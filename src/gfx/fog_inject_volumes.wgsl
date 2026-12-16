// Fog inject pass with local fog volumes: scattering (rgb, per metre) and
// extinction (a, per metre) per froxel, with temporal reprojection of the
// previous volume. Prepended with fog_common.wgsl at load. Dispatch:
// (width / 8, height / 8, slices). This is the volumes variant of
// fog_inject.wgsl; both share fog_common.wgsl. Volume parameters ride in
// otherwise-unused FogParams components: range.z volume count, sun_color.w
// local-light scatter multiplier, tan_fov.w slice exponent, cam_pos.w time.

@group(0) @binding(0) var<uniform> fog: FogParams;
@group(0) @binding(1) var history: texture_3d<f32>;
@group(0) @binding(2) var lin: sampler;
@group(0) @binding(3) var current: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var shadow_map: texture_depth_2d_array;
@group(0) @binding(5) var shadow_cmp: sampler_comparison;
@group(0) @binding(6) var<uniform> lf: LightingFrame;
// Cloud shadow map of this frame slot (R32F), sampled with `lin`.
@group(0) @binding(7) var cloud_shadow_map: texture_2d<f32>;

// Local light records and cluster indices (the buffers the scene shading
// reads at set 3 bindings 11/12). Gated on `lf.clusters.x`; the dummies
// bound when no lights are set are never read past that gate.
struct LightRecord {
    pos_range: vec4<f32>, // xyz position (world), w range
    color: vec4<f32>,     // rgb colour * intensity, w source radius
    dir_cos: vec4<f32>,   // xyz direction, w cos(outer), -2 for point lights
    params: vec4<f32>,    // x cos(inner), y shadows, z volumetric, w unused
};
struct LightBuffer {
    lights: array<LightRecord>,
};
@group(0) @binding(8) var<storage, read> fog_lights: LightBuffer;
struct ClusterBuffer {
    data: array<u32>,
};
@group(0) @binding(9) var<storage, read> fog_clusters: ClusterBuffer;

// Local fog volume records (see `FogVolumeRecord` in render/fog.rs). Gated
// on `fog.range.z`; the dummy bound when no volumes are set is never read
// past that gate.
struct FogVolumeRecord {
    position_shape: vec4<f32>,      // xyz position (world), w shape (0 box, 1 ellipsoid)
    rotation: vec4<f32>,            // xyzw quaternion (local axes to world axes)
    half_extents_density: vec4<f32>, // xyz half extents / radii, w density (1/m)
    albedo_edge: vec4<f32>,         // rgb albedo, w edge falloff (fraction of extent)
    emission_noise: vec4<f32>,      // rgb emission, w noise strength
    noise_speed_scale: vec4<f32>,   // xyz noise speed (m/s), w noise scale (m)
    aabb_min_height: vec4<f32>,     // xyz AABB minimum (world), w height falloff (1/m)
    aabb_max: vec4<f32>,            // xyz AABB maximum (world), w unused
};
struct FogVolumeBuffer {
    volumes: array<FogVolumeRecord>,
};
@group(0) @binding(10) var<storage, read> fog_volumes: FogVolumeBuffer;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let width = u32(fog.grid.x);
    let height = u32(fog.grid.y);
    let slices = u32(fog.grid.z);
    if gid.x >= width || gid.y >= height || gid.z >= slices {
        return;
    }
    let near = fog.grid.w;
    let dist = fog.range.x;
    let n = fog.grid.z;
    let exponent = fog.tan_fov.w;
    let k = f32(gid.z);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(width), f32(height));
    let ndc = uv * 2.0 - vec2<f32>(1.0);
    let cam = fog.cam_pos.xyz;
    // World-space ray per unit of view depth for this froxel column. Every
    // slice lies on the same ray, so one matrix multiply serves the current
    // slice, local-light depth and temporal reprojection, and the ray's
    // direction is shared by all of them.
    let ray_world = (fog.cam_to_world * vec4<f32>(ndc.x * fog.tan_fov.x, ndc.y * fog.tan_fov.y, -1.0, 0.0)).xyz;
    let log_ratio = log2(dist / near);
    let slice_z = fog_slice_depth_log(k + fog.light.w, near, n, log_ratio, exponent);
    let world = cam + ray_world * slice_z;
    let density = fog_density(fog, world);

    // Local fog volumes covering this froxel. The density terms need no
    // lighting yet (the sun, ambient and local-light terms below are the
    // same for every volume at this froxel), so accumulate the
    // albedo-weighted density and the emission, then light the sum once.
    // Volumes are culled per workgroup: every thread of this workgroup
    // computes the same AABB of its 8x8 froxel footprint over this slice's
    // depth span, and only volumes overlapping it are tested per froxel.
    var vol_density = 0.0;
    var vol_albedo = vec3<f32>(0.0);
    var vol_emission = vec3<f32>(0.0);
    let volume_count = u32(fog.range.z + 0.5);
    if volume_count > 0u {
        let cell = vec2<i32>(gid.xy) - vec2<i32>(lid.xy);
        let wg = fog_workgroup_aabb(fog, cell, k, near, n, log_ratio, exponent);
        let wg_min = wg[0];
        let wg_max = wg[1];
        for (var i = 0u; i < volume_count; i++) {
            let rec = fog_volumes.volumes[i];
            if any(rec.aabb_min_height.xyz > wg_max) || any(rec.aabb_max.xyz < wg_min) {
                continue;
            }
            let d = fog_volume_shape_density(rec, world, fog.cam_pos.w);
            if d <= 1e-7 {
                continue;
            }
            vol_density += d;
            vol_albedo += d * rec.albedo_edge.rgb;
            vol_emission += d * rec.emission_noise.rgb;
        }
    }

    var value = vec4<f32>(0.0);
    let total_density = density + vol_density;
    if total_density > 1e-7 {
        let dir = ray_world * inverseSqrt(max(dot(ray_world, ray_world), 1e-20));
        let cos_sd = dot(dir, fog.sun_dir.xyz);
        let vis = fog_shadow(lf, shadow_map, shadow_cmp, cam, world)
            * fog_cloud_visibility(lf, cloud_shadow_map, lin, world);
        let sun_term = fog.sun_color.rgb * vis * fog_hg(cos_sd, fog.scatter.w) * fog.light.y;
        let ambient = fog.ambient.rgb * fog.light.x;
        // Local lights scatter in the fog like the sun: colour * windowed
        // falloff * spot cone * volumetric multiplier * phase along the
        // view ray. Only the froxel's cluster lights are tested (the same
        // cluster math as the scene shading, from this froxel's screen
        // position and slice depth).
        var local = vec3<f32>(0.0);
        if lf.clusters.x > 0.5 {
            let frag = uv * lf.screen.xy;
            let cid = fog_cluster_index(lf, frag, slice_z);
            let offset = fog_clusters.data[cid * 2u];
            let count = fog_clusters.data[cid * 2u + 1u];
            for (var i = 0u; i < count; i++) {
                let rec = fog_lights.lights[fog_clusters.data[offset + i]];
                let to_light = rec.pos_range.xyz - world;
                let d = length(to_light);
                let range = rec.pos_range.w;
                if d > range || d < 1e-6 {
                    continue;
                }
                let l = to_light / d;
                let dc = max(d, rec.color.w);
                let x = clamp(dc / range, 0.0, 1.0);
                let x2 = x * x;
                let win = 1.0 - x2 * x2;
                let falloff = win * win / (dc * dc + 1e-4);
                var spot = 1.0;
                if rec.dir_cos.w > -1.0 {
                    let cosl = dot(-l, rec.dir_cos.xyz);
                    if rec.params.x > rec.dir_cos.w {
                        spot = smoothstep(rec.dir_cos.w, rec.params.x, cosl);
                    } else {
                        spot = select(0.0, 1.0, cosl >= rec.dir_cos.w);
                    }
                    if spot <= 0.0 {
                        continue;
                    }
                }
                local += rec.color.rgb * falloff * spot * rec.params.z
                    * fog_hg(dot(dir, l), fog.scatter.w);
            }
        }
        let lighting = sun_term + ambient + local * fog.sun_color.w;
        let scatter = fog.scatter.rgb * density * lighting
            + vol_albedo * lighting + vol_emission;
        value = vec4<f32>(scatter, total_density);
    }

    // Reproject the unjittered centre of this froxel into the previous volume.
    if fog.wind.w > 0.0 && fog.range.w < 0.5 {
        let centre_z = fog_slice_depth_log(k + 0.5, near, n, log_ratio, exponent);
        let centre = cam + ray_world * centre_z;
        let prev = fog.prev_view_proj * vec4<f32>(centre, 1.0);
        if prev.w > near && prev.w < dist {
            let uvp = prev.xy / prev.w * 0.5 + vec2<f32>(0.5);
            let r = log2(max(prev.w, near) / near) / log_ratio;
            var sp = n * r;
            if exponent != 1.0 {
                sp = n * pow(max(r, 0.0), 1.0 / exponent);
            }
            if uvp.x >= 0.0 && uvp.x <= 1.0 && uvp.y >= 0.0 && uvp.y <= 1.0 {
                // Injected texels are centred on their slice: texel k sits at s = k + 0.5.
                let hist = textureSampleLevel(history, lin, vec3<f32>(uvp, sp / n), 0.0);
                var weight = fog.wind.w;
                if volume_count > 0u {
                    // A volume that moved (or noise that turned over) leaves
                    // history from the wrong place behind: where the fresh
                    // extinction disagrees with the reprojected history,
                    // trust the fresh sample instead of smearing the volume
                    // along its motion. Static volumes agree and keep the
                    // full temporal weight.
                    weight *= exp(-abs(value.a - hist.a) * 12.0);
                }
                value = mix(value, hist, weight);
            }
        }
    }
    textureStore(current, vec3<i32>(vec2<i32>(gid.xy), i32(gid.z)), value);
}

// Rotate `v` by the unit quaternion `q` (xyzw).
fn fog_quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let uv = cross(q.xyz, v);
    return v + 2.0 * (q.w * uv + cross(q.xyz, uv));
}

// Extinction (1/m) of one volume at a world position and scene time: shape
// SDF with edge falloff, height falloff from the bottom of the volume's
// AABB, and animated noise (mean 1). Mirrors `fog_volume_density` in
// render/fog.rs.
fn fog_volume_shape_density(rec: FogVolumeRecord, world: vec3<f32>, time: f32) -> f32 {
    let rel = world - rec.position_shape.xyz;
    // World to local: rotate by the conjugate quaternion.
    let inv = vec4<f32>(-rec.rotation.xyz, rec.rotation.w);
    let local = fog_quat_rotate(inv, rel);
    let q = local / rec.half_extents_density.xyz;
    var m = length(q);
    if rec.position_shape.w < 0.5 {
        m = max(abs(q.x), max(abs(q.y), abs(q.z)));
    }
    let edge = rec.albedo_edge.w;
    var factor = 1.0;
    if edge > 0.0 {
        factor = 1.0 - smoothstep(1.0 - edge, 1.0, m);
    } else {
        factor = select(0.0, 1.0, m <= 1.0);
    }
    if factor <= 0.0 {
        return 0.0;
    }
    let height = exp(-rec.aabb_min_height.w * max(world.y - rec.aabb_min_height.y, 0.0));
    var noise_factor = 1.0;
    let strength = rec.emission_noise.w;
    if strength > 0.0 {
        let at = (world - rec.noise_speed_scale.xyz * time) / rec.noise_speed_scale.w;
        noise_factor = 1.0 - strength + 2.0 * strength * fog_fbm(at);
    }
    return rec.half_extents_density.w * factor * height * noise_factor;
}

// World-space AABB of this workgroup's froxel footprint: the 8x8 screen cell
// at the slice's near and far depth bounds. Every thread computes the same
// box, so no workgroup reduction is needed. `cell` is the workgroup's first
// froxel (global id minus local id). Returns (min, max).
fn fog_workgroup_aabb(p: FogParams, cell: vec2<i32>, k: f32, near: f32, n: f32, log_ratio: f32, exponent: f32) -> array<vec3<f32>, 2> {
    let grid = vec2<f32>(p.grid.xy);
    let lo = clamp(vec2<f32>(cell) / grid, vec2<f32>(0.0), vec2<f32>(1.0));
    let hi = clamp(vec2<f32>(cell + vec2<i32>(8)) / grid, vec2<f32>(0.0), vec2<f32>(1.0));
    let z0 = fog_slice_depth_log(k, near, n, log_ratio, exponent);
    let z1 = fog_slice_depth_log(k + 1.0, near, n, log_ratio, exponent);
    var mn = vec3<f32>(1e30);
    var mx = vec3<f32>(-1e30);
    for (var ix = 0u; ix < 2u; ix++) {
        for (var iy = 0u; iy < 2u; iy++) {
            for (var iz = 0u; iz < 2u; iz++) {
                let uv = vec2<f32>(select(lo.x, hi.x, ix == 1u), select(lo.y, hi.y, iy == 1u));
                let z = select(z0, z1, iz == 1u);
                let wpos = fog_world_at(p, uv * 2.0 - vec2<f32>(1.0), z);
                mn = min(mn, wpos);
                mx = max(mx, wpos);
            }
        }
    }
    return array<vec3<f32>, 2>(mn, mx);
}

// Cluster index of a froxel centre: `frag` in render-target pixels at view
// depth `view_depth`. Mirrors `lighting_cluster_index` in lighting.wgsl and
// `cluster_index` in lighting::lights; keep the three in step.
fn fog_cluster_index(lf: LightingFrame, frag: vec2<f32>, view_depth: f32) -> u32 {
    let grid = lf.cluster_grid;
    let c = lf.clusters;
    let uv = frag / max(lf.screen.xy, vec2<f32>(1.0));
    let x = u32(clamp(floor(uv.x * grid.x), 0.0, grid.x - 1.0));
    let y = u32(clamp(floor(uv.y * grid.y), 0.0, grid.y - 1.0));
    var z = 0u;
    if view_depth > c.y && c.w > 0.0 {
        z = u32(clamp(floor(log(view_depth / c.y) / c.w * grid.z), 0.0, grid.z - 1.0));
    }
    return x + y * u32(grid.x) + z * u32(grid.x * grid.y);
}

// World position of the view-space point at ndc (x, y) and view depth z.
fn fog_world_at(p: FogParams, ndc: vec2<f32>, z: f32) -> vec3<f32> {
    let view = vec4<f32>(ndc.x * p.tan_fov.x * z, ndc.y * p.tan_fov.y * z, -z, 1.0);
    return (p.cam_to_world * view).xyz;
}

// Slice mapping with the distribution exponent (see `slice_depth` in
// gfx/fog.rs) and the frame's precomputed log2(dist / near). Exponent 1 is
// the exponential mapping (taken exactly, without the pow).
fn fog_slice_depth_log(s: f32, near: f32, n: f32, log_ratio: f32, exponent: f32) -> f32 {
    let t = s / n;
    var p = t;
    if exponent != 1.0 {
        p = pow(t, exponent);
    }
    return near * exp2(log_ratio * p);
}
