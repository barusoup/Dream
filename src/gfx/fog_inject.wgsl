// Fog inject pass: scattering (rgb, per metre) and extinction (a, per metre)
// per froxel, with temporal reprojection of the previous volume. Prepended
// with fog_common.wgsl at load. Dispatch: (width / 8, height / 8, slices).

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

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u32(fog.grid.x);
    let height = u32(fog.grid.y);
    let slices = u32(fog.grid.z);
    if gid.x >= width || gid.y >= height || gid.z >= slices {
        return;
    }
    let near = fog.grid.w;
    let dist = fog.range.x;
    let n = fog.grid.z;
    let k = f32(gid.z);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(width), f32(height));
    let ndc = uv * 2.0 - vec2<f32>(1.0);
    let tan_x = fog.tan_fov.x;
    let tan_y = fog.tan_fov.y;
    let cam = fog.cam_pos.xyz;
    // World-space ray per unit of view depth for this froxel column. Every
    // slice lies on the same ray, so one matrix multiply serves the current
    // slice, local-light depth and temporal reprojection, and the ray's
    // direction is shared by all of them.
    let ray_world = (fog.cam_to_world * vec4<f32>(ndc.x * tan_x, ndc.y * tan_y, -1.0, 0.0)).xyz;
    let log_ratio = log2(dist / near);
    let slice_z = near * exp2(log_ratio * ((k + fog.light.w) / n));
    let world = cam + ray_world * slice_z;
    let density = fog_density(fog, world);
    var value = vec4<f32>(0.0);
    if density > 1e-7 {
        let inv_ray = inverseSqrt(max(dot(ray_world, ray_world), 1e-20));
        let dir = ray_world * inv_ray;
        let cos_sd = dot(dir, fog.sun_dir.xyz);
        let vis = fog_shadow(lf, shadow_map, shadow_cmp, cam, world)
            * fog_cloud_visibility(lf, cloud_shadow_map, lin, world);
        let albedo = fog.scatter.rgb;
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
        let scatter = albedo * density * (sun_term + ambient + local);
        value = vec4<f32>(scatter, density);
    }

    // Reproject the unjittered centre of this froxel into the previous volume.
    if fog.wind.w > 0.0 && fog.range.w < 0.5 {
        let centre_z = near * exp2(log_ratio * ((k + 0.5) / n));
        let centre = cam + ray_world * centre_z;
        let prev = fog.prev_view_proj * vec4<f32>(centre, 1.0);
        if prev.w > near && prev.w < dist {
            let uvp = prev.xy / prev.w * 0.5 + vec2<f32>(0.5);
            let sp = n * log2(max(prev.w, near) / near) / log_ratio;
            if uvp.x >= 0.0 && uvp.x <= 1.0 && uvp.y >= 0.0 && uvp.y <= 1.0 {
                // Injected texels are centred on their slice: texel k sits at s = k + 0.5.
                let hist = textureSampleLevel(history, lin, vec3<f32>(uvp, sp / n), 0.0);
                value = mix(value, hist, fog.wind.w);
            }
        }
    }
    textureStore(current, vec3<i32>(vec2<i32>(gid.xy), i32(gid.z)), value);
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
