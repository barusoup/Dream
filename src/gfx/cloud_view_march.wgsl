// Per-pixel view cloud march (gfx/cloud_view.rs). Each texel of the half-
// resolution grid marches the cloud layer along the ray through one full-
// resolution pixel: `fp = 2 * gid.xy + o` for this frame's 2x2 offset `o`.
// The march stops at that pixel's scene depth and writes radiance/transmittance
// plus front/back distances (negative back = geometry). Prepended with
// atmo_common.wgsl and cloud_common.wgsl.

@group(0) @binding(0) var<uniform> vp: ViewParams;
@group(0) @binding(1) var<uniform> cp: CloudParams;
@group(0) @binding(2) var<uniform> atmo: AtmoParams;
@group(0) @binding(3) var cloud_base: texture_3d<f32>;
@group(0) @binding(4) var cloud_detail: texture_3d<f32>;
@group(0) @binding(5) var cloud_samp: sampler;
@group(0) @binding(6) var tlut: texture_2d<f32>;
@group(0) @binding(7) var skyview: texture_2d<f32>;
@group(0) @binding(8) var lut_sampler: sampler;
// Linear view depth of the scene (metres), at its own resolution.
@group(0) @binding(9) var scene_depth: texture_2d<f32>;
@group(0) @binding(10) var low_colour: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var low_dist: texture_storage_2d<rg32float, write>;
// Developer weather map (a dummy while none is supplied).
@group(0) @binding(12) var weather_tex: texture_2d<f32>;
@group(0) @binding(13) var weather_samp: sampler;

// Farthest linear depth of the render-target pixels at q, read from the depth
// texture, which may be at a coarser resolution than the render target.
fn view_depth_at(q: vec2<u32>) -> f32 {
    let dims = vec2<u32>(textureDimensions(scene_depth));
    let full = vec2<u32>(vp.screen.xy);
    // Uniform branch: the linear depth is full resolution whenever clouds
    // are on, so the rescaling division is skipped in that case.
    if (all(dims == full)) {
        return textureLoad(scene_depth, vec2<i32>(q), 0).r;
    }
    let t = min(q * dims / full, dims - 1u);
    return textureLoad(scene_depth, vec2<i32>(t), 0).r;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let low = vec2<u32>(vp.res.zw);
    if gid.x >= low.x || gid.y >= low.y {
        return;
    }
    let frame = u32(vp.state.x);
    var offs = array<vec2<u32>, 4>(vec2<u32>(0u, 0u), vec2<u32>(1u, 1u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u));
    let o = offs[frame % 4u];
    let full = vec2<u32>(vp.screen.xy);
    let fp = gid.xy * 2u + o;
    let out_c = vec2<i32>(gid.xy);
    if fp.x >= full.x || fp.y >= full.y {
        textureStore(low_colour, out_c, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(low_dist, out_c, vec4<f32>(CLOUD_NO_HIT, CLOUD_NO_HIT, 0.0, 0.0));
        return;
    }

    let z = view_depth_at(fp);
    let geom = z < CLOUD_SKY_DEPTH;
    let dir = cloud_view_ray(vp, vec2<f32>(fp) + 0.5);
    cloud_pix = length(cloud_view_ray(vp, vec2<f32>(fp) + vec2<f32>(1.5, 0.5)) - dir);

    let sun = atmo.sun_dir.xyz;
    let zenith_uv = atmo_skyview_uv(atmo, vec3<f32>(0.0, 1.0, 0.0), sun);
    let amb_zenith = textureSampleLevel(skyview, lut_sampler, zenith_uv, 0.0).rgb * atmo.camera.w;

    let jitter = fract(
        0.7548776662 * f32(fp.x)
            + 0.5698402910 * f32(fp.y)
            + 0.61803398875 * f32(frame / 4u),
    );
    // March every live layer over its depth-clipped span, composite in
    // ray-entry order and apply aerial perspective once. Near-camera fine/
    // coarse steps scale with distance in `cloud_integrate_layer` so close
    // and inside views stay finely sampled without overflowing the budget on
    // 60 km horizon rays. Thin layers render as a sheet (one sample).
    var hits: array<CloudHit, 4>;
    var entries: array<f32, 4>;
    let empty = CloudHit(vec3<f32>(0.0), 1.0, CLOUD_NO_HIT, CLOUD_NO_HIT, 0.0);
    for (var li = 0; li < 4; li++) {
        hits[li] = empty;
        entries[li] = CLOUD_NO_HIT;
        let layer = cloud_layer_slot(li, 0);
        if cloud_layer_slot(li, 1).x <= 0.0 {
            continue;
        }
        var span = cloud_layer_span(cloud_planet_centre(cp.cam, layer), dir, layer);
        if geom {
            span.y = min(span.y, z / max(dot(dir, vp.fwd.xyz), 1e-3));
        }
        if span.y <= span.x {
            continue;
        }
        if layer.z < CLOUD_SHEET_M {
            hits[li] = cloud_sheet_layer(atmo, cloud_base, cloud_detail, weather_tex,
                cloud_samp, weather_samp, tlut, lut_sampler, dir, span.x, span.y, amb_zenith,
                li);
        } else {
            // Steps follow the layer thickness, capped by the cloud's noise scale:
            // a thick storm deck would otherwise step past its own features at
            // distance and quantise their edges into per-row teeth.
            let fine = clamp(min(layer.z / max(vp.march.x * 1.1, 24.0),
                cloud_layer_slot(li, 1).z / 200.0), 16.0, 96.0);
            hits[li] = cloud_integrate_layer(atmo, cloud_base, cloud_detail, weather_tex,
                cloud_samp, weather_samp, tlut, skyview, lut_sampler, dir, span.x, span.y,
                fine, fine * 2.5, u32(vp.march.x) * 5u, jitter, amb_zenith, vp.march.y, li, true);
        }
        entries[li] = span.x;
    }
    let hit = cloud_apply_aerial(atmo, skyview, lut_sampler, dir,
        cloud_composite_layers(hits, entries));

    var back = max(hit.back, 1.0);
    if geom {
        back = -back;
    }
    textureStore(low_colour, out_c, vec4<f32>(hit.light, hit.trans));
    textureStore(low_dist, out_c, vec4<f32>(hit.front, back, 0.0, 0.0));
}
