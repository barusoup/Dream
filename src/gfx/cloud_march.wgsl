// Panorama cloud march: fills the sky environment panorama for this frame. The
// dispatch covers only this frame's refresh block (one texel in each
// `stride x stride` block, or every texel on a full refresh), so no thread idles
// through a warp that marches for one lane. The Rust side first copies the
// previous panorama into the write image (`cloud_panorama_copy.wgsl`), so
// refreshed texels march and blend over their previous value while the rest
// carry over. A full refresh (first fill, settings change, history reset)
// replaces every texel.
// Writes rgb = in-scattered cloud radiance and a = transmittance through the
// layer. The panorama feeds the sky environment map only; the view clouds are
// marched per pixel (cloud_view_march.wgsl). Prepended with atmo_common.wgsl
// and cloud_common.wgsl, which hold the density and march core.

@group(0) @binding(0) var<uniform> atmo: AtmoParams;
@group(0) @binding(1) var<uniform> cp: CloudParams;
@group(0) @binding(2) var cloud_base: texture_3d<f32>;
@group(0) @binding(3) var cloud_detail: texture_3d<f32>;
@group(0) @binding(4) var cloud_samp: sampler;
@group(0) @binding(5) var tlut: texture_2d<f32>;
@group(0) @binding(6) var skyview: texture_2d<f32>;
@group(0) @binding(7) var lut_sampler: sampler;
@group(0) @binding(8) var panorama: texture_storage_2d<rgba16float, write>;
// The previous frame's panorama.
@group(0) @binding(9) var prev_panorama: texture_2d<f32>;
// Developer weather map (a dummy while none is supplied).
@group(0) @binding(10) var weather_tex: texture_2d<f32>;
@group(0) @binding(11) var weather_samp: sampler;

// Weight of a refreshed texel's new sample against its previous value.
const PANORAMA_BLEND: f32 = 0.35;

fn cloud_march(dir: vec3<f32>, texel: vec2<u32>, amb_zenith: vec3<f32>, jitter: f32) -> vec4<f32> {
    if dir.y < 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    cloud_pix = 6.2831853 / f32(textureDimensions(panorama).x);
    // March every live layer along its span (thin layers as a sheet),
    // composite in ray-entry order and apply aerial perspective once.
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
        let o = cloud_planet_centre(cp.cam, layer);
        let span = cloud_layer_span(o, dir, layer);
        if span.y <= span.x {
            continue;
        }
        if layer.z < CLOUD_SHEET_M {
            hits[li] = cloud_sheet_layer(atmo, cloud_base, cloud_detail, weather_tex,
                cloud_samp, weather_samp, tlut, lut_sampler, dir, span.x, span.y, amb_zenith,
                li);
        } else {
            let t1 = min(span.y, span.x + layer.w);
            let steps = u32(cp.look.z);
            let dt = (t1 - span.x) / f32(max(steps, 1u));
            // Coarse steps through empty space and a half step inside cloud,
            // after stepping back onto the entry: a uniform grid puts the
            // first sample inside a dense cloud at a depth that cycles
            // smoothly across texels, which draws its lighting as wood-grain
            // contour bands. Dense cloud is opaque within a few fine steps,
            // so the 1.5x budget is rarely reached.
            hits[li] = cloud_integrate_layer(atmo, cloud_base, cloud_detail, weather_tex,
                cloud_samp, weather_samp, tlut, skyview, lut_sampler, dir, span.x, t1, dt * 0.5,
                dt, steps + steps / 2u, jitter, amb_zenith, 0.0, li, false);
        }
        entries[li] = span.x;
    }
    let hit = cloud_apply_aerial(atmo, skyview, lut_sampler, dir,
        cloud_composite_layers(hits, entries));
    return vec4<f32>(hit.light, hit.trans);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = vec2<u32>(u32(cp.panorama.x), u32(cp.panorama.y));
    if gid.x >= size.x || gid.y >= size.y {
        return;
    }
    let full = cp.panorama.z > 0.5;
    let stride = u32(cp.refresh.x);
    let texel = gid.xy * stride + vec2<u32>(u32(cp.refresh.y), u32(cp.refresh.z));
    if texel.x >= size.x || texel.y >= size.y {
        return;
    }
    let prev = textureLoad(prev_panorama, vec2<i32>(texel), 0);
    let sun = atmo.sun_dir.xyz;
    let zenith_uv = atmo_skyview_uv(atmo, vec3<f32>(0.0, 1.0, 0.0), sun);
    let amb_zenith = textureSampleLevel(skyview, lut_sampler, zenith_uv, 0.0).rgb * atmo.camera.w;
    let uv = (vec2<f32>(texel) + 0.5) / vec2<f32>(size);
    let dir = cloud_panorama_dir(uv);
    // Full-frame resets use midpoint sampling to avoid freezing per-texel
    // dither noise into unrefreshed tiles; incremental refreshes dither in
    // time with golden-ratio offsets so they converge smoothly.
    let temporal_jitter = fract(cp.refresh.w * 0.6180339887 + cloud_ign(vec2<f32>(texel)));
    let jitter = select(temporal_jitter, 0.5, full);
    let sample = cloud_march(dir, texel, amb_zenith, jitter);
    let out = select(mix(prev, sample, PANORAMA_BLEND), sample, full);
    textureStore(panorama, vec2<i32>(texel), out);
}
