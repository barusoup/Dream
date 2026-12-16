// Screen-space reflections, pass 2: temporal accumulation. The previous
// accumulated result is reprojected with the surface velocity and the sampled
// full-resolution texel's motion, rejected where the stored depth disagrees with
// the current surface, clamped to the local mean plus or minus 2 sigma of the
// confident samples in the current 3x3 neighbourhood (floor 0.04) and blended
// with the current trace premultiplied by confidence. Fast motion raises the
// current-frame weight so trails stay short.
//
// Mirror of `ReflectionParams`; see reflection_trace.wgsl.

struct ReflectionParams {
    size: vec4<f32>,
    full: vec4<f32>,
    depth: vec4<f32>,
    proj: vec4<f32>,
    view_from_world: mat4x4<f32>,
    trace: vec4<f32>,
    surface: vec4<f32>,
    frame: vec4<f32>,
    temporal: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: ReflectionParams;
// This frame's trace (rgb colour, a confidence).
@group(0) @binding(1) var raw: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
// Full-resolution motion: prev_uv - curr_uv, bottom-up uv.
@group(0) @binding(3) var velocity: texture_2d<f32>;
// The previous accumulated result (same format as `raw`).
@group(0) @binding(4) var history: texture_2d<f32>;
@group(0) @binding(5) var depth_prev: texture_2d<f32>;
@group(0) @binding(6) var history_sampler: sampler;
@group(0) @binding(7) var out_tex: texture_storage_2d<rgba16float, write>;

const SKY_DEPTH: f32 = 65000.0;

// Linear depth at UV `uv` (depth texel containing it).
fn depth_at_uv(tex: texture_2d<f32>, uv: vec2<f32>, dmax: vec2<i32>) -> f32 {
    let dq = clamp(vec2<i32>(floor(uv * P.depth.xy)), vec2<i32>(0), dmax);
    return textureLoad(tex, dq, 0).r;
}

@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let size_max = vec2<i32>(P.size.xy) - vec2<i32>(1);
    let dmax = vec2<i32>(round(P.depth.xy)) - vec2<i32>(1);
    let depth_scale = P.depth.xy * P.size.zw;
    let cur = textureLoad(raw, q, 0);
    let dq = clamp(vec2<i32>(vec2<f32>(q) * depth_scale), vec2<i32>(0), dmax);
    let dc = textureLoad(linear_depth, dq, 0).r;
    if dc >= SKY_DEPTH * 0.5 {
        textureStore(out_tex, q, cur);
        return;
    }

    let full_max = vec2<i32>(P.full.xy) - vec2<i32>(1);
    // The full-resolution texel at the working texel's top-left; the trace
    // reconstructs that texel's centre, so the history UV must use it too.
    let fq = clamp(vec2<i32>(vec2<f32>(q) * P.full.xy * P.size.zw), vec2<i32>(0), full_max);
    let uv = (vec2<f32>(fq) + vec2<f32>(0.5)) * P.full.zw;
    let vel = textureLoad(velocity, fq, 0).xy;
    // The history is stored at jittered sample positions, so the reprojection
    // also carries the current-minus-previous jitter offset.
    let prev_uv = uv + vel + P.frame.zw * P.full.zw;

    // Blend weight of the current frame: 1 starts a fresh history. Decide this
    // before reading the neighbourhood so rejected pixels skip those loads.
    var weight = 1.0;
    if P.frame.y < 0.5 && all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0)) {
        let dp = depth_at_uv(depth_prev, prev_uv, dmax);
        // The current pixel is already known to be a surface (the sky early-out
        // above), so only the previous depth can be sky here.
        if dp < SKY_DEPTH * 0.5 && abs(dp - dc) <= P.temporal.y * dc + 0.02 {
            // Static pixels keep a longer history; moving ones take the new
            // frame sooner so trails stay short.
            let motion_texels = length(vel * P.size.xy);
            let static_weight = P.temporal.x * 0.5;
            weight = mix(static_weight, P.temporal.x, smoothstep(0.0, 1.0, motion_texels));
            weight = max(weight, clamp(motion_texels / 16.0, 0.0, 0.75));
        }
    }
    // A fresh history is never read: an uninitialised image may hold NaN.
    if weight >= 1.0 {
        textureStore(out_tex, q, cur);
        return;
    }

    let hist = textureSampleLevel(history, history_sampler, prev_uv, 0.0);
    var hist_rgb = hist.rgb;
    var hist_a = hist.a;
    // A pixel with no current confidence keeps only the temporal fade.
    var mn = cur.rgb;
    var mx = cur.rgb;
    var mn_a = cur.a;
    var mx_a = cur.a;
    var sum = cur.rgb;
    var sum2 = cur.rgb * cur.rgb;
    var count = select(0.0, 1.0, cur.a > 0.01);
    if cur.a > 0.01 {
        // Variance clipping of the history against the confident samples of the
        // current 3x3 neighbourhood (SVGF-style: keep history within 2 sigma
        // of the local mean, floor 0.04). The centre was loaded above.
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let s = textureLoad(raw, clamp(q + vec2<i32>(dx, dy), vec2<i32>(0), size_max), 0);
                if s.a > 0.01 {
                    mn = min(mn, s.rgb);
                    mx = max(mx, s.rgb);
                    mn_a = min(mn_a, s.a);
                    mx_a = max(mx_a, s.a);
                    sum += s.rgb;
                    sum2 += s.rgb * s.rgb;
                    count += 1.0;
                }
            }
        }
        let mean = sum / count;
        let sigma = sqrt(max(sum2 / count - mean * mean, vec3<f32>(0.0)));
        let half_range = max(sigma * 2.0, vec3<f32>(0.04));
        hist_rgb = clamp(hist_rgb, mean - half_range, mean + half_range);
        hist_a = clamp(hist_a, mn_a * 0.5, max(mx_a * 1.25, 0.05));
    }
    let pm = mix(hist_rgb * hist_a, cur.rgb * cur.a, weight);
    let conf = mix(hist_a, cur.a, weight);
    let rgb = select(vec3<f32>(0.0), pm / max(conf, 1e-4), conf > 1e-4);
    textureStore(out_tex, q, vec4<f32>(rgb, conf));
}
