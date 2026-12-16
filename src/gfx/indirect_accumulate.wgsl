// Indirect chain, pass 4: temporal accumulation. Reprojects the previous
// accumulated result with this frame's velocity, rejects history whose stored
// depth disagrees with the current surface, and blends in the current frame.

// Mirror of `IndirectParams` (336 bytes); see `indirect_horizon.wgsl`.
struct IndirectParams {
    size: vec4<f32>,
    full: vec4<f32>,
    proj: vec4<f32>,
    view_from_world: mat4x4<f32>,
    ao: vec4<f32>,
    gi: vec4<f32>,
    march: vec4<f32>,
    temporal: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: IndirectParams;
@group(0) @binding(1) var current: texture_2d<f32>;
@group(0) @binding(2) var depth_now: texture_2d<f32>;
// Full-resolution motion: prev_uv - curr_uv, bottom-up uv.
@group(0) @binding(3) var velocity: texture_2d<f32>;
@group(0) @binding(4) var history: texture_2d<f32>;
@group(0) @binding(5) var depth_prev: texture_2d<f32>;
@group(0) @binding(6) var history_sampler: sampler;
@group(0) @binding(7) var out_tex: texture_storage_2d<rgba16float, write>;

const SKY_DEPTH: f32 = 65000.0;

@compute @workgroup_size(8, 8)
fn accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let max_q = vec2<i32>(P.size.xy) - vec2<i32>(1);
    let march_xy = P.march.zw;
    let depth_size = P.size.xy * march_xy;
    let dmax = vec2<i32>(round(depth_size)) - vec2<i32>(1);
    let cur = textureLoad(current, q, 0);
    // q is inside [0, max_q], so the lower depth clamp is unnecessary.
    let dq0 = min(vec2<i32>(vec2<f32>(q) * march_xy), dmax);
    let dc = textureLoad(depth_now, dq0, 0).r;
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
    let prev_uv = uv + vel + P.temporal.zw * P.full.zw;

    // Weight of the current frame: 1 starts a fresh history.
    var weight = 1.0;
    if P.march.y < 0.5 && all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0)) {
        let pq = clamp(vec2<i32>(floor(prev_uv * depth_size)), vec2<i32>(0), dmax);
        let dp = textureLoad(depth_prev, pq, 0).r;
        if dp < SKY_DEPTH * 0.5 && abs(dp - dc) <= P.temporal.y * dc + 0.02 {
            // Static pixels keep a longer history; moving ones take the new
            // frame sooner so trails stay short.
            let motion_texels = length(vel * P.size.xy);
            let static_weight = P.temporal.x * 0.5;
            weight = mix(static_weight, P.temporal.x, smoothstep(0.0, 1.0, motion_texels));
            weight = max(weight, clamp(motion_texels * 0.0625, 0.0, 0.6));
        }
    }
    // A fresh history is never read: an uninitialised image may hold NaN.
    if weight >= 1.0 {
        textureStore(out_tex, q, cur);
        return;
    }
    // The centre is `cur` itself (already loaded and on the finite-depth side).
    var mn = cur;
    var mx = cur;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nq = clamp(q + vec2<i32>(dx, dy), vec2<i32>(0), max_q);
            let dqn = min(vec2<i32>(vec2<f32>(nq) * march_xy), dmax);
            let ds = textureLoad(depth_now, dqn, 0).r;
            if ds < SKY_DEPTH * 0.5 && abs(ds - dc) <= 0.08 * dc + 0.03 {
                let s = textureLoad(current, nq, 0);
                mn = min(mn, s);
                mx = max(mx, s);
            }
        }
    }
    let centre = 0.5 * (mn + mx);
    let half_range = max(0.5 * (mx - mn) * 2.0, vec4<f32>(0.04, 0.04, 0.04, 0.05));
    let hist = clamp(textureSampleLevel(history, history_sampler, prev_uv, 0.0), centre - half_range, centre + half_range);
    let out = mix(hist, cur, weight);
    textureStore(out_tex, q, out);
}
