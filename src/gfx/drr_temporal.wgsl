// Dream Ray Reconstruction, pass 1: temporal accumulation of the raw path
// tracing diffuse and specular estimates at the PT working resolution.
//
// Static pixels use a true running mean: the history alpha channel stores the
// effective sample count (1..64), so the new sample gets weight 1/(n+1). That
// converges much faster and more smoothly than a fixed exponential blend when
// the trace is one sample per pixel. Moving pixels and history that disagrees
// with the current neighbourhood fall back toward the current sample. The
// current sample is outlier-clamped in luminance against the 3x3 neighbourhood
// statistics so single fireflies cannot poison the running mean.
//
// Mirror of PtParams in pt_trace.wgsl. Depth textures are the shared linear
// depth at its own resolution (P.depth.xy); the velocity buffer is the render
// resolution texture (P.full.xy).
struct PtParams {
    size: vec4<f32>, full: vec4<f32>, depth: vec4<f32>, proj: vec4<f32>,
    view_from_world: mat4x4<f32>, world_from_view: mat4x4<f32>,
    sun_direction: vec4<f32>, sun_color: vec4<f32>, sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>, sky_ground: vec4<f32>, env_valid: vec4<f32>,
    trace: vec4<f32>, opt: vec4<f32>, denoise: vec4<f32>, misc: vec4<f32>,
    cam_pos: vec4<f32>, sky_extra: vec4<f32>,
};
@group(0) @binding(0) var<uniform> P: PtParams;
@group(0) @binding(1) var diffuse_cur: texture_2d<f32>;
@group(0) @binding(2) var specular_cur: texture_2d<f32>;
@group(0) @binding(3) var depth_now: texture_2d<f32>;
@group(0) @binding(4) var depth_prev: texture_2d<f32>;
@group(0) @binding(5) var velocity: texture_2d<f32>;
@group(0) @binding(6) var diffuse_hist: texture_2d<f32>;
@group(0) @binding(7) var specular_hist: texture_2d<f32>;
@group(0) @binding(8) var hist_sampler: sampler;
@group(0) @binding(9) var diffuse_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var specular_out: texture_storage_2d<rgba16float, write>;

const SKY_DEPTH: f32 = 65000.0;
const MAX_COUNT: f32 = 64.0;

fn depth_at(q: vec2<i32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(depth_now));
    let dq = clamp(vec2<i32>((vec2<f32>(q) + vec2<f32>(0.5)) * P.depth.xy / P.size.xy), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(depth_now, dq, 0).r;
}

fn depth_load_full(q: vec2<i32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(depth_now));
    let dq = clamp(vec2<i32>((vec2<f32>(q) + vec2<f32>(0.5)) * P.depth.xy / P.full.xy), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(depth_now, dq, 0).r;
}

// Motion vector of the nearest-depth render texel in this working texel's
// footprint. The footprint is sampled on a 2x2 grid at the render position
// (also correct for non-integer render/working ratios).
fn nearest_velocity(q: vec2<i32>, dc: f32) -> vec2<f32> {
    let full_max = vec2<i32>(P.full.xy) - vec2<i32>(1);
    let centre = (vec2<f32>(q) + vec2<f32>(0.5)) * P.full.xy / P.size.xy;
    let lo = clamp(vec2<i32>(floor(centre - vec2<f32>(1.0))), vec2<i32>(0), full_max);
    let hi = clamp(vec2<i32>(ceil(centre + vec2<f32>(1.0))), vec2<i32>(0), full_max);
    let mid = clamp(vec2<i32>(floor(centre)), vec2<i32>(0), full_max);
    var best = mid;
    var best_err = 1e30;
    for (var j = lo.y; j <= hi.y; j++) {
        for (var i = lo.x; i <= hi.x; i++) {
            let fq = vec2<i32>(i, j);
            let err = abs(depth_load_full(fq) - dc);
            if err < best_err { best_err = err; best = fq; }
        }
    }
    return textureLoad(velocity, best, 0).xy;
}

fn rgb_to_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}
fn ycocg_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let t = c.x - c.z;
    return vec3<f32>(t + c.y, c.x + c.z, t - c.y);
}
fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}
fn clip_to_box(q: vec3<f32>, centre: vec3<f32>, half: vec3<f32>) -> vec3<f32> {
    let v = q - centre;
    let u = abs(v) / max(half, vec3<f32>(1e-6));
    let m = max(u.x, max(u.y, u.z));
    if m > 1.0 { return centre + v / m; }
    return q;
}

struct Stats { mean_d: vec3<f32>, mean_s: vec3<f32>, sigma_d: vec3<f32>, sigma_s: vec3<f32> };

fn stats(q: vec2<i32>, dc: f32) -> Stats {
    let max_q = vec2<i32>(P.size.xy) - vec2<i32>(1);
    var sd = vec3<f32>(0.0); var sd2 = vec3<f32>(0.0);
    var ss = vec3<f32>(0.0); var ss2 = vec3<f32>(0.0);
    var n = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let nq = clamp(q + vec2<i32>(dx, dy), vec2<i32>(0), max_q);
            let ds = depth_at(nq);
            if ds < SKY_DEPTH * 0.5 && abs(ds - dc) <= 0.10 * dc + 0.04 {
                let cd = max(textureLoad(diffuse_cur, nq, 0).rgb, vec3<f32>(0.0));
                let cs = max(textureLoad(specular_cur, nq, 0).rgb, vec3<f32>(0.0));
                sd += cd; sd2 += cd * cd;
                ss += cs; ss2 += cs * cs;
                n += 1.0;
            }
        }
    }
    let inv = 1.0 / max(n, 1.0);
    var out: Stats;
    out.mean_d = sd * inv;
    out.sigma_d = sqrt(max(sd2 * inv - out.mean_d * out.mean_d, vec3<f32>(0.0)));
    out.mean_s = ss * inv;
    out.sigma_s = sqrt(max(ss2 * inv - out.mean_s * out.mean_s, vec3<f32>(0.0)));
    return out;
}

// Blend one channel pair with a running sample count (history alpha), YCoCg
// variance clipping with a generous gamma, and current-sample outlier clamp.
// Returns (rgb, new_count).
fn resolve_channel(hist_rgba: vec4<f32>, current_in: vec3<f32>, mean: vec3<f32>, sigma: vec3<f32>,
    gamma: f32, motion: f32, valid: bool) -> vec4<f32> {
    var current = max(current_in, vec3<f32>(0.0));
    if !valid {
        return vec4<f32>(current, 1.0);
    }
    // Clamp isolated bright/dark fireflies to the neighbourhood's luminance
    // range before they enter the running mean.
    let mean_y = rgb_to_ycocg(mean);
    let sigma_y = rgb_to_ycocg(sigma);
    let cur_l = luma(current);
    let lim_hi = mean_y.x + 6.0 * max(sigma_y.x, 0.02);
    let lim_lo = max(mean_y.x - 6.0 * max(sigma_y.x, 0.02), 0.0);
    if cur_l > lim_hi && cur_l > 1e-6 {
        current *= lim_hi / cur_l;
    } else if cur_l < lim_lo && cur_l > 1e-6 {
        current *= lim_lo / cur_l;
    }
    let hist_raw = max(hist_rgba.rgb, vec3<f32>(0.0));
    var count = clamp(hist_rgba.a, 1.0, MAX_COUNT);
    let centre = mean_y;
    // Moving pixels use a tighter neighbourhood box: same-surface history
    // still fits and is trusted, while stale history is clipped hard.
    let half = max(sigma_y * mix(gamma, 1.6, motion), vec3<f32>(0.006));
    let hy = clip_to_box(rgb_to_ycocg(hist_raw), centre, half);
    let hist = max(ycocg_to_rgb(hy), vec3<f32>(0.0));
    // How far the history had to be clipped toward the current neighbourhood:
    // small values mean it agrees with the current surface, large values mean
    // it is stale (disocclusion, lighting or object change).
    let clip_err = luma(abs(hist - hist_raw)) / (luma(hist_raw) + 0.05);
    let trust = exp(-clip_err * mix(2.5, 6.0, clamp(P.misc[3], 0.0, 1.0)));
    if motion < 0.05 && clip_err > 0.35 {
        count = 1.0 + (count - 1.0) * exp(-clip_err * 1.5);
    }
    let alpha_static = 1.0 / (count + 1.0);
    // Variance-aware rejection for moving pixels: trust up to ~82% of the
    // reprojected history when it agrees with the neighbourhood (less noise),
    // and fall to the current sample when it does not (no ghosting).
    let alpha_move = mix(1.0, 0.15, trust);
    let lighting = clamp(P.misc[3], 0.0, 1.0);
    let alpha = mix(alpha_static, mix(alpha_move, mix(1.0, 0.50, trust), lighting), motion);
    let out_rgb = mix(hist, current, alpha);
    let out_count = clamp(min(count + 1.0, 1.0 / max(alpha, 0.0156)), 1.0, MAX_COUNT);
    return vec4<f32>(out_rgb, out_count);
}

@compute @workgroup_size(8, 8)
fn accumulate_drr(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y { return; }
    let q = vec2<i32>(gid.xy);
    let cur_d = textureLoad(diffuse_cur, q, 0).rgb;
    let cur_s = textureLoad(specular_cur, q, 0).rgb;
    let dc = depth_at(q);
    if dc >= SKY_DEPTH * 0.5 {
        textureStore(diffuse_out, q, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(specular_out, q, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let vel = nearest_velocity(q, dc);
    let uv = (vec2<f32>(q) + vec2<f32>(0.5)) * P.size.zw;
    let prev_uv = uv + vel;
    let speed = length(vel * P.full.xy);
    let inside = all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0));
    var valid = false;
    if P.denoise.y < 0.5 && inside {
        let pq = clamp(vec2<i32>(prev_uv * P.depth.xy), vec2<i32>(0), vec2<i32>(P.depth.xy) - vec2<i32>(1));
        let dp = textureLoad(depth_prev, pq, 0).r;
        let tol = 0.05 * dc + 0.02;
        valid = dp < SKY_DEPTH * 0.5 && abs(dp - dc) <= tol;
    }
    if !valid {
        textureStore(diffuse_out, q, vec4<f32>(max(cur_d, vec3<f32>(0.0)), 1.0));
        textureStore(specular_out, q, vec4<f32>(max(cur_s, vec3<f32>(0.0)), 1.0));
        return;
    }
    let st = stats(q, dc);
    let hist_d = textureSampleLevel(diffuse_hist, hist_sampler, prev_uv, 0.0);
    let hist_s = textureSampleLevel(specular_hist, hist_sampler, prev_uv, 0.0);
    // Moving pixels and animated lighting use variance-aware history
    // rejection; static pixels keep the running mean.
    let lighting = clamp(P.misc[3], 0.0, 1.0);
    let motion = max(smoothstep(0.25, 2.0, speed), lighting);
    let out_d = resolve_channel(hist_d, cur_d, st.mean_d, st.sigma_d, 2.6, motion, true);
    let out_s = resolve_channel(hist_s, cur_s, st.mean_s, st.sigma_s, 3.4, motion, true);
    textureStore(diffuse_out, q, out_d);
    textureStore(specular_out, q, out_s);
}
