// Real-time path tracing, pass 2: temporal accumulation of the raw
// diffuse and specular estimates. Reprojects the previous history with
// the nearest-surface motion vector under the working texel, rejects history
// whose stored depth disagrees with the current surface (disocclusion),
// variance-clips the history in YCoCg against the current 3x3 neighbourhood,
// and blends with a motion-adaptive current weight. Mirror of PtParams in
// pt_trace.wgsl; depth_now/depth_prev are the shared linear depth at its own
// resolution (depth.xy).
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
@group(0) @binding(4) var velocity: texture_2d<f32>;
@group(0) @binding(5) var diffuse_hist: texture_2d<f32>;
@group(0) @binding(6) var specular_hist: texture_2d<f32>;
@group(0) @binding(7) var depth_prev: texture_2d<f32>;
@group(0) @binding(8) var hist_sampler: sampler;
@group(0) @binding(9) var diffuse_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var specular_out: texture_storage_2d<rgba16float, write>;
const SKY_DEPTH: f32 = 65000.0;
const DEPTH_TOLERANCE: f32 = 0.05;
fn depth_load_full(q: vec2<i32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(depth_now));
    let dq = clamp(vec2<i32>((vec2<f32>(q) + vec2<f32>(0.5)) * P.depth.xy / P.full.xy), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(depth_now, dq, 0).r;
}
fn depth_at(tex: texture_2d<f32>, q: vec2<i32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(tex));
    // The trace reads the top-left full-resolution texel of the working
    // texel's footprint, so the depth lookup uses the same texel.
    let dq = clamp(vec2<i32>(vec2<f32>(q) * P.depth.xy / P.size.xy), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(tex, dq, 0).r;
}
// Motion vector of the render texel in this working texel's footprint whose
// linear depth is closest to `dc`: silhouettes then reproject with the motion
// of the surface they actually belong to.
fn nearest_velocity(q: vec2<i32>, dc: f32) -> vec2<f32> {
    let ratio = max(vec2<i32>(round(P.full.xy / P.size.xy)), vec2<i32>(1));
    let full_max = vec2<i32>(P.full.xy) - vec2<i32>(1);
    let base = q * ratio;
    var best = clamp(base, vec2<i32>(0), full_max);
    var best_err = 1e30;
    for (var j = 0; j < ratio.y; j++) {
        for (var i = 0; i < ratio.x; i++) {
            let fq = clamp(base + vec2<i32>(i, j), vec2<i32>(0), full_max);
            let err = abs(depth_load_full(fq) - dc);
            if err < best_err {
                best_err = err;
                best = fq;
            }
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
// Clip `q` toward the box centre just far enough to lie inside the box.
fn clip_to_box(q: vec3<f32>, centre: vec3<f32>, half: vec3<f32>) -> vec3<f32> {
    let v = q - centre;
    let u = abs(v) / max(half, vec3<f32>(1e-6));
    let m = max(u.x, max(u.y, u.z));
    if m > 1.0 { return centre + v / m; }
    return q;
}
struct Neighbourhood {
    mean_d: vec3<f32>, sigma_d: vec3<f32>,
    mean_s: vec3<f32>, sigma_s: vec3<f32>,
};
fn neighbourhood(q: vec2<i32>, dc: f32, cur_d: vec4<f32>, cur_s: vec4<f32>) -> Neighbourhood {
    let max_q = vec2<i32>(P.size.xy) - vec2<i32>(1);
    var sum_d = vec3<f32>(0.0); var sum2_d = vec3<f32>(0.0);
    var sum_s = vec3<f32>(0.0); var sum2_s = vec3<f32>(0.0);
    var n = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let nq = clamp(q + vec2<i32>(dx, dy), vec2<i32>(0), max_q);
            let ds = depth_at(depth_now, nq);
            if ds < SKY_DEPTH * 0.5 && abs(ds - dc) <= 0.12 * dc + 0.05 {
                let sd = textureLoad(diffuse_cur, nq, 0).rgb;
                let ss = textureLoad(specular_cur, nq, 0).rgb;
                sum_d += sd; sum2_d += sd * sd;
                sum_s += ss; sum2_s += ss * ss;
                n += 1.0;
            }
        }
    }
    let inv = 1.0 / max(n, 1.0);
    var out: Neighbourhood;
    out.mean_d = sum_d * inv;
    out.sigma_d = sqrt(max(sum2_d * inv - out.mean_d * out.mean_d, vec3<f32>(0.0)));
    out.mean_s = sum_s * inv;
    out.sigma_s = sqrt(max(sum2_s * inv - out.mean_s * out.mean_s, vec3<f32>(0.0)));
    return out;
}
@compute @workgroup_size(8, 8)
fn accumulate_pt(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y { return; }
    let q = vec2<i32>(gid.xy);
    let cur_d = textureLoad(diffuse_cur, q, 0);
    let cur_s = textureLoad(specular_cur, q, 0);
    let dc = depth_at(depth_now, q);
    if dc >= SKY_DEPTH * 0.5 {
        textureStore(diffuse_out, q, cur_d);
        textureStore(specular_out, q, cur_s);
        return;
    }
    let vel = nearest_velocity(q, dc);
    let full_max = vec2<i32>(P.full.xy) - vec2<i32>(1);
    // The full-resolution texel at the working texel's top-left; the trace
    // reconstructs that texel's centre, so the history UV must use it too.
    let fq = clamp(vec2<i32>(vec2<f32>(q) * P.full.xy / P.size.xy), vec2<i32>(0), full_max);
    let uv = (vec2<f32>(fq) + vec2<f32>(0.5)) * P.full.zw;
    // The history is stored at jittered sample positions, so the reprojection
    // also carries the current-minus-previous jitter offset.
    let prev_uv = uv + vel + P.sky_extra.zw * P.full.zw;
    let speed = length(vel * P.size.xy);
    var weight = 1.0;
    if P.denoise.y < 0.5 && all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0)) {
        let pq = clamp(vec2<i32>(prev_uv * P.depth.xy), vec2<i32>(0), vec2<i32>(P.depth.xy) - vec2<i32>(1));
        let dp = textureLoad(depth_prev, pq, 0).r;
        if dp < SKY_DEPTH * 0.5 && abs(dp - dc) <= DEPTH_TOLERANCE * dc + 0.02 {
            // Moving surfaces take more of the current sample; static ones
            // keep the long accumulation that removes path-tracing noise.
            let static_weight = P.denoise.x * 0.5;
            weight = mix(static_weight, 0.4, smoothstep(2.0, 24.0, speed));
        }
    }
    if weight >= 1.0 {
        textureStore(diffuse_out, q, cur_d);
        textureStore(specular_out, q, cur_s);
        return;
    }
    let stats = neighbourhood(q, dc, cur_d, cur_s);
    // YCoCg variance clipping with a generous sigma so a 1-spp frame does not
    // repeatedly clip the converged history (which is what reads as flicker).
    let half_d = max(stats.sigma_d * 2.5, vec3<f32>(0.03));
    let hist_raw_d = textureSampleLevel(diffuse_hist, hist_sampler, prev_uv, 0.0).rgb;
    let hist_ycc = clip_to_box(rgb_to_ycocg(hist_raw_d), rgb_to_ycocg(stats.mean_d), rgb_to_ycocg(half_d));
    let hist_d = ycocg_to_rgb(hist_ycc);
    let out_d = mix(hist_d, cur_d.rgb, weight);
    textureStore(diffuse_out, q, vec4<f32>(max(out_d, vec3<f32>(0.0)), 1.0));
    if P.denoise.z < 0.5 {
        textureStore(specular_out, q, cur_s);
        return;
    }
    let half_s = max(stats.sigma_s * 2.0, vec3<f32>(0.02));
    let hist_raw_s = textureSampleLevel(specular_hist, hist_sampler, prev_uv, 0.0).rgb;
    let hist_sycc = clip_to_box(rgb_to_ycocg(hist_raw_s), rgb_to_ycocg(stats.mean_s), rgb_to_ycocg(half_s));
    let hist_s = ycocg_to_rgb(hist_sycc);
    let out_s = mix(hist_s, cur_s.rgb, weight);
    textureStore(specular_out, q, vec4<f32>(max(out_s, vec3<f32>(0.0)), 1.0));
}
