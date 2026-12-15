// Real-time path tracing, pass 2: temporal accumulation of the raw
// diffuse and specular estimates. Reprojects the previous history with
// the scene velocity, rejects history whose stored depth disagrees with
// the current surface (disocclusion), clips the diffuse history to the
// current 3x3 min/max box and the specular history to the local mean plus
// or minus 1.5 sigma (SVGF-style variance clipping, floor 0.015), and
// blends with the current weight (denoise.x). Mirror of PtParams in
// pt_trace.wgsl; depth_now/depth_prev are the shared linear depth at its
// own resolution (depth.xy).
struct PtParams {
    size: vec4<f32>, full: vec4<f32>, depth: vec4<f32>, proj: vec4<f32>,
    view_from_world: mat4x4<f32>, world_from_view: mat4x4<f32>,
    sun_direction: vec4<f32>, sun_color: vec4<f32>, sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>, sky_ground: vec4<f32>, env_valid: vec4<f32>,
    trace: vec4<f32>, opt: vec4<f32>, denoise: vec4<f32>, misc: vec4<f32>,
    cam_pos: vec4<f32>,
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
const DEPTH_TOLERANCE: f32 = 0.15;
fn depth_at(tex: texture_2d<f32>, q: vec2<i32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(tex));
    let dq = clamp(vec2<i32>((vec2<f32>(q) + vec2<f32>(0.5)) * P.depth.xy / P.size.xy), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(tex, dq, 0).r;
}
@compute @workgroup_size(8, 8)
fn accumulate_pt(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let max_q = vec2<i32>(P.size.xy) - vec2<i32>(1);
    let cur_d = textureLoad(diffuse_cur, q, 0);
    let cur_s = textureLoad(specular_cur, q, 0);
    let dc = depth_at(depth_now, q);
    if dc >= SKY_DEPTH * 0.5 {
        textureStore(diffuse_out, q, cur_d);
        textureStore(specular_out, q, cur_s);
        return;
    }
    let scale = vec2<i32>(round(P.full.xy / P.size.xy));
    let full_max = vec2<i32>(P.full.xy) - vec2<i32>(1);
    let vel = textureLoad(velocity, min(q * scale, full_max), 0).xy;
    let uv = (vec2<f32>(q) + vec2<f32>(0.5)) * P.size.zw;
    let prev_uv = uv + vel;
    var weight = 1.0;
    if P.denoise.y < 0.5 && all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0)) {
        let pq = clamp(vec2<i32>(prev_uv * P.depth.xy), vec2<i32>(0), vec2<i32>(P.depth.xy) - vec2<i32>(1));
        let dp = textureLoad(depth_prev, pq, 0).r;
        if dp < SKY_DEPTH * 0.5 && abs(dp - dc) <= DEPTH_TOLERANCE * dc {
            weight = P.denoise.x;
        }
    }
    if weight >= 1.0 {
        textureStore(diffuse_out, q, cur_d);
        textureStore(specular_out, q, cur_s);
        return;
    }
    var mn_d = cur_d; var mx_d = cur_d;
    var sum_s = cur_s; var sum2_s = cur_s * cur_s; var n_s = 1.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let nq = clamp(q + vec2<i32>(dx, dy), vec2<i32>(0), max_q);
            let ds = depth_at(depth_now, nq);
            if ds < SKY_DEPTH * 0.5 && abs(ds - dc) <= 0.2 * dc + 0.05 {
                let sd = textureLoad(diffuse_cur, nq, 0);
                mn_d = min(mn_d, sd); mx_d = max(mx_d, sd);
                let ss = textureLoad(specular_cur, nq, 0);
                sum_s += ss; sum2_s += ss * ss; n_s += 1.0;
            }
        }
    }
    let half_d = max(0.5 * (mx_d - mn_d) * 1.4, vec4<f32>(0.025, 0.025, 0.025, 0.04));
    let centre_d = 0.5 * (mn_d + mx_d);
    let hist_d = clamp(textureSampleLevel(diffuse_hist, hist_sampler, prev_uv, 0.0), centre_d - half_d, centre_d + half_d);
    textureStore(diffuse_out, q, mix(hist_d, cur_d, weight));
    if P.denoise.z < 0.5 {
        textureStore(specular_out, q, cur_s);
        return;
    }
    // SVGF-style variance clipping for the specular history: keep it unless
    // it leaves 1.5 sigma of the current neighbourhood, with a small floor so
    // smooth metal can accumulate while moving highlights still react.
    let mean_s = sum_s / n_s;
    let var_s = max(sum2_s / n_s - mean_s * mean_s, vec4<f32>(0.0));
    let half_s = max(sqrt(var_s) * 1.5, vec4<f32>(0.015, 0.015, 0.015, 0.0));
    let hist_s = clamp(textureSampleLevel(specular_hist, hist_sampler, prev_uv, 0.0), mean_s - half_s, mean_s + half_s);
    textureStore(specular_out, q, mix(hist_s, cur_s, weight));
}
