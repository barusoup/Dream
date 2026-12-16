// God rays, volumetric mode, pass 2: temporal reprojection. The previous
// frame's shafts are reprojected with the surface velocity, rejected where the
// depth disagrees, clamped to the current 3x3 neighbourhood and blended with
// the fresh march. The history is never read on a reset.

struct GodRayParams {
    size: vec4<f32>,
    full: vec4<f32>,
    depth: vec4<f32>,
    proj: vec4<f32>,
    world_from_view: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_view: vec4<f32>,
    sun_color: vec4<f32>,
    sun_uv: vec4<f32>,
    set0: vec4<f32>,
    set1: vec4<f32>,         // occlusion, sun size (rad), steps, history weight
    set2: vec4<f32>,         // height falloff, base height, frame, history reset
};

@group(0) @binding(0) var<uniform> P: GodRayParams;
@group(0) @binding(1) var raw: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
// Full-resolution motion: prev_uv - curr_uv, bottom-up uv.
@group(0) @binding(3) var velocity: texture_2d<f32>;
@group(0) @binding(4) var history: texture_2d<f32>;
@group(0) @binding(5) var depth_prev: texture_2d<f32>;
@group(0) @binding(6) var lin: sampler;
@group(0) @binding(7) var out_tex: texture_storage_2d<rgba16float, write>;

const SKY_LIMIT: f32 = 32000.0;

@compute @workgroup_size(8, 8, 1)
fn temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let max_q = vec2<i32>(P.size.xy) - vec2<i32>(1);
    let cur = textureLoad(raw, q, 0);
    let hist_weight = P.set1.w;
    if P.set2.w >= 0.5 || hist_weight <= 0.0 {
        textureStore(out_tex, q, cur);
        return;
    }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * P.size.zw;
    // Depth texel mapping is row-independent: hoist it once per pixel.
    let depth_xy = P.depth.xy;
    let dmax = vec2<i32>(round(depth_xy)) - vec2<i32>(1);
    let dc = textureLoad(linear_depth, clamp(vec2<i32>(floor(uv * depth_xy)), vec2<i32>(0), dmax), 0).r;

    var weight = 1.0;
    let full_max = vec2<i32>(P.full.xy) - vec2<i32>(1);
    let fq = clamp(vec2<i32>(floor(uv * P.full.xy)), vec2<i32>(0), full_max);
    let prev_uv = uv + textureLoad(velocity, fq, 0).xy;
    if all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0)) {
        let dp = textureLoad(depth_prev,
            clamp(vec2<i32>(floor(prev_uv * depth_xy)), vec2<i32>(0), dmax), 0).r;
        let dc_sky = dc >= SKY_LIMIT;
        let dp_sky = dp >= SKY_LIMIT;
        var depth_ok = false;
        if dc_sky || dp_sky {
            depth_ok = dc_sky && dp_sky;
        } else {
            depth_ok = abs(dp - dc) <= 0.1 * dc + 0.05;
        }
        if depth_ok {
            weight = hist_weight;
        }
    }
    if weight >= 1.0 {
        textureStore(out_tex, q, cur);
        return;
    }

    let hist = textureSampleLevel(history, lin, clamp(prev_uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    var mn = cur.rgb;
    var mx = cur.rgb;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let s = textureLoad(raw, clamp(q + vec2<i32>(dx, dy), vec2<i32>(0), max_q), 0).rgb;
            mn = min(mn, s);
            mx = max(mx, s);
        }
    }
    let centre = 0.5 * (mn + mx);
    let half_range = 0.5 * (mx - mn) * 1.25 + vec3<f32>(1e-4);
    let hist_clamped = clamp(hist, centre - half_range, centre + half_range);
    let rgb = mix(hist_clamped, cur.rgb, weight);
    textureStore(out_tex, q, vec4<f32>(rgb, 1.0));
}
