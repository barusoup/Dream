// Real-time path tracing, pass 3: a-trous spatial filtering of the
// temporally accumulated diffuse and specular estimates. One 3x3 pass per
// dispatch at step misc.y (1, 2, 4, ...). Neighbours are weighted by
// distance, linear-depth agreement, world-normal agreement (sharper on
// smooth surfaces) and roughness agreement, all read from the current
// frame's depth and surface attachments. With denoise_specular off the
// specular estimate passes through unchanged. Mirror of PtParams in
// pt_trace.wgsl.
struct PtParams {
    size: vec4<f32>, full: vec4<f32>, depth: vec4<f32>, proj: vec4<f32>,
    view_from_world: mat4x4<f32>, world_from_view: mat4x4<f32>,
    sun_direction: vec4<f32>, sun_color: vec4<f32>, sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>, sky_ground: vec4<f32>, env_valid: vec4<f32>,
    trace: vec4<f32>, opt: vec4<f32>, denoise: vec4<f32>, misc: vec4<f32>,
    cam_pos: vec4<f32>,
};
@group(0) @binding(0) var<uniform> P: PtParams;
@group(0) @binding(1) var diffuse_in: texture_2d<f32>;
@group(0) @binding(2) var specular_in: texture_2d<f32>;
@group(0) @binding(3) var linear_depth: texture_2d<f32>;
@group(0) @binding(4) var surface_tex: texture_2d<f32>;
@group(0) @binding(5) var diffuse_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var specular_out: texture_storage_2d<rgba16float, write>;
const SKY_DEPTH: f32 = 65000.0;
fn decode_normal(s: vec4<f32>) -> vec3<f32> {
    let e = s.xy * 2.0 - vec2<f32>(1.0);
    var o = e;
    let folded = abs(e.x) + abs(e.y) > 1.0;
    if folded { o = (vec2<f32>(1.0) - abs(e.yx)) * vec2<f32>(select(-1.0, 1.0, e.x >= 0.0), select(-1.0, 1.0, e.y >= 0.0)); }
    return normalize(vec3<f32>(o.x, (1.0 - abs(o.x) - abs(o.y)) * select(1.0, -1.0, folded), o.y));
}
fn depth_at(q: vec2<i32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(linear_depth));
    let dq = clamp(vec2<i32>((vec2<f32>(q) + vec2<f32>(0.5)) * P.depth.xy / P.size.xy), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(linear_depth, dq, 0).r;
}
fn surface_at(q: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(surface_tex));
    let fq = clamp(vec2<i32>((vec2<f32>(q) + vec2<f32>(0.5)) * P.full.xy / P.size.xy), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(surface_tex, fq, 0);
}
@compute @workgroup_size(8, 8)
fn spatial_pt(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let max_q = vec2<i32>(P.size.xy) - vec2<i32>(1);
    let centre_d = textureLoad(diffuse_in, q, 0);
    let centre_s = textureLoad(specular_in, q, 0);
    let spec_on = P.denoise.z > 0.5;
    let dc = depth_at(q);
    let surf_c = surface_at(q);
    if dc >= SKY_DEPTH * 0.5 || surf_c.a <= 0.1 {
        textureStore(diffuse_out, q, centre_d);
        textureStore(specular_out, q, centre_s);
        return;
    }
    let nc = decode_normal(surf_c);
    let rough_c = surf_c.b;
    let step = clamp(i32(P.misc.y + 0.5), 1, 64);
    let normal_pow = mix(32.0, 4.0, rough_c);
    var sum_d = vec4<f32>(0.0);
    var sum_s = vec4<f32>(0.0);
    var total = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let sq = clamp(q + vec2<i32>(dx, dy) * step, vec2<i32>(0), max_q);
            let ds = depth_at(sq);
            if ds >= SKY_DEPTH * 0.5 { continue; }
            let ss = surface_at(sq);
            if ss.a <= 0.1 { continue; }
            let ns = decode_normal(ss);
            let w_dist = exp(-f32(dx * dx + dy * dy) * 0.5);
            let w_depth = exp(-abs(ds - dc) / (0.05 * dc + 0.015));
            let nd = max(dot(nc, ns), 0.0);
            let w_normal = pow(nd, normal_pow);
            if w_normal < 1e-4 { continue; }
            let w_rough = exp(-abs(ss.b - rough_c) * 3.0);
            let w = w_dist * w_depth * w_normal * w_rough;
            sum_d += textureLoad(diffuse_in, sq, 0) * w;
            sum_s += textureLoad(specular_in, sq, 0) * w;
            total += w;
        }
    }
    if total <= 1e-6 {
        textureStore(diffuse_out, q, centre_d);
        textureStore(specular_out, q, centre_s);
        return;
    }
    textureStore(diffuse_out, q, sum_d / total);
    textureStore(specular_out, q, select(centre_s, sum_s / total, spec_on));
}
