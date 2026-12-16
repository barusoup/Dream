// Dream Ray Reconstruction, pass 2: edge-aware a-trous spatial filter at the
// PT working resolution. A 3x3 kernel at step 1, 2, ... guided by
// full-resolution linear depth, surface normals and roughness. The diffuse and
// specular channels share the geometry weights with separate normal powers
// (specular tighter). A gentle luminance gate keeps residual fireflies from
// spreading into neighbours.
//
// Mirror of PtParams. misc.y is the a-trous step (1, 2, ...).
struct PtParams {
    size: vec4<f32>, full: vec4<f32>, depth: vec4<f32>, proj: vec4<f32>,
    view_from_world: mat4x4<f32>, world_from_view: mat4x4<f32>,
    sun_direction: vec4<f32>, sun_color: vec4<f32>, sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>, sky_ground: vec4<f32>, env_valid: vec4<f32>,
    trace: vec4<f32>, opt: vec4<f32>, denoise: vec4<f32>, misc: vec4<f32>,
    cam_pos: vec4<f32>, sky_extra: vec4<f32>,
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
fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}
// Robust multiplicative gate: a tap far brighter or darker than the centre
// contributes less, so residual fireflies cannot bleed into neighbours.
fn luma_gate(sample_luma: f32, centre_luma: f32) -> f32 {
    let ratio = max(sample_luma, centre_luma) / max(min(sample_luma, centre_luma) + 0.02, 0.02);
    return 1.0 / (1.0 + ratio * ratio * 0.004);
}

@compute @workgroup_size(8, 8)
fn filter_drr(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y { return; }
    let q = vec2<i32>(gid.xy);
    let max_q = vec2<i32>(P.size.xy) - vec2<i32>(1);
    let centre_d = textureLoad(diffuse_in, q, 0);
    let centre_s = textureLoad(specular_in, q, 0);
    let dc = depth_at(q);
    let surf_c = surface_at(q);
    if dc >= SKY_DEPTH * 0.5 || surf_c.a <= 0.1 {
        textureStore(diffuse_out, q, vec4<f32>(centre_d.rgb, 1.0));
        textureStore(specular_out, q, vec4<f32>(centre_s.rgb, 1.0));
        return;
    }
    let nc = decode_normal(surf_c);
    let rough_c = clamp(surf_c.b, 0.03, 1.0);
    let step = clamp(i32(P.misc.y + 0.5), 1, 16);
    let n_pow_d = mix(24.0, 2.0, rough_c);
    let n_pow_s = mix(72.0, 6.0, rough_c);
    let centre_lum_d = luma(max(centre_d.rgb, vec3<f32>(0.0)));
    let centre_lum_s = luma(max(centre_s.rgb, vec3<f32>(0.0)));
    var sum_d = vec3<f32>(0.0);
    var sum_s = vec3<f32>(0.0);
    var total_d = 0.0;
    var total_s = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let sq = clamp(q + vec2<i32>(dx, dy) * step, vec2<i32>(0), max_q);
            let ds = depth_at(sq);
            if ds >= SKY_DEPTH * 0.5 { continue; }
            let ss = surface_at(sq);
            if ss.a <= 0.1 { continue; }
            let ns = decode_normal(ss);
            let w_dist = exp(-f32(dx * dx + dy * dy) * 0.55);
            let w_depth = exp(-abs(ds - dc) / (0.035 * dc + 0.012));
            let nd = max(dot(nc, ns), 0.0);
            let w_n_d = pow(nd, n_pow_d);
            let w_n_s = pow(nd, n_pow_s);
            let w_rough = exp(-abs(clamp(ss.b, 0.03, 1.0) - rough_c) * 4.0);
            let base = w_dist * w_depth * w_rough;
            let cd = textureLoad(diffuse_in, sq, 0).rgb;
            let cs = textureLoad(specular_in, sq, 0).rgb;
            let wd = base * w_n_d * luma_gate(luma(max(cd, vec3<f32>(0.0))), centre_lum_d);
            let ws = base * w_n_s * luma_gate(luma(max(cs, vec3<f32>(0.0))), centre_lum_s);
            sum_d += cd * wd;
            sum_s += cs * ws;
            total_d += wd;
            total_s += ws;
        }
    }
    let out_d = select(centre_d.rgb, sum_d / max(total_d, 1e-6), total_d > 1e-6);
    // Specular reflections are high-frequency (mirror-like on glossy
    // surfaces): only the fine step-1/2 passes filter specular, while the
    // wider steps refine the low-frequency diffuse irradiance. This removes
    // residual diffuse blocks without smearing reflections.
    let out_s = select(
        centre_s.rgb,
        sum_s / max(total_s, 1e-6),
        step <= 1 && total_s > 1e-6,
    );
    textureStore(diffuse_out, q, vec4<f32>(out_d, 1.0));
    textureStore(specular_out, q, vec4<f32>(out_s, 1.0));
}
