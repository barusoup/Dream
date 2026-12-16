// Dream Ray Reconstruction, pass 3: joint-bilateral guided upscale of the
// denoised diffuse and specular estimates from the PT working resolution to
// the render resolution. Each render pixel gathers a 2x2 working-resolution
// neighbourhood (bilinear footprint) and weights the taps by agreement with
// the output pixel's full-resolution linear depth, normal and roughness.
// These outputs feed the next frame's forward shading at render resolution.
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
fn depth_full(q: vec2<i32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(linear_depth));
    let dq = clamp(vec2<i32>((vec2<f32>(q) + vec2<f32>(0.5)) * P.depth.xy / P.full.xy), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(linear_depth, dq, 0).r;
}
fn surface_full(q: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(textureDimensions(surface_tex));
    let sq = clamp(vec2<i32>((vec2<f32>(q) + vec2<f32>(0.5)) * (vec2<f32>(dims) / P.full.xy)), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(surface_tex, sq, 0);
}

@compute @workgroup_size(8, 8)
fn upsample_drr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rmax = vec2<i32>(P.full.xy) - vec2<i32>(1);
    let q = vec2<i32>(gid.xy);
    if any(q > rmax) { return; }
    let dc = depth_full(q);
    let surf_c = surface_full(q);
    if dc >= SKY_DEPTH * 0.5 || surf_c.a <= 0.1 {
        textureStore(diffuse_out, q, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(specular_out, q, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let nc = decode_normal(surf_c);
    let rough_c = clamp(surf_c.b, 0.03, 1.0);
    let wsize = P.size.xy;
    let wmax = vec2<i32>(wsize) - vec2<i32>(1);
    // Working-resolution texel coordinates (texel centres at t + 0.5).
    let wpos = (vec2<f32>(q) + vec2<f32>(0.5)) * wsize / P.full.xy;
    let p = wpos - vec2<f32>(0.5);
    let b0 = floor(p);
    let f = clamp(p - b0, vec2<f32>(0.0), vec2<f32>(1.0));
    let n_pow_s = mix(72.0, 6.0, rough_c);
    // Diffuse irradiance is low frequency: gather a 3x3 working footprint
    // with a depth-only guide so residual working-resolution noise cannot
    // become render-pixel blocks after the upsample.
    let d_centre = vec2<i32>(floor(wpos));
    var sum_d = vec3<f32>(0.0);
    var total_d = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let tq = clamp(d_centre + vec2<i32>(dx, dy), vec2<i32>(0), wmax);
            let delta = (vec2<f32>(tq) + vec2<f32>(0.5)) - wpos;
            let bw = exp(-0.45 * dot(delta, delta));
            let rq = clamp(vec2<i32>(floor((vec2<f32>(tq) + vec2<f32>(0.5)) * P.full.xy / wsize)), vec2<i32>(0), rmax);
            let ds = depth_full(rq);
            if ds >= SKY_DEPTH * 0.5 { continue; }
            let w_depth = exp(-abs(ds - dc) / (0.035 * dc + 0.012));
            let wd = bw * w_depth;
            sum_d += textureLoad(diffuse_in, tq, 0).rgb * wd;
            total_d += wd;
        }
    }
    // Specular uses the tight 2x2 normal- and roughness-guided footprint.
    var sum_s = vec3<f32>(0.0);
    var total_s = 0.0;
    for (var j = 0; j < 2; j++) {
        for (var i = 0; i < 2; i++) {
            let tq = clamp(vec2<i32>(b0) + vec2<i32>(i, j), vec2<i32>(0), wmax);
            let bw = select(1.0 - f.x, f.x, i == 1) * select(1.0 - f.y, f.y, j == 1);
            let rq = clamp(vec2<i32>(floor((vec2<f32>(tq) + vec2<f32>(0.5)) * P.full.xy / wsize)), vec2<i32>(0), rmax);
            let ds = depth_full(rq);
            if ds >= SKY_DEPTH * 0.5 { continue; }
            let ss = surface_full(rq);
            if ss.a <= 0.1 { continue; }
            let ns = decode_normal(ss);
            let w_depth = exp(-abs(ds - dc) / (0.035 * dc + 0.012));
            let nd = max(dot(nc, ns), 0.0);
            let w_rough = exp(-abs(clamp(ss.b, 0.03, 1.0) - rough_c) * 4.0);
            let ws = bw * w_depth * w_rough * pow(nd, n_pow_s);
            sum_s += textureLoad(specular_in, tq, 0).rgb * ws;
            total_s += ws;
        }
    }
    let out_d = select(vec3<f32>(0.0), sum_d / max(total_d, 1e-6), total_d > 1e-6);
    let out_s = select(vec3<f32>(0.0), sum_s / max(total_s, 1e-6), total_s > 1e-6);
    // Dielectric-class surfaces (2-bit class, includes partial metals) blend
    // the forward pass's environment lookup with the traced reflection: this
    // restores sky and cloud reflection detail that the rough VNDF lobe and
    // the working-resolution filter smooth away.
    let spec_conf = select(1.0, 0.70, surf_c.a > 0.85);
    textureStore(diffuse_out, q, vec4<f32>(max(out_d, vec3<f32>(0.0)), 1.0));
    textureStore(specular_out, q, vec4<f32>(max(out_s, vec3<f32>(0.0)), spec_conf));
}
