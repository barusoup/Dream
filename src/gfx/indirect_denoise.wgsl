// Indirect chain, pass 3: bilateral spatial filter over the raw horizon output.
// A Gaussian 5x5 kernel weighted by linear-depth similarity, world/view-normal
// alignment, and tangent-plane distance so GI and AO never bleed across walls,
// floors, or foreground edges.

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
@group(0) @binding(1) var raw: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var surface_tex: texture_2d<f32>;

const SKY_DEPTH: f32 = 65000.0;
const DEPTH_EDGE: f32 = 0.04;
// Separable Gaussian exp(-dx^2 / 4.5) steps 1 and 2; the spatial weight is
// wx * wy, so the 5x5 kernel needs no exp per neighbour.
const GAUSS_1: f32 = 0.8007374029;
const GAUSS_2: f32 = 0.4111122905;

fn decode_world_normal(s: vec4<f32>) -> vec3<f32> {
    let e = s.xy * 2.0 - vec2<f32>(1.0);
    let folded = abs(e.x) + abs(e.y) > 1.0;
    var o = e;
    if folded {
        let sign_e = vec2<f32>(select(-1.0, 1.0, e.x >= 0.0), select(-1.0, 1.0, e.y >= 0.0));
        o = (vec2<f32>(1.0) - abs(e.yx)) * sign_e;
    }
    let ny = (1.0 - abs(o.x) - abs(o.y)) * select(1.0, -1.0, folded);
    return normalize(vec3<f32>(o.x, ny, o.y));
}

fn normal_at(q: vec2<i32>, scale: vec2<i32>, full_max: vec2<i32>, fallback: vec3<f32>) -> vec3<f32> {
    let fq = min(q * scale, full_max);
    let s = textureLoad(surface_tex, fq, 0);
    if s.a > 0.1 {
        return normalize((P.view_from_world * vec4<f32>(decode_world_normal(s), 0.0)).xyz);
    }
    return fallback;
}

@compute @workgroup_size(8, 8)
fn denoise(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let max_q = vec2<i32>(P.size.xy) - vec2<i32>(1);
    let march_xy = P.march.zw;
    let depth_size = P.size.xy * march_xy;
    let dmax = vec2<i32>(round(depth_size)) - vec2<i32>(1);
    let dq0 = min(vec2<i32>(vec2<f32>(q) * march_xy), dmax);
    let dc = textureLoad(linear_depth, dq0, 0).r;
    let centre = textureLoad(raw, q, 0);
    if dc >= SKY_DEPTH * 0.5 {
        textureStore(out_tex, q, centre);
        return;
    }
    let scale = vec2<i32>(round(P.full.xy / P.size.xy));
    let full_max = vec2<i32>(P.full.xy) - vec2<i32>(1);
    let proj_x = P.proj.z * P.proj.w;
    let proj_y = P.proj.z;
    let sx = 2.0 * proj_x / depth_size.x;
    let sy = 2.0 * proj_y / depth_size.y;
    let pv = vec3<f32>(
        (sx * (f32(dq0.x) + 0.5) - proj_x) * dc,
        (sy * (f32(dq0.y) + 0.5) - proj_y) * dc,
        -dc,
    );
    let facing = normalize(-pv);
    let nc = normal_at(q, scale, full_max, facing);
    let plane_tol = 0.012 * dc + 0.008;
    let plane_k = 1.0 / (2.0 * plane_tol * plane_tol);
    let inv_dc = 1.0 / max(dc, 1e-3);
    let inv_edge = 1.0 / DEPTH_EDGE;

    // The centre texel has every weight equal to 1; start from it so the loop
    // skips its redundant depth, surface and colour loads.
    var sum = centre;
    var total = 1.0;
    for (var dy = -2; dy <= 2; dy++) {
        let ady = abs(dy);
        let wy = select(select(1.0, GAUSS_1, ady == 1), GAUSS_2, ady == 2);
        for (var dx = -2; dx <= 2; dx++) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let sq = clamp(q + vec2<i32>(dx, dy), vec2<i32>(0), max_q);
            let dq = min(vec2<i32>(vec2<f32>(sq) * march_xy), dmax);
            let ds = textureLoad(linear_depth, dq, 0).r;
            if ds >= SKY_DEPTH * 0.5 {
                continue;
            }
            let rel = abs(ds - dc) * inv_dc;
            if rel >= DEPTH_EDGE {
                continue;
            }
            let sv = vec3<f32>(
                (sx * (f32(dq.x) + 0.5) - proj_x) * ds,
                (sy * (f32(dq.y) + 0.5) - proj_y) * ds,
                -ds,
            );
            let plane = abs(dot(sv - pv, nc));
            let plane_arg = plane * plane * plane_k;
            // exp(-4.6) ~ 0.01: skip the normal and colour loads entirely.
            if plane_arg > 4.6 {
                continue;
            }
            let ns = normal_at(sq, scale, full_max, nc);
            // dot^16 by four squarings (pow is ~20 instructions on some GPUs).
            let nd = max(dot(nc, ns), 0.0);
            let nd2 = nd * nd;
            let nd4 = nd2 * nd2;
            let nd8 = nd4 * nd4;
            let nw = nd8 * nd8;
            let adx = abs(dx);
            let wx = select(select(1.0, GAUSS_1, adx == 1), GAUSS_2, adx == 2);
            let dw = 1.0 - rel * inv_edge;
            let gw = wx * wy;
            let pw = exp(-plane_arg);
            let w = gw * dw * nw * pw;
            sum += textureLoad(raw, sq, 0) * w;
            total += w;
        }
    }
    let out = select(centre, sum / max(total, 1e-6), total > 1e-5);
    textureStore(out_tex, q, out);
}
