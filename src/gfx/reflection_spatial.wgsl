// Screen-space reflections, pass 3: edge-aware spatial filter. A 3x3 tap
// grid whose Gaussian radius grows with roughness (sharp for mirror-like
// surfaces, about two working texels at max_roughness; the tap step widens to
// two texels on broad rough lobes) and whose taps are weighted by Gaussian
// distance, linear-depth similarity, normal alignment, material roughness
// similarity and confidence. Mirror-like pixels (roughness below 0.03) are
// copied unfiltered. Output stays premultiplied-safe: rgb is confidence-
// weighted colour, a the mean confidence.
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
// Temporal output (rgb colour, a confidence).
@group(0) @binding(1) var acc: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var surface_tex: texture_2d<f32>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;

const SKY_DEPTH: f32 = 65000.0;
// Relative depth difference at which a neighbour stops contributing.
const DEPTH_EDGE: f32 = 0.1;

// Unit decoded surface normal in world space. Normal alignment is a dot
// product, which is invariant under the camera's rotation, so the filter
// compares world normals directly instead of rotating every neighbour.
fn world_normal(s: vec4<f32>) -> vec3<f32> {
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

@compute @workgroup_size(8, 8)
fn spatial(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let qf = vec2<f32>(q) + vec2<f32>(0.5);
    let max_q = vec2<i32>(P.size.xy) - vec2<i32>(1);
    let dmax = vec2<i32>(round(P.depth.xy)) - vec2<i32>(1);
    let depth_scale = P.depth.xy * P.size.zw;
    let full_max = vec2<i32>(P.full.xy) - vec2<i32>(1);
    let full_scale = P.full.xy * P.size.zw;
    let centre = textureLoad(acc, q, 0);
    let surf = textureLoad(surface_tex, clamp(vec2<i32>(floor(qf * full_scale)), vec2<i32>(0), full_max), 0);
    let rough = surf.b;
    let max_rough = max(P.surface.x, 1e-3);
    let radius = 2.0 * clamp((rough - 0.03) / max(max_rough - 0.03, 1e-3), 0.0, 1.0);
    let dc = textureLoad(linear_depth, clamp(vec2<i32>(vec2<f32>(q) * depth_scale), vec2<i32>(0), dmax), 0).r;
    if rough < 0.03 || radius < 0.15 || dc >= SKY_DEPTH * 0.5 || surf.a <= 0.1 {
        textureStore(out_tex, q, centre);
        return;
    }
    let nc = world_normal(surf);
    let inv_r2 = 0.5 / max(radius * radius, 0.05);
    // The centre contributes with full weight (all similarity terms are 1).
    var sum_pm = centre.rgb * centre.a;
    var sum_c = centre.a;
    var sum_w = 1.0;
    // A 3x3 tap grid covers the whole radius: the step widens to two texels
    // only on rough surfaces (radius > 1), where the lobe is broad and the
    // skipped in-between taps carry negligible detail. Centre is included above.
    let step: i32 = select(1, 2, radius > 1.0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let ox = dx * step;
            let oy = dy * step;
            let sq = clamp(q + vec2<i32>(ox, oy), vec2<i32>(0), max_q);
            let ds = textureLoad(linear_depth, clamp(vec2<i32>(vec2<f32>(sq) * depth_scale), vec2<i32>(0), dmax), 0).r;
            if ds >= SKY_DEPTH * 0.5 {
                continue;
            }
            let rel = abs(ds - dc) / max(dc, 1e-3);
            if rel >= DEPTH_EDGE {
                continue;
            }
            let ss = textureLoad(surface_tex, clamp(vec2<i32>(floor((vec2<f32>(sq) + vec2<f32>(0.5)) * full_scale)), vec2<i32>(0), full_max), 0);
            if ss.a <= 0.1 {
                continue;
            }
            let ns = world_normal(ss);
            let s = textureLoad(acc, sq, 0);
            let d2 = f32(ox * ox + oy * oy);
            let w_gauss = exp(-d2 * inv_r2);
            let w_depth = 1.0 - rel / DEPTH_EDGE;
            let nd = max(dot(nc, ns), 0.0);
            let nd2 = nd * nd;
            let nd4 = nd2 * nd2;
            let nd8 = nd4 * nd4;
            let w_normal = nd8 * nd8;
            let w_rough = exp(-abs(ss.b - rough) * 12.0);
            let w = w_gauss * w_depth * w_normal * w_rough;
            sum_pm += s.rgb * s.a * w;
            sum_c += s.a * w;
            sum_w += w;
        }
    }
    // The centre always contributes weight 1, so sum_w is at least 1.
    let conf = sum_c / sum_w;
    let rgb = select(vec3<f32>(0.0), sum_pm / max(sum_c, 1e-6), sum_c > 1e-6);
    textureStore(out_tex, q, vec4<f32>(rgb, conf));
}
