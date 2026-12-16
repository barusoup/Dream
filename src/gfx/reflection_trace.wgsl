// Screen-space reflections, pass 1: trace. Per working texel, one or more
// reflection directions (mirror, or visible-normal GGX samples for rough
// surfaces) are marched through the linear depth of the scene pass, and the lit
// colour at each hit is gathered. Output: rgb = gathered colour (0 on a miss),
// a = confidence.
//
// Mirror of `ReflectionParams` (352 bytes) in reflection.rs.
//
// March: the ray segment is projected to working-texel space and sampled at
// uniform screen intervals with perspective-correct view depth; a crossing
// from in front of the visible surface to behind it is refined binary-search
// style, then validated for thickness, surface class and front-facing normal.
// Thin-feature misses are accepted; hits are sub-texel accurate.

struct ReflectionParams {
    size: vec4<f32>,         // working width, height, 1/width, 1/height
    full: vec4<f32>,         // render width, height, 1/width, 1/height
    depth: vec4<f32>,        // linear depth width, height, 1/width, 1/height
    proj: vec4<f32>,         // near, far, tan(fov_y / 2), aspect
    view_from_world: mat4x4<f32>,
    trace: vec4<f32>,        // max distance (m), thickness (m), steps, refinement steps
    surface: vec4<f32>,      // max roughness, edge fade, intensity, samples
    frame: vec4<f32>,        // frame index (0 unless animated), reset, jitter delta
    temporal: vec4<f32>,     // current weight, relative depth tolerance, unused
};

@group(0) @binding(0) var<uniform> P: ReflectionParams;
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
// Full-resolution scene surface: rg octahedral world normal, b roughness, a class.
@group(0) @binding(2) var surface_tex: texture_2d<f32>;
// Full-resolution lit colour of frame N.
@group(0) @binding(3) var colour_tex: texture_2d<f32>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265359;
const SKY_DEPTH: f32 = 65000.0;
// Soft-knee firefly ceiling so bright highlights stay vivid without single-texel blowouts.
const FIREFLY_LIMIT: f32 = 24.0;
const FIREFLY_KNEE: f32 = 12.0;
// The two random numbers are kept in the central ~85% of the lobe.
const VNDF_LO: f32 = 0.075;
const VNDF_HI: f32 = 0.925;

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

// View-space position of working-texel-space point `q` (texel q covers
// [q, q+1)) at linear depth `d`.
fn view_at(q: vec2<f32>, d: f32) -> vec3<f32> {
    let ndc = q * P.size.zw * 2.0 - vec2<f32>(1.0);
    return vec3<f32>(ndc.x * P.proj.z * P.proj.w * d, ndc.y * P.proj.z * d, -d);
}

// Continuous working-texel position of a view-space point (texel q covers [q, q+1)).
fn view_to_texel(v: vec3<f32>) -> vec2<f32> {
    let ndc = vec2<f32>(v.x / (-v.z * P.proj.z * P.proj.w), v.y / (-v.z * P.proj.z));
    return (ndc * 0.5 + 0.5) * P.size.xy;
}

// Linear depth at the working-texel-space point `sp` (texel q covers [q, q+1)).
// `scale` is depth texels per working texel, `dmax` the last depth texel.
fn depth_at_scaled(sp: vec2<f32>, scale: vec2<f32>, dmax: vec2<i32>) -> f32 {
    let dq = clamp(vec2<i32>(floor(sp * scale)), vec2<i32>(0), dmax);
    return textureLoad(linear_depth, dq, 0).r;
}

fn world_to_view_normal(n: vec3<f32>) -> vec3<f32> {
    return normalize((P.view_from_world * vec4<f32>(n, 0.0)).xyz);
}

// Interleaved gradient noise (Jimenez 2014).
fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Reflection direction for a GGX lobe of roughness alpha (= roughness^2) around
// `n`, for a view vector `v` pointing at the viewer (both unit, view space).
// The half vector is a visible-normal sample (Heitz 2018); the direction is the
// mirror of `v` about it, falling back to the mirror about `n` when the sample
// lies below the surface. Mirror: `reflection_direction` in reflection.rs.
fn reflection_direction(v: vec3<f32>, n: vec3<f32>, alpha: f32, u1_in: f32, u2_in: f32) -> vec3<f32> {
    // Orthonormal basis around n (Duff et al. 2017).
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let tb = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bb = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    let ve = vec3<f32>(dot(v, tb), dot(v, bb), dot(v, n));
    // Sample the visible normals in the local frame where n is +z.
    let vh = normalize(vec3<f32>(alpha * ve.x, alpha * ve.y, ve.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    var t1 = vec3<f32>(1.0, 0.0, 0.0);
    if lensq > 0.0 {
        t1 = vec3<f32>(-vh.y, vh.x, 0.0) / sqrt(lensq);
    }
    let t2 = cross(vh, t1);
    let u1 = clamp(u1_in, VNDF_LO, VNDF_HI);
    let u2 = clamp(u2_in, VNDF_LO, VNDF_HI);
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let hs = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - hs) * sqrt(1.0 - p1 * p1) + hs * p2;
    let p3 = sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2));
    let nh = p1 * t1 + p2 * t2 + p3 * vh;
    let he = normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
    let h = he.x * tb + he.y * bb + he.z * n;
    var dir = reflect(-v, h);
    if dot(dir, n) <= 0.0 {
        dir = reflect(-v, n);
    }
    return normalize(dir);
}

// Bilinear surface-aware fetch from the full-resolution lit colour at `sp`.
fn gather_colour(sp: vec2<f32>, full_scale: vec2<f32>, full_max: vec2<i32>) -> vec3<f32> {
    let fc = sp * full_scale - vec2<f32>(0.5);
    let f0 = floor(fc);
    let ff = fc - f0;
    let i0 = clamp(vec2<i32>(f0), vec2<i32>(0), full_max);
    let i1 = clamp(vec2<i32>(f0) + vec2<i32>(1), vec2<i32>(0), full_max);
    let w00 = (1.0 - ff.x) * (1.0 - ff.y) * select(0.0, 1.0, textureLoad(surface_tex, vec2<i32>(i0.x, i0.y), 0).a > 0.1);
    let w10 = ff.x * (1.0 - ff.y) * select(0.0, 1.0, textureLoad(surface_tex, vec2<i32>(i1.x, i0.y), 0).a > 0.1);
    let w01 = (1.0 - ff.x) * ff.y * select(0.0, 1.0, textureLoad(surface_tex, vec2<i32>(i0.x, i1.y), 0).a > 0.1);
    let w11 = ff.x * ff.y * select(0.0, 1.0, textureLoad(surface_tex, vec2<i32>(i1.x, i1.y), 0).a > 0.1);
    let wsum = w00 + w10 + w01 + w11;
    if wsum > 1e-4 {
        return (textureLoad(colour_tex, vec2<i32>(i0.x, i0.y), 0).rgb * w00
            + textureLoad(colour_tex, vec2<i32>(i1.x, i0.y), 0).rgb * w10
            + textureLoad(colour_tex, vec2<i32>(i0.x, i1.y), 0).rgb * w01
            + textureLoad(colour_tex, vec2<i32>(i1.x, i1.y), 0).rgb * w11) / wsum;
    }
    let centre = clamp(vec2<i32>(floor(sp * full_scale)), vec2<i32>(0), full_max);
    return textureLoad(colour_tex, centre, 0).rgb;
}

fn apply_firefly_knee(col: vec3<f32>) -> vec3<f32> {
    let lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    if lum > FIREFLY_KNEE {
        let head = FIREFLY_LIMIT - FIREFLY_KNEE;
        let soft = FIREFLY_KNEE + head * (1.0 - exp(-(lum - FIREFLY_KNEE) / head));
        return col * (soft / max(lum, 1e-4));
    }
    return col;
}

// Trace one reflection ray from surface point `pv` with unit direction `dir`.
// `start`, `s0` and `inv0` are the shared, direction-independent ray origin
// offset along the surface normal and its working-texel and depth projections.
// Returns rgb = hit colour, a = confidence (0 on a miss).
fn trace_ray(
    pv: vec3<f32>,
    view_dir: vec3<f32>,
    dir: vec3<f32>,
    rough: f32,
    jitter: f32,
    start: vec3<f32>,
    s0: vec2<f32>,
    inv0: f32,
    near: f32,
    depth_scale: vec2<f32>,
    dmax: vec2<i32>,
    full_scale: vec2<f32>,
    full_max: vec2<i32>,
) -> vec4<f32> {
    let max_dist = P.trace.x;
    var len = max_dist;
    if dir.z > 0.0 {
        len = min(len, max((-near - pv.z) / dir.z, 0.0));
    }
    if len <= 1e-4 {
        return vec4<f32>(0.0);
    }
    let far_pt = pv + dir * len;
    let inv1 = 1.0 / -far_pt.z;
    let s1 = view_to_texel(far_pt);
    let seg = s1 - s0;
    let seg_len = length(seg);
    if seg_len < 0.5 {
        return vec4<f32>(0.0);
    }
    let steps = max(u32(P.trace.z + 0.5), 1u);
    let refine = u32(P.trace.w + 0.5);
    let inv_steps = 1.0 / f32(steps);
    // Uniform screen-space samples; the perspective-correct view depth is
    // linear in 1/z along the projected segment. Near the start the minimum
    // step is one working texel so several samples never repeat one texel.
    var prev_t = 0.0;
    var prev_front = true;
    var hit = false;
    var lo = 0.0;
    var hi = 0.0;
    let min_step = 1.0 / seg_len;
    for (var i = 0u; i < steps; i++) {
        let tt = (f32(i) + jitter) * inv_steps;
        let t = max(tt, prev_t + min_step);
        if t > 1.0 {
            break;
        }
        let sp = s0 + seg * t;
        if any(sp < vec2<f32>(0.0)) || any(sp >= P.size.xy) {
            break;
        }
        // Behind when a surface is closer than the ray: sd < ray_d, and
        // ray_d = 1 / mix(inv0, inv1, t), so sd * mix(inv0, inv1, t) < 1.
        let inv_ray = mix(inv0, inv1, t);
        let sd = depth_at_scaled(sp, depth_scale, dmax);
        let behind = sd < SKY_DEPTH * 0.5 && sd * inv_ray < 1.0;
        if behind && prev_front {
            hit = true;
            lo = prev_t;
            hi = t;
            break;
        }
        prev_front = !behind;
        prev_t = t;
    }
    if !hit {
        return vec4<f32>(0.0);
    }
    // Binary refinement between the last sample in front and the first behind.
    for (var k = 0u; k < refine; k++) {
        let mid = 0.5 * (lo + hi);
        let sd = depth_at_scaled(s0 + seg * mid, depth_scale, dmax);
        if sd < SKY_DEPTH * 0.5 && sd * mix(inv0, inv1, mid) < 1.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let hit_t = hi;
    let hit_sp = s0 + seg * hit_t;
    let ray_d = 1.0 / mix(inv0, inv1, hit_t);
    let sd = depth_at_scaled(hit_sp, depth_scale, dmax);
    // Thickness: the surface behind the visible depth must be close enough
    // that this is a real hit and not something hidden far behind a wall.
    if ray_d - sd > P.trace.y * (1.0 + 0.03 * ray_d) {
        return vec4<f32>(0.0);
    }
    let hit_surf = textureLoad(surface_tex, clamp(vec2<i32>(floor(hit_sp * full_scale)), vec2<i32>(0), full_max), 0);
    if hit_surf.a <= 0.1 {
        return vec4<f32>(0.0);
    }
    // The hit surface must face the ray; its back is not a reflection.
    let hit_n = world_to_view_normal(decode_world_normal(hit_surf));
    if dot(hit_n, dir) > -0.01 {
        return vec4<f32>(0.0);
    }
    // Distance along the 3D ray: perspective-correct mapping of the screen
    // parameter to the ray fraction.
    let tau = clamp(hit_t * ray_d / -far_pt.z, 0.0, 1.0);
    let dist = tau * length(far_pt - start);
    let hit_uv = hit_sp * P.size.zw;
    let edge = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
    var c_edge = 1.0;
    if P.surface.y > 0.0 {
        c_edge = smoothstep(0.0, P.surface.y, edge);
    }
    let max_rough = P.surface.x;
    let c_rough = clamp((max_rough - rough) / 0.12, 0.0, 1.0);
    let c_dist = 1.0 - smoothstep(0.85 * max_dist, max_dist, dist);
    let c_view = 1.0 - smoothstep(0.65, 0.97, dot(dir, view_dir));
    let conf = c_rough * c_edge * c_dist * c_view;
    if conf <= 0.0 {
        return vec4<f32>(0.0);
    }
    let col = apply_firefly_knee(gather_colour(hit_sp, full_scale, full_max));
    return vec4<f32>(col, conf);
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let qf = vec2<f32>(q) + vec2<f32>(0.5);
    let depth_scale = P.depth.xy * P.size.zw;
    let dmax = vec2<i32>(round(P.depth.xy)) - vec2<i32>(1);
    let full_scale = P.full.xy * P.size.zw;
    let full_max = vec2<i32>(P.full.xy) - vec2<i32>(1);
    // Top-left full-resolution texel of this working texel: depth, surface
    // and the reconstructed view point all describe that texel.
    let sample_q = vec2<f32>(q) + vec2<f32>(0.5) / full_scale;
    let d = depth_at_scaled(sample_q, depth_scale, dmax);
    let surf = textureLoad(surface_tex, clamp(vec2<i32>(floor(sample_q * full_scale)), vec2<i32>(0), full_max), 0);
    let rough = surf.b;
    let max_rough = P.surface.x;
    if d >= SKY_DEPTH * 0.5 || surf.a <= 0.1 || rough >= max_rough {
        textureStore(out_tex, q, vec4<f32>(0.0));
        return;
    }
    let pv = view_at(sample_q, d);
    let view_dir = normalize(-pv);
    var n = world_to_view_normal(decode_world_normal(surf));
    if dot(n, view_dir) < 0.0 {
        n = -n;
    }
    // Push the start off the surface along its normal by about one and a half
    // working texels at this depth, so the ray cannot hit its own surface.
    let texel_world = 2.0 * P.proj.z / P.size.y;
    let start = pv + n * max(d * texel_world * 1.5, 0.0015);
    if -start.z <= P.proj.x * 0.5 {
        textureStore(out_tex, q, vec4<f32>(0.0));
        return;
    }
    let inv0 = 1.0 / -start.z;
    let s0 = view_to_texel(start);
    let alpha = rough * rough;
    let frame_offset = 5.588238 * P.frame.x;
    let noise_p = qf + vec2<f32>(frame_offset, frame_offset * 0.5625);
    let rot = ign(noise_p) + ign(noise_p + vec2<f32>(17.0, 9.0)) * 0.6180339887;
    // Mirror-like surfaces always trace one deterministic ray; rough surfaces
    // trace the requested number of visible-normal samples with a rotated R2
    // sequence and average them by confidence.
    let mirror = alpha < 0.005;
    let samples = select(clamp(u32(P.surface.w + 0.5), 1u, 4u), 1u, mirror);
    var col_sum = vec3<f32>(0.0);
    var conf_sum = 0.0;
    for (var si = 0u; si < samples; si++) {
        var dir = reflect(-view_dir, n);
        var jitter = 0.5;
        if !mirror {
            let u1 = fract(rot + f32(si) * 0.6180339887);
            let u2 = fract(rot * 1.3247179572 + f32(si) * 0.7548776662 + 0.5);
            dir = reflection_direction(view_dir, n, alpha, u1, u2);
            jitter = fract(ign(noise_p + vec2<f32>(f32(si) * 41.0, f32(si) * 13.0)));
        }
        // Rays this close to the view direction have zero confidence.
        if dot(dir, view_dir) >= 0.97 {
            continue;
        }
        let r = trace_ray(pv, view_dir, dir, rough, jitter, start, s0, inv0, P.proj.x,
            depth_scale, dmax, full_scale, full_max);
        col_sum += r.rgb * r.a;
        conf_sum += r.a;
    }
    let conf = conf_sum / f32(samples);
    let rgb = select(vec3<f32>(0.0), col_sum / max(conf_sum, 1e-5), conf_sum > 1e-5);
    textureStore(out_tex, q, vec4<f32>(rgb, conf));
}
