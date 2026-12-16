// Indirect chain, pass 2: horizon march for ambient occlusion (AO) and one
// bounce of indirect diffuse light (GI), after Therrien et al. 2023, "Screen
// Space Indirect Lighting with Visibility Bitmask".
//
// Output: rgb = indirect diffuse radiance (before the forward shader's GI
// intensity), a = ambient visibility in [0, 1] (before its AO intensity).
// Both are in view space's frame of the current scene pass.

// Mirror of `IndirectParams` (336 bytes); see `indirect_denoise.wgsl`.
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
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
// Full-resolution scene surface: rg octahedral world normal (0..1), b roughness,
// a class (0 no surface, 1 dielectric, 2/3 metal).
@group(0) @binding(2) var surface_tex: texture_2d<f32>;
@group(0) @binding(3) var colour_tex: texture_2d<f32>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265359;
const SKY_DEPTH: f32 = 65000.0;
// Soft-knee firefly ceiling so bright emissives keep bounce energy without
// single-texel blowouts.
const FIREFLY_LIMIT: f32 = 24.0;
const FIREFLY_KNEE: f32 = 12.0;

// Inverse of `surface_encode` (lighting.wgsl): octahedral unwrap, with the
// lower hemisphere folded into the corners of the square. A folded point has
// |e|_1 > 1.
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

// Depth texel that working texel q reads: its top-left texel in the shared
// full-resolution depth (`march.zw` is depth texels per working texel). Clamped
// to the chain's edges.
fn depth_texel(q: vec2<i32>) -> vec2<i32> {
    let wq = clamp(q, vec2<i32>(0), vec2<i32>(P.size.xy) - vec2<i32>(1));
    let dmax = vec2<i32>(round(P.size.xy * P.march.zw)) - vec2<i32>(1);
    return clamp(vec2<i32>(vec2<f32>(wq) * P.march.zw), vec2<i32>(0), dmax);
}

// View-space position of depth texel `dq` at linear depth `d`. The position is
// taken at the centre of the same texel that `d` was read from, so a point and
// its depth describe one surface point. The depth texture's own size is used
// (it is the working size times `march.zw`, not the render size). uv is
// bottom-up (`uv = ndc * 0.5 + 0.5`), so +y in texels is +y in view space.
fn view_at_texel(dq: vec2<i32>, d: f32) -> vec3<f32> {
    let depth_size = P.size.xy * P.march.zw;
    let ndc = (vec2<f32>(dq) + vec2<f32>(0.5)) / depth_size * 2.0 - vec2<f32>(1.0);
    return vec3<f32>(ndc.x * P.proj.z * P.proj.w * d, ndc.y * P.proj.z * d, -d);
}

// Linear depth of working texel q (see `depth_texel`).
fn depth_at(q: vec2<i32>) -> f32 {
    return textureLoad(linear_depth, depth_texel(q), 0).r;
}

// View-space position of working texel q with linear depth d.
fn view_of(q: vec2<i32>, d: f32) -> vec3<f32> {
    return view_at_texel(depth_texel(q), d);
}

fn world_to_view_normal(n: vec3<f32>) -> vec3<f32> {
    return normalize((P.view_from_world * vec4<f32>(n, 0.0)).xyz);
}

// Normal from depth neighbours, for pixels whose surface class is 0. Each
// axis uses the neighbour on the side with the closer depth.
fn reconstruct_normal(q: vec2<i32>, d: f32, pv: vec3<f32>, facing: vec3<f32>) -> vec3<f32> {
    let dl = depth_at(q - vec2<i32>(1, 0));
    let dr = depth_at(q + vec2<i32>(1, 0));
    let du = depth_at(q - vec2<i32>(0, 1));
    let dd = depth_at(q + vec2<i32>(0, 1));
    let pl = view_of(q - vec2<i32>(1, 0), dl);
    let pr = view_of(q + vec2<i32>(1, 0), dr);
    let pu = view_of(q - vec2<i32>(0, 1), du);
    let pd = view_of(q + vec2<i32>(0, 1), dd);
    let dx = select(pr - pv, pv - pl, abs(dl - d) < abs(dr - d));
    let dy = select(pd - pv, pv - pu, abs(du - d) < abs(dd - d));
    var n = cross(dx, dy);
    if length(n) < 1e-12 {
        return facing;
    }
    n = normalize(n);
    if dot(n, facing) < 0.0 {
        n = -n;
    }
    return n;
}

// Fast minimax atan2 approximation (max error < 2e-4 rad, ~1/500th of a sector).
fn fast_atan2(y: f32, x: f32) -> f32 {
    let ax = abs(x);
    let ay = abs(y);
    let mn = min(ax, ay);
    let mx = max(ax, ay);
    let a = mn / max(mx, 1e-12);
    let s = a * a;
    var r = ((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * a + a;
    if ay > ax {
        r = 1.57079637 - r;
    }
    if x < 0.0 {
        r = 3.14159274 - r;
    }
    if y < 0.0 {
        r = -r;
    }
    return r;
}

// Interleaved gradient noise (Jimenez 2014).
fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Bits covering the sectors of [lo, hi] (fractions of the hemisphere) in a
// 32-sector bitmask. Sector i covers [i/32, (i+1)/32).
fn sector_mask(lo: f32, hi: f32) -> u32 {
    // Round both ends to the nearest sector boundary. Nearest-boundary rounding
    // is unbiased, whereas rounding the span up would add a constant occlusion
    // per sample and defeat the distance falloff.
    let start = u32(clamp(floor(lo * 32.0 + 0.5), 0.0, 32.0));
    let end = u32(clamp(floor(hi * 32.0 + 0.5), 0.0, 32.0));
    if end <= start {
        return 0u;
    }
    let count = end - start;
    return (0xFFFFFFFFu >> (32u - count)) << start;
}

// Precomputed cos/sin of the 32 sector centres beta_k = -PI/2 + (k + 0.5) PI/32,
// so the cosine-lobe sector weight needs no trigonometry per sector.
const SECTOR_COS = array<f32, 32>(
    0.049067674, 0.146730474, 0.242980180, 0.336889853,
    0.427555093, 0.514102744, 0.595699304, 0.671558955,
    0.740951125, 0.803207531, 0.857728610, 0.903989293,
    0.941544065, 0.970031253, 0.989176510, 0.998795456,
    0.998795456, 0.989176510, 0.970031253, 0.941544065,
    0.903989293, 0.857728610, 0.803207531, 0.740951125,
    0.671558955, 0.595699304, 0.514102744, 0.427555093,
    0.336889853, 0.242980180, 0.146730474, 0.049067674
);
const SECTOR_SIN = array<f32, 32>(
    -0.998795456, -0.989176510, -0.970031253, -0.941544065,
    -0.903989293, -0.857728610, -0.803207531, -0.740951125,
    -0.671558955, -0.595699304, -0.514102744, -0.427555093,
    -0.336889853, -0.242980180, -0.146730474, -0.049067674,
    0.049067674, 0.146730474, 0.242980180, 0.336889853,
    0.427555093, 0.514102744, 0.595699304, 0.671558955,
    0.740951125, 0.803207531, 0.857728610, 0.903989293,
    0.941544065, 0.970031253, 0.989176510, 0.998795456
);

// Occluded sectors of one occluder arc, from the sample's horizon `h_front`
// (the occluder's near surface, at distance `d_front`) to its far side `h_back`
// (at `d_back`). Along the arc the ray distance is interpolated, and a direction
// is occluded with the reference's ray weight `1 - (d / radius)^2`.
//
// A sector is occluded when its threshold, fract(seed + k * golden), is below
// that weight. `seed` is one draw per pixel and slice, shared by every sample of
// the slice, so a sector is occluded with probability equal to the largest weight
// of any arc covering it. That is the weight of the nearest occluder along those
// directions, which is what a ray gets in the reference, rather than a full
// sector for every sample that reaches it.
fn arc_weight_mask(h_front: f32, h_back: f32, d_front: f32, d_back: f32, radius: f32, seed: f32) -> u32 {
    let lo = min(h_front, h_back);
    let hi = max(h_front, h_back);
    let start = u32(clamp(floor(lo * 32.0 + 0.5), 0.0, 32.0));
    let end = u32(clamp(floor(hi * 32.0 + 0.5), 0.0, 32.0));
    if end <= start {
        return 0u;
    }
    // Order the endpoints so the sector loop runs in ascending angle order;
    // the distance endpoints swap with them, so every sector's ray distance is
    // unchanged. Hoist the divisions and the clamp out of the loop.
    let flat = abs(h_back - h_front) < 1e-6;
    let flip = h_front > h_back && !flat;
    let hf = select(h_front, h_back, flip);
    let span = select(h_back - h_front, h_front - h_back, flip);
    let inv_span = select(1.0 / max(span, 1e-6), 0.0, flat);
    let inv_radius = 1.0 / radius;
    let d0 = select(d_front, d_back, flip) * inv_radius;
    let dd = (select(d_back, d_front, flip) - select(d_front, d_back, flip)) * inv_radius;
    var bits = 0u;
    for (var k = start; k < end; k++) {
        let along = select(
            clamp(((f32(k) + 0.5) * 0.03125 - hf) * inv_span, 0.0, 1.0),
            0.0,
            flat,
        );
        let d = d0 + dd * along;
        // A non-positive weight can never pass the threshold (fract >= 0).
        if fract(seed + f32(k) * 0.6180339887) < 1.0 - d * d {
            bits = bits | (1u << k);
        }
    }
    return bits;
}

// Cosine-lobe weight of the sectors set in `bits` (unnormalised). Sector k
// spans the angles -90 deg + k * 5.625 deg from the projected normal and has
// weight cos(beta_k) * |sin(beta_k + n)|; the slice sums these weights only
// over set bits and divides by the closed-form 32-sector total, so a full mask
// gives 1. CPU reference: `band_weight` in indirect.rs.
fn sector_bits_weight(bits: u32, cn: f32, sn: f32) -> f32 {
    var acc = 0.0;
    var b = bits;
    while b != 0u {
        let k = countTrailingZeros(b);
        let cb = SECTOR_COS[k];
        let sb = SECTOR_SIN[k];
        acc += cb * abs(sb * cn + cb * sn);
        b = b & (b - 1u);
    }
    return acc;
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    if l < 1e-12 {
        return fallback;
    }
    return v / l;
}

@compute @workgroup_size(8, 8)
fn horizon(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let ao_on = P.ao.z > 0.5;
    let gi_on = P.gi.y > 0.5;
    if !ao_on && !gi_on {
        textureStore(out_tex, q, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    // Shared depth texel mapping and view reconstruction, hoisted out of the
    // per-slice and per-sample loops.
    let scale = vec2<i32>(round(P.full.xy / P.size.xy));
    let full_max = vec2<i32>(P.full.xy) - vec2<i32>(1);
    let max_q = vec2<i32>(P.size.xy) - vec2<i32>(1);
    let march_xy = P.march.zw;
    let depth_size = P.size.xy * march_xy;
    let dmax = vec2<i32>(round(depth_size)) - vec2<i32>(1);
    let base = vec2<f32>(q) + vec2<f32>(0.5);
    let dq0 = min(vec2<i32>(vec2<f32>(q) * march_xy), dmax);
    let d = textureLoad(linear_depth, dq0, 0).r;
    if d >= SKY_DEPTH * 0.5 {
        textureStore(out_tex, q, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let proj_x = P.proj.z * P.proj.w;
    let proj_y = P.proj.z;
    let sx = 2.0 * proj_x / depth_size.x;
    let sy = 2.0 * proj_y / depth_size.y;
    let pv = vec3<f32>(
        (sx * (f32(dq0.x) + 0.5) - proj_x) * d,
        (sy * (f32(dq0.y) + 0.5) - proj_y) * d,
        -d,
    );
    let pv_len = length(pv);
    let facing = -pv / max(pv_len, 1e-12);
    let qf = vec2<f32>(q);
    let fq = min(q * scale, full_max);
    let surf = textureLoad(surface_tex, fq, 0);
    var n = facing;
    if surf.a > 0.1 {
        n = world_to_view_normal(decode_world_normal(surf));
    } else {
        n = reconstruct_normal(q, d, pv, facing);
    }

    let ao_radius = P.ao.x;
    let thickness = P.ao.y;
    let gi_radius = P.gi.x;
    let all_slices = max(u32(P.gi.z + 0.5), 1u);
    let steps = max(u32(P.gi.w + 0.5), 1u);
    let frame = u32(P.march.x);
    // Even slice budgets alternate two half sets between frames ({0,2}/{1,3}
    // for four slices) while temporal accumulation runs; it covers the full
    // set again. The reset frame renders every slice so new history starts
    // complete, and without accumulation (denoise off) every slice is needed.
    let half_slices = all_slices % 2u == 0u && all_slices >= 2u && P.march.y < 0.5 && P.ao.w > 0.5;
    let slice_count = select(all_slices, all_slices >> 1u, half_slices);
    // Alternate the half set in a checkerboard too, so the spatial denoise
    // blends both halves every frame and temporal accumulation still covers all
    // slices for every pixel.
    let slice_parity = (frame ^ (gid.x + gid.y)) & 1u;

    // Per-frame animated noise: temporal accumulation averages it out.
    let frame_offset = 5.588238 * f32(frame % 64u);
    let noise_p = qf + vec2<f32>(frame_offset);
    let noise1 = ign(noise_p);
    let noise2 = ign(noise_p + vec2<f32>(17.0, 9.0));

    // Screen-space march length: allow up to 65% of vertical resolution so
    // `gi_radius` (6 m) still reaches nearby courtyard walls and pillars.
    let projection_scale = 0.5 * P.size.y / P.proj.z;
    let radius_px = clamp(max(ao_radius, gi_radius) * projection_scale / d,
        8.0, max(8.0, 0.65 * P.size.y));

    let active_radius = max(select(0.0, ao_radius, ao_on), select(0.0, gi_radius, gi_on));
    let active_radius_sq = active_radius * active_radius;
    let inv_steps = 1.0 / f32(steps);

    var visible = 0.0;
    var visible_norm = 0.0;
    var gi_acc = vec3<f32>(0.0);
    for (var s = 0u; s < slice_count; s++) {
        let slice_id = select(s, s * 2u + slice_parity, half_slices);
        let phi = (f32(slice_id) + noise1) / f32(all_slices) * PI;
        let omega = vec2<f32>(cos(phi), sin(phi));
        let dir_slice = vec3<f32>(omega, 0.0);
        // The slice plane spans `facing` (the direction to the eye) and `in_u`.
        // Every horizon angle is the signed angle from `facing` toward `in_u`,
        // taken from the sample vector itself.
        let in_u = safe_normalize(dir_slice - facing * dot(dir_slice, facing), vec3<f32>(0.0, 1.0, 0.0));
        let dot_nf = dot(n, facing);
        let dot_nu = dot(n, in_u);
        let n_angle = fast_atan2(dot_nu, dot_nf);
        let slice_len = sqrt(dot_nf * dot_nf + dot_nu * dot_nu);
        let degenerate = slice_len < 1e-6;
        let inv_slice_len = 1.0 / max(slice_len, 1e-12);
        let cn = select(dot_nf * inv_slice_len, 1.0, degenerate);
        let sn = select(dot_nu * inv_slice_len, 0.0, degenerate);
        // Closed form of the 32-sector total sum(cos(beta_k) * |sin(beta_k + n)|) =
        // (32/pi) * (|cos(a)| + a * sin(a)), a = n - round(n/pi) * pi; the
        // midpoint sum matches it to within 0.2% and replaces 32 trig steps
        // per slice. Reuse cn/sn via the parity of the wrap count.
        let wrap = round(n_angle / PI);
        let ap = n_angle - wrap * PI;
        let wrap_sign = select(1.0, -1.0, (i32(wrap) & 1) != 0);
        let slice_total = (32.0 / PI) * (abs(cn) + ap * sn * wrap_sign);
        let inv_slice_total = 1.0 / max(slice_total, 1e-6);

        var occ_ao = 0u;
        var occ_gi = 0u;
        var gi_slice = vec3<f32>(0.0);
        let ao_seed = ign(noise_p + vec2<f32>(f32(slice_id) * 41.0, 7.0));
        var done = false;
        // One step distance serves both sides, so the ray distance is
        // computed once per sample pair instead of once per side; t0 * sqrt(t0)
        // is within 3% of t0^1.55 and avoids a pow.
        for (var j = 0u; j < steps; j++) {
            let t0 = (f32(j) + noise2) * inv_steps;
            let t = t0 * sqrt(t0);
            let step_px = max(t * radius_px, 1.0 + f32(j));
            let step_vec = omega * step_px;
            for (var side_i = 0u; side_i < 2u; side_i++) {
                let side = select(1.0, -1.0, side_i == 0u);
                let sq = base + side * step_vec;
                let sqi = vec2<i32>(floor(sq));
                if sqi.x < 0 || sqi.y < 0 || sqi.x > max_q.x || sqi.y > max_q.y {
                    continue;
                }
                let dq = min(vec2<i32>(vec2<f32>(sqi) * march_xy), dmax);
                let sd = textureLoad(linear_depth, dq, 0).r;
                if sd >= SKY_DEPTH * 0.5 {
                    continue;
                }
                let sv = vec3<f32>(
                    (sx * (f32(dq.x) + 0.5) - proj_x) * sd,
                    (sy * (f32(dq.y) + 0.5) - proj_y) * sd,
                    -sd,
                );
                let dv = sv - pv;
                let dist_sq = dot(dv, dv);
                if dist_sq >= active_radius_sq {
                    continue;
                }
                let dist = sqrt(dist_sq);
                if dot(dv, n) <= 0.01 * dist {
                    continue;
                }
                let near_gi = gi_on && dist < gi_radius;
                let near_ao = ao_on && dist < ao_radius;
                if !near_gi && !near_ao {
                    continue;
                }
                // Back-point offsets in the slice plane: since `pv = -pv_len * facing`
                // and `in_u` is orthogonal to `facing`, `dot(sv, facing) = yf - pv_len`
                // and `dot(sv, in_u) = xf`, so the back horizon needs no vector.
                let xf = dot(dv, in_u);
                let yf = dot(dv, facing);
                let sv_len_sq = max(pv_len * pv_len - 2.0 * pv_len * yf + dist_sq, 1e-12);
                let k = thickness * inverseSqrt(sv_len_sq);
                let angles = vec2<f32>(
                    fast_atan2(xf, yf),
                    fast_atan2(xf * (1.0 + k), yf + k * (yf - pv_len)),
                );
                let h = clamp((angles - vec2<f32>(n_angle) + vec2<f32>(PI * 0.5)) / PI,
                    vec2<f32>(0.0), vec2<f32>(1.0));
                let bits = sector_mask(min(h.x, h.y), max(h.x, h.y));

                if near_gi {
                    let newly = bits & ~occ_gi;
                    let dist_fade = 1.0 - smoothstep(0.65 * gi_radius, gi_radius, dist);
                    if newly != 0u && dist_fade > 0.002 {
                        let sfq = min(sqi * scale, full_max);
                        var radiance = textureLoad(colour_tex, sfq, 0).rgb;
                        let lum = dot(radiance, vec3<f32>(0.2126, 0.7152, 0.0722));
                        if lum > FIREFLY_KNEE {
                            let head = FIREFLY_LIMIT - FIREFLY_KNEE;
                            let soft = FIREFLY_KNEE + head * (1.0 - exp(-(lum - FIREFLY_KNEE) / head));
                            radiance = radiance * (soft / max(lum, 1e-4));
                        }
                        let ss = textureLoad(surface_tex, sfq, 0);
                        let inv_dist = 1.0 / max(dist, 1e-6);
                        var ns = -dv * inv_dist;
                        if ss.a > 0.1 {
                            ns = world_to_view_normal(decode_world_normal(ss));
                        }
                        let w = sector_bits_weight(newly, cn, sn)
                            * inv_slice_total
                            * dist_fade
                            * clamp(dot(ns, -dv) * (4.0 * inv_dist), 0.0, 1.0);
                        gi_slice += radiance * w;
                    }
                    occ_gi = occ_gi | bits;
                }
                if near_ao && (bits & ~occ_ao) != 0u {
                    let back_sq = dist_sq + 2.0 * k * (dist_sq - pv_len * yf) + k * k * sv_len_sq;
                    let far_dist = max(dist, sqrt(max(back_sq, 0.0)));
                    occ_ao = occ_ao | arc_weight_mask(h.x, h.y, dist, far_dist, ao_radius, ao_seed);
                }
                if (!ao_on || occ_ao == 0xFFFFFFFFu) && (!gi_on || occ_gi == 0xFFFFFFFFu) {
                    done = true;
                    break;
                }
            }
            if done {
                break;
            }
        }
        if ao_on {
            if occ_ao == 0u {
                visible += slice_len;
            } else if occ_ao != 0xFFFFFFFFu {
                // Sum only the set sectors (popcount order) instead of
                // rotating through all 32 sectors of the hemisphere.
                let occ = min(sector_bits_weight(occ_ao, cn, sn) * inv_slice_total, 1.0);
                visible += slice_len * (1.0 - occ);
            }
        }
        if gi_on {
            gi_acc += gi_slice * slice_len;
        }
        visible_norm += slice_len;
    }

    var vis = visible / max(visible_norm, 1e-6);
    if !ao_on {
        vis = 1.0;
    }
    let gi_out = gi_acc / max(visible_norm, 1e-6);
    textureStore(out_tex, q, vec4<f32>(gi_out, clamp(vis, 0.0, 1.0)));
}
