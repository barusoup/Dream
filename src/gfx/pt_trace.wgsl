// Pass 1 of real-time path tracing: multi-bounce paths from the visible
// surface. Two estimators per sample are deposited into the feedback
// textures frame N+1's forward shading reads:
// - diffuse (rgb, a=1): incident irradiance over pi, estimated by a
//   cosine-weighted ray whose arriving radiance is the bouncing surface's
//   outgoing radiance (the deferred deposit is albedo-free, so the forward
//   pass multiplies it by the primary albedo as the other chains do).
// - specular (rgb, a=confidence): lobe-averaged incoming radiance along a
//   GGX VNDF-sampled direction, divided by the split-sum estimate of the
//   brdf(cos) integral, matching the reflection binding's convention.
// Each estimator's path uses next-event estimation (sun and sampled local
// lights, shadow tested) at every hit, emissive hits, roughness-dependent
// lobe choice at secondary hits, and Russian roulette. Secondary hits shade
// from the registered material factors, with interpolated vertex normals
// where the mesh registered them (otherwise the flat triangle normal).
// Real-time-only additions (absent from the unbiased reference): the first
// hit of a leg reuses this frame's lit colour where it is on screen, and
// secondary vertices apply path-space roughness regularization so smooth
// metal secondary highlights cannot become fireflies.
// Keep the shared core in step with pt_reference.wgsl.
struct PtParams {
    size: vec4<f32>, full: vec4<f32>, depth: vec4<f32>, proj: vec4<f32>,
    view_from_world: mat4x4<f32>, world_from_view: mat4x4<f32>,
    sun_direction: vec4<f32>, sun_color: vec4<f32>, sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>, sky_ground: vec4<f32>, env_valid: vec4<f32>,
    trace: vec4<f32>, opt: vec4<f32>, denoise: vec4<f32>, misc: vec4<f32>,
    cam_pos: vec4<f32>, sky_extra: vec4<f32>, jitter: vec4<f32>,
};
struct RtMaterial { base: vec4<f32>, emissive: vec4<f32>, params: vec4<f32> };
struct LightRecord {
    pos_range: vec4<f32>, color: vec4<f32>, dir_cos: vec4<f32>, params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> P: PtParams;
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
@group(0) @binding(2) var surface_tex: texture_2d<f32>;
@group(0) @binding(3) var diffuse_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var specular_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var scene: acceleration_structure<vertex_return>;
@group(0) @binding(6) var<storage, read> materials: array<RtMaterial>;
@group(0) @binding(7) var environment: texture_2d<f32>;
@group(0) @binding(8) var env_sampler: sampler;
@group(0) @binding(9) var<storage, read> lights: array<LightRecord>;
@group(0) @binding(10) var<storage, read> vertex_normals: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> prim_indices: array<u32>;
@group(0) @binding(12) var<storage, read> mesh_prims: array<vec4<u32>>;
// Full-resolution lit scene colour of this frame (first-hit screen reuse).
@group(0) @binding(13) var colour_tex: texture_2d<f32>;
const PI: f32 = 3.14159265359;
const SKY_DEPTH: f32 = 65000.0;
fn decode_normal(s: vec4<f32>) -> vec3<f32> {
    let e = s.xy * 2.0 - vec2<f32>(1.0);
    var o = e;
    let folded = abs(e.x) + abs(e.y) > 1.0;
    if folded { o = (vec2<f32>(1.0) - abs(e.yx)) * vec2<f32>(select(-1.0, 1.0, e.x >= 0.0), select(-1.0, 1.0, e.y >= 0.0)); }
    return normalize(vec3<f32>(o.x, (1.0 - abs(o.x) - abs(o.y)) * select(1.0, -1.0, folded), o.y));
}
fn env_uv(d: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(atan2(d.z, d.x) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI);
}
fn sky(d: vec3<f32>) -> vec3<f32> {
    if P.env_valid.x > 0.5 { return textureSampleLevel(environment, env_sampler, env_uv(d), 0.0).rgb; }
    if d.y >= 0.0 { return mix(P.sky_horizon.rgb, P.sky_zenith.rgb, pow(clamp(d.y, 0.0, 1.0), 0.65)); }
    return mix(P.sky_horizon.rgb, P.sky_ground.rgb, clamp(-d.y * 1.5, 0.0, 1.0));
}
// Direction just outside the sun disk along the same azimuth from the sun:
// sampling the sky there keeps the non-disk sky (the glow around the sun)
// while excluding the disk itself. Identity outside the disk, and when no
// disk radius is configured.
fn sun_disk_pushout(d: vec3<f32>) -> vec3<f32> {
    let rad = P.sky_extra.y;
    if rad <= 0.0 { return d; }
    let sun = normalize(P.sun_direction.xyz);
    let cosang = dot(d, sun);
    let cosr = cos(rad);
    if cosang <= cosr { return d; }
    let tang = d - sun * cosang;
    let tl = length(tang);
    if tl < 1e-6 { return d; }
    return sun * cosr + (tang / tl) * sin(rad);
}
fn pcg(state: ptr<function, u32>) -> f32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    var word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    word = (word ^ (word >> 22u)) * 59713137u;
    word = word ^ (word >> 22u);
    return f32(word) / 4294967296.0;
}
fn hash_seed(pixel: vec2<u32>, a: u32, b: u32) -> u32 {
    var h = pixel.x * 1973u + pixel.y * 9277u + a * 26699u + b * 18397u + 1u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    return (h ^ (h >> 16u)) | 1u;
}
fn rand2(state: ptr<function, u32>) -> vec2<f32> { return vec2<f32>(pcg(state), pcg(state)); }
fn axis_basis(a: vec3<f32>) -> vec3<f32> {
    let helper = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(a.y) > 0.95);
    return normalize(cross(helper, a));
}
fn cosine_dir(n: vec3<f32>, r: vec2<f32>) -> vec3<f32> {
    let radius = sqrt(r.x); let phi = 2.0 * PI * r.y;
    let t = axis_basis(n); let b = cross(n, t);
    return normalize(t * (radius * cos(phi)) + b * (radius * sin(phi)) + n * sqrt(max(0.0, 1.0 - r.x)));
}
fn g1_schlick(no: f32, rough: f32) -> f32 {
    if no <= 0.0 { return 0.0; }
    let a = rough * rough;
    return no / (no * (1.0 - a) + a);
}
fn g1_exact(no: f32, rough: f32) -> f32 {
    if no <= 0.0 { return 0.0; }
    let a = rough * rough;
    return 2.0 * no / (no + sqrt(a * a + (1.0 - a * a) * no * no));
}
fn d_ggx(noh: f32, rough: f32) -> f32 {
    let a = max(rough * rough, 1e-4);
    let a2 = a * a;
    let d = noh * noh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}
fn f_schlick(f0: vec3<f32>, cos_theta: f32) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x2 = x * x;
    return f0 + (vec3<f32>(1.0) - f0) * (x2 * x2 * x);
}
fn env_brdf(rough: f32, nov: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * nov)) * r.x + r.y;
    return vec2<f32>(-1.04, 1.04) * a004 + r.zw;
}
struct VndfSample { dir: vec3<f32>, half: vec3<f32> };
fn vndf_sample(v: vec3<f32>, n: vec3<f32>, rough: f32, r: vec2<f32>) -> VndfSample {
    let alpha = clamp(rough * rough, 1e-4, 1.0);
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z); let b = n.x * n.y * a;
    let tb = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bb = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    let ve = vec3<f32>(dot(v, tb), dot(v, bb), dot(v, n));
    let vh = normalize(vec3<f32>(alpha * ve.x, alpha * ve.y, ve.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    var t1 = vec3<f32>(1.0, 0.0, 0.0);
    if lensq > 0.0 { t1 = vec3<f32>(-vh.y, vh.x, 0.0) / sqrt(lensq); }
    let t2 = cross(vh, t1);
    let u1 = clamp(r.x, 0.001, 0.999); let u2 = clamp(r.y, 0.001, 0.999);
    let rad = sqrt(u1); let phi = 2.0 * PI * u2; let p1 = rad * cos(phi);
    var p2 = rad * sin(phi); let hs = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - hs) * sqrt(max(0.0, 1.0 - p1 * p1)) + hs * p2;
    let p3 = sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2));
    let nh = p1 * t1 + p2 * t2 + p3 * vh;
    let he = normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
    let h = normalize(he.x * tb + he.y * bb + he.z * n);
    var dir = reflect(-v, h);
    if dot(dir, n) <= 0.0 { dir = reflect(-v, n); }
    return VndfSample(normalize(dir), h);
}
struct PathHit {
    hit: bool, pos: vec3<f32>, n: vec3<f32>, base: vec3<f32>, emissive: vec3<f32>,
    rough: f32, metal: f32,
}
fn trace_ray(origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> PathHit {
    var out: PathHit;
    var q: ray_query<vertex_return>;
    rayQueryInitialize(&q, scene, RayDesc(RAY_FLAG_FORCE_OPAQUE, 255u, 0.01, t_max, origin, dir));
    while rayQueryProceed(&q) {}
    let hit = rayQueryGetCommittedIntersection(&q);
    if hit.kind == RAY_QUERY_INTERSECTION_NONE { return out; }
    let t = hit.t;
    let verts = getCommittedHitVertexPositions(&q);
    let a = (hit.object_to_world * vec4<f32>(verts[0].xyz, 1.0)).xyz;
    let b = (hit.object_to_world * vec4<f32>(verts[1].xyz, 1.0)).xyz;
    let c = (hit.object_to_world * vec4<f32>(verts[2].xyz, 1.0)).xyz;
    var n = cross(b - a, c - a);
    let nl = length(n);
    if nl <= 1e-12 { return out; }
    n = n / nl;
    // Interpolated vertex normal where the mesh registered one: barycentric
    // interpolation of the primitive's vertex normals, transformed by the
    // inverse-transpose of the object-to-world matrix. Meshes without
    // normal data (sentinel offsets) keep the flat triangle normal.
    let prim_meta = mesh_prims[hit.instance_custom_data];
    if prim_meta.x != 4294967295u {
        let base = prim_meta.y + hit.primitive_index * 3u;
        let bary = hit.barycentrics;
        let w0 = 1.0 - bary.x - bary.y;
        let on = vertex_normals[prim_meta.x + prim_indices[base]].xyz * w0
            + vertex_normals[prim_meta.x + prim_indices[base + 1u]].xyz * bary.x
            + vertex_normals[prim_meta.x + prim_indices[base + 2u]].xyz * bary.y;
        let ol = length(on);
        if ol > 1e-8 {
            let wn = (transpose(hit.world_to_object) * (on / ol)).xyz;
            let wl = length(wn);
            if wl > 1e-8 { n = wn / wl; }
        }
    }
    if !hit.front_face { n = -n; }
    if dot(n, dir) > 0.0 { n = -n; }
    let mat = materials[hit.instance_custom_data];
    out.hit = true;
    out.pos = origin + dir * t;
    out.n = n;
    out.base = max(mat.base.rgb, vec3<f32>(0.0));
    out.emissive = max(mat.emissive.rgb, vec3<f32>(0.0));
    out.rough = clamp(mat.params.x, 0.03, 1.0);
    out.metal = clamp(mat.params.y, 0.0, 1.0);
    return out;
}
fn visibility(origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> f32 {
    if t_max <= 0.0 { return 1.0; }
    var q: ray_query<vertex_return>;
    rayQueryInitialize(&q, scene, RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 255u, 0.01, t_max, origin, dir));
    while rayQueryProceed(&q) {}
    return select(1.0, 0.0, rayQueryGetCommittedIntersection(&q).kind != RAY_QUERY_INTERSECTION_NONE);
}
// BRDF times cos(theta_i) at `wi` seen from `wo` (both unit, from the
// surface): the factor next-event estimation multiplies direct radiance by.
fn brdf_cos(base: vec3<f32>, rough: f32, metal: f32, n: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>) -> vec3<f32> {
    let nov = dot(n, wo); let noi = dot(n, wi);
    if nov <= 0.0 || noi <= 0.0 { return vec3<f32>(0.0); }
    let h = normalize(wo + wi);
    let noh = clamp(dot(n, h), 0.0, 1.0);
    let f0 = mix(vec3<f32>(0.04), base, metal);
    let f = f_schlick(f0, clamp(dot(h, wo), 0.0, 1.0));
    let diffuse = base * (vec3<f32>(1.0) - f) * (1.0 - metal) * noi / PI;
    let spec = f * (d_ggx(noh, rough) * g1_schlick(noi, rough) * g1_schlick(nov, rough) / (4.0 * nov));
    return diffuse + spec;
}
fn spot_factor(rec: LightRecord, l: vec3<f32>) -> f32 {
    if rec.dir_cos.w <= -1.0 { return 1.0; }
    let cosl = dot(-l, rec.dir_cos.xyz);
    if rec.params.x > rec.dir_cos.w { return smoothstep(rec.dir_cos.w, rec.params.x, cosl); }
    return select(0.0, 1.0, cosl >= rec.dir_cos.w);
}
struct LightEval { rgb: vec3<f32>, l: vec3<f32>, d: f32, ok: bool }
fn light_eval(aim: vec3<f32>, rec: LightRecord, base: vec3<f32>, rough: f32, metal: f32, n: vec3<f32>, wo: vec3<f32>, hit_pos: vec3<f32>) -> LightEval {
    var out: LightEval;
    let to_light = aim - hit_pos;
    let d = length(to_light);
    let range = rec.pos_range.w;
    if d > range || d < 1e-6 { return out; }
    let l = to_light / d;
    let spot = spot_factor(rec, l);
    if spot <= 0.0 { return out; }
    let dc = max(d, rec.color.w);
    let x = clamp(dc / range, 0.0, 1.0);
    let win = 1.0 - pow(x, 4.0);
    let falloff = win * win / (dc * dc + 1e-4);
    out.rgb = brdf_cos(base, rough, metal, n, wo, l) * rec.color.rgb * (falloff * spot);
    out.l = l; out.d = d; out.ok = true;
    return out;
}
// Cheap unshadowed contribution estimate used only to choose which local
// light to sample. Picking lights by estimated contribution (resampled
// importance sampling over the light list) removes the coloured speckle that
// uniform light selection left when many lights overlap: the nearest bright
// lights get most of the picks, and each pick is reweighted by 1 / p.
fn light_pick_weight(rec: LightRecord, hit_pos: vec3<f32>, n: vec3<f32>) -> f32 {
    let to_light = rec.pos_range.xyz - hit_pos;
    let d = length(to_light);
    let range = rec.pos_range.w;
    if d > range || d < 1e-6 { return 0.0; }
    let l = to_light / d;
    let nl = max(dot(n, l), 0.0);
    if nl <= 0.0 { return 0.0; }
    let spot = spot_factor(rec, l);
    if spot <= 0.0 { return 0.0; }
    let dc = max(d, rec.color.w);
    let x = clamp(dc / range, 0.0, 1.0);
    let win = 1.0 - pow(x, 4.0);
    let falloff = win * win / (dc * dc + 1e-4);
    let power = dot(rec.color.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    return max(power * falloff * spot * nl, 0.0);
}
fn nee(hit_pos: vec3<f32>, n: vec3<f32>, wo: vec3<f32>, base: vec3<f32>, rough: f32, metal: f32, rng: ptr<function, u32>) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    let origin = hit_pos + n * 0.03;
    let sun_dir = normalize(P.sun_direction.xyz);
    if dot(n, sun_dir) > 0.0 {
        let vis = visibility(origin, sun_dir, max(P.env_valid.w, 1.0));
        sum += brdf_cos(base, rough, metal, n, wo, sun_dir) * P.sun_color.rgb * vis;
    }
    let count = u32(P.misc.x + 0.5);
    if count > 0u {
        let samples = clamp(u32(P.opt.y + 0.5), 1u, 8u);
        var light_sum = vec3<f32>(0.0);
        for (var s = 0u; s < samples; s++) {
            // Total selection weight over the lights in range.
            var total = 0.0;
            for (var i = 0u; i < count; i++) {
                total += light_pick_weight(lights[i], hit_pos, n);
            }
            if total <= 1e-9 { continue; }
            let pick = pcg(rng) * total;
            var acc = 0.0;
            var chosen = 0u;
            var chosen_w = 0.0;
            for (var i = 0u; i < count; i++) {
                let w = light_pick_weight(lights[i], hit_pos, n);
                if w <= 0.0 { continue; }
                acc += w;
                chosen = i;
                chosen_w = w;
                if acc >= pick { break; }
            }
            if chosen_w <= 1e-12 { continue; }
            let rec = lights[chosen];
            var aim = rec.pos_range.xyz;
            let radius = rec.color.w;
            if radius > 1e-4 {
                let l0 = normalize(aim - hit_pos + vec3<f32>(1e-6));
                let t = axis_basis(l0); let b = cross(l0, t);
                let disk_r = radius * sqrt(pcg(rng));
                let disk_a = 2.0 * PI * pcg(rng);
                aim += (t * cos(disk_a) + b * sin(disk_a)) * disk_r;
            }
            let term = light_eval(aim, rec, base, rough, metal, n, wo, hit_pos);
            if !term.ok { continue; }
            // Direct light in a path tracer is always visibility tested, even
            // when a forward-shading light record disables its shadow hint.
            let vis = visibility(origin, term.l, term.d);
            light_sum += term.rgb * vis * (total / chosen_w);
        }
        sum += light_sum / f32(samples);
    }
    return sum;
}
struct BsdfSample { dir: vec3<f32>, weight: vec3<f32> }
fn spec_weight(f0: vec3<f32>, half: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>, n: vec3<f32>, rough: f32) -> vec3<f32> {
    let nov = max(dot(n, wo), 1e-4);
    let noi = max(dot(n, wi), 0.0);
    let f = f_schlick(f0, clamp(dot(half, wo), 0.0, 1.0));
    return f * g1_schlick(noi, rough) * (g1_schlick(nov, rough) / max(g1_exact(nov, rough), 1e-4));
}
fn sample_bsdf(base: vec3<f32>, rough: f32, metal: f32, n: vec3<f32>, wo: vec3<f32>, rng: ptr<function, u32>) -> BsdfSample {
    var out: BsdfSample;
    let nov = max(dot(n, wo), 1e-4);
    let f0 = mix(vec3<f32>(0.04), base, metal);
    let f_at_wo = f_schlick(f0, nov);
    let p_spec = select(clamp(dot(f_at_wo, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.02, 0.85), 1.0, metal > 0.5);
    if pcg(rng) < p_spec {
        let s = vndf_sample(wo, n, rough, rand2(rng));
        out.dir = s.dir;
        out.weight = spec_weight(f0, s.half, wo, s.dir, n, rough) / p_spec;
    } else {
        let wi = cosine_dir(n, rand2(rng));
        let h = normalize(wo + wi);
        let f = f_schlick(f0, clamp(dot(h, wo), 0.0, 1.0));
        out.dir = wi;
        out.weight = base * (vec3<f32>(1.0) - f) * (1.0 - metal) / (1.0 - p_spec);
    }
    return out;
}
fn clamp_firefly(c: vec3<f32>) -> vec3<f32> {
    let limit = P.opt.w;
    if limit <= 0.0 { return c; }
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    if lum > limit { return c * (limit / lum); }
    return c;
}
// Path-space regularization (Kaplanyan & Dachsbacher 2013; OPSR 2021): a
// secondary vertex adds 0.02 to alpha (= roughness^2) per path depth. This
// bounds the GGX peak next-event estimation sees on a smooth metal hit (the
// source of extreme secondary fireflies); rough surfaces barely change.
fn regularized_rough(rough: f32, bounce: u32) -> f32 {
    let alpha = rough * rough + 0.02 * f32(bounce + 1u);
    return sqrt(min(alpha, 1.0));
}
// The old first-hit screen-space radiance reuse is deliberately gone: the lit
// colour already contains the previous frame's indirect feedback, so feeding it
// back into the path estimator made indirect light compound every frame (and
// leak unshadowed local light through geometry). Secondary vertices are shaded
// from the traced material and visibility instead.
fn trace_path(origin: vec3<f32>, dir_in: vec3<f32>, primary_normal: vec3<f32>, primary_depth: f32, use_primary_normal: bool, rng: ptr<function, u32>) -> vec3<f32> {
    var throughput = vec3<f32>(1.0);
    var radiance = vec3<f32>(0.0);
    var pos = origin;
    var dir = dir_in;
    // The previous vertex estimated the sun by next-event estimation, so
    // this leg's escaped sky must not count the sun disk a second time.
    var exclude_disk = false;
    let sun_dir = normalize(P.sun_direction.xyz);
    let bounces = clamp(u32(P.trace.x + 0.5), 1u, 8u);
    let rr_start = u32(P.trace.z + 0.5);
    for (var bounce = 0u; bounce < bounces; bounce++) {
        var hit = trace_ray(pos, dir, P.trace.w);
        if !hit.hit {
            let esc = select(dir, sun_disk_pushout(dir), exclude_disk);
            radiance += throughput * sky(esc);
            break;
        }
        // Reference primary hits may substitute the G-buffer's
        // interpolated normal (see pt_reference.wgsl).
        if bounce == 0u && use_primary_normal && abs(length(hit.pos - pos) - primary_depth) <= max(0.05, primary_depth * 0.02) { hit.n = primary_normal; }
        let wo = -dir;
        let rough = regularized_rough(hit.rough, bounce);
        if P.opt.z > 0.5 { radiance += throughput * hit.emissive; }
        let did_sun_nee = P.opt.x > 0.5 && dot(hit.n, sun_dir) > 0.0;
        if P.opt.x > 0.5 { radiance += throughput * nee(hit.pos, hit.n, wo, hit.base, rough, hit.metal, rng); }
        if bounce + 1u >= bounces { break; }
        let s = sample_bsdf(hit.base, rough, hit.metal, hit.n, wo, rng);
        exclude_disk = did_sun_nee;
        throughput *= s.weight;
        if dot(throughput, vec3<f32>(0.2126, 0.7152, 0.0722)) < 1e-5 { break; }
        if bounce >= rr_start {
            let p = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
            if pcg(rng) > p { break; }
            throughput /= p;
        }
        pos = hit.pos + hit.n * 0.03;
        dir = s.dir;
    }
    return radiance;
}
@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = vec2<i32>(gid.xy);
    if any(q >= vec2<i32>(P.size.xy)) {
        return;
    }
    // Top-left full-resolution texel of this working texel, matching the
    // indirect and reflection chains' sample-location convention.
    let pixel = clamp(vec2<i32>(vec2<f32>(gid.xy) * P.full.xy / P.size.xy), vec2<i32>(0), vec2<i32>(P.full.xy) - vec2<i32>(1));
    let depth_size = vec2<i32>(textureDimensions(linear_depth));
    let dp = clamp(vec2<i32>(vec2<f32>(gid.xy) * P.depth.xy / P.size.xy), vec2<i32>(0), depth_size - vec2<i32>(1));
    let d = textureLoad(linear_depth, dp, 0).r;
    let surf = textureLoad(surface_tex, pixel, 0);
    if d >= SKY_DEPTH || surf.a <= 0.1 {
        textureStore(diffuse_out, q, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(specular_out, q, vec4<f32>(0.0));
        return;
    }
    let ndc = (vec2<f32>(pixel) + vec2<f32>(0.5) + P.jitter.xy) / P.full.xy * 2.0 - vec2<f32>(1.0);
    let view_pos = vec3<f32>(ndc.x * P.proj.z * P.proj.w * d, ndc.y * P.proj.z * d, -d);
    let world_pos = (P.world_from_view * vec4<f32>(view_pos, 1.0)).xyz;
    let n = decode_normal(surf);
    let wo = normalize((P.world_from_view * vec4<f32>(normalize(-view_pos), 0.0)).xyz);
    let rough = clamp(surf.b, 0.03, 1.0);
    // Surface class: 1 dielectric, about 2/3 metallic (2-bit alpha). The
    // class alone loses partial metallic values, so probe the primary mesh's
    // material with one short inward ray: secondary hits already shade from
    // the material factors, and the primary must match them or partial metals
    // lose most of their reflections.
    var metal = select(0.0, 1.0, surf.a > 0.1 && surf.a < 0.85);
    var metal_base = vec3<f32>(0.8);
    // The 2-bit surface class cannot store partial metallic values (materials
    // with metallic in 0.1..0.5 encode as the dielectric class). Probe the
    // primary mesh's material for that class so partial metals keep the
    // reflection strength the forward pass gives them.
    if surf.a > 0.85 {
        let probe = trace_ray(world_pos + n * 0.05, -n, 0.3);
        if probe.hit && dot(probe.n, n) > 0.5 {
            metal = probe.metal;
            metal_base = probe.base;
        }
    }
    let spp = clamp(u32(P.trace.y + 0.5), 1u, 8u);
    let frame = u32(P.denoise.w + 0.5);
    let origin = world_pos + n * 0.03;
    var diffuse_sum = vec3<f32>(0.0);
    var spec_sum = vec3<f32>(0.0);
    let nov = max(dot(n, wo), 1e-4);
    let ab = env_brdf(rough, nov);
    let f0p = select(
        mix(vec3<f32>(0.04), metal_base, metal),
        vec3<f32>(0.8),
        metal > 0.5,
    );
    let split = f0p * ab.x + ab.y;
    for (var s = 0u; s < spp; s++) {
        if metal < 0.5 {
            var rng = hash_seed(vec2<u32>(pixel), frame * 131u + s * 17u + 1u, 7u);
            let dir = cosine_dir(n, rand2(&rng));
            let sample = clamp_firefly(trace_path(origin, dir, vec3<f32>(0.0), 0.0, false, &rng));
            diffuse_sum += sample;
        }
        var rng2 = hash_seed(vec2<u32>(pixel), frame * 137u + s * 19u + 3u, 13u);
        let vs = vndf_sample(wo, n, rough, rand2(&rng2));
        let weight = spec_weight(f0p, vs.half, wo, vs.dir, n, rough);
        let arriving = clamp_firefly(trace_path(origin, vs.dir, vec3<f32>(0.0), 0.0, false, &rng2));
        spec_sum += arriving * weight / max(split, vec3<f32>(1e-3));
    }
    let inv = 1.0 / f32(spp);
    textureStore(diffuse_out, q, vec4<f32>(diffuse_sum * inv, 1.0));
    textureStore(specular_out, q, vec4<f32>(spec_sum * inv, 1.0));
}

