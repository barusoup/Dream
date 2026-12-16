// Reference (progressive) path tracing: primary rays carry a low-discrepancy
// sub-pixel jitter per sample, so the converged accumulation integrates over
// the pixel footprint and has antialiased geometry. The same path core as pt_trace.wgsl
// (next-event estimation at every hit including the primary, emissive
// hits, lobe choice, Russian roulette) estimates the outgoing radiance
// along the primary ray directly, because throughput starts at 1 on the
// primary hit. The per-frame mean goes to `frame_out`; pt_accumulate.wgsl
// adds it into the rgba32f accumulation. Secondary hits shade from the
// registered material factors, with interpolated vertex normals where the
// mesh registered them (otherwise the flat triangle normal). Keep the
// shared core in step with pt_trace.wgsl.
struct PtParams {
    size: vec4<f32>, full: vec4<f32>, depth: vec4<f32>, proj: vec4<f32>,
    view_from_world: mat4x4<f32>, world_from_view: mat4x4<f32>,
    sun_direction: vec4<f32>, sun_color: vec4<f32>, sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>, sky_ground: vec4<f32>, env_valid: vec4<f32>,
    trace: vec4<f32>, opt: vec4<f32>, denoise: vec4<f32>, misc: vec4<f32>,
    cam_pos: vec4<f32>, sky_extra: vec4<f32>,
};
struct RtMaterial { base: vec4<f32>, emissive: vec4<f32>, params: vec4<f32> };
struct LightRecord {
    pos_range: vec4<f32>, color: vec4<f32>, dir_cos: vec4<f32>, params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> P: PtParams;
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
@group(0) @binding(2) var surface_tex: texture_2d<f32>;
@group(0) @binding(3) var frame_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var scene: acceleration_structure<vertex_return>;
@group(0) @binding(5) var<storage, read> materials: array<RtMaterial>;
@group(0) @binding(6) var environment: texture_2d<f32>;
@group(0) @binding(7) var env_sampler: sampler;
@group(0) @binding(8) var<storage, read> lights: array<LightRecord>;
@group(0) @binding(9) var<uniform> atmo: AtmoParams;
@group(0) @binding(10) var skyview: texture_2d<f32>;
@group(0) @binding(11) var tlut: texture_2d<f32>;
@group(0) @binding(12) var lut_sampler: sampler;
@group(0) @binding(13) var<storage, read> vertex_normals: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read> prim_indices: array<u32>;
@group(0) @binding(15) var<storage, read> mesh_prims: array<vec4<u32>>;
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
// Primary-miss sky: the sky the forward sky pass draws (atmo_sky.wgsl),
// horizon haze and sun disk included, read from this frame's sky-view LUT.
// Without an atmosphere (sky_extra.x off) this is the env/gradient sky.
fn sky_primary(d: vec3<f32>) -> vec3<f32> {
    if P.sky_extra.x < 0.5 { return sky(d); }
    let sun = atmo.sun_dir.xyz;
    var sdir = d;
    var haze = 1.0;
    if atmo.ground.w < 0.5 && d.y < 0.0 {
        let hd = vec3<f32>(d.x, 0.0, d.z);
        let hl = length(hd);
        var az = vec3<f32>(1.0, 0.0, 0.0);
        if hl > 1e-6 { az = hd / hl; }
        sdir = normalize(vec3<f32>(az.x, 0.0005, az.z));
        let below = asin(clamp(-d.y, 0.0, 1.0));
        haze = mix(1.0, 0.6, smoothstep(0.0, 0.10471976, below));
    }
    var radiance = atmo_sky_view_radiance(atmo, skyview, lut_sampler, sdir, sun) * haze
        + atmo_night(atmo);
    if atmo.camera.y > 0.5 {
        let ang = acos(clamp(dot(d, sun), -1.0, 1.0));
        let rad = atmo.camera.z;
        if ang < rad {
            let x = ang / rad;
            let limb = 1.0 - 0.6 * (1.0 - sqrt(max(1.0 - x * x, 0.0)));
            let t = atmo_transmittance(atmo, tlut, lut_sampler, atmo.camera.x, sun.y);
            let disk = atmo.sun_irradiance.rgb * t * limb / (ATMO_PI * rad * rad);
            radiance += min(disk, vec3<f32>(256.0));
        }
    }
    return radiance;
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
fn radical_inverse(index: u32, base: u32) -> f32 {
    var i = index;
    var f = 1.0;
    var r = 0.0;
    while i > 0u {
        f = f / f32(base);
        r = r + f * f32(i % base);
        i = i / base;
    }
    return r;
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
fn nee(hit_pos: vec3<f32>, n: vec3<f32>, wo: vec3<f32>, base: vec3<f32>, rough: f32, metal: f32, rng: ptr<function, u32>) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    let origin = hit_pos + n * 0.03;
    let sun_dir = normalize(P.sun_direction.xyz);
    if dot(n, sun_dir) > 0.0 {
        let vis = visibility(origin, sun_dir, 10000.0);
        sum += brdf_cos(base, rough, metal, n, wo, sun_dir) * P.sun_color.rgb * vis;
    }
    let count = u32(P.misc.x + 0.5);
    if count > 0u {
        let samples = clamp(u32(P.opt.y + 0.5), 1u, 8u);
        let coeff = f32(count) / f32(samples);
        for (var s = 0u; s < samples; s++) {
            var index = u32(pcg(rng) * f32(count));
            if index >= count { index = count - 1u; }
            let rec = lights[index];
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
            var vis = 1.0;
            if rec.params.y > 0.5 { vis = visibility(origin, term.l, term.d); }
            sum += term.rgb * vis * coeff;
        }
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
            if bounce == 0u {
                // Primary miss: the sky pass's sky, disk included (no
                // vertex has estimated the sun yet).
                radiance += throughput * sky_primary(dir);
            } else {
                let esc = select(dir, sun_disk_pushout(dir), exclude_disk);
                radiance += throughput * sky(esc);
            }
            break;
        }
        // Reference primary hits may substitute the G-buffer's
        // interpolated normal (see pt_reference.wgsl).
        if bounce == 0u && use_primary_normal && abs(length(hit.pos - pos) - primary_depth) <= max(0.05, primary_depth * 0.02) { hit.n = primary_normal; }
        let wo = -dir;
        if P.opt.z > 0.5 { radiance += throughput * hit.emissive; }
        let did_sun_nee = P.opt.x > 0.5 && dot(hit.n, sun_dir) > 0.0;
        if P.opt.x > 0.5 { radiance += throughput * nee(hit.pos, hit.n, wo, hit.base, hit.rough, hit.metal, rng); }
        if bounce + 1u >= bounces { break; }
        let s = sample_bsdf(hit.base, hit.rough, hit.metal, hit.n, wo, rng);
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
fn trace_reference(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = vec2<i32>(gid.xy);
    if any(q >= vec2<i32>(P.size.xy)) {
        return;
    }
    // P.size is the reference size (the render size), P.proj carries
    // tan(fov_y / 2) and the aspect. Each sample jitters the primary ray
    // inside the pixel with a Halton(2,3) offset, so the running mean is an
    // antialiased, area-integrated reference.
    let ndc0 = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / P.size.xy * 2.0 - vec2<f32>(1.0);
    let dir_view0 = vec3<f32>(ndc0.x * P.proj.z * P.proj.w, ndc0.y * P.proj.z, -1.0);
    let dir0 = normalize((P.world_from_view * vec4<f32>(dir_view0, 0.0)).xyz);
    let spp = clamp(u32(P.trace.y + 0.5), 1u, 8u);
    // misc.z is the accumulation batch index, so successive frames draw
    // fresh sequences for the same pixel.
    let batch = u32(P.misc.z + 0.5);
    // The rasterized surface at this pixel carries the interpolated
    // normal the ray-query position fetch cannot: substitute it at the
    // primary hit when the traced distance agrees with the linear depth
    // (converted from view depth to ray length here).
    var primary_normal = vec3<f32>(0.0);
    var primary_depth = 0.0;
    var use_primary_normal = false;
    {
        let depth_size = vec2<i32>(textureDimensions(linear_depth));
        let dp = clamp(vec2<i32>(gid.xy), vec2<i32>(0), depth_size - vec2<i32>(1));
        let surf_size = vec2<i32>(textureDimensions(surface_tex));
        let sp = clamp(vec2<i32>(gid.xy), vec2<i32>(0), surf_size - vec2<i32>(1));
        let d = textureLoad(linear_depth, dp, 0).r;
        let surf = textureLoad(surface_tex, sp, 0);
        if d < SKY_DEPTH && surf.a > 0.1 {
            let forward = normalize((P.world_from_view * vec4<f32>(0.0, 0.0, -1.0, 0.0)).xyz);
            primary_depth = d / max(dot(dir0, forward), 1e-4);
            primary_normal = decode_normal(surf);
            use_primary_normal = true;
        }
    }
    var sum = vec3<f32>(0.0);
    for (var s = 0u; s < spp; s++) {
        let sample_index = batch * spp + s + 1u;
        let jitter = vec2<f32>(radical_inverse(sample_index, 2u), radical_inverse(sample_index, 3u)) - vec2<f32>(0.5);
        let ndc = (vec2<f32>(gid.xy) + vec2<f32>(0.5) + jitter) / P.size.xy * 2.0 - vec2<f32>(1.0);
        let dir_view = vec3<f32>(ndc.x * P.proj.z * P.proj.w, ndc.y * P.proj.z, -1.0);
        let dir = normalize((P.world_from_view * vec4<f32>(dir_view, 0.0)).xyz);
        var rng = hash_seed(gid.xy, batch * 131u + s * 17u + 1u, 7u);
        sum += clamp_firefly(trace_path(P.cam_pos.xyz, dir, primary_normal, primary_depth, use_primary_normal, &rng));
    }
    textureStore(frame_out, q, vec4<f32>(sum / f32(spp), 1.0));
}

