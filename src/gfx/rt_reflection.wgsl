// Ray-traced reflections. A reflected ray hits registered geometry; the hit
// surface is shaded physically from its material with visibility-tested sun,
// local lights and environment lighting. The old current-frame colour lookup
// was removed: it fed last frame's indirect result back into the new frame.
struct ReflectionParams {
    size: vec4<f32>, full: vec4<f32>, depth: vec4<f32>, proj: vec4<f32>,
    view_from_world: mat4x4<f32>, trace: vec4<f32>, surface: vec4<f32>,
    frame: vec4<f32>, temporal: vec4<f32>, world_from_view: mat4x4<f32>,
    sun_direction: vec4<f32>, sun_color: vec4<f32>, sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>, sky_ground: vec4<f32>, env_valid: vec4<f32>,
    jitter: vec4<f32>,
};
struct RtMaterial { base: vec4<f32>, emissive: vec4<f32>, params: vec4<f32> };
struct LightRecord {
    pos_range: vec4<f32>, color: vec4<f32>, dir_cos: vec4<f32>, params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> P: ReflectionParams;
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
@group(0) @binding(2) var surface_tex: texture_2d<f32>;
// Kept in the layout for binding compatibility; the reflection pass no longer
// samples this frame's lit colour.
@group(0) @binding(3) var colour_tex: texture_2d<f32>;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var scene: acceleration_structure<vertex_return>;
@group(0) @binding(6) var<storage, read> materials: array<RtMaterial>;
@group(0) @binding(7) var environment: texture_2d<f32>;
@group(0) @binding(8) var env_sampler: sampler;
// Local lights; count is env_valid.y from the CPU frame block.
@group(0) @binding(9) var<storage, read> lights: array<LightRecord>;
// Vertex normals, triangle indices and per-mesh table for interpolated
// secondary-hit normals (same layout as the path tracer).
@group(0) @binding(10) var<storage, read> vertex_normals: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read> prim_indices: array<u32>;
@group(0) @binding(12) var<storage, read> mesh_prims: array<vec4<u32>>;
const PI: f32 = 3.14159265359;
const SKY_DEPTH: f32 = 65000.0;
const VNDF_LO: f32 = 0.075;
const VNDF_HI: f32 = 0.925;
fn decode_normal(s: vec4<f32>) -> vec3<f32> {
    let e = s.xy * 2.0 - vec2<f32>(1.0);
    var o = e;
    let folded = abs(e.x) + abs(e.y) > 1.0;
    if folded { o = (vec2<f32>(1.0) - abs(e.yx)) * vec2<f32>(select(-1.0, 1.0, e.x >= 0.0), select(-1.0, 1.0, e.y >= 0.0)); }
    return normalize(vec3<f32>(o.x, (1.0 - abs(o.x) - abs(o.y)) * select(1.0, -1.0, folded), o.y));
}
fn environment_uv(d: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(atan2(d.z, d.x) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI);
}
fn fallback_sky(d: vec3<f32>) -> vec3<f32> {
    if P.env_valid.x > 0.5 { return textureSampleLevel(environment, env_sampler, environment_uv(d), 0.0).rgb; }
    if d.y >= 0.0 { return mix(P.sky_horizon.rgb, P.sky_zenith.rgb, pow(clamp(d.y, 0.0, 1.0), 0.65)); }
    return mix(P.sky_horizon.rgb, P.sky_ground.rgb, clamp(-d.y * 1.5, 0.0, 1.0));
}
fn sky_diffuse(d: vec3<f32>) -> vec3<f32> {
    if P.env_valid.x > 0.5 {
        return textureSampleLevel(environment, env_sampler, environment_uv(d), max(P.env_valid.z * 0.5, 0.0)).rgb;
    }
    if d.y >= 0.0 { return mix(P.sky_horizon.rgb, P.sky_zenith.rgb, pow(clamp(d.y, 0.0, 1.0), 0.65)); }
    return mix(P.sky_horizon.rgb, P.sky_ground.rgb, clamp(-d.y * 1.5, 0.0, 1.0));
}
fn sky_specular(d: vec3<f32>, rough: f32) -> vec3<f32> {
    if P.env_valid.x > 0.5 {
        return textureSampleLevel(environment, env_sampler, environment_uv(d), clamp(rough, 0.0, 1.0) * P.env_valid.z).rgb;
    }
    if d.y >= 0.0 { return mix(P.sky_horizon.rgb, P.sky_zenith.rgb, pow(clamp(d.y, 0.0, 1.0), 0.65)); }
    return mix(P.sky_horizon.rgb, P.sky_ground.rgb, clamp(-d.y * 1.5, 0.0, 1.0));
}
fn ign(p: vec2<f32>, frame: f32) -> f32 {
    let q = p + vec2<f32>(5.588238 * (frame % 64.0), 3.14159 * (frame % 64.0));
    return fract(52.9829189 * fract(dot(q, vec2<f32>(0.06711056, 0.00583715))));
}
fn pcg(state: ptr<function, u32>) -> f32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    var word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    word = (word ^ (word >> 22u)) * 59713137u;
    word = word ^ (word >> 22u);
    return f32(word) / 4294967296.0;
}
fn f_schlick(f0: vec3<f32>, cos_theta: f32) -> vec3<f32> {
    let x = clamp(1.0 - cos_theta, 0.0, 1.0);
    let x2 = x * x;
    return f0 + (vec3<f32>(1.0) - f0) * (x2 * x2 * x);
}
fn d_ggx(noh: f32, rough: f32) -> f32 {
    let a = max(rough * rough, 1e-4); let a2 = a * a;
    let d = noh * noh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}
fn g1_schlick(no: f32, rough: f32) -> f32 {
    if no <= 0.0 { return 0.0; }
    let a = rough * rough;
    return no / (no * (1.0 - a) + a);
}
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
fn reflection_direction(v: vec3<f32>, n: vec3<f32>, alpha: f32, u1_in: f32, u2_in: f32) -> vec3<f32> {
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
    let u1 = clamp(u1_in, VNDF_LO, VNDF_HI); let u2 = clamp(u2_in, VNDF_LO, VNDF_HI);
    let r = sqrt(u1); let phi = 2.0 * PI * u2; let p1 = r * cos(phi);
    var p2 = r * sin(phi); let hs = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - hs) * sqrt(1.0 - p1 * p1) + hs * p2;
    let p3 = sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2));
    let nh = p1 * t1 + p2 * t2 + p3 * vh;
    let he = normalize(vec3<f32>(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
    let h = he.x * tb + he.y * bb + he.z * n;
    var dir = reflect(-v, h);
    if dot(dir, n) <= 0.0 { dir = reflect(-v, n); }
    return normalize(dir);
}
fn visibility(origin: vec3<f32>, direction: vec3<f32>) -> f32 {
    var q: ray_query<vertex_return>;
    rayQueryInitialize(&q, scene, RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 255u, 0.02, max(P.env_valid.w, 1.0), origin, direction));
    while rayQueryProceed(&q) {}
    let h = rayQueryGetCommittedIntersection(&q);
    return select(1.0, 0.0, h.kind != RAY_QUERY_INTERSECTION_NONE);
}
fn shade_hit(origin: vec3<f32>, direction: vec3<f32>, max_t: f32, pixel: vec2<i32>, frame: f32) -> vec4<f32> {
    var q: ray_query<vertex_return>;
    rayQueryInitialize(&q, scene, RayDesc(RAY_FLAG_FORCE_OPAQUE, 255u, 0.025, max_t, origin, direction));
    while rayQueryProceed(&q) {}
    let hit = rayQueryGetCommittedIntersection(&q);
    if hit.kind == RAY_QUERY_INTERSECTION_NONE { return vec4<f32>(fallback_sky(direction), 1.0); }
    let world_pos = origin + direction * hit.t;
    let verts = getCommittedHitVertexPositions(&q);
    let a = (hit.object_to_world * vec4<f32>(verts[0].xyz, 1.0)).xyz;
    let b = (hit.object_to_world * vec4<f32>(verts[1].xyz, 1.0)).xyz;
    let c = (hit.object_to_world * vec4<f32>(verts[2].xyz, 1.0)).xyz;
    var n = cross(b - a, c - a);
    let nlen = length(n);
    if nlen > 1e-12 { n = n / nlen; } else { n = vec3<f32>(0.0, 1.0, 0.0); }
    // Interpolated vertex normal where the mesh registered one.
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
    if dot(n, direction) > 0.0 { n = -n; }
    let mat = materials[hit.instance_custom_data];
    let base = max(mat.base.rgb, vec3<f32>(0.0));
    let emissive = max(mat.emissive.rgb, vec3<f32>(0.0));
    let metal = clamp(mat.params.y, 0.0, 1.0);
    let rough = clamp(mat.params.x, 0.03, 1.0);
    let reflectance = 1.0 - metal;
    let f0 = mix(vec3<f32>(0.04), base, metal);
    let wo = -direction;
    let nov = max(dot(n, wo), 1e-4);
    let sun_dir = normalize(P.sun_direction.xyz);
    let nl = clamp(dot(n, sun_dir), 0.0, 1.0);
    let hp = world_pos + n * 0.03;
    var radiance = vec3<f32>(0.0);
    // Direct sun: diffuse plus GGX specular, visibility tested.
    if nl > 0.0 {
        let vis = visibility(hp, sun_dir);
        let h = normalize(wo + sun_dir);
        let f = f_schlick(f0, clamp(dot(h, wo), 0.0, 1.0));
        let spec = d_ggx(clamp(dot(n, h), 0.0, 1.0), rough)
            * g1_schlick(nl, rough) * g1_schlick(nov, rough) * f / (4.0 * nov);
        let diffuse = base * (vec3<f32>(1.0) - f) * reflectance / PI;
        radiance += P.sun_color.rgb * (vis * nl) * (diffuse + spec);
    }
    // Environment: only where the sky is actually visible from the hit point.
    let sky_vis = visibility(hp, n);
    radiance += base * reflectance * sky_diffuse(n) * sky_vis;
    let rdir = reflect(direction, n);
    let env_dir = normalize(mix(rdir, n, rough * rough));
    let env_vis = visibility(hp, env_dir);
    radiance += sky_specular(env_dir, rough) * env_vis * f0 * mix(1.0, sky_vis, 0.35);
    // Local lights: one importance-sampled light, shadow tested, reweighted by
    // the light count; the reflection chain's temporal filter averages it.
    let count = u32(P.env_valid.y + 0.5);
    if count > 0u {
        var seed = u32(pixel.x) * 1973u + u32(pixel.y) * 9277u + u32(frame + 0.5) * 26699u + 11u;
        var index = u32(pcg(&seed) * f32(count));
        if index >= count { index = count - 1u; }
        let rec = lights[index];
        let to_light = rec.pos_range.xyz - world_pos;
        let d = length(to_light);
        let range = rec.pos_range.w;
        if d > 1e-6 && d <= range {
            let l = to_light / d;
            let spot = spot_factor(rec, l);
            if spot > 0.0 {
                let term = brdf_cos(base, rough, metal, n, wo, l);
                let vis = visibility(hp, l);
                let dc = max(d, rec.color.w);
                let x = clamp(dc / range, 0.0, 1.0);
                let win = 1.0 - pow(x, 4.0);
                let falloff = win * win / (dc * dc + 1e-4);
                radiance += term * rec.color.rgb * (falloff * spot * vis * f32(count));
            }
        }
    }
    return vec4<f32>(radiance + emissive, 1.0);
}
@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = vec2<i32>(P.size.xy); let q = vec2<i32>(gid.xy);
    if any(q >= size) { return; }
    // Top-left full-resolution texel of this working texel, matching the
    // reflection chain's depth/surface convention.
    let pixel = clamp(vec2<i32>(vec2<f32>(q) * P.full.xy * P.size.zw), vec2<i32>(0), vec2<i32>(P.full.xy) - vec2<i32>(1));
    let dp = clamp(vec2<i32>(vec2<f32>(q) * P.depth.xy * P.size.zw), vec2<i32>(0), vec2<i32>(P.depth.xy) - vec2<i32>(1));
    let d = textureLoad(linear_depth, dp, 0).r;
    let surf = textureLoad(surface_tex, pixel, 0);
    if d > 64000.0 || surf.a <= 0.1 || surf.b >= P.surface.x { textureStore(out_tex, q, vec4<f32>(0.0)); return; }
    let ndc = (vec2<f32>(pixel) + vec2<f32>(0.5) + P.jitter.xy) / P.full.xy * 2.0 - vec2<f32>(1.0);
    let view_pos = vec3<f32>(ndc.x * P.proj.z * P.proj.w * d, ndc.y * P.proj.z * d, -d);
    let world_pos = (P.world_from_view * vec4<f32>(view_pos, 1.0)).xyz;
    let n = decode_normal(surf);
    let view_world = normalize((P.world_from_view * vec4<f32>(normalize(-view_pos), 0.0)).xyz);
    let alpha = surf.b * surf.b;
    var dir = normalize(reflect(-view_world, n));
    if alpha >= 0.005 {
        let r1 = ign(vec2<f32>(pixel), P.frame.x);
        let r2 = ign(vec2<f32>(pixel) + vec2<f32>(17.0, 9.0), P.frame.x);
        dir = reflection_direction(view_world, n, alpha, r1, r2);
    }
    let hit = shade_hit(world_pos + n * 0.025, dir, P.trace.x, pixel, P.frame.x);
    var color = hit.rgb;
    let luminance = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    if luminance > 8.0 { color *= 8.0 / luminance; }
    textureStore(out_tex, q, vec4<f32>(color, 1.0));
}
