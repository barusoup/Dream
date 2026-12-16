// Ray-traced ambient occlusion and one-bounce indirect diffuse light.
//
// The secondary hit is shaded as a real surface: sun and local lights are
// visibility tested, and the environment contribution is only added when the
// environment is visible from the hit point. That removes the old unoccluded
// sky term, which lit enclosed rooms from nowhere.
struct IndirectParams {
    size: vec4<f32>, full: vec4<f32>, proj: vec4<f32>, view_from_world: mat4x4<f32>,
    ao: vec4<f32>, gi: vec4<f32>, march: vec4<f32>, temporal: vec4<f32>,
    world_from_view: mat4x4<f32>, sun_direction: vec4<f32>, sun_color: vec4<f32>,
    sky_zenith: vec4<f32>, sky_horizon: vec4<f32>, sky_ground: vec4<f32>, env_valid: vec4<f32>,
    jitter: vec4<f32>,
};
struct RtMaterial { base: vec4<f32>, emissive: vec4<f32>, params: vec4<f32> };
struct LightRecord {
    pos_range: vec4<f32>, color: vec4<f32>, dir_cos: vec4<f32>, params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> P: IndirectParams;
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
@group(0) @binding(2) var surface_tex: texture_2d<f32>;
@group(0) @binding(3) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var scene: acceleration_structure<vertex_return>;
@group(0) @binding(5) var<storage, read> materials: array<RtMaterial>;
@group(0) @binding(6) var environment: texture_2d<f32>;
@group(0) @binding(7) var env_sampler: sampler;
// Local lights; count is env_valid.y from the CPU frame block.
@group(0) @binding(8) var<storage, read> lights: array<LightRecord>;
// Vertex normals, triangle indices and per-mesh table for interpolated
// secondary-hit normals (same layout as the path tracer).
@group(0) @binding(9) var<storage, read> vertex_normals: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> prim_indices: array<u32>;
@group(0) @binding(11) var<storage, read> mesh_prims: array<vec4<u32>>;
const PI: f32 = 3.14159265359;
const SKY_DEPTH: f32 = 65000.0;
fn decode_normal(s: vec4<f32>) -> vec3<f32> {
    let e = s.xy * 2.0 - vec2<f32>(1.0); var o = e;
    let folded = abs(e.x) + abs(e.y) > 1.0;
    if folded { o = (vec2<f32>(1.0) - abs(e.yx)) * vec2<f32>(select(-1.0, 1.0, e.x >= 0.0), select(-1.0, 1.0, e.y >= 0.0)); }
    return normalize(vec3<f32>(o.x, (1.0 - abs(o.x) - abs(o.y)) * select(1.0, -1.0, folded), o.y));
}
fn env_uv(d: vec3<f32>) -> vec2<f32> { return vec2<f32>(atan2(d.z, d.x) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI); }
fn sky_diffuse(d: vec3<f32>) -> vec3<f32> {
    if P.env_valid.x > 0.5 {
        // A blurred environment mip approximates the cosine-weighted sky
        // irradiance over pi instead of one sharp radiance sample.
        let mip = max(P.env_valid.z * 0.5, 0.0);
        return textureSampleLevel(environment, env_sampler, env_uv(d), mip).rgb;
    }
    if d.y >= 0.0 { return mix(P.sky_horizon.rgb, P.sky_zenith.rgb, pow(clamp(d.y, 0.0, 1.0), 0.65)); }
    return mix(P.sky_horizon.rgb, P.sky_ground.rgb, clamp(-d.y * 1.5, 0.0, 1.0));
}
fn random2(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453), fract(sin(dot(p, vec2<f32>(269.5, 183.3))) * 43758.5453));
}
fn pcg(state: ptr<function, u32>) -> f32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    var word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    word = (word ^ (word >> 22u)) * 59713137u;
    word = word ^ (word >> 22u);
    return f32(word) / 4294967296.0;
}
fn cosine_dir(n: vec3<f32>, r: vec2<f32>) -> vec3<f32> {
    let radius = sqrt(r.x); let phi = 2.0 * PI * r.y;
    let t = normalize(cross(select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.95), n));
    let b = cross(n, t);
    return normalize(t * (radius * cos(phi)) + b * (radius * sin(phi)) + n * sqrt(max(0.0, 1.0 - r.x)));
}
fn occluded(origin: vec3<f32>, direction: vec3<f32>, max_t: f32) -> bool {
    var q: ray_query<vertex_return>;
    rayQueryInitialize(&q, scene, RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 255u, 0.02, max_t, origin, direction));
    while rayQueryProceed(&q) {}
    return rayQueryGetCommittedIntersection(&q).kind != RAY_QUERY_INTERSECTION_NONE;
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
fn local_light_radiance(hp: vec3<f32>, n: vec3<f32>, wo: vec3<f32>, base: vec3<f32>, rough: f32, metal: f32, rng: ptr<function, u32>) -> vec3<f32> {
    let count = u32(P.env_valid.y + 0.5);
    if count == 0u { return vec3<f32>(0.0); }
    var index = u32(pcg(rng) * f32(count));
    if index >= count { index = count - 1u; }
    let rec = lights[index];
    let to_light = rec.pos_range.xyz - hp;
    let d = length(to_light);
    let range = rec.pos_range.w;
    if d > range || d < 1e-6 { return vec3<f32>(0.0); }
    let l = to_light / d;
    let spot = spot_factor(rec, l);
    if spot <= 0.0 { return vec3<f32>(0.0); }
    let term = brdf_cos(base, rough, metal, n, wo, l);
    if dot(term, vec3<f32>(0.2126, 0.7152, 0.0722)) <= 1e-8 { return vec3<f32>(0.0); }
    let dc = max(d, rec.color.w);
    let x = clamp(dc / range, 0.0, 1.0);
    let win = 1.0 - pow(x, 4.0);
    let falloff = win * win / (dc * dc + 1e-4);
    let origin = hp + n * 0.02;
    let vis = select(1.0, 0.0, occluded(origin, l, d));
    return term * rec.color.rgb * (falloff * spot) * vis * f32(count);
}
@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = vec2<i32>(gid.xy); if any(q >= vec2<i32>(P.size.xy)) { return; }
    // Top-left full-resolution texel of this working texel, matching the
    // indirect chain's depth/surface convention.
    let pixel = clamp(vec2<i32>(vec2<f32>(q) * P.full.xy * P.size.zw), vec2<i32>(0), vec2<i32>(P.full.xy) - vec2<i32>(1));
    let depth_size = vec2<i32>(textureDimensions(linear_depth));
    let dp = clamp(vec2<i32>(vec2<f32>(q) * P.march.zw), vec2<i32>(0), depth_size - vec2<i32>(1));
    let d = textureLoad(linear_depth, dp, 0).r; let surf = textureLoad(surface_tex, pixel, 0);
    if d >= SKY_DEPTH || surf.a <= 0.1 { textureStore(out_tex, q, vec4<f32>(0.0, 0.0, 0.0, 1.0)); return; }
    let ndc = (vec2<f32>(pixel) + vec2<f32>(0.5) + P.jitter.xy) / P.full.xy * 2.0 - vec2<f32>(1.0);
    let view_pos = vec3<f32>(ndc.x * P.proj.z * P.proj.w * d, ndc.y * P.proj.z * d, -d);
    let world_pos = (P.world_from_view * vec4<f32>(view_pos, 1.0)).xyz;
    let n = decode_normal(surf);
    let rnd = random2(vec2<f32>(pixel) + P.march.x * vec2<f32>(17.0, 31.0));
    let direction = cosine_dir(n, rnd);
    let max_t = max(P.ao.x, P.gi.x);
    var query: ray_query<vertex_return>;
    rayQueryInitialize(&query, scene, RayDesc(RAY_FLAG_FORCE_OPAQUE, 255u, 0.02, max_t, world_pos + n * 0.025, direction));
    while rayQueryProceed(&query) {}
    let hit = rayQueryGetCommittedIntersection(&query);
    var visibility = 1.0;
    var radiance = vec3<f32>(0.0);
    if hit.kind != RAY_QUERY_INTERSECTION_NONE {
        if hit.t < P.ao.x { visibility = min(1.0, (hit.t / max(P.ao.x, 1e-3)) * (hit.t / max(P.ao.x, 1e-3))); }
        if hit.t < P.gi.x {
            let verts = getCommittedHitVertexPositions(&query);
            let a = (hit.object_to_world * vec4<f32>(verts[0].xyz, 1.0)).xyz;
            let b = (hit.object_to_world * vec4<f32>(verts[1].xyz, 1.0)).xyz;
            let c = (hit.object_to_world * vec4<f32>(verts[2].xyz, 1.0)).xyz;
            var hn = cross(b - a, c - a);
            let hnl = length(hn);
            if hnl > 1e-12 { hn = hn / hnl; } else { hn = vec3<f32>(0.0, 1.0, 0.0); }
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
                    if wl > 1e-8 { hn = wn / wl; }
                }
            }
            if !hit.front_face { hn = -hn; }
            if dot(hn, direction) > 0.0 { hn = -hn; }
            let hp = world_pos + direction * hit.t;
            let origin = hp + hn * 0.025;
            let m = materials[hit.instance_custom_data];
            let base = max(m.base.rgb, vec3<f32>(0.0));
            let metal = clamp(m.params.y, 0.0, 1.0);
            let rough = clamp(m.params.x, 0.03, 1.0);
            let reflectance = 1.0 - metal;
            let wo = -direction;
            let sun = normalize(P.sun_direction.xyz);
            let sun_cos = max(dot(hn, sun), 0.0);
            let range = max(P.env_valid.w, 1.0);
            let shadow = select(1.0, 0.0, occluded(origin, sun, range));
            // Two cosine-hemisphere visibility rays reduce the single-ray
            // window leak: a hit sees sky only in the fraction of its
            // hemisphere that is open.
            let sky_vis_a = select(1.0, 0.0, occluded(origin, hn, range));
            let t = normalize(cross(select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(hn.y) > 0.95), hn));
            let sky_dir_b = normalize(hn + t * 0.7);
            let sky_vis_b = select(1.0, 0.0, occluded(origin, sky_dir_b, range));
            let sky_term = 0.5 * (sky_diffuse(hn) * sky_vis_a + sky_diffuse(sky_dir_b) * sky_vis_b);
            var out_rad = base * (sky_term
                + P.sun_color.rgb * (sun_cos * shadow / PI)) * reflectance;
            // Sun specular at the secondary hit.
            if sun_cos > 0.0 {
                let h = normalize(wo + sun);
                let f0 = mix(vec3<f32>(0.04), base, metal);
                let f = f_schlick(f0, clamp(dot(h, wo), 0.0, 1.0));
                let nov = max(dot(hn, wo), 1e-4);
                let spec = f * d_ggx(clamp(dot(hn, h), 0.0, 1.0), rough)
                    * g1_schlick(sun_cos, rough) * g1_schlick(nov, rough) / (4.0 * nov);
                out_rad += P.sun_color.rgb * (spec * sun_cos * shadow);
            }
            var rng = u32(pixel.x) * 1973u + u32(pixel.y) * 9277u + u32(P.march.x + 0.5) * 26699u + 7u;
            out_rad += local_light_radiance(hp, hn, wo, base, rough, metal, &rng);
            radiance = out_rad + max(m.emissive.rgb, vec3<f32>(0.0));
        } else { radiance = vec3<f32>(0.0); }
    }
    if P.ao.z < 0.5 { visibility = 1.0; }
    if P.gi.y < 0.5 { radiance = vec3<f32>(0.0); }
    let luminance = dot(radiance, vec3<f32>(0.2126, 0.7152, 0.0722));
    if luminance > 8.0 { radiance *= 8.0 / luminance; }
    textureStore(out_tex, q, vec4<f32>(radiance, visibility));
}
