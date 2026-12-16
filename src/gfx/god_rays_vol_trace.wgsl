// God rays, volumetric mode, pass 1: ray march. Each view ray is marched from
// the camera to the scene surface (or `max_distance`) through the sun's shadow
// cascades and a height-falloff medium, accumulating in-scattered sunlight with
// self extinction. Output: rgb = in-scattered light, a = 1. The per-pixel start
// jitter is integrated by the temporal pass.

struct GodRayParams {
    size: vec4<f32>,
    full: vec4<f32>,
    depth: vec4<f32>,
    proj: vec4<f32>,
    world_from_view: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_view: vec4<f32>,
    sun_color: vec4<f32>,
    sun_uv: vec4<f32>,
    set0: vec4<f32>,         // density, decay, anisotropy, max distance
    set1: vec4<f32>,         // occlusion, sun size (rad), steps, history weight
    set2: vec4<f32>,         // height falloff, base height, frame, reset
};

struct LightingFrame {
    cascade_view_proj: array<mat4x4<f32>, 4>,
    cascade_params: array<vec4<f32>, 4>,
    shadow: vec4<f32>,
    shadow2: vec4<f32>,
    shadow_fade: vec4<f32>,
    screen: vec4<f32>,
    features: vec4<f32>,
    prev_view_proj: mat4x4<f32>,
    indirect: vec4<f32>,
    cloud_shadow: vec4<f32>,
    cloud_layer: vec4<f32>,
    clusters: vec4<f32>,
    cluster_grid: vec4<f32>,
    view_forward: vec4<f32>,
    rt_shadow: vec4<f32>,
    rt_sun: vec4<f32>,
    rt_bias: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: GodRayParams;
@group(0) @binding(1) var linear_depth: texture_2d<f32>;
@group(0) @binding(2) var shadow_map: texture_depth_2d_array;
@group(0) @binding(3) var shadow_cmp: sampler_comparison;
@group(0) @binding(4) var<uniform> lf: LightingFrame;
@group(0) @binding(5) var cloud_shadow_map: texture_2d<f32>;
@group(0) @binding(6) var lin: sampler;
@group(0) @binding(7) var out_tex: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265359;
const SKY_LIMIT: f32 = 32000.0;

fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn god_hg(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    let d = max(1.0 + g2 - 2.0 * g * c, 1e-4);
    return (1.0 - g2) / (4.0 * PI * d * sqrt(d));
}

fn gr_cloud_visibility(world: vec3<f32>) -> f32 {
    let s = lf.cloud_shadow;
    if s.w <= 0.0 {
        return 1.0;
    }
    let uv = (world.xz - s.xy) * s.z + vec2<f32>(0.5);
    if uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0 {
        return 1.0;
    }
    let cloud_t = textureSampleLevel(cloud_shadow_map, lin, uv, 0.0).r;
    let fade = 1.0 - smoothstep(lf.cloud_layer.x, lf.cloud_layer.x + 50.0, world.y);
    return mix(1.0, cloud_t, s.w * fade);
}

// Sun visibility at a world point: the first cascade containing it, one
// hardware-compared bilinear tap (four taps when the sun size asks for soft
// shafts). 1 when shadows are off or the point is outside every cascade.
fn gr_shadow(world: vec3<f32>, taps: u32, radius_texels: f32, phi: f32) -> f32 {
    let count = u32(lf.shadow.x + 0.5);
    for (var c = 0u; c < count; c++) {
        let clip = lf.cascade_view_proj[c] * vec4<f32>(world, 1.0);
        if clip.w <= 0.0 {
            continue;
        }
        let ndc = clip.xyz / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, ndc.y * 0.5 + 0.5);
        if uv.x > 0.0 && uv.x < 1.0 && uv.y > 0.0 && uv.y < 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0 {
            if taps <= 1u {
                return textureSampleCompareLevel(shadow_map, shadow_cmp, uv, i32(c), ndc.z - 0.0008);
            }
            let texel = lf.shadow.y;
            var sum = 0.0;
            for (var i = 0u; i < taps; i++) {
                let r = sqrt((f32(i) + 0.5) / f32(taps)) * radius_texels;
                let th = f32(i) * 2.39996323 + phi;
                let o = vec2<f32>(cos(th), sin(th)) * r * texel;
                let suv = clamp(uv + o, vec2<f32>(0.0), vec2<f32>(1.0));
                sum += textureSampleCompareLevel(shadow_map, shadow_cmp, suv, i32(c), ndc.z - 0.0008);
            }
            return sum / f32(taps);
        }
    }
    return 1.0;
}

@compute @workgroup_size(8, 8, 1)
fn trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let qf = vec2<f32>(gid.xy) + vec2<f32>(0.5);
    let uv = qf * P.size.zw;
    let ndc = uv * 2.0 - vec2<f32>(1.0);
    let tan_y = P.proj.z;
    let tan_x = tan_y * P.proj.w;
    let ray_v = vec3<f32>(ndc.x * tan_x, ndc.y * tan_y, -1.0);
    let ray_w = (P.world_from_view * vec4<f32>(ray_v, 0.0)).xyz;
    let dir = normalize(ray_w);
    let world_per_view = length(ray_v);

    let dmax = vec2<i32>(round(P.depth.xy)) - vec2<i32>(1);
    let dq = clamp(vec2<i32>(floor(uv * P.depth.xy)), vec2<i32>(0), dmax);
    let d = textureLoad(linear_depth, dq, 0).r;
    var t_end = P.set0.w;
    if d < SKY_LIMIT {
        t_end = min(t_end, d * world_per_view);
    }
    if t_end <= 1e-3 {
        textureStore(out_tex, q, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let steps = u32(P.set1.z + 0.5);
    let dt = t_end / f32(steps);
    let noise_p = qf + vec2<f32>(P.set2.z * 5.588238, P.set2.z * 3.14159);
    let jitter = ign(noise_p);
    let cam = P.cam_pos.xyz;
    let sun = P.sun_dir.xyz;
    let phase = god_hg(dot(dir, sun), P.set0.z);
    let density = P.set0.x;
    let occlusion = P.set1.x;
    let falloff = P.set2.x;
    let base = P.set2.y;
    let sun_deg = P.set1.y * 57.29578;
    let taps = select(1u, 4u, sun_deg > 2.0);
    let radius = clamp(1.0 + sun_deg * 0.8, 1.0, 8.0);
    let phi = ign(noise_p + vec2<f32>(7.0, 3.0)) * 6.2831853;
    let cloud_scale = lf.cloud_shadow.w;

    var acc = vec3<f32>(0.0);
    var trans = 1.0;
    for (var i = 0u; i < steps; i++) {
        let t = (f32(i) + jitter) * dt;
        let p = cam + dir * t;
        let od_h = exp(-falloff * max(p.y - base, 0.0));
        let sigma = density * od_h;
        if sigma <= 1e-5 {
            continue;
        }
        var vis = gr_shadow(p, taps, radius, phi);
        if cloud_scale > 0.0 {
            vis *= gr_cloud_visibility(p);
        }
        let occ = mix(1.0, vis, occlusion);
        acc += trans * P.sun_color.rgb * (sigma * phase * occ * dt);
        trans *= exp(-sigma * dt);
        if trans <= 0.003 {
            break;
        }
    }
    textureStore(out_tex, q, vec4<f32>(acc, 1.0));
}
