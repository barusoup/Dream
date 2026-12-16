// God rays, screen-space mode, pass 1: sun-visibility mask. Every working
// texel gets 1 on the sky and the shadowed sun visibility on surfaces (dimmed,
// since only sunlit gaps and shadow edges should emit shafts). See
// `god_rays.rs` for `GodRayParams` and the `LightingFrame` mirror.

struct GodRayParams {
    size: vec4<f32>,         // working width, height, 1/width, 1/height
    full: vec4<f32>,         // render width, height, 1/width, 1/height
    depth: vec4<f32>,        // linear depth width, height, 1/width, 1/height
    proj: vec4<f32>,         // near, far, tan(fov_y / 2), aspect
    world_from_view: mat4x4<f32>,
    cam_pos: vec4<f32>,      // xyz camera position, w unused
    sun_dir: vec4<f32>,      // xyz direction TO the sun (world, unit)
    sun_view: vec4<f32>,     // xyz direction TO the sun (view, unit)
    sun_color: vec4<f32>,    // rgb sun colour * intensity * tint
    sun_uv: vec4<f32>,       // xy sun screen uv (bottom-up), z on-screen fade, w unused
    set0: vec4<f32>,         // density, decay, anisotropy, max distance
    set1: vec4<f32>,         // occlusion, sun size (rad), steps, history weight
    set2: vec4<f32>,         // height falloff, base height, frame, history reset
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
// Cloud shadow map of this frame slot (R32F), sampled with `lin`.
@group(0) @binding(5) var cloud_shadow_map: texture_2d<f32>;
@group(0) @binding(6) var lin: sampler;
@group(0) @binding(7) var out_tex: texture_storage_2d<rgba16float, write>;

const SKY_LIMIT: f32 = 32000.0;
// Surfaces emit far less than open sky so the shafts are shaped by gaps.
const SURFACE_MASK: f32 = 0.15;

fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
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

// Sun visibility at a world point: the first cascade that contains it, with a
// small Vogel disk (4 taps) whose radius grows with the shafts' sun size.
fn gr_shadow(world: vec3<f32>, radius_texels: f32, phi: f32) -> f32 {
    let count = u32(lf.shadow.x + 0.5);
    for (var c = 0u; c < count; c++) {
        let clip = lf.cascade_view_proj[c] * vec4<f32>(world, 1.0);
        if clip.w <= 0.0 {
            continue;
        }
        let ndc = clip.xyz / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, ndc.y * 0.5 + 0.5);
        if uv.x > 0.0 && uv.x < 1.0 && uv.y > 0.0 && uv.y < 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0 {
            let texel = lf.shadow.y;
            var sum = 0.0;
            for (var i = 0u; i < 4u; i++) {
                let r = sqrt((f32(i) + 0.5) / 4.0) * radius_texels;
                let th = f32(i) * 2.39996323 + phi;
                let o = vec2<f32>(cos(th), sin(th)) * r * texel;
                let suv = clamp(uv + o, vec2<f32>(0.0), vec2<f32>(1.0));
                sum += textureSampleCompareLevel(shadow_map, shadow_cmp, suv, i32(c), ndc.z - 0.0008);
            }
            return sum * 0.25;
        }
    }
    return 1.0;
}

@compute @workgroup_size(8, 8, 1)
fn mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * P.size.zw;
    let dmax = vec2<i32>(round(P.depth.xy)) - vec2<i32>(1);
    let dq = clamp(vec2<i32>(floor(uv * P.depth.xy)), vec2<i32>(0), dmax);
    let d = textureLoad(linear_depth, dq, 0).r;
    var value = 1.0;
    if d < SKY_LIMIT {
        let ndc = uv * 2.0 - vec2<f32>(1.0);
        let tan_y = P.proj.z;
        let view_p = vec3<f32>(ndc.x * tan_y * P.proj.w * d, ndc.y * tan_y * d, -d);
        let world = (P.world_from_view * vec4<f32>(view_p, 1.0)).xyz;
        let sun_deg = P.set1.y * 57.29578;
        let radius = clamp(1.0 + sun_deg * 0.8, 1.0, 8.0);
        let phi = ign(vec2<f32>(gid.xy) + vec2<f32>(P.set2.z * 5.588238)) * 6.2831853;
        let vis = gr_shadow(world, radius, phi) * gr_cloud_visibility(world);
        value = SURFACE_MASK * mix(1.0, vis, P.set1.x);
    }
    textureStore(out_tex, q, vec4<f32>(value, value, value, 1.0));
}
