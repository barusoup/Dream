// God rays, screen-space mode, pass 2: radial blur toward the sun. Marches a
// fixed number of diminishing samples from the pixel to the sun's screen
// position, weighted by `decay`, with a depth test that stops light behind a
// near receiver from bleeding onto it. Output: rgb = in-scattered light, a = 1.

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
    set0: vec4<f32>,
    set1: vec4<f32>,
    set2: vec4<f32>,
};

@group(0) @binding(0) var<uniform> P: GodRayParams;
@group(0) @binding(1) var mask_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_depth: texture_2d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265359;
const SKY_LIMIT: f32 = 32000.0;

fn god_hg(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    let d = max(1.0 + g2 - 2.0 * g * c, 1e-4);
    return (1.0 - g2) / (4.0 * PI * d * sqrt(d));
}

@compute @workgroup_size(8, 8, 1)
fn blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    if f32(gid.x) >= P.size.x || f32(gid.y) >= P.size.y {
        return;
    }
    let q = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * P.size.zw;
    let sun_uv = P.sun_uv.xy;
    let on_screen = P.sun_uv.z;
    if on_screen <= 0.0 {
        textureStore(out_tex, q, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let depth_xy = P.depth.xy;
    let dmax = vec2<i32>(round(depth_xy)) - vec2<i32>(1);
    let dc = textureLoad(linear_depth, clamp(vec2<i32>(floor(uv * depth_xy)), vec2<i32>(0), dmax), 0).r;
    let steps = u32(P.set1.z + 0.5);
    let decay = P.set0.y;
    var sum = 0.0;
    var wsum = 0.0;
    var w = 1.0;
    let noise_p = vec2<f32>(gid.xy) + vec2<f32>(P.set2.z * 5.588238, P.set2.z * 3.14159);
    let jitter = fract(52.9829189 * fract(dot(noise_p, vec2<f32>(0.06711056, 0.00583715))));
    // Sky receivers need no depth test; branch once instead of per sample.
    if dc < SKY_LIMIT {
        let depth_limit = dc * 1.15 + 0.05;
        for (var i = 0u; i < steps; i++) {
            let f = (f32(i) + jitter) / f32(steps);
            let suv = uv + (sun_uv - uv) * f;
            var m = textureSampleLevel(mask_tex, lin, clamp(suv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
            let dq = clamp(vec2<i32>(floor(clamp(suv, vec2<f32>(0.0), vec2<f32>(1.0)) * depth_xy)),
                vec2<i32>(0), dmax);
            // Sources farther than the receiver sit behind it: they cannot add
            // light in front of the receiver's surface.
            if textureLoad(linear_depth, dq, 0).r > depth_limit {
                m = 0.0;
            }
            sum += m * w;
            wsum += w;
            w *= decay;
        }
    } else {
        for (var i = 0u; i < steps; i++) {
            let f = (f32(i) + jitter) / f32(steps);
            let suv = uv + (sun_uv - uv) * f;
            let m = textureSampleLevel(mask_tex, lin, clamp(suv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
            sum += m * w;
            wsum += w;
            w *= decay;
        }
    }
    let radial = sum / max(wsum, 1e-6);
    let ndc = uv * 2.0 - vec2<f32>(1.0);
    let view_dir = normalize(vec3<f32>(ndc.x * P.proj.z * P.proj.w, ndc.y * P.proj.z, -1.0));
    let phase = god_hg(dot(view_dir, P.sun_view.xyz), P.set0.z);
    let rgb = P.sun_color.rgb * (radial * phase * P.set0.x * on_screen);
    textureStore(out_tex, q, vec4<f32>(rgb, 1.0));
}
