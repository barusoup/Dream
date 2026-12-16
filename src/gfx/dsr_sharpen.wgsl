// Dream Super Resolution, pass 2: contrast-adaptive sharpening at display
// resolution. Runs on a 5-tap cross in the reversible tonemapped space
// c / (1 + max c), with the negative lobe limited by the local headroom so it
// cannot ring or clip.

struct DsrParams {
    size: vec4<f32>,    // display width, height, 1/w, 1/h
    render: vec4<f32>,  // render width, height, 1/w, 1/h
    jitter: vec4<f32>,  // xy: jitter; z: upscale ratio; w unused
    blend: vec4<f32>,   // x: history weight, y: variance gamma, z: sharpness, w: anti-flicker
    proj: vec4<f32>,    // x: near, y: far, zw unused
    flags: vec4<f32>,   // x: reset
};

@group(0) @binding(0) var<uniform> P: DsrParams;
@group(0) @binding(1) var history: texture_2d<f32>;
@group(0) @binding(2) var sharpened: texture_storage_2d<rgba16float, write>;

fn tone(c: vec3<f32>) -> vec3<f32> {
    let m = max(max(c.r, c.g), c.b);
    return c / (1.0 + max(m, 0.0));
}

fn untone(t: vec3<f32>) -> vec3<f32> {
    let m = clamp(max(max(t.r, t.g), t.b), 0.0, 0.999);
    return t / (1.0 - m);
}

@compute @workgroup_size(8, 8)
fn sharpen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = P.size.xy;
    if f32(gid.x) >= size.x || f32(gid.y) >= size.y {
        return;
    }
    let px = vec2<i32>(gid.xy);
    let max_px = vec2<i32>(size) - vec2<i32>(1);
    let centre = textureLoad(history, px, 0);
    let n = tone(textureLoad(history, clamp(px + vec2<i32>(0, -1), vec2<i32>(0), max_px), 0).rgb);
    let s = tone(textureLoad(history, clamp(px + vec2<i32>(0, 1), vec2<i32>(0), max_px), 0).rgb);
    let e = tone(textureLoad(history, clamp(px + vec2<i32>(1, 0), vec2<i32>(0), max_px), 0).rgb);
    let w = tone(textureLoad(history, clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), max_px), 0).rgb);
    let c = tone(centre.rgb);
    let lo = min(min(min(n, s), min(e, w)), c);
    let hi = max(max(max(n, s), max(e, w)), c);
    let amp = sqrt(clamp(min(lo, 1.0 - hi) / max(hi, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0)));
    // Scale the setting by half so the default sharpness (0.6) gives a
    // moderate contrast-adaptive sharpen, raised slightly at lower presets.
    let ratio = max(P.size.x / max(P.render.x, 1.0), 1.0);
    let strength = clamp(P.blend.z * 0.5 * mix(1.0, 1.60, clamp((ratio - 1.0) * 0.5, 0.0, 1.0)), 0.0, 1.0);
    let peak = -1.0 / mix(11.0, 6.0, strength);
    let lobe = amp * peak;
    let out_t = (c + lobe * (n + s + e + w)) / (1.0 + 4.0 * lobe);
    let out_rgb = untone(clamp(out_t, vec3<f32>(0.0), vec3<f32>(0.999)));
    textureStore(sharpened, px, vec4<f32>(out_rgb, centre.a));
}
