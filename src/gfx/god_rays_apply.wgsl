// God rays, apply pass: a fullscreen draw adding the shafts to the scene colour
// with blend ONE / SRC_ALPHA (out.rgb = shafts, out.a = 1).

@group(0) @binding(0) var shafts: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;

struct ApplyVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> ApplyVsOut {
    var corners = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    let c = corners[i];
    var out: ApplyVsOut;
    out.pos = vec4<f32>(c, 0.0, 1.0);
    out.ndc = c;
    return out;
}

@fragment
fn fs_main(in: ApplyVsOut) -> @location(0) vec4<f32> {
    let uv = in.ndc * 0.5 + vec2<f32>(0.5);
    let light = textureSampleLevel(shafts, lin, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
    return vec4<f32>(light, 1.0);
}
