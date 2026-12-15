// Composite the frame-generation UI layer over a composed frame.
//
// The layer holds straight-alpha UI drawn over transparent black with
// the UI pipelines' SRC_ALPHA / ONE_MINUS_SRC_ALPHA blending, so its
// stored RGB is already premultiplied by its alpha. Compositing it with
// ONE / ONE_MINUS_SRC_ALPHA therefore matches drawing the UI directly
// over the frame (Porter-Duff over is associative in this form).

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct Push {
    scale: f32,
}

var<push_constant> push: Push;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var o: VsOut;
    o.pos = vec4<f32>(p[i], 0.0, 1.0);
    o.uv = vec2<f32>(p[i].x * 0.5 + 0.5, p[i].y * 0.5 + 0.5);
    return o;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let c = textureSample(src_tex, samp, in.uv);
    return vec4<f32>(c.rgb * push.scale, c.a * push.scale);
}
