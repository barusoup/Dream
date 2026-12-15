// Reference accumulation: add this frame's mean into the rgba32f running
// sum (ping-ponged between two images) and write the running mean to the
// display image the blit samples. Mirror of PtParams in pt_trace.wgsl
// (only the fields used here matter, but the block layout is shared).
// misc.x is the samples this frame added, misc.y the total after,
// denoise.y is the reset flag (the previous sum is then ignored).
struct PtParams {
    size: vec4<f32>, full: vec4<f32>, depth: vec4<f32>, proj: vec4<f32>,
    view_from_world: mat4x4<f32>, world_from_view: mat4x4<f32>,
    sun_direction: vec4<f32>, sun_color: vec4<f32>, sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>, sky_ground: vec4<f32>, env_valid: vec4<f32>,
    trace: vec4<f32>, opt: vec4<f32>, denoise: vec4<f32>, misc: vec4<f32>,
    cam_pos: vec4<f32>,
};
@group(0) @binding(0) var<uniform> P: PtParams;
@group(0) @binding(1) var frame_tex: texture_2d<f32>;
@group(0) @binding(2) var acc_in: texture_storage_2d<rgba32float, read>;
@group(0) @binding(3) var acc_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var display_out: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn accumulate_reference(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = vec2<i32>(gid.xy);
    if any(q >= vec2<i32>(P.size.xy)) {
        return;
    }
    let frame = textureLoad(frame_tex, q, 0).rgb;
    let added = max(P.misc.x, 1.0);
    var total = frame * added;
    if P.denoise.y < 0.5 { total += textureLoad(acc_in, q).rgb; }
    let done = max(P.misc.y, added);
    textureStore(acc_out, q, vec4<f32>(total, done));
    textureStore(display_out, q, vec4<f32>(total / done, 1.0));
}
