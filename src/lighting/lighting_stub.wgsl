// Non-ray-traced visibility stub, concatenated after lighting.wgsl for
// `crate::lighting::SHADER` (the public, self-contained variant) and for
// every pipeline built on a device without ray queries. The RT variant
// (`lighting_rt.wgsl`) defines the same function with a ray query instead.
fn lighting_trace_visibility(origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> f32 {
    _ = origin;
    _ = dir;
    _ = t_max;
    return 1.0;
}
