// Ray-traced visibility, concatenated after lighting.wgsl for the pipelines
// built on a device with ray queries (see `crate::lighting::SHADER_RT`).
// Binding 13 is the scene TLAS, bound per frame slot by `Lighting`; when no
// scene is registered it points at a tiny dummy TLAS far below the scene, so
// the set is always complete and every ray misses. Geometry is traced
// opaque (alpha masks cast as solid triangles), matching the other RT
// traces. The ray is terminate-on-first-hit: shadow visibility only needs
// whether anything blocks the segment.
@group(3) @binding(13) var lighting_tlas: acceleration_structure<vertex_return>;

fn lighting_trace_visibility(origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> f32 {
    if t_max <= 0.0 {
        return 1.0;
    }
    var q: ray_query<vertex_return>;
    rayQueryInitialize(&q, lighting_tlas,
        RayDesc(RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xffu, 0.001, t_max, origin, dir));
    while (rayQueryProceed(&q)) {}
    return select(1.0, 0.0, rayQueryGetCommittedIntersection(&q).kind != RAY_QUERY_INTERSECTION_NONE);
}
