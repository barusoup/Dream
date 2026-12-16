// Detail volume, 32^3 rgba8unorm, built once (the paper's second 3D texture
// and its curl noise). R: the erosion fbm, Worley fbm at 2, 4 and 8 cells per
// tile combined with weights 0.625, 0.25 and 0.125, which erodes the base
// shape's edges. G, B: the x and z components of curl noise (the curl of a
// tiling Perlin vector potential, so the field is divergence-free), stored as
// 0.5 + 0.5 * curl / CURL_RANGE; it bends the erosion samples to fake the
// swirls of atmospheric turbulence. A: Worley fbm at 4 cells, a finer erosion
// band. Prepended with cloud_common.wgsl.

@group(0) @binding(0) var out_vol: texture_storage_3d<rgba8unorm, write>;

// Curl magnitude mapped to the full [0, 1] channel range.
const CURL_RANGE: f32 = 6.0;

// One component of the tiling vector potential (offset per component).
fn potential(p: vec3<f32>, k: i32) -> f32 {
    let offs = array<vec3<f32>, 3>(vec3<f32>(0.0), vec3<f32>(0.37, 0.11, 0.73),
        vec3<f32>(0.61, 0.83, 0.29));
    return cloud_perlin_fbm(fract(p + offs[k]), 3, 2);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(out_vol);
    if gid.x >= size.x || gid.y >= size.y || gid.z >= size.z {
        return;
    }
    let p = (vec3<f32>(gid) + 0.5) / vec3<f32>(size);
    let r = cloud_worley_fbm(p, 2) * 0.625 + cloud_worley_fbm(p, 4) * 0.25
        + cloud_worley_fbm(p, 8) * 0.125;
    // Central differences of the potential over one texel, in units of p.
    let e = 1.0 / f32(size.x);
    let dx = vec3<f32>(e, 0.0, 0.0);
    let dy = vec3<f32>(0.0, e, 0.0);
    let dz = vec3<f32>(0.0, 0.0, e);
    let inv = 1.0 / (2.0 * e);
    let d1dy = (potential(p + dy, 0) - potential(p - dy, 0)) * inv;
    let d1dz = (potential(p + dz, 0) - potential(p - dz, 0)) * inv;
    let d2dx = (potential(p + dx, 1) - potential(p - dx, 1)) * inv;
    let d2dz = (potential(p + dz, 1) - potential(p - dz, 1)) * inv;
    let d3dx = (potential(p + dx, 2) - potential(p - dx, 2)) * inv;
    let d3dy = (potential(p + dy, 2) - potential(p - dy, 2)) * inv;
    let curl = vec3<f32>(d3dy - d2dz, d1dz - d3dx, d2dx - d1dy);
    let c = clamp(curl / CURL_RANGE, vec3<f32>(-1.0), vec3<f32>(1.0)) * 0.5 + 0.5;
    let a = cloud_worley_fbm(p, 4);
    textureStore(out_vol, vec3<i32>(gid), vec4<f32>(r, c.x, c.z, a));
}
