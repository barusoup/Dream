// Base cloud shape volume, 128^3 rgba8unorm, built once (the paper's first 3D
// texture). G, B, A: Worley fbm at 4, 8 and 16 cells per tile. R: the base
// cloud shape, finished here rather than per march sample: Perlin-Worley (a
// 5-octave Perlin fbm dilated by the 4-cell Worley fbm, `remap(perlin, 0, 1,
// worley, 1)`, which keeps Perlin's connectedness but packs it with billows),
// dilated again by the low-frequency fbm of G, B and A (`remap(pw, fbm - 1, 1,
// 0, 1)`), then equalised through the normal CDF of its measured distribution
// so it is about uniform in [0, 1]: a coverage threshold of `1 - c` then keeps
// close to `c` of the volume. Every channel tiles seamlessly. Prepended with
// cloud_common.wgsl.

// Mean and standard deviation of the dilated base shape before equalising,
// measured over 4000 random points of this generator.
const BASE_MEAN: f32 = 0.8295;
const BASE_SD: f32 = 0.0626;

@group(0) @binding(0) var out_vol: texture_storage_3d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(out_vol);
    if gid.x >= size.x || gid.y >= size.y || gid.z >= size.z {
        return;
    }
    let p = (vec3<f32>(gid) + 0.5) / vec3<f32>(size);
    let perlin = cloud_perlin_fbm(p, 4, 5);
    let g = cloud_worley_fbm(p, 4);
    let b = cloud_worley_fbm(p, 8);
    let a = cloud_worley_fbm(p, 16);
    let pw = cloud_remap(perlin, 0.0, 1.0, g, 1.0);
    let low_fbm = g * 0.625 + b * 0.25 + a * 0.125;
    let x = (cloud_remap(pw, low_fbm - 1.0, 1.0, 0.0, 1.0) - BASE_MEAN) / BASE_SD;
    // Normal CDF (tanh approximation).
    let r = 0.5 * (1.0 + tanh(0.7978845 * (x + 0.044715 * x * x * x)));
    textureStore(out_vol, vec3<i32>(gid), vec4<f32>(r, g, b, a));
}
