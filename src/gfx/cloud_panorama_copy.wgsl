// Panorama copy (gfx/clouds.rs): copies the previous panorama into the image
// the march writes this frame, so the march dispatch itself only covers the
// refreshed texels. Prepended with atmo_common.wgsl and cloud_common.wgsl by
// build.rs (unused there).

@group(0) @binding(0) var prev_panorama: texture_2d<f32>;
@group(0) @binding(1) var out_panorama: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = vec2<u32>(textureDimensions(prev_panorama));
    if gid.x >= size.x || gid.y >= size.y {
        return;
    }
    let v = textureLoad(prev_panorama, vec2<i32>(gid.xy), 0);
    textureStore(out_panorama, vec2<i32>(gid.xy), v);
}
