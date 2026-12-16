use super::pipeline::{create_pbr_pipeline, create_pbr_shadow_pipeline};
use super::{MaterialFactors, PbrMaterialGpu, PbrState, scene_set_layout};
use crate::gfx::vulkan::GpuContext;
use crate::model::Material;
use crate::texture::{self, GpuTexture, PreparedTexture, TextureFormat, TextureOptions};
use ash::vk;
use std::sync::{Arc, Weak};

// ---------------------------------------------------------------- PBR path

/// Build the interleaved PBR vertex stream (uv1 + tangents; missing tangent
/// attribute emits a zero vector so the shader falls back to a derivative
/// frame).
pub(crate) fn pbr_vertex_buffer(
    ctx: &Arc<GpuContext>,
    mesh: &crate::model::Mesh,
) -> crate::gfx::GpuBuffer {
    // One interleaved buffer, cast once (no per-vertex Vec).
    let vertices = super::pbr_vertices(mesh);
    ctx.create_vertex_buffer(
        &format!("model pbr mesh {}", mesh.name),
        bytemuck::cast_slice(&vertices),
    )
}

/// Shared neutral 1x1 fallback textures reused across all PBR materials whose
/// slots omit a map (saves up to 5 images/samplers/one_shots per material).
pub(crate) struct PbrFallbacks {
    pub white_srgb: Arc<GpuTexture>,
    pub white_linear: Arc<GpuTexture>,
    pub flat_normal: Arc<GpuTexture>,
    pub black_srgb: Arc<GpuTexture>,
}

impl PbrFallbacks {
    pub(crate) fn new(ctx: &Arc<GpuContext>) -> Self {
        let one_by_one = |label: &str, rgba: [u8; 4], format: TextureFormat| {
            Arc::new(GpuTexture::from_rgba8(
                ctx,
                label,
                &rgba,
                1,
                1,
                TextureOptions {
                    format,
                    mip_levels: Some(1),
                    ..Default::default()
                },
            ))
        };
        Self {
            white_srgb: one_by_one("pbr fallback white srgb", [255; 4], TextureFormat::Srgb),
            white_linear: one_by_one("pbr fallback white linear", [255; 4], TextureFormat::Linear),
            flat_normal: one_by_one(
                "pbr fallback normal",
                [128, 128, 255, 255],
                TextureFormat::Linear,
            ),
            black_srgb: one_by_one("pbr fallback black", [0; 4], TextureFormat::Srgb),
        }
    }
}

/// Identity of an uploaded PBR map: prepared source, dimensions, format and
/// sampler. Models referencing the same prepared texture share one GPU image
/// and one upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PbrTextureKey {
    source: usize,
    width: u32,
    height: u32,
    format: TextureFormat,
    sampler: texture::SamplerDesc,
    mip_levels: Option<u32>,
}

/// Weak cache of prepared PBR textures owned by the renderer's materials.
/// Both the image and its source are weak: entries never keep a model alive,
/// stale entries are rejected by source identity, and dead entries are pruned
/// periodically and on lookup.
struct PbrCacheEntry {
    texture: Weak<GpuTexture>,
    source: Weak<PreparedTexture>,
}

#[derive(Default)]
pub(crate) struct PbrTextureCache {
    entries: std::collections::HashMap<PbrTextureKey, PbrCacheEntry>,
    prune_at: usize,
}

impl PbrTextureCache {
    fn get(
        &mut self,
        key: PbrTextureKey,
        source: &Arc<PreparedTexture>,
    ) -> Option<Arc<GpuTexture>> {
        let entry = self.entries.get(&key)?;
        let same_source = entry
            .source
            .upgrade()
            .is_some_and(|alive| Arc::as_ptr(&alive) == Arc::as_ptr(source));
        if !same_source {
            self.entries.remove(&key);
            return None;
        }
        match entry.texture.upgrade() {
            Some(texture) => Some(texture),
            None => {
                self.entries.remove(&key);
                None
            }
        }
    }

    fn put(
        &mut self,
        key: PbrTextureKey,
        source: &Arc<PreparedTexture>,
        texture: &Arc<GpuTexture>,
    ) {
        let prune_at = if self.prune_at == 0 {
            256
        } else {
            self.prune_at
        };
        if self.entries.len() >= prune_at {
            self.entries.retain(|_, entry| {
                entry.texture.strong_count() > 0 && entry.source.strong_count() > 0
            });
            self.prune_at = (self.entries.len() * 2).max(256);
        } else {
            self.prune_at = prune_at;
        }
        self.entries.insert(
            key,
            PbrCacheEntry {
                texture: Arc::downgrade(texture),
                source: Arc::downgrade(source),
            },
        );
    }
}

/// One material map: real pixels when present, else a neutral 1x1 that is
/// identity under the factor multiply (black for emissive, flat normal for
/// the normal map, white elsewhere).
#[allow(clippy::too_many_arguments)]
fn map_texture(
    ctx: &Arc<GpuContext>,
    label: &str,
    map: Option<&crate::model::TextureRef>,
    fallback: [u8; 4],
    format: TextureFormat,
    shared_fallback: Option<&Arc<GpuTexture>>,
    cache: &mut PbrTextureCache,
) -> Arc<GpuTexture> {
    map_texture_with_mips(
        ctx,
        label,
        map,
        fallback,
        format,
        shared_fallback,
        None,
        cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn map_texture_with_mips(
    ctx: &Arc<GpuContext>,
    label: &str,
    map: Option<&crate::model::TextureRef>,
    fallback: [u8; 4],
    format: TextureFormat,
    shared_fallback: Option<&Arc<GpuTexture>>,
    mip_levels: Option<u32>,
    cache: &mut PbrTextureCache,
) -> Arc<GpuTexture> {
    match map {
        Some(reference) => {
            // The file can ask per-axis wrap/filter; the sampler has one
            // shared address mode — take S (the overwhelmingly common case
            // is symmetric anyway).
            let sampler = texture::SamplerDesc {
                filter: match reference.mag_filter {
                    crate::model::TexelFilter::Nearest => texture::Filter::Nearest,
                    crate::model::TexelFilter::Linear => texture::Filter::Linear,
                },
                mip: texture::MipFilter::Linear,
                address: match reference.wrap_s {
                    crate::model::Wrap::Repeat => texture::AddressMode::Repeat,
                    crate::model::Wrap::ClampToEdge => texture::AddressMode::ClampToEdge,
                    crate::model::Wrap::MirroredRepeat => texture::AddressMode::MirrorRepeat,
                },
                anisotropy: true,
            };
            let options = TextureOptions {
                format,
                sampler,
                mip_levels,
            };
            let Some(prepared) = &reference.texture.prepared else {
                return Arc::new(GpuTexture::from_rgba8(
                    ctx,
                    label,
                    &reference.texture.pixels,
                    reference.texture.width,
                    reference.texture.height,
                    options,
                ));
            };
            let key = PbrTextureKey {
                source: Arc::as_ptr(prepared) as usize,
                width: reference.texture.width,
                height: reference.texture.height,
                format,
                sampler,
                mip_levels,
            };
            if let Some(texture) = cache.get(key, prepared) {
                return texture;
            }
            let texture = Arc::new(GpuTexture::from_prepared(ctx, label, prepared, options));
            cache.put(key, prepared, &texture);
            texture
        }
        None => {
            if let Some(shared) = shared_fallback {
                return Arc::clone(shared);
            }
            Arc::new(GpuTexture::from_rgba8(
                ctx,
                label,
                &fallback,
                1,
                1,
                TextureOptions {
                    format,
                    mip_levels: Some(1),
                    ..Default::default()
                },
            ))
        }
    }
}

/// Pack a map's uv transform: `(scale.xy, offset.xy)` and `(cos, sin, set, _)`.
pub(crate) fn pack_transform(map: Option<&crate::model::TextureRef>) -> ([f32; 4], [f32; 4]) {
    let Some(map) = map else {
        return ([1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]);
    };
    let (offset, rotation, scale) = map
        .transform
        .map(|t| (t.offset, t.rotation, t.scale))
        .unwrap_or(([0.0, 0.0], 0.0, [1.0, 1.0]));
    (
        [scale[0], scale[1], offset[0], offset[1]],
        [rotation.cos(), rotation.sin(), map.uv_set() as f32, 0.0],
    )
}

impl PbrMaterialGpu {
    pub(crate) fn new(
        ctx: &Arc<GpuContext>,
        layout: vk::DescriptorSetLayout,
        material: &Material,
        fallbacks: Option<&PbrFallbacks>,
        cache: &mut PbrTextureCache,
    ) -> Self {
        let name = material.name.as_str();
        let textures: Vec<Arc<GpuTexture>> = vec![
            map_texture(
                ctx,
                &format!("{name} base"),
                material.base_color_map.as_ref(),
                [255; 4],
                TextureFormat::Srgb,
                fallbacks.map(|f| &f.white_srgb),
                cache,
            ),
            map_texture(
                ctx,
                &format!("{name} mr"),
                material.metallic_roughness_texture.as_ref(),
                [255; 4],
                TextureFormat::Linear,
                fallbacks.map(|f| &f.white_linear),
                cache,
            ),
            map_texture(
                ctx,
                &format!("{name} normal"),
                material.normal_texture.as_ref(),
                [128, 128, 255, 255],
                TextureFormat::Linear,
                fallbacks.map(|f| &f.flat_normal),
                cache,
            ),
            map_texture(
                ctx,
                &format!("{name} ao"),
                material.occlusion_texture.as_ref(),
                [255; 4],
                TextureFormat::Linear,
                fallbacks.map(|f| &f.white_linear),
                cache,
            ),
            map_texture(
                ctx,
                &format!("{name} emissive"),
                material.emissive_texture.as_ref(),
                [0; 4],
                TextureFormat::Srgb,
                fallbacks.map(|f| &f.black_srgb),
                cache,
            ),
            map_texture_with_mips(
                ctx,
                &format!("{name} lightmap"),
                material.lightmap.as_ref(),
                [0, 0, 0, 255],
                TextureFormat::Srgb,
                fallbacks.map(|f| &f.black_srgb),
                Some(1),
                cache,
            ),
        ];

        let maps: [Option<&crate::model::TextureRef>; 5] = [
            material.base_color_map.as_ref(),
            material.metallic_roughness_texture.as_ref(),
            material.normal_texture.as_ref(),
            material.occlusion_texture.as_ref(),
            material.emissive_texture.as_ref(),
        ];
        let map_flags = u32::from(material.normal_texture.is_some())
            | (u32::from(material.occlusion_texture.is_some()) << 1)
            | (u32::from(material.metallic_roughness_texture.is_some()) << 2)
            | (u32::from(material.emissive_texture.is_some()) << 3)
            | (u32::from(material.base_color_map.is_some()) << 4)
            | (u32::from(material.lightmap.is_some()) << 5);
        let mut factors = MaterialFactors {
            params: [
                material.metallic_factor,
                material.roughness_factor,
                material.alpha_cutoff,
                match material.alpha_mode {
                    crate::model::AlphaMode::Opaque => 0.0,
                    crate::model::AlphaMode::Mask => 1.0,
                    crate::model::AlphaMode::Blend => 2.0,
                },
            ],
            params2: [
                material.occlusion_strength,
                material.normal_scale,
                map_flags as f32,
                material.base_color[3], // materialAlphaFactor
            ],
            emissive: [
                material.emissive_factor[0],
                material.emissive_factor[1],
                material.emissive_factor[2],
                material.emissive_strength,
            ],
            lightmap: [
                material.lightmap_strength,
                material.lightmap_scale,
                0.0,
                0.0,
            ],
            ..Default::default()
        };
        for (index, map) in maps.iter().enumerate() {
            let (uv, tf) = pack_transform(*map);
            factors.uv[index] = uv;
            factors.tf[index] = tf;
        }
        let mut factor_buffer = ctx.create_host_buffer(
            &format!("{name} factors"),
            std::mem::size_of::<MaterialFactors>() as u64,
        );
        factor_buffer.write(0, bytemuck::bytes_of(&factors));
        {
            let pool_size = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(6),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLER)
                    .descriptor_count(6),
            ];
            let pool = unsafe {
                ctx.device().create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_size),
                    None,
                )
            }
            .expect("material descriptor pool");
            let set = unsafe {
                ctx.device().allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(std::slice::from_ref(&layout)),
                )
            }
            .expect("material descriptor set")[0];
            let buffer_info = vk::DescriptorBufferInfo::default()
                .buffer(factor_buffer.buffer)
                .offset(0)
                .range(std::mem::size_of::<MaterialFactors>() as u64);
            let mut writes = vec![
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(std::slice::from_ref(&buffer_info)),
            ];
            // Keep the image infos alive until update_descriptor_sets runs.
            let image_infos: Vec<_> = textures
                .iter()
                .flat_map(|texture| {
                    [
                        vk::DescriptorImageInfo::default()
                            .image_view(texture.view())
                            .image_layout(vk::ImageLayout::GENERAL),
                        vk::DescriptorImageInfo::default().sampler(texture.sampler()),
                    ]
                })
                .collect();
            for (index, info) in image_infos.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1 + index as u32)
                        .descriptor_type(if index % 2 == 0 {
                            vk::DescriptorType::SAMPLED_IMAGE
                        } else {
                            vk::DescriptorType::SAMPLER
                        })
                        .image_info(std::slice::from_ref(info)),
                );
            }
            unsafe { ctx.device().update_descriptor_sets(&writes, &[]) };
            Self {
                ctx: Arc::clone(ctx),
                _textures: textures,
                _factors: factor_buffer,
                pool,
                set,
            }
        }
    }
}

impl PbrState {
    pub(super) fn new(
        ctx: &Arc<GpuContext>,
        color_formats: &[vk::Format],
        depth_format: vk::Format,
        dsl_joints: vk::DescriptorSetLayout,
        lighting: &crate::lighting::Lighting,
    ) -> Self {
        // set 2 = material: factors uniform + six image/sampler pairs
        let mut bindings = vec![
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        for index in 0..6 {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1 + index * 2)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            );
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2 + index * 2)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            );
        }
        let dsl_material = unsafe {
            ctx.device().create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .expect("pbr material set layout");
        // set 1 reuses the renderer's joint/draw layout: the PBR shader reads
        // the same DrawData block (base colour carries opacity).
        let push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(144);
        let camera_layout = scene_set_layout(ctx);
        let layout = {
            let set_layouts = [
                camera_layout,
                dsl_joints,
                dsl_material,
                lighting.set_layout(),
            ];
            unsafe {
                ctx.device().create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&set_layouts)
                        .push_constant_ranges(std::slice::from_ref(&push)),
                    None,
                )
            }
            .expect("pbr pipeline layout")
        };
        // Consumed by the pipeline layout above and not kept: destroy it so it
        // does not leak past vkDestroyDevice (VUID-vkDestroyDevice-device-05137).
        unsafe {
            ctx.device()
                .destroy_descriptor_set_layout(camera_layout, None)
        };
        let shader = ctx.compile_shader(
            &format!(
                "{}{}",
                crate::lighting::shader_variant(ctx),
                include_str!("../model_pbr.wgsl")
            ),
            "model_pbr",
        );
        let shadow_format = ctx.shadow_depth_format();
        let pipeline = create_pbr_pipeline(
            ctx,
            shader,
            layout,
            color_formats,
            depth_format,
            false,
            c"vs_main",
            false,
            vk::CullModeFlags::NONE,
        );
        let pipeline_cull = create_pbr_pipeline(
            ctx,
            shader,
            layout,
            color_formats,
            depth_format,
            false,
            c"vs_main",
            false,
            vk::CullModeFlags::BACK,
        );
        let pipeline_blended = create_pbr_pipeline(
            ctx,
            shader,
            layout,
            color_formats,
            depth_format,
            true,
            c"vs_main",
            false,
            vk::CullModeFlags::NONE,
        );
        let pipeline_transparent = create_pbr_pipeline(
            ctx,
            shader,
            layout,
            color_formats,
            depth_format,
            true,
            c"vs_main",
            true,
            vk::CullModeFlags::NONE,
        );
        let shadow_opaque = create_pbr_shadow_pipeline(
            ctx,
            shader,
            layout,
            shadow_format,
            false,
            c"vs_main",
            vk::CullModeFlags::NONE,
        );
        let shadow_opaque_cull = create_pbr_shadow_pipeline(
            ctx,
            shader,
            layout,
            shadow_format,
            false,
            c"vs_main",
            vk::CullModeFlags::BACK,
        );
        let shadow_mask = create_pbr_shadow_pipeline(
            ctx,
            shader,
            layout,
            shadow_format,
            true,
            c"vs_main",
            vk::CullModeFlags::NONE,
        );
        // Instanced twins: same shader, `vs_instanced` placed by the draw block.
        let pipeline_instanced = create_pbr_pipeline(
            ctx,
            shader,
            layout,
            color_formats,
            depth_format,
            false,
            c"vs_instanced",
            false,
            vk::CullModeFlags::NONE,
        );
        let pipeline_instanced_cull = create_pbr_pipeline(
            ctx,
            shader,
            layout,
            color_formats,
            depth_format,
            false,
            c"vs_instanced",
            false,
            vk::CullModeFlags::BACK,
        );
        let shadow_instanced_opaque = create_pbr_shadow_pipeline(
            ctx,
            shader,
            layout,
            shadow_format,
            false,
            c"vs_instanced",
            vk::CullModeFlags::NONE,
        );
        let shadow_instanced_opaque_cull = create_pbr_shadow_pipeline(
            ctx,
            shader,
            layout,
            shadow_format,
            false,
            c"vs_instanced",
            vk::CullModeFlags::BACK,
        );
        let shadow_instanced_mask = create_pbr_shadow_pipeline(
            ctx,
            shader,
            layout,
            shadow_format,
            true,
            c"vs_instanced",
            vk::CullModeFlags::NONE,
        );
        unsafe { ctx.device().destroy_shader_module(shader, None) };
        let fallbacks = PbrFallbacks::new(ctx);
        Self {
            pipeline,
            pipeline_cull,
            pipeline_blended,
            pipeline_transparent,
            shadow_opaque,
            shadow_opaque_cull,
            shadow_mask,
            pipeline_instanced,
            pipeline_instanced_cull,
            shadow_instanced_opaque,
            shadow_instanced_opaque_cull,
            shadow_instanced_mask,
            layout,
            dsl_material,
            fallbacks,
            textures: PbrTextureCache::default(),
        }
    }
}
