use super::{ModelVertex, PbrVertex, SkinnedVertex};
use crate::gfx::vulkan::GpuContext;
use ash::vk;

/// Vertex buffers and attributes of the simple model path: static or skinned.
fn model_vertex_input(
    skinned: bool,
) -> (
    Vec<vk::VertexInputBindingDescription>,
    Vec<vk::VertexInputAttributeDescription>,
) {
    let bindings = if skinned {
        vec![
            vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(std::mem::size_of::<SkinnedVertex>() as u32)
                .input_rate(vk::VertexInputRate::VERTEX),
        ]
    } else {
        vec![
            vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(std::mem::size_of::<ModelVertex>() as u32)
                .input_rate(vk::VertexInputRate::VERTEX),
        ]
    };
    let mut attrs = vec![
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(24),
    ];
    if skinned {
        attrs.push(
            vk::VertexInputAttributeDescription::default()
                .location(3)
                .binding(0)
                .format(vk::Format::R16G16B16A16_UINT)
                .offset(32),
        );
        attrs.push(
            vk::VertexInputAttributeDescription::default()
                .location(4)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(40),
        );
    }
    (bindings, attrs)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn create_model_pipeline(
    ctx: &GpuContext,
    shader: vk::ShaderModule,
    layout: vk::PipelineLayout,
    color_formats: &[vk::Format],
    depth_format: vk::Format,
    entry: &std::ffi::CStr,
    skinned: bool,
    blended: bool,
    transparent: bool,
) -> vk::Pipeline {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(shader)
            .name(entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(shader)
            .name(c"fs_main"),
    ];
    let (bindings, attrs) = model_vertex_input(skinned);
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    // Blended (transparent) surfaces keep their surface data out of
    // attachment 2, and transparent draws write no motion vectors into
    // attachment 1: both are composited over the opaque data behind them.
    crate::gfx::create_scene_graphics_pipeline(
        ctx,
        &stages,
        &vertex_input,
        layout,
        color_formats,
        depth_format,
        vk::CullModeFlags::BACK,
        !blended,
        if blended {
            vk::CompareOp::LESS_OR_EQUAL
        } else {
            vk::CompareOp::LESS
        },
        blended,
        transparent,
        blended,
        "create model pipeline",
    )
}

/// Vertex layout of the PBR path (`PbrVertex`).
fn pbr_vertex_input() -> (
    [vk::VertexInputBindingDescription; 1],
    [vk::VertexInputAttributeDescription; 6],
) {
    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(std::mem::size_of::<PbrVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attrs = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(24),
        vk::VertexInputAttributeDescription::default()
            .location(3)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .location(4)
            .binding(0)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(40),
        vk::VertexInputAttributeDescription::default()
            .location(5)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(56),
    ];
    (bindings, attrs)
}

/// PBR pipeline: static meshes only, no culling (glTF `doubleSided`; the
/// shader flips the normal on back faces), same blend contract as
/// `create_model_pipeline`.
#[allow(clippy::too_many_arguments)]
pub(super) fn create_pbr_pipeline(
    ctx: &GpuContext,
    shader: vk::ShaderModule,
    layout: vk::PipelineLayout,
    color_formats: &[vk::Format],
    depth_format: vk::Format,
    blended: bool,
    vertex_entry: &std::ffi::CStr,
    transparent: bool,
    cull: vk::CullModeFlags,
) -> vk::Pipeline {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(shader)
            .name(vertex_entry),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(shader)
            .name(c"fs_main"),
    ];
    let (bindings, attrs) = pbr_vertex_input();
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    // Attachment 2 is the surface target: blended surfaces leave it
    // unwritten (see the matching comment in `create_model_pipeline`).
    crate::gfx::create_scene_graphics_pipeline(
        ctx,
        &stages,
        &vertex_input,
        layout,
        color_formats,
        depth_format,
        cull,
        !blended,
        if blended {
            vk::CompareOp::LESS_OR_EQUAL
        } else {
            vk::CompareOp::LESS
        },
        blended,
        transparent,
        blended,
        "create pbr pipeline",
    )
}

/// Depth-only twin of [`create_model_pipeline`] for sun shadow passes. Only
/// opaque casters use it; blended draws are skipped by the caller.
pub(super) fn create_model_shadow_pipeline(
    ctx: &GpuContext,
    shader: vk::ShaderModule,
    layout: vk::PipelineLayout,
    depth_format: vk::Format,
    entry: &std::ffi::CStr,
    skinned: bool,
) -> vk::Pipeline {
    let (bindings, attrs) = model_vertex_input(skinned);
    crate::gfx::create_shadow_pipeline(
        ctx,
        shader,
        entry,
        &bindings,
        &attrs,
        layout,
        depth_format,
        None,
    )
}

/// Shadow pass pipeline for PBR casters: vertex stage only for opaque
/// materials, plus `fs_shadow` (alpha-mask cut-outs) when `mask` is set.
pub(super) fn create_pbr_shadow_pipeline(
    ctx: &GpuContext,
    shader: vk::ShaderModule,
    layout: vk::PipelineLayout,
    depth_format: vk::Format,
    mask: bool,
    vertex_entry: &std::ffi::CStr,
    cull: vk::CullModeFlags,
) -> vk::Pipeline {
    let (bindings, attrs) = pbr_vertex_input();
    crate::gfx::create_shadow_pipeline_cull(
        ctx,
        shader,
        vertex_entry,
        &bindings,
        &attrs,
        layout,
        depth_format,
        mask.then_some(c"fs_shadow"),
        cull,
    )
}
