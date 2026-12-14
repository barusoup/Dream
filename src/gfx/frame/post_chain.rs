//! Post-scene work: Hi-Z and the shared linear depth, sky, clouds and
//! fog, the transparent pass, the scene thumbnail, and the screen-space
//! indirect and reflection chains, ending with FSR or TAA. It finishes by
//! producing the blit source on the record.

use super::super::indirect::{IndirectFrameSetup, IndirectInputs, IndirectParams};
use super::super::linear_depth::{DepthParams, DepthViews};
use super::super::pipeline::{attachment, general_barrier};
use super::super::reflection::{ReflectionFrameSetup, ReflectionInputs, ReflectionParams};
use super::super::taa::TaaInputs;
use super::super::vulkan;
use super::super::{DrawCtx, Renderer, ScenePass};
use super::{FrameRecord, SceneRequest};
use crate::camera::Camera;
use ash::vk;

impl Renderer {
    /// Everything between the scene pass and the blit: the scene barriers,
    /// Hi-Z, linear depth, sky and fog, the transparent pass, the thumbnail,
    /// the screen-space chains and the temporal upscale. Ends by producing
    /// the blit source on the record.
    pub(super) fn post_chain(
        &mut self,
        record: &mut FrameRecord,
        camera: &Camera,
        scene: Option<&SceneRequest<'_>>,
        draw: &mut dyn FnMut(&mut DrawCtx<'_>) -> usize,
    ) {
        let device = record.device.clone();
        let frame = record.frame;
        let cmd = record.cmd;
        let render_size = record.render_size;
        let jp = record.jp;
        let reset = record.reset;
        let scene_enabled = record.scene_enabled;
        let scene_pass_begun = record.scene_pass_begun;
        let scene_viewport = record.scene_viewport;
        let scene_scissor = record.scene_scissor;
        let scissor = record.scissor;
        let scene_pipeline = record.scene_pipeline;
        let scene_layout = record.scene_layout;
        let scene_set = record.scene_set;
        let pulling = record.pulling;
        let frame_id = record.frame_id;
        let cloud_shadow = record.cloud_shadow;
        if scene_pass_begun {
            // Scene colour, depth and motion vectors become readable.
            unsafe {
                let barriers = [
                    general_barrier(
                        self.targets.color.image,
                        vk::ImageAspectFlags::COLOR,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    general_barrier(
                        self.targets.depth.image,
                        vk::ImageAspectFlags::DEPTH,
                        vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    general_barrier(
                        self.targets.velocity.image,
                        vk::ImageAspectFlags::COLOR,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    general_barrier(
                        self.targets.surface.image,
                        vk::ImageAspectFlags::COLOR,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                ];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                );
            }

            // --- Hi-Z occlusion grid: the farthest depth per block of this frame's
            // scene, copied into this slot's readback. Recorded before the sky so
            // that sky (depth 1) and fog do not change what is read back. ---
            self.pass_timer.mark(&device, cmd, frame, "hi-z");
            if let Some(hiz) = self.occlusion.as_mut() {
                hiz.record(cmd, frame, self.targets.depth.view);
                let settings = *hiz.settings();
                record.occlusion_meta = Some((
                    self.occlusion_generation,
                    crate::cull::OcclusionMeta {
                        // The unjittered matrix: the grid is tested as "hidden
                        // from where the camera was", not from the jittered pixel.
                        view_projection: camera.view_projection(),
                        camera_position: camera.position,
                        frame_id: self.frame_id,
                        margin_texels: settings.margin_texels,
                        depth_bias: settings.depth_bias,
                    },
                ));
            }

            self.pass_timer.mark(&device, cmd, frame, "linear depth");

            // --- Shared linear depth. The view clouds read it before the sky pass,
            // and the screen-space chains below read it after the transparent pass.
            // Depth is not changed by either, so recording it first is exact. ---
            let (near, far) = camera.clip_planes();
            if let Some(depth) = self.linear_depth.as_mut() {
                let params = DepthParams::new(
                    depth.size(),
                    render_size,
                    near,
                    far,
                    camera.fov_y(),
                    camera.aspect(),
                );
                depth.record(cmd, frame, self.targets.depth.view, &params);
            }

            // --- Physically based sky, then the per-pixel view clouds, then volumetric
            // fog: over the scene's empty pixels and through its geometry, before the
            // chains below read it ---
            if let Some(request) = scene {
                self.record_sky_and_fog(
                    &device,
                    cmd,
                    frame,
                    camera,
                    jp,
                    (scene_viewport, scene_scissor),
                    scissor,
                    &request.source,
                    &request.env,
                    reset,
                    cloud_shadow.map(|shadow| shadow.view),
                );
            }

            self.pass_timer.mark(&device, cmd, frame, "transparent");

            // --- Transparent pass: alpha-blended draws composited over the sky and
            // fog. It loads colour, motion vectors and surface data, tests depth
            // without writing it, and writes colour only (the blended pipelines
            // mask the other two). Begun lazily, so a frame without transparent
            // draws records nothing. ---
            if scene.is_some() {
                let mut began = false;
                let mut starter = || {
                    if began {
                        return;
                    }
                    began = true;
                    let color = attachment(
                        self.targets.color.view,
                        vk::AttachmentLoadOp::LOAD,
                        [0.0; 4],
                    );
                    let keep = |view| {
                        attachment(view, vk::AttachmentLoadOp::LOAD, [0.0; 4])
                            .store_op(vk::AttachmentStoreOp::NONE)
                    };
                    let colours = [
                        color,
                        keep(self.targets.velocity.view),
                        keep(self.targets.surface.view),
                    ];
                    let depth = vk::RenderingAttachmentInfo::default()
                        .image_view(self.targets.depth.view)
                        .image_layout(vk::ImageLayout::GENERAL)
                        .load_op(vk::AttachmentLoadOp::LOAD)
                        .store_op(vk::AttachmentStoreOp::NONE);
                    let info = vk::RenderingInfo::default()
                        .render_area(scissor)
                        .layer_count(1)
                        .color_attachments(&colours)
                        .depth_attachment(&depth);
                    unsafe {
                        device.cmd_begin_rendering(cmd, &info);
                        device.cmd_set_viewport(cmd, 0, &[scene_viewport]);
                        device.cmd_set_scissor(cmd, 0, &[scene_scissor]);
                    }
                };
                let mut ctx = DrawCtx {
                    device: &device,
                    cmd,
                    scene_pipeline,
                    scene_layout,
                    scene_set,
                    pulling,
                    frame_slot: frame,
                    frame_id,
                    starter: std::cell::RefCell::new(Some(&mut starter)),
                    pass: ScenePass::Transparent,
                    view_proj: camera
                        .jittered_view_projection(jp, [render_size.0 as f32, render_size.1 as f32]),
                    occlusion: None,
                    has_transparent: true,
                };
                draw(&mut ctx);
                let _ = ctx.starter.borrow_mut().take();
                if began {
                    unsafe { device.cmd_end_rendering(cmd) };
                    super::super::sky_frame::barrier_all(&device, cmd);
                }
            }

            self.record_scene_thumbnail(cmd, frame);

            self.pass_timer.mark(&device, cmd, frame, "AO and GI");

            // --- Screen-space AO/GI and reflections (read by frame N+1) ---
            let depth_size = self.linear_depth.as_ref().map_or(render_size, |d| d.size());
            let depth_views = self.linear_depth.as_ref().and_then(|depth| {
                Some(DepthViews {
                    now: depth.now()?,
                    prev: depth.prev(),
                })
            });
            if let (Some(views), Some(chain)) = (depth_views, self.indirect.as_mut()) {
                let mut inputs = IndirectInputs {
                    colour: self.targets.color.view,
                    surface: self.targets.surface.view,
                    velocity: self.targets.velocity.view,
                    rt: None,
                };
                let quality = self.render_settings.indirect_quality;
                let setup = IndirectFrameSetup {
                    view: camera.view(),
                    near,
                    far,
                    fov_y: camera.fov_y(),
                    aspect: camera.aspect(),
                    full: render_size,
                    ao: self.render_settings.ao.as_ref(),
                    gi: self.render_settings.gi.as_ref(),
                    quality,
                    frame: self.frame_id as u32,
                    reset,
                    env: scene.map_or_else(crate::lighting::LightingEnv::default, |s| s.env),
                    env_valid: self.atmosphere.as_ref().is_some_and(|a| a.has_env_map()),
                };
                let mut params = IndirectParams::new(&setup, chain.working_size(), depth_size);
                let rt_binds = if self
                    .render_settings
                    .ray_tracing
                    .is_some_and(|rt| rt.ambient)
                {
                    let slots = self.ctx.max_frames_in_flight();
                    let env = self
                        .atmosphere
                        .as_ref()
                        .and_then(|atmosphere| atmosphere.env_map((frame + slots - 1) % slots));
                    self.rt_scene.as_ref().and_then(|rt| rt.binds(frame, env))
                } else {
                    None
                };
                if rt_binds.is_some()
                    && let Some(rt) = self.render_settings.ray_tracing
                {
                    let limit = if rt.ambient_distance.is_finite() {
                        rt.ambient_distance.clamp(0.5, 500.0)
                    } else {
                        30.0
                    };
                    params.ao[0] = params.ao[0].min(limit);
                    params.gi[0] = params.gi[0].min(limit);
                }
                inputs.rt = rt_binds;
                chain.record(cmd, frame, &inputs, views, &params, quality.denoise);
            }

            self.pass_timer.mark(&device, cmd, frame, "reflections");

            // --- Screen-space reflections (read by frame N+1) ---
            let refl_animated = self.taa_active() || self.temporal;
            if let (Some(views), Some(chain), Some(settings)) = (
                depth_views,
                self.reflection.as_mut(),
                self.render_settings.reflections,
            ) {
                let mut inputs = ReflectionInputs {
                    colour: self.targets.color.view,
                    surface: self.targets.surface.view,
                    velocity: self.targets.velocity.view,
                    rt: None,
                };
                let setup = ReflectionFrameSetup {
                    view: camera.view(),
                    near,
                    far,
                    fov_y: camera.fov_y(),
                    aspect: camera.aspect(),
                    full: render_size,
                    settings,
                    animated: refl_animated || settings.denoise,
                    frame: self.frame_id as u32,
                    reset,
                    env: scene.map_or_else(crate::lighting::LightingEnv::default, |s| s.env),
                    env_valid: self.atmosphere.as_ref().is_some_and(|a| a.has_env_map()),
                };
                let mut params = ReflectionParams::new(&setup, chain.working_size(), depth_size);
                let rt_binds = if self
                    .render_settings
                    .ray_tracing
                    .is_some_and(|rt| rt.reflections)
                {
                    let slots = self.ctx.max_frames_in_flight();
                    let env = self
                        .atmosphere
                        .as_ref()
                        .and_then(|atmosphere| atmosphere.env_map((frame + slots - 1) % slots));
                    self.rt_scene.as_ref().and_then(|rt| rt.binds(frame, env))
                } else {
                    None
                };
                if rt_binds.is_some()
                    && let Some(rt) = self.render_settings.ray_tracing
                {
                    params.trace[0] = if rt.reflection_distance.is_finite() {
                        rt.reflection_distance.clamp(1.0, 2000.0)
                    } else {
                        150.0
                    };
                }
                inputs.rt = rt_binds;
                chain.record(cmd, frame, &inputs, views, &params, settings.denoise);
            }

            self.pass_timer
                .mark(&device, cmd, frame, "temporal upscale");

            // --- FSR 3.1 temporal upscale ---
            if self.temporal
                && let Some(fsr) = self.fsr.as_mut()
            {
                fsr.record(cmd, !reset, frame);
            }

            self.pass_timer.mark(&device, cmd, frame, "TAA");

            // --- Native temporal anti-aliasing (resolve, then sharpen) ---
            if self.taa_active()
                && let Some(taa) = self.taa.as_mut()
            {
                let inputs = TaaInputs {
                    color: self.targets.color.view,
                    depth: self.targets.depth.view,
                    velocity: self.targets.velocity.view,
                };
                let settings = self.render_settings.taa.clone();
                taa.record(cmd, frame, &inputs, &settings, jp, reset);
            }
        }

        // Produce the blit source in one place, for the barrier below and
        // the blit pass: a later pass can be inserted between the
        // anti-aliasing above and the blit.
        if scene_enabled {
            record.blit_source = self.blit_source();
        }
        if scene_enabled && self.temporal {
            unsafe {
                vulkan::image_barrier(
                    &device,
                    cmd,
                    record.blit_source.0,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageAspectFlags::COLOR,
                );
            }
        }
    }
}
