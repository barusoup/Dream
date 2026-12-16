//! Post-scene work: Hi-Z and the shared linear depth, sky, clouds and
//! fog, the transparent pass, the scene thumbnail, and the screen-space
//! indirect and reflection chains, ending with FSR or TAA. It finishes by
//! producing the blit source on the record.

use super::super::drr::DrrInputs;
use super::super::dsr::DsrInputs;
use super::super::indirect::{IndirectFrameSetup, IndirectInputs, IndirectParams};
use super::super::linear_depth::{DepthParams, DepthViews};
use super::super::path_trace::{PtFrameSetup, PtInputs, PtParams, PtSkyBinds};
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
        // Current minus previous jitter: chain texels hold samples at
        // `q + 0.5 + jitter`, so a fixed world point moves by that delta.
        let jitter_delta = if reset {
            [0.0, 0.0]
        } else {
            [jp[0] - self.prev_jitter[0], jp[1] - self.prev_jitter[1]]
        };
        let rt_registration = self
            .render_settings
            .rt_registration_distance(&self.local_lights);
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

            // --- Shared linear depth views for the sky block, god rays, and the
            // screen-space chains below. ---
            let depth_size = self.linear_depth.as_ref().map_or(render_size, |d| d.size());
            let depth_views = self.linear_depth.as_ref().and_then(|depth| {
                Some(DepthViews {
                    now: depth.now()?,
                    prev: depth.prev(),
                })
            });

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

                // --- God rays, additive over sky, fog and opaque geometry,
                // before the transparent pass composites over them ---
                self.pass_timer.mark(&device, cmd, frame, "god rays");
                if let (Some(views), Some(god), Some(god_settings)) = (
                    depth_views,
                    self.god_rays.as_mut(),
                    self.render_settings.god_rays.as_ref(),
                ) {
                    let god_frame = super::super::god_rays::GodRayFrame {
                        settings: god_settings,
                        view: camera.view(),
                        view_projection: camera.view_projection(),
                        cam_pos: camera.position,
                        near,
                        far,
                        fov_y: camera.fov_y(),
                        aspect: camera.aspect(),
                        full: render_size,
                        depth: depth_size,
                        sun_dir: glam::Vec3::from_slice(&request.env.sun_direction[..3]),
                        sun_color: glam::Vec3::from_slice(&request.env.sun_color[..3]),
                        frame: self.frame_id,
                        reset,
                    };
                    let shadow_view = if self.render_settings.shadows.is_some() {
                        self.shadows.as_ref().map(|map| map.image.view)
                    } else {
                        None
                    };
                    let targets = super::super::god_rays::GodRayTargets {
                        colour: self.targets.color.view,
                        depth: views,
                        velocity: self.targets.velocity.view,
                        shadow: shadow_view,
                        cloud_shadow: cloud_shadow.map(|shadow| shadow.view),
                        region: (scene_viewport, scene_scissor),
                    };
                    god.record(&device, cmd, frame, &god_frame, &targets, &mut |label| {
                        self.pass_timer.mark(&device, cmd, frame, label);
                    });
                }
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
            if let (Some(views), Some(chain)) = (depth_views, self.indirect.as_mut()) {
                let lights_buf = if self.local_lights.is_empty() {
                    None
                } else {
                    self.local_light_gpu
                        .as_ref()
                        .map(|gpu| gpu.lights_buffer(frame))
                };
                let light_count = if lights_buf.is_some() {
                    self.local_lights.len() as f32
                } else {
                    0.0
                };
                let mut inputs = IndirectInputs {
                    colour: self.targets.color.view,
                    surface: self.targets.surface.view,
                    velocity: self.targets.velocity.view,
                    rt: None,
                    lights: lights_buf,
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
                    jitter_delta,
                    jitter: jp,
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
                params.env_valid[1] = light_count;
                params.env_valid[2] = (crate::render::SKY_ENV_MIPS - 1) as f32;
                params.env_valid[3] = rt_registration;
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
                let lights_buf = if self.local_lights.is_empty() {
                    None
                } else {
                    self.local_light_gpu
                        .as_ref()
                        .map(|gpu| gpu.lights_buffer(frame))
                };
                let light_count = if lights_buf.is_some() {
                    self.local_lights.len() as f32
                } else {
                    0.0
                };
                let mut inputs = ReflectionInputs {
                    colour: self.targets.color.view,
                    surface: self.targets.surface.view,
                    velocity: self.targets.velocity.view,
                    rt: None,
                    lights: lights_buf,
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
                    jitter_delta,
                    jitter: jp,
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
                params.env_valid[1] = light_count;
                params.env_valid[2] = (crate::render::SKY_ENV_MIPS - 1) as f32;
                params.env_valid[3] = rt_registration;
                inputs.rt = rt_binds;
                chain.record(cmd, frame, &inputs, views, &params, settings.denoise);
            }

            self.pass_timer.mark(&device, cmd, frame, "path tracing");

            // --- Path tracing (supersedes the AO/GI and reflection chains
            // above while on; they were not allocated or recorded). The
            // real-time mode publishes into the feedback bindings for the
            // next frame; the reference mode accumulates its own image,
            // which the blit samples instead (see `blit_source`). ---
            if let Some(pt_settings) = self.render_settings.path_tracing {
                // Computed before the mutable chain borrow below.
                let signature = pt_signature(
                    self,
                    camera,
                    &scene.map_or_else(crate::lighting::LightingEnv::default, |s| s.env),
                    pt_settings,
                );
                if let Some(chain) = self.path_trace.as_mut() {
                    let rt_binds = {
                        let slots = self.ctx.max_frames_in_flight();
                        let env = self
                            .atmosphere
                            .as_ref()
                            .and_then(|atmosphere| atmosphere.env_map((frame + slots - 1) % slots));
                        self.rt_scene.as_ref().and_then(|rt| rt.binds(frame, env))
                    };
                    if let Some(rt_binds) = rt_binds {
                        let working = chain.working_size();
                        let lights = if self.local_lights.is_empty() {
                            None
                        } else {
                            self.local_light_gpu
                                .as_ref()
                                .map(|gpu| gpu.lights_buffer(frame))
                        };
                        // This frame's sky LUTs (recorded by the sky pass
                        // above) for the reference primary sky.
                        let sky_lut = self.atmosphere.as_ref().map(|atmosphere| {
                            let march = atmosphere.march_inputs(frame);
                            PtSkyBinds {
                                params: march.params,
                                skyview: march.skyview,
                                transmittance: march.transmittance,
                                sampler: march.lut_sampler,
                            }
                        });
                        let inputs = PtInputs {
                            surface: self.targets.surface.view,
                            velocity: self.targets.velocity.view,
                            colour: self.targets.color.view,
                            depth: depth_views.map(|views| views.now),
                            rt: rt_binds,
                            lights,
                            sky_lut,
                        };
                        let mut setup = PtFrameSetup {
                            view: camera.view(),
                            near,
                            far,
                            fov_y: camera.fov_y(),
                            aspect: camera.aspect(),
                            full: render_size,
                            settings: pt_settings,
                            frame: self.frame_id as u32,
                            reset,
                            jitter_delta,
                            jitter: jp,
                            env: scene
                                .map_or_else(crate::lighting::LightingEnv::default, |s| s.env),
                            env_valid: self.atmosphere.as_ref().is_some_and(|a| a.has_env_map()),
                            cam_pos: camera.position,
                            primary_sky_lut: inputs.sky_lut.is_some(),
                            sun_disk_radius: self
                                .atmosphere
                                .as_ref()
                                .filter(|atmosphere| atmosphere.built_for().sun_disk)
                                .map_or(0.0, |atmosphere| {
                                    atmosphere.built_for().sun_angular_radius
                                }),
                            light_count: if lights.is_some() {
                                self.local_lights.len() as u32
                            } else {
                                0
                            },
                            rt_distance: rt_registration,
                        };
                        // DRR reconstructs from the traced estimates, so extra
                        // samples per pixel in the trace buy a big drop in
                        // residual noise for little cost at working resolution:
                        // two at Quality, three at the lower presets. Reference
                        // and plain real-time PT keep the configured count.
                        if self.aa_mode == crate::settings::AaMode::Drr
                            && !chain.is_reference()
                            && setup.settings.mode == crate::render::PathTracingMode::RealTime
                        {
                            let min_spp = if self.fsr_render_scale > 0.6 { 2 } else { 3 };
                            setup.settings.samples_per_pixel =
                                setup.settings.samples_per_pixel.max(min_spp);
                        }
                        let params = PtParams::new(&setup, working, depth_size);
                        if chain.is_reference() && inputs.depth.is_some() {
                            let (max_samples, spp) = match pt_settings.mode {
                                crate::render::PathTracingMode::Reference { max_samples } => {
                                    (max_samples, pt_settings.samples_per_pixel)
                                }
                                crate::render::PathTracingMode::RealTime => {
                                    (1, pt_settings.samples_per_pixel)
                                }
                            };
                            chain.record_reference(
                                cmd,
                                frame,
                                &inputs,
                                &params,
                                signature,
                                reset,
                                max_samples,
                                spp,
                            );
                        } else if let Some(views) = depth_views {
                            if self.aa_mode == crate::settings::AaMode::Drr && self.drr.is_some() {
                                // Dream Ray Reconstruction: trace only, then
                                // DRR temporal, filter and guided upsample.
                                let (raw_d, raw_s, _) =
                                    chain.record_trace(cmd, frame, &inputs, views, &params);
                                let dinputs = DrrInputs {
                                    raw_diffuse: raw_d,
                                    raw_specular: raw_s,
                                    depth: views,
                                    velocity: self.targets.velocity.view,
                                    surface: self.targets.surface.view,
                                };
                                if let Some(drr) = self.drr.as_mut() {
                                    drr.record(cmd, frame, &dinputs, &params, reset);
                                }
                            } else {
                                chain.record_realtime(
                                    cmd,
                                    frame,
                                    &inputs,
                                    views,
                                    &params,
                                    pt_settings.spatial_passes.min(5),
                                );
                            }
                        }
                    }
                }
            }

            self.pass_timer
                .mark(&device, cmd, frame, "temporal upscale");

            // --- FSR 3.1 temporal upscale ---
            if self.fsr_enabled
                && !self.pt_reference_active()
                && let Some(fsr) = self.fsr.as_mut()
            {
                fsr.record(cmd, !reset, frame);
            }

            // --- Dream Super Resolution (DSR mode and DRR's final output) ---
            if matches!(
                self.aa_mode,
                crate::settings::AaMode::Dsr | crate::settings::AaMode::Drr
            ) && !self.pt_reference_active()
                && let Some(dsr) = self.dsr.as_mut()
            {
                let inputs = DsrInputs {
                    color: self.targets.color.view,
                    depth: self.targets.depth.view,
                    velocity: self.targets.velocity.view,
                    surface: self.targets.surface.view,
                };
                dsr.record(
                    cmd,
                    frame,
                    &inputs,
                    jp,
                    near,
                    far,
                    self.sharpness,
                    reset,
                    self.aa_mode == crate::settings::AaMode::Drr,
                );
            }

            self.pass_timer.mark(&device, cmd, frame, "TAA");

            // --- Native temporal anti-aliasing (resolve, then sharpen) ---
            let clouds = self.render_settings.clouds.is_some();
            if self.taa_active()
                && !self.pt_reference_active()
                && let Some(taa) = self.taa.as_mut()
            {
                let inputs = TaaInputs {
                    color: self.targets.color.view,
                    depth: self.targets.depth.view,
                    velocity: self.targets.velocity.view,
                };
                let settings = self.render_settings.taa.clone();
                taa.record(cmd, frame, &inputs, &settings, jp, reset, clouds);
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

/// Scene signature for the reference accumulation: camera pose, sun and
/// sky, local lights, traced instance contents (mesh and transform of
/// every placed instance, so a moved object restarts accumulation) and
/// the estimator settings. A change restarts accumulation.
fn pt_signature(
    renderer: &Renderer,
    camera: &Camera,
    env: &crate::lighting::LightingEnv,
    settings: crate::render::PathTracingSettings,
) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |value: u64| {
        hash ^= value.wrapping_add(0x9e37_79b9_7f4a_7c15);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for value in camera.view().to_cols_array() {
        mix(f64::from(value).to_bits());
    }
    for value in camera.position.to_array() {
        mix(f64::from(value).to_bits());
    }
    for field in [
        &env.sun_direction,
        &env.sun_color,
        &env.sky_zenith,
        &env.sky_horizon,
        &env.sky_ground,
    ] {
        for value in field {
            mix(f64::from(*value).to_bits());
        }
    }
    let s = settings.sanitised();
    mix(u64::from(s.max_bounces) * 1_000_003 + u64::from(s.samples_per_pixel));
    mix(s.max_ray_distance.to_bits() as u64 * 31 + s.firefly_clamp.to_bits() as u64);
    mix(if s.next_event_estimation { 1 } else { 0 } * 131
        + u64::from(s.light_samples) * 17
        + if s.emissive_surfaces { 1 } else { 0 });
    mix(match s.mode {
        crate::render::PathTracingMode::Reference { max_samples } => u64::from(max_samples),
        crate::render::PathTracingMode::RealTime => 0,
    });
    mix(renderer.local_lights.len() as u64);
    for light in &renderer.local_lights {
        mix(light.position.x.to_bits() as u64);
        mix(light.position.y.to_bits() as u64);
        mix(light.position.z.to_bits() as u64);
        mix(light.intensity.to_bits() as u64);
        mix(light.range.to_bits() as u64);
        for channel in light.color {
            mix(channel.to_bits() as u64);
        }
    }
    if let Some(rt) = renderer.rt_scene.as_ref() {
        mix(rt.last_instances() as u64 * 1_000_003 + rt.instance_count() as u64);
        mix(rt.instances_content_hash());
    }
    // The reference primary sky reads the atmosphere build (its LUTs, sun
    // disk and horizon treatment), so a rebuild restarts accumulation.
    if let Some(atmosphere) = renderer.atmosphere.as_ref() {
        mix(atmosphere.generation());
        let built = atmosphere.built_for();
        mix(built.sun_angular_radius.to_bits() as u64 * 31 + built.sun_disk as u64);
        mix(built.show_ground as u64 * 131 + built.sky_intensity.to_bits() as u64);
    }
    hash
}
