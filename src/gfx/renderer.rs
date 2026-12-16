#[cfg(doc)]
use super::PulledMesh;
use super::create_shadow_pipeline;
use super::pipeline::{
    allocate_sets, binding, build_display, build_targets, composes_direct, create_descriptor_pool,
    create_dsl, create_graphics_pipeline, create_graphics_pipeline_fs, create_pipeline_layout,
    display_format, image_write, new_fence, new_semaphore, present_fragment_entry, sampled,
    sampler_info, sampler_write, scaled_size, uniform_write, write_sets,
};
use super::vulkan;
use super::{
    ColorVertex, DEPTH_FORMAT, FramePhases, GpuContext, GpuPreference, Renderer,
    SCENE_COLOR_FORMATS, ViewUniform,
};
use crate::camera::Camera;
use crate::fsr3::{Fsr3, JitterSequence};
use crate::render::RenderSettings;
use crate::settings::{AaMode, Settings};
use crate::ui::render::UiBlend;
use ash::vk;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::{dpi::PhysicalSize, window::Window};

/// The swapchain options a renderer with these settings creates. Gamma
/// blending prefers a UNORM surface so its encoded values reach the screen
/// without a decode/encode round trip, which keeps it on the direct path.
/// One binary render-finished semaphore per swapchain image. Presentation keeps
/// a semaphore referenced until its image is re-acquired, so the semaphore
/// must be keyed by image, not by frame slot (VUID-vkQueueSubmit-pSignalSemaphores-00067).
fn new_render_finished(ctx: &GpuContext, image_count: usize) -> Vec<vk::Semaphore> {
    (0..image_count).map(|_| new_semaphore(ctx)).collect()
}

fn swapchain_options(
    present_mode: vulkan::PresentMode,
    blend: UiBlend,
    min_image_count: u32,
) -> vulkan::SwapchainOptions {
    vulkan::SwapchainOptions {
        present_mode,
        prefer_unorm: blend == UiBlend::Gamma,
        min_image_count,
    }
}

impl Renderer {
    /// Return the optional hardware ray-tracing scene, creating it on first
    /// access when the device supports ray queries. Returns `None` on devices
    /// without the complete Vulkan ray-tracing feature set. No resources are
    /// allocated until this method is called.
    pub fn ray_tracing_scene_mut(&mut self) -> Option<&mut super::RayTracingScene> {
        if !self.ctx.ray_tracing_supported() {
            return None;
        }
        Some(
            self.rt_scene
                .get_or_insert_with(|| super::rt::RayTracingScene::new(&self.ctx)),
        )
    }

    /// Release cached ray-tracing geometry and per-frame acceleration structures.
    /// Call when discarding a world or level to reclaim its registrations. This
    /// waits for GPU use to finish and invalidates temporal history. `World`
    /// registers its needed meshes again on its next RT frame; manually held
    /// mesh handles become invalid and must be registered again.
    pub fn clear_ray_tracing_scene(&mut self) {
        if self.rt_scene.take().is_some() {
            self.reset_history();
        }
    }

    /// Build a renderer whose UI blends in [`UiBlend::default()`]
    /// ([`UiBlend::Gamma`], browser-matching).
    pub fn new(window: Arc<Window>, shader_src: &str, settings: Settings) -> Self {
        Self::new_inner(
            window,
            shader_src,
            None,
            settings,
            UiBlend::default(),
            GpuPreference::default(),
        )
    }

    /// Like [`Self::new`], with the UI pass blending in `blend`'s colour
    /// space. [`UiBlend::Gamma`] (the default) composites like a web browser:
    /// the display image becomes UNORM holding sRGB-encoded values, and scene
    /// output is encoded into it by the blit, so 3D content still shows
    /// correctly. [`UiBlend::Linear`] blends in physically linear light.
    pub fn new_with_ui_blend(
        window: Arc<Window>,
        shader_src: &str,
        settings: Settings,
        blend: UiBlend,
    ) -> Self {
        Self::new_inner(
            window,
            shader_src,
            None,
            settings,
            blend,
            GpuPreference::default(),
        )
    }

    /// Like [`Self::new_with_ui_blend`], with an explicit [`GpuPreference`]
    /// for multi-GPU systems (e.g. [`GpuPreference::LowPower`] for UI-only
    /// desktop apps on laptops).
    pub fn new_with_options(
        window: Arc<Window>,
        shader_src: &str,
        settings: Settings,
        blend: UiBlend,
        preference: GpuPreference,
    ) -> Self {
        Self::new_inner(window, shader_src, None, settings, blend, preference)
    }

    /// Like [`Self::new`], but additionally compiles `pulling_shader_src` as
    /// a zero-vertex-input pipeline that fetches packed quads from a set-1
    /// storage buffer and takes a 16-byte vertex-stage origin push constant.
    /// `DrawCtx::draw_pulled*` then draws [`PulledMesh`]es through it. The UI
    /// blends in [`UiBlend::default()`], as with [`Self::new`].
    pub fn new_with_pulling(
        window: Arc<Window>,
        shader_src: &str,
        pulling_shader_src: &str,
        settings: Settings,
    ) -> Self {
        Self::new_inner(
            window,
            shader_src,
            Some(pulling_shader_src),
            settings,
            UiBlend::default(),
            GpuPreference::default(),
        )
    }

    fn new_inner(
        window: Arc<Window>,
        shader_src: &str,
        pulling_shader_src: Option<&str>,
        settings: Settings,
        ui_blend: UiBlend,
        preference: GpuPreference,
    ) -> Self {
        let size = window.inner_size();
        let display_size = (size.width.max(1), size.height.max(1)); // requested
        // The context keeps the window alive until its own teardown destroys
        // the surface: the caller's Arc may drop as soon as `new` returns.
        let ctx = GpuContext::new_owned_with_preference(window.clone(), preference);

        let temporal = matches!(settings.aa, AaMode::Fsr | AaMode::Dsr | AaMode::Drr);
        // TAA always renders at native resolution; FSR keeps its preset scale,
        // remembered so `set_aa_mode` can return to it.
        let fsr_render_scale = settings.render_scale().clamp(0.1, 1.0);
        let render_scale = Self::render_scale_for(settings.aa, fsr_render_scale);
        let present_mode = vulkan::PresentMode::default();
        // `vkCreateSwapchainKHR` spends most of its time waiting inside
        // the driver, so run it on a side thread while this thread builds
        // everything that needs only the planned format and extent: the
        // layouts, pools, display image and the UI renderer below. The
        // plan's format and extent are exactly what the created swapchain
        // carries, so nothing downstream can tell the difference.
        let plan = vulkan::Swapchain::plan(
            &ctx,
            display_size.0,
            display_size.1,
            swapchain_options(present_mode, ui_blend, 0),
        );
        let planned_extent = plan.extent;
        let planned_format = plan.format.format;
        let swapchain_thread = {
            let thread_ctx = Arc::clone(&ctx);
            std::thread::spawn(move || {
                vulkan::Swapchain::create(&thread_ctx, plan, vk::SwapchainKHR::null())
            })
        };
        // The surface may clamp the requested extent — derive display
        // size from the planned (== created) swapchain extent.
        let display_size = (planned_extent.width.max(1), planned_extent.height.max(1));
        let render_size = scaled_size(display_size, render_scale);
        let display_fmt = display_format(planned_format, ui_blend);
        let gamma = ui_blend == UiBlend::Gamma;
        let sampler = ctx.create_sampler("scene sampler");
        let max_frames_init = ctx.max_frames_in_flight();
        let scene_uniforms: Vec<_> = (0..max_frames_init)
            .map(|_| {
                ctx.create_host_buffer("camera uniform", std::mem::size_of::<ViewUniform>() as u64)
            })
            .collect();

        let scene_dsl = create_dsl(
            &ctx,
            "scene layout",
            // Camera uniform: VERTEX|FRAGMENT — vertex shaders transform, and
            // the impostor fragment shader needs the matrices for frag_depth
            // and motion vectors (the ray itself comes from the lighting env).
            &[binding(
                0,
                vk::DescriptorType::UNIFORM_BUFFER,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            )],
        );
        let blit_dsl = create_dsl(
            &ctx,
            "blit layout",
            &[
                binding(
                    0,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
                binding(
                    1,
                    vk::DescriptorType::SAMPLER,
                    vk::ShaderStageFlags::FRAGMENT,
                ),
            ],
        );

        let scene_layout = create_pipeline_layout(&ctx, "scene layout", &[scene_dsl], &[]);
        // Fragment push constants for the blit's tone curve and dither (`BlitPush`).
        let blit_push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(std::mem::size_of::<super::frame::BlitPush>() as u32);
        let blit_layout = create_pipeline_layout(&ctx, "blit layout", &[blit_dsl], &[blit_push]);
        let scene_pipeline = None;
        let blit_pipeline = None;

        let pulling = pulling_shader_src.map(|source| {
            // Set 1 binds one packed-quad storage buffer per mesh; the
            // 16-byte origin rides along as a vertex-stage push constant.
            let pulled_dsl = create_dsl(
                &ctx,
                "pulled quads",
                &[binding(
                    0,
                    vk::DescriptorType::STORAGE_BUFFER,
                    vk::ShaderStageFlags::VERTEX,
                )],
            );
            let push = vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX)
                .offset(0)
                .size(16);
            let layout =
                create_pipeline_layout(&ctx, "pulling layout", &[scene_dsl, pulled_dsl], &[push]);
            let shader = ctx.compile_shader(source, "pulling shader");
            let pipeline = create_graphics_pipeline(
                &ctx,
                shader,
                &[],
                &[],
                layout,
                &SCENE_COLOR_FORMATS,
                Some(DEPTH_FORMAT),
            );
            let shadow = create_shadow_pipeline(
                &ctx,
                shader,
                c"vs_main",
                &[],
                &[],
                layout,
                ctx.shadow_depth_format(),
                None,
            );
            unsafe { ctx.device().destroy_shader_module(shader, None) };
            (pipeline, layout, pulled_dsl, shadow)
        });
        let (pulling, shadow_pulling) = match pulling {
            Some((pipeline, layout, dsl, shadow)) => (Some((pipeline, layout, dsl)), Some(shadow)),
            None => (None, None),
        };

        let descriptor_pool = create_descriptor_pool(&ctx, ctx.max_frames_in_flight());
        let (scene_sets, blit_sets, present_set) =
            allocate_sets(&ctx, descriptor_pool, &scene_dsl, &blit_dsl);

        let max_frames = ctx.max_frames_in_flight();
        let frame_pool = unsafe {
            ctx.device().create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.queue_family())
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .expect("create frame command pool");
        // Three primary buffers per slot: the scene half, the late half
        // recorded before the latch, and the frame-generation snapshot
        // copy submission.
        let all_cmd = unsafe {
            ctx.device().allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(frame_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(3 * max_frames as u32),
            )
        }
        .expect("allocate frame command buffers");
        let (cmd, rest) = all_cmd.split_at(max_frames);
        let (cmd_late, cmd_copy) = rest.split_at(max_frames);
        let (cmd, cmd_late, cmd_copy) = (cmd.to_vec(), cmd_late.to_vec(), cmd_copy.to_vec());
        let scene_done = (0..max_frames).map(|_| new_fence(&ctx)).collect();
        let image_available = (0..max_frames).map(|_| new_semaphore(&ctx)).collect();
        // `render_finished` is created after the swapchain thread joins:
        // it is sized by the created swapchain's image count.
        let in_flight = (0..max_frames).map(|_| new_fence(&ctx)).collect();

        // Allocate a 1x1 placeholder until a frame actually records 3D scene
        // draws (or requests a scene readback/thumbnail): UI-only apps never
        // pay for full-resolution HDR color/velocity/surface/depth or FSR 3.1 targets.
        let targets = build_targets(&ctx, (1, 1));
        let thumb = None;
        let fsr = None;

        // Composed display image + present pass + UI overlay. The blit writes
        // the display image, UI draws over it, the present pass copies it to
        // the swapchain.
        // A fresh renderer has no crosshair and no capture, so the full-size
        // image is needed only when the colour spaces differ (gamma blend on
        // an sRGB surface that offers no UNORM format).
        let display_live = !composes_direct(false, false, planned_format, ui_blend);
        let display = build_display(
            &ctx,
            if display_live { display_size } else { (1, 1) },
            display_fmt,
        );
        let present_push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(12);
        let present_layout =
            create_pipeline_layout(&ctx, "present layout", &[blit_dsl], &[present_push]);
        let present_pipeline = None;
        let _ = gamma;
        let ui = crate::ui::render::UiRenderer::new_with_blend(
            &ctx,
            display_fmt,
            crate::ui::atlas::AtlasConfig::default().page_size,
            ui_blend,
        );
        crate::startup_trace::mark("ui renderer");

        // Everything that does not need the swapchain object exists now;
        // collect it and finish the pieces sized by its image count.
        let swapchain = swapchain_thread.join().expect("swapchain creation thread");
        crate::startup_trace::mark("swapchain");
        let render_finished = new_render_finished(&ctx, swapchain.images.len());

        let pass_timer = super::pass_timer::PassTimer::new(&ctx, max_frames);
        let gpu_pool = unsafe {
            ctx.device()
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(6 * max_frames as u32),
                    None,
                )
                .expect("renderer timestamp pool")
        };
        let renderer = Self {
            ctx,
            swapchain,
            scene_pipeline,
            scene_shader_src: shader_src.to_string(),
            scene_layout,
            scene_dsl,
            pulling,
            blit_pipeline,
            blit_layout,
            blit_dsl,
            display_fmt,
            descriptor_pool,
            scene_sets,
            blit_sets,
            sampler,
            scene_uniforms,
            frame_pool,
            cmd,
            cmd_late,
            cmd_copy,
            frame_images: vec![None; max_frames],
            scene_done,
            frame_warp_settings: None,
            frame_warp: None,
            view_latch_shared: Arc::new(std::sync::Mutex::new(None)),
            frame_gen_settings: None,
            frame_gen: None,
            fg_pending_ui: None,
            fg_images: 0,
            fg_real_dt: 1.0 / 60.0,
            image_available,
            render_finished,
            in_flight,
            frame_serials: vec![0; max_frames],
            frame: 0,
            frame_id: 0,
            gpu_pool,
            pass_timer,
            scene_ms: vec![0.0; max_frames],
            post_ms: vec![0.0; max_frames],
            shadow_ms: vec![0.0; max_frames],
            scene_sample: None,
            scene_recorded: vec![false; max_frames],
            occlusion: None,
            occlusion_data: None,
            occlusion_pending: vec![None; max_frames],
            occlusion_generation: 0,
            targets,
            targets_ready: false,
            thumb,
            fsr,
            fsr_enabled: temporal && settings.aa == AaMode::Fsr,
            aa_mode: settings.aa,
            dsr: None,
            drr: None,
            taa: None,
            linear_depth: None,
            indirect: None,
            reflection: None,
            path_trace: None,
            atmosphere: None,
            fog: None,
            god_rays: None,
            clouds: None,
            rt_scene: None,
            sky_cpu: Default::default(),
            scene_time: 0.0,
            scene_time_scale: 1.0,
            prev_sky_view_proj: glam::Mat4::IDENTITY,
            screen_generation: 0,
            fsr_render_scale,
            parked_token: None,
            display,
            display_live,
            display_written: false,
            frame_capture: false,
            present_mode,
            capture_notice: false,
            present_pipeline,
            present_layout,
            present_set,
            ui,
            ui_blend,
            display_size,
            render_size,
            jitter: JitterSequence::default(),
            jitter_override: None,
            prev_view_projection: glam::Mat4::IDENTITY,
            prev_jittered_view_projection: glam::Mat4::IDENTITY,
            prev_jitter: [0.0, 0.0],
            history_valid: false,
            temporal,
            show_crosshair: false,
            sharpness: settings.sharpness,
            render_scale,
            last_frame: Instant::now(),
            phases: FramePhases::default(),
            acquire: super::acquire::AcquireWorker::new(),
            frame_wait_budget: None,
            render_settings: RenderSettings::default(),
            shadows: None,
            shadow_generation: 0,
            shadow_all_dirty: true,
            shadow_scene: None,
            shadow_scene_pipeline: None,
            shadow_pulling_pipeline: shadow_pulling,
            local_lights: Vec::new(),
            local_light_gpu: None,
            fog_volumes: Vec::new(),
        };
        renderer.write_sets();
        crate::startup_trace::mark("renderer new");
        renderer
    }

    pub(super) fn ensure_scene_pipeline(&mut self) -> vk::Pipeline {
        if let Some(p) = self.scene_pipeline {
            return p;
        }
        let scene_shader = self
            .ctx
            .compile_shader(&self.scene_shader_src, "game shader");
        let vertex_binding = vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<ColorVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX);
        let vertex_attrs = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R8G8B8A8_UNORM)
                .offset(12),
        ];
        let pipeline = create_graphics_pipeline(
            &self.ctx,
            scene_shader,
            &[vertex_binding],
            &vertex_attrs,
            self.scene_layout,
            &SCENE_COLOR_FORMATS,
            Some(DEPTH_FORMAT),
        );
        unsafe { self.ctx.device().destroy_shader_module(scene_shader, None) };
        self.scene_pipeline = Some(pipeline);
        pipeline
    }

    /// Depth-only twin of the scene pipeline for the sun shadow cascades.
    pub(super) fn ensure_shadow_pipeline(&mut self) -> vk::Pipeline {
        if let Some(p) = self.shadow_scene_pipeline {
            return p;
        }
        let scene_shader = self
            .ctx
            .compile_shader(&self.scene_shader_src, "game shader");
        let vertex_binding = vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(std::mem::size_of::<ColorVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX);
        let vertex_attrs = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R8G8B8A8_UNORM)
                .offset(12),
        ];
        let pipeline = create_shadow_pipeline(
            &self.ctx,
            scene_shader,
            c"vs_main",
            &[vertex_binding],
            &vertex_attrs,
            self.scene_layout,
            self.ctx.shadow_depth_format(),
            None,
        );
        unsafe { self.ctx.device().destroy_shader_module(scene_shader, None) };
        self.shadow_scene_pipeline = Some(pipeline);
        pipeline
    }

    pub(super) fn ensure_blit_pipeline(&mut self) -> vk::Pipeline {
        if let Some(p) = self.blit_pipeline {
            return p;
        }
        let gamma = self.ui_blend == UiBlend::Gamma;
        let blit_shader = self
            .ctx
            .compile_shader(include_str!("../blit.wgsl"), "blit");
        let pipeline = create_graphics_pipeline_fs(
            &self.ctx,
            blit_shader,
            &[],
            &[],
            self.blit_layout,
            &[self.display_fmt],
            None,
            if gamma { c"fs_gamma" } else { c"fs_main" },
        );
        unsafe { self.ctx.device().destroy_shader_module(blit_shader, None) };
        self.blit_pipeline = Some(pipeline);
        crate::startup_trace::mark("blit pipeline");
        pipeline
    }

    pub(super) fn ensure_present_pipeline(&mut self) -> vk::Pipeline {
        if let Some(p) = self.present_pipeline {
            return p;
        }
        let present_shader = self
            .ctx
            .compile_shader(include_str!("../present.wgsl"), "present");
        let pipeline = create_graphics_pipeline_fs(
            &self.ctx,
            present_shader,
            &[],
            &[],
            self.present_layout,
            &[self.swapchain.format],
            None,
            present_fragment_entry(self.ui_blend, self.swapchain.format),
        );
        unsafe {
            self.ctx
                .device()
                .destroy_shader_module(present_shader, None)
        };
        self.present_pipeline = Some(pipeline);
        crate::startup_trace::mark("present pipeline");
        pipeline
    }

    /// Present a parked acquire token's image (transition only, no
    /// draw) so the presentation engine can retire it before the old
    /// swapchain goes away. Best effort: called from [`Self::resize`]
    /// with the device idle and the presenter stopped. Waits the
    /// slot's acquire semaphore (balanced with the worker's acquire)
    /// and signals the image's render-finished for the present.
    fn present_parked_image(&self, token: &super::acquire::Token) {
        let device = self.ctx.device();
        let image = self.swapchain.images[token.image_index as usize];
        let cmd = self.cmd[token.slot];
        unsafe {
            if device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .is_err()
                || device
                    .begin_command_buffer(
                        cmd,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .is_err()
            {
                return;
            }
            vulkan::image_barrier(
                device,
                cmd,
                image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::AccessFlags::empty(),
                vk::AccessFlags::empty(),
                vk::ImageAspectFlags::COLOR,
            );
            if device.end_command_buffer(cmd).is_err() {
                return;
            }
            let waits = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.image_available[token.slot])
                .value(0)
                .stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .device_index(0)];
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.render_finished[token.image_index as usize])
                .value(0)
                .stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .device_index(0)];
            let infos = [vk::CommandBufferSubmitInfo::default()
                .command_buffer(cmd)
                .device_mask(0)];
            let submit = vk::SubmitInfo2::default()
                .command_buffer_infos(&infos)
                .wait_semaphore_infos(&waits)
                .signal_semaphore_infos(&signals);
            let _lock = self.ctx.queue_lock.lock().unwrap();
            if device
                .queue_submit2(self.ctx.queue(), &[submit], vk::Fence::null())
                .is_err()
            {
                return;
            }
            let wait_sems = [self.render_finished[token.image_index as usize]];
            let swapchains = [self.swapchain.swapchain];
            let indices = [token.image_index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&wait_sems)
                .swapchains(&swapchains)
                .image_indices(&indices);
            let _ = self
                .ctx
                .swapchain_loader
                .queue_present(self.ctx.queue(), &present);
        }
    }

    pub fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        // The presenter holds swapchain handles; join it before they go.
        self.stop_frame_gen_presenter();
        // Quiesce the acquire-ahead worker before the swapchain goes away: a
        // request in flight would otherwise touch a destroyed swapchain, and
        // a token it already delivered carries a dead image index (see
        // `quiesce_gpu`).
        self.quiesce_gpu();
        // Its image belongs to the swapchain being replaced: present it
        // (transition only) so the presentation engine can retire it,
        // then release the slot and let the next frame acquire afresh.
        // Destroying the old swapchain with this image still acquired
        // can block vkCreateSwapchainKHR(oldSwapchain) indefinitely:
        // the driver waits for an image it will never retire on its own
        // (the frame-generation toggle hang).
        if let Some(token) = self.parked_token.take() {
            self.present_parked_image(&token);
            self.reclaim_slot(token.slot, true);
            // The transition submit uses a swapchain image: it must finish
            // before the swapchain is destroyed below.
            unsafe { self.ctx.device().device_wait_idle() }.expect("wait idle on display change");
        }

        // Destroy the old swapchain BEFORE creating its replacement
        // (null oldSwapchain): creating with the old handle can block
        // indefinitely in the driver while the old chain's presents
        // retire — measured as the frame-generation toggle hang, even
        // with every acquired image presented and the device idle.
        // The device is idle here and any presents still queued on the
        // old chain are dropped by the driver on destroy.
        let retired_swapchain =
            std::mem::replace(&mut self.swapchain, vulkan::Swapchain::empty(&self.ctx));
        drop(retired_swapchain);
        self.swapchain = vulkan::Swapchain::new_with(
            &self.ctx,
            size.width,
            size.height,
            vk::SwapchainKHR::null(),
            swapchain_options(self.present_mode, self.ui_blend, self.fg_images),
        );
        // The render-finished semaphores track the swapchain's images, so they
        // follow it. `quiesce_gpu` above has already waited the device idle,
        // so nothing still waits on the retired set.
        let retired = std::mem::replace(
            &mut self.render_finished,
            new_render_finished(&self.ctx, self.swapchain.images.len()),
        );
        for semaphore in retired {
            unsafe { self.ctx.device().destroy_semaphore(semaphore, None) };
        }
        // The surface may clamp or refuse the requested extent — every
        // downstream size derives from the extent actually chosen.
        let actual = self.swapchain.extent;
        self.display_size = (actual.width, actual.height);
        self.render_size = scaled_size(self.display_size, self.render_scale);
        if self.targets_ready {
            self.targets = build_targets(&self.ctx, self.render_size);
        }
        self.rebuild_display(self.needs_display());
        if let Some(fsr) = self.fsr.as_mut() {
            fsr.resize(self.render_size, self.display_size);
            fsr.set_inputs([
                self.targets.color.view,
                self.targets.velocity.view,
                self.targets.depth.view,
            ]);
        }
        // TAA and the internal upscalers are sized to the render target, so
        // they are rebuilt; their history is invalid after a resize anyway.
        self.taa = None;
        self.dsr = None;
        self.drr = None;
        self.sync_taa();
        self.sync_upscalers();
        self.drop_screen_space();
        self.sync_screen_space();
        self.history_valid = false;
        self.jitter.reset();
        self.shadow_all_dirty = true;
        if let Some(warp) = self.frame_warp.as_mut() {
            warp.reset();
        }
        self.write_sets();
        self.acquire.respawn();
    }

    /// Rebuild the swapchain and every size-dependent target for the surface's current extent. Call after `render*` returned [`super::SurfaceError::Outdated`]; the surface reports its real extent, so the size passed through is only a fallback.
    pub fn recreate_swapchain(&mut self) {
        self.resize(PhysicalSize::new(self.display_size.0, self.display_size.1));
    }

    /// Wall-clock bound on the frame-start wait for the frame's swapchain
    /// image (slot fence + acquire, resolved on the acquire-ahead worker).
    /// `None` -- the default -- waits as long as the presentation engine
    /// needs, up to the engine's liveness cap (`acquire::UNBUDGETED_WAIT_CAP`,
    /// 250 ms): scripted capture runs render every requested frame without
    /// ever freezing behind a dead presentation engine. Interactive apps pass
    /// a frame-scale budget so a stall skips the frame
    /// (`SurfaceError::Timeout`) instead of freezing the app loop while the
    /// simulation falls behind.
    pub fn set_frame_wait_budget(&mut self, budget: Option<Duration>) {
        self.frame_wait_budget = budget;
    }

    /// The current [`Self::set_frame_wait_budget`] value.
    pub fn frame_wait_budget(&self) -> Option<Duration> {
        self.frame_wait_budget
    }

    /// Enable or disable frame warp (late-latched re-projection; see
    /// [`crate::render::FrameWarpSettings`]). `None` (the default) keeps
    /// the ordinary single-submission frame byte-for-byte.
    ///
    /// Warp only runs on frames with a scene while a view latch is set
    /// (see [`Self::set_view_latch`]); without a latch every frame takes
    /// the ordinary path. Changing the setting resets the warp history;
    /// turning warp off frees its resources (after the GPU goes idle).
    /// Resources are built lazily at the blit-source size on the first
    /// warped frame and rebuilt when that size changes.
    pub fn set_frame_warp(&mut self, settings: Option<crate::render::FrameWarpSettings>) {
        let settings = settings.map(|s| s.sanitised());
        if settings == self.frame_warp_settings {
            return;
        }
        self.frame_warp_settings = settings;
        if settings.is_none() {
            self.frame_warp = None;
        } else if let Some(warp) = self.frame_warp.as_mut() {
            warp.reset();
        }
    }

    /// The frame-warp settings in effect; see [`Self::set_frame_warp`].
    pub fn frame_warp(&self) -> Option<crate::render::FrameWarpSettings> {
        self.frame_warp_settings
    }

    /// Set the newest-camera source sampled at the frame-warp latch point
    /// (see [`crate::latency::ViewLatch`]), or `None` for no latch: with no
    /// latch set, frame warp never runs. Setting a latch resets the warp
    /// history.
    pub fn set_view_latch(&mut self, latch: Option<Box<dyn crate::latency::ViewLatch>>) {
        *self.view_latch_shared.lock().unwrap() = latch;
        if let Some(warp) = self.frame_warp.as_mut() {
            warp.reset();
        }
    }

    /// Enable or disable extrapolation frame generation (see
    /// [`crate::render::FrameGenSettings`]). `None` (the default) keeps
    /// the ordinary frame byte-for-byte.
    ///
    /// Generation needs a view latch (see [`Self::set_view_latch`]) and
    /// timeline semaphores; without either it stays inactive and frames
    /// present exactly as without it. Enabling rebuilds the swapchain
    /// with extra images for the presenter (and disabling gives them
    /// back); the presenter thread and its snapshot ring start lazily
    /// on the first generated frame.
    pub fn set_frame_generation(&mut self, settings: Option<crate::render::FrameGenSettings>) {
        let settings = settings.map(|s| s.sanitised());
        if settings == self.frame_gen_settings {
            return;
        }
        self.frame_gen_settings = settings;
        let desired = settings.map(|s| (4 + 2 * s.multiplier).min(8)).unwrap_or(0);
        if desired != self.fg_images {
            self.fg_images = desired;
            let (width, height) = self.display_size;
            // Recreates the swapchain at the new image count and stops
            // the presenter; it restarts on the next generated frame.
            self.resize(PhysicalSize::new(width, height));
            return;
        }
        match settings {
            None => self.stop_frame_gen_presenter(),
            Some(settings) => {
                if let Some(handle) = &self.frame_gen {
                    handle.shared.lock_settings(settings);
                }
            }
        }
    }

    /// The frame-generation settings in effect; see
    /// [`Self::set_frame_generation`].
    pub fn frame_generation(&self) -> Option<crate::render::FrameGenSettings> {
        self.frame_gen_settings
    }

    /// Presenter counters and timings since frame generation was first
    /// enabled on this renderer (zero when it never ran). See
    /// [`crate::render::FrameGenStats`].
    pub fn frame_generation_stats(&self) -> crate::render::FrameGenStats {
        match &self.frame_gen {
            Some(handle) => handle.shared.stats_snapshot(),
            None => crate::render::FrameGenStats::default(),
        }
    }

    pub fn context(&self) -> &Arc<GpuContext> {
        &self.ctx
    }

    /// Show or hide the centred crosshair drawn by the present pass. Off by
    /// default; apps that want it (a game's aim reticle) turn it on. The
    /// crosshair is drawn from the composed display image, so turning it on
    /// switches frames off the direct path until it is turned off again.
    pub fn set_show_crosshair(&mut self, show: bool) {
        if self.show_crosshair == show {
            return;
        }
        self.show_crosshair = show;
        self.ensure_display();
    }

    /// Keep the composed frame so [`Self::capture_rgba8`], [`Self::save_png`],
    /// [`Self::frame_metrics`] and [`Self::readback_stats`] can read it back.
    ///
    /// Off by default: frames are then composed straight into the swapchain
    /// image, and those readbacks have nothing retained. Call this with `true`
    /// before rendering the frames you want to read; the next frame is then
    /// composed into the display image. Turning it off frees that image again
    /// (after the GPU goes idle).
    pub fn set_frame_capture(&mut self, enabled: bool) {
        if self.frame_capture == enabled {
            return;
        }
        self.frame_capture = enabled;
        self.ensure_display();
    }

    /// Whether the composed frame is kept for CPU readbacks; see
    /// [`Self::set_frame_capture`].
    pub fn frame_capture(&self) -> bool {
        self.frame_capture
    }

    /// Choose how finished frames reach the screen (see [`vulkan::PresentMode`]).
    /// The default is [`vulkan::PresentMode::Fifo`]. Changing it rebuilds the
    /// swapchain at the current display size; a mode the surface lacks falls
    /// back to FIFO.
    ///
    /// Presenting does not pace the app: a non-FIFO mode lets frames run as
    /// fast as the CPU builds them, so an animation must sleep to the refresh
    /// period itself. On some drivers (NVIDIA on Windows) the swapchain and
    /// fence waits busy-wait, which costs a whole core at high refresh rates.
    pub fn set_present_mode(&mut self, mode: vulkan::PresentMode) {
        if self.present_mode == mode {
            return;
        }
        self.present_mode = mode;
        let (width, height) = self.display_size;
        self.resize(PhysicalSize::new(width, height));
    }

    /// The requested present mode; see [`Self::set_present_mode`].
    pub fn present_mode(&self) -> vulkan::PresentMode {
        self.present_mode
    }

    /// Whether frames must be composed through the display image: a crosshair
    /// is drawn from it, a capture reads it, and it is needed when the gamma
    /// blend has no UNORM surface to encode into.
    pub(super) fn needs_display(&self) -> bool {
        !composes_direct(
            self.show_crosshair,
            self.frame_capture,
            self.swapchain.format,
            self.ui_blend,
        )
    }

    /// Make the display image match [`Self::needs_display`]: allocate it at the
    /// display size when a frame needs it, otherwise return to the 1x1
    /// placeholder. Frames in flight may still read the old image, so the GPU
    /// goes idle before it is replaced.
    pub(super) fn ensure_display(&mut self) {
        let live = self.needs_display();
        if live == self.display_live {
            return;
        }
        self.quiesce_gpu();
        self.rebuild_display(live);
        self.write_sets();
        self.acquire.respawn();
    }

    /// Replace the display image: full size when `live`, else the 1x1
    /// placeholder. The caller has quiesced the GPU; the present set is not
    /// rebound here.
    fn rebuild_display(&mut self, live: bool) {
        let size = if live { self.display_size } else { (1, 1) };
        self.display = build_display(
            &self.ctx,
            size,
            display_format(self.swapchain.format, self.ui_blend),
        );
        self.display_live = live;
        self.display_written = false;
    }

    /// Join the acquire-ahead worker and wait for the device to go idle, so
    /// that memory frames may reference can be freed. A reply that landed
    /// before the join is reclaimed (its slot's semaphore is signalled and
    /// must be waited out). The worker is left shut down: the caller respawns
    /// it before the next frame posts a request.
    ///
    /// Joining first keeps the device wait from overlapping a
    /// `vkAcquireNextImageKHR` on the worker thread.
    pub(super) fn quiesce_gpu(&mut self) {
        // A token that already landed holds a swapchain image the next frame
        // will present; drop it here and the image is lost to the swapchain for
        // good. Park it instead. Resize retires the swapchain and discards it.
        if let Some(Ok(token)) = self.acquire.shutdown()
            && let Some(stale) = self.parked_token.replace(token)
        {
            // The stale token's image was acquired and never presented:
            // present it too, or it strands in the acquired state and
            // pins the swapchain (see `present_parked_image`).
            self.present_parked_image(&stale);
            self.reclaim_slot(stale.slot, true);
        }
        // Read the serial before waiting: idle covers every submission made so
        // far, and a submission another thread makes later must not be confirmed.
        let submitted = self.ctx.submitted_serial();
        unsafe { self.ctx.device().device_wait_idle() }.expect("wait idle on display change");
        self.ctx.confirm_completed(submitted);
        self.ctx.collect_retired_buffers();
    }

    /// Give idle memory back: the UI's upload buffers drop to their start-up
    /// size, and the composed display image returns to its placeholder when no
    /// frame needs it. The GPU is waited idle first. Call this when the window
    /// is hidden; the next frame allocates what it needs again.
    pub fn trim_memory(&mut self) {
        self.quiesce_gpu();
        self.ui.trim();
        let live = self.needs_display();
        if live != self.display_live {
            self.rebuild_display(live);
            self.write_sets();
        }
        self.acquire.respawn();
    }

    /// BedFrame's private instanced-quad path (default on). The legacy
    /// indexed path renders identically — a pure A/B switch.
    pub fn set_ui_instancing(&mut self, enabled: bool) {
        self.ui.set_instancing(enabled);
    }

    /// UI-owned GPU resource sizes, raw per resource
    /// (`(name, allocation bytes)`) — the bench-side accounting reads
    /// these directly; nothing here derives a total.
    pub fn ui_allocation_sizes(&self) -> Vec<(String, u64)> {
        self.ui.allocation_sizes()
    }

    /// Bytes uploaded into the UI slot's geometry buffers by the last
    /// record: `(legacy_vertex_bytes, legacy_index_bytes, instance_bytes)`.
    pub fn ui_last_geometry_upload_sizes(&self) -> (u64, u64, u64) {
        self.ui.last_geometry_upload_sizes()
    }

    /// Primitive counts of the last UI record: `(instances, raw_tris,
    /// draws)`.
    pub fn ui_last_prepared_counts(&self) -> (u64, u64, u64) {
        self.ui.last_prepared_counts()
    }

    /// The anti-aliasing mode in effect: [`AaMode::None`], [`AaMode::Fsr`],
    /// [`AaMode::Taa`], [`AaMode::Dsr`] or [`AaMode::Drr`].
    pub fn aa_mode(&self) -> AaMode {
        self.aa_mode
    }

    /// Switch the anti-aliasing mode at runtime: none, FSR 3.1, native TAA,
    /// Dream Super Resolution or Dream Ray Reconstruction (DRR also needs
    /// path tracing enabled in the render settings).
    ///
    /// The GPU is waited idle, the render size is recomputed (TAA and no AA
    /// render at native resolution, FSR/DSR/DRR at the preset scale), the
    /// upscaler, DRR and TAA resources the new mode needs are built or freed,
    /// and the temporal history is reset. Scene targets are rebuilt only when
    /// they exist; they are otherwise created on first use.
    /// Scene render scale for one AA mode and upscale preset. DRR renders the
    /// scene at no lower than half resolution (2x upscale) even at the
    /// UltraPerformance preset: it reconstructs lighting into the forward
    /// pass, and a 3x render grid there turns residual noise into chunky
    /// render-pixel blocks. DSR/FSR keep the configured preset scale.
    fn render_scale_for(mode: AaMode, preset_scale: f32) -> f32 {
        if mode == AaMode::Drr {
            preset_scale.clamp(0.5, 1.0)
        } else if matches!(mode, AaMode::Fsr | AaMode::Dsr) {
            preset_scale
        } else {
            1.0
        }
    }

    pub fn set_aa_mode(&mut self, mode: AaMode) {
        if self.aa_mode == mode {
            return;
        }
        // Snapshot sizes follow the blit source, which the mode changes.
        self.stop_frame_gen_presenter();
        self.quiesce_gpu();
        self.aa_mode = mode;
        self.fsr_enabled = mode == AaMode::Fsr;
        self.temporal = matches!(mode, AaMode::Fsr | AaMode::Dsr | AaMode::Drr);
        self.render_scale = Self::render_scale_for(mode, self.fsr_render_scale);
        self.render_size = scaled_size(self.display_size, self.render_scale);
        self.history_valid = false;
        self.jitter.reset();
        // Upscalers are rebuilt from scratch: their size and history belong to
        // the mode that made them.
        self.fsr = None;
        self.taa = None;
        self.dsr = None;
        self.drr = None;
        self.drop_screen_space();
        if self.targets_ready {
            self.targets = build_targets(&self.ctx, self.render_size);
            if self.fsr_enabled {
                self.build_fsr();
            }
        }
        self.sync_taa();
        self.sync_upscalers();
        self.sync_screen_space();
        self.write_sets();
        self.acquire.respawn();
    }

    /// Change the upscale preset at runtime. Only the temporal modes (FSR,
    /// DSR, DRR) render below native resolution, so other modes just remember
    /// the preset for the next time one of them is selected.
    pub fn set_upscale_preset(&mut self, preset: crate::settings::UpscalePreset) {
        let scale = preset.scale().recip().clamp(0.1, 1.0);
        if (self.fsr_render_scale - scale).abs() < 1e-6 {
            return;
        }
        self.fsr_render_scale = scale;
        if !self.temporal {
            return;
        }
        self.stop_frame_gen_presenter();
        self.quiesce_gpu();
        self.render_scale = Self::render_scale_for(self.aa_mode, scale);
        self.render_size = scaled_size(self.display_size, self.render_scale);
        self.history_valid = false;
        self.jitter.reset();
        self.fsr = None;
        self.taa = None;
        self.dsr = None;
        self.drr = None;
        self.drop_screen_space();
        if self.targets_ready {
            self.targets = build_targets(&self.ctx, self.render_size);
            if self.fsr_enabled {
                self.build_fsr();
            }
        }
        self.sync_taa();
        self.sync_upscalers();
        self.sync_screen_space();
        self.write_sets();
        self.acquire.respawn();
    }

    /// Whether TAA is the anti-aliasing mode (see [`Self::set_aa_mode`]).
    pub(super) fn taa_active(&self) -> bool {
        self.aa_mode == AaMode::Taa
    }

    /// Create the FSR upscaler over the current scene targets.
    fn build_fsr(&mut self) {
        let mut fsr = Fsr3::new(
            &self.ctx,
            self.render_size,
            self.display_size,
            [
                self.targets.color.view,
                self.targets.velocity.view,
                self.targets.depth.view,
            ],
        );
        fsr.write_rcas_config(self.sharpness);
        self.fsr = Some(fsr);
    }

    /// Free every screen-space chain and the shared linear depth. Their images
    /// are waited on in their `Drop`s.
    fn drop_screen_space(&mut self) {
        self.indirect = None;
        self.reflection = None;
        self.path_trace = None;
        self.god_rays = None;
        self.linear_depth = None;
        self.screen_generation += 1;
    }

    /// Working resolution of the path tracer: `resolution_scale` of the render
    /// target for real-time tracing (DSR/DRR/FSR all render the scene at the
    /// upscale preset's render size), and full render resolution for the
    /// reference estimator.
    fn pt_working_size(&self) -> Option<(u32, u32)> {
        let pt = self.render_settings.path_tracing?;
        if pt.is_reference() {
            return Some(self.render_size);
        }
        let mut scale = pt.resolution_scale.clamp(0.25, 1.0);
        if self.aa_mode == AaMode::Drr {
            // DRR reconstructs reflections and feeds the forward pass. Trace
            // near 600x338 for a 1280x720 display at every preset (and at
            // native DRR, whose render size is the full display): 1.3x at
            // Quality, 1.875x at Performance/UltraPerformance (UltraPerformance
            // itself renders at 2x), and 1x at native. That keeps reflections
            // sharp and post under a millisecond.
            let ratio = self.display_size.0 as f32 / self.render_size.0.max(1) as f32;
            let boost = if ratio >= 2.5 {
                3.0
            } else if ratio >= 1.8 {
                1.875
            } else if ratio >= 1.3 {
                1.30
            } else {
                1.0
            };
            scale = (scale * boost).min(1.5);
        }
        Some((
            ((self.render_size.0 as f32 * scale).ceil() as u32).max(1),
            ((self.render_size.1 as f32 * scale).ceil() as u32).max(1),
        ))
    }

    /// Whether path tracing should allocate resources: enabled in settings
    /// on a device with the ray-tracing feature set. On unsupported devices
    /// the configured screen-space chains run unchanged instead.
    pub(super) fn pt_active(&self) -> bool {
        self.render_settings.path_tracing.is_some() && self.ctx.ray_tracing_supported()
    }

    /// Whether the reference (progressive) estimator is the active mode.
    pub(super) fn pt_reference_active(&self) -> bool {
        self.pt_active()
            && self
                .render_settings
                .path_tracing
                .is_some_and(|pt| pt.is_reference())
    }

    /// Build or free the screen-space chains so each exists exactly when it is
    /// enabled and the scene targets are allocated:
    ///
    /// - the indirect chain (AO or GI), at its own half-resolution choice;
    /// - the reflection chain, at its own half-resolution choice;
    /// - the shared linear depth, whenever either chain runs, at the finer of
    ///   their resolutions (full when any chain runs at full resolution).
    ///
    /// A chain whose half-resolution choice no longer matches is rebuilt.
    fn sync_screen_space(&mut self) {
        let settings = &self.render_settings;
        // Path tracing supersedes the AO/GI and reflection chains (both
        // screen-space and ray-traced): while it is active they are neither
        // allocated nor dispatched.
        let pt_active = self.pt_active();
        let pt_reference = pt_active && settings.path_tracing.is_some_and(|pt| pt.is_reference());
        let pt_realtime = pt_active && !pt_reference;
        let pt_working = self.pt_working_size();
        let want_pt = self.targets_ready && pt_active;
        let want_indirect =
            self.targets_ready && !pt_active && (settings.ao.is_some() || settings.gi.is_some());
        let indirect_half = settings.indirect_quality.half_res;
        let want_reflection = self.targets_ready && !pt_active && settings.reflections.is_some();
        let reflection_half = settings.reflections.is_some_and(|r| r.half_res);
        // God rays work at their own resolution but read the full-resolution
        // linear depth for exact surface distances.
        let god_settings = settings.god_rays;
        let want_god_rays = self.targets_ready && god_settings.is_some();
        // The view clouds read the depth per pixel, so they need it at full resolution.
        let want_clouds = self.targets_ready && settings.clouds.is_some();
        // Real-time path tracing reads the depth at its working resolution,
        // so a half-size trace only needs the half-size depth.
        let pt_depth_half = pt_working.is_some_and(|working| {
            working.0 * 2 <= self.render_size.0.max(1) + 1
                && working.1 * 2 <= self.render_size.1.max(1) + 1
        });
        // The depth is built at the finer resolution of the passes that run.
        // DRR's guided upsample needs full-resolution linear depth.
        let depth_half = self.aa_mode != AaMode::Drr
            && !want_clouds
            && !want_god_rays
            && (!want_indirect || indirect_half)
            && (!want_reflection || reflection_half)
            && (!pt_realtime || pt_depth_half)
            && !pt_reference;
        let want_depth = want_indirect
            || want_reflection
            || want_god_rays
            || want_clouds
            || pt_realtime
            || pt_reference;

        let mut changed = false;
        if self
            .indirect
            .as_ref()
            .is_some_and(|chain| !want_indirect || chain.half_res() != indirect_half)
        {
            self.indirect = None;
            changed = true;
        }
        if self
            .reflection
            .as_ref()
            .is_some_and(|chain| !want_reflection || chain.half_res() != reflection_half)
        {
            self.reflection = None;
            changed = true;
        }
        // Only the mode and working resolution force a rebuild; the other
        // controls are uploaded every frame.
        if self.god_rays.as_ref().is_some_and(|chain| {
            let Some(settings) = god_settings else {
                return true;
            };
            let settings = settings.sanitised();
            !want_god_rays
                || chain.built_for().mode != settings.mode
                || chain.built_for().resolution != settings.resolution
        }) {
            self.god_rays = None;
            changed = true;
        }
        let mut depth_rebuilt = false;
        if self
            .linear_depth
            .as_ref()
            .is_some_and(|depth| !want_depth || depth.half_res() != depth_half)
        {
            self.linear_depth = None;
            changed = true;
            depth_rebuilt = true;
        }
        if want_depth && self.linear_depth.is_none() {
            self.linear_depth = Some(super::linear_depth::LinearDepth::new(
                &self.ctx,
                self.render_size,
                depth_half,
            ));
            changed = true;
            depth_rebuilt = true;
        }
        let pt_mismatch = self.path_trace.as_ref().is_some_and(|pt| {
            !want_pt
                || pt.working_size() != pt_working.unwrap_or((0, 0))
                || pt.is_reference() != pt_reference
        });
        if pt_mismatch {
            self.path_trace = None;
            changed = true;
        }
        if depth_rebuilt {
            if let Some(chain) = &mut self.indirect {
                chain.invalidate_history();
            }
            if let Some(chain) = &mut self.reflection {
                chain.invalidate_history();
            }
            if let Some(pt) = &mut self.path_trace {
                pt.invalidate_history();
            }
            if let Some(chain) = &mut self.god_rays {
                chain.invalidate_history();
            }
        }
        if want_indirect && self.indirect.is_none() {
            self.indirect = Some(super::indirect::Indirect::new(
                &self.ctx,
                self.render_size,
                indirect_half,
            ));
            changed = true;
        }
        if want_reflection && self.reflection.is_none() {
            self.reflection = Some(super::reflection::Reflection::new(
                &self.ctx,
                self.render_size,
                reflection_half,
            ));
            changed = true;
        }
        if want_pt && self.path_trace.is_none() {
            self.path_trace = Some(super::path_trace::PathTrace::new(
                &self.ctx,
                self.render_size,
                pt_working.expect("path tracing working size"),
                pt_reference,
            ));
            changed = true;
        }
        if want_god_rays
            && self.god_rays.is_none()
            && let Some(settings) = god_settings
        {
            self.god_rays = Some(super::god_rays::GodRays::new(
                &self.ctx,
                &settings,
                self.render_size,
            ));
            changed = true;
        }
        if changed {
            self.screen_generation += 1;
        }
        self.sync_upscalers();
    }

    /// Build or free the internal upscalers (DSR and DRR) so they exist
    /// exactly when the active mode needs them and the scene targets are
    /// allocated.
    fn sync_upscalers(&mut self) {
        self.sync_dsr();
        self.sync_drr();
    }

    /// Build or free DSR, which produces the final display image for both DSR
    /// and DRR modes.
    fn sync_dsr(&mut self) {
        let want_dsr = self.targets_ready && matches!(self.aa_mode, AaMode::Dsr | AaMode::Drr);
        if want_dsr && self.dsr.is_none() {
            self.dsr = Some(super::dsr::Dsr::new(
                &self.ctx,
                self.render_size,
                self.display_size,
            ));
        } else if !want_dsr {
            self.dsr = None;
        }
    }

    /// Build or free DRR's denoiser, which denoises real-time path tracing at
    /// its working resolution and upsamples the result to render resolution
    /// for the forward feedback.
    fn sync_drr(&mut self) {
        let pt_working = self.render_settings.path_tracing.and_then(|pt| {
            if pt.is_reference() {
                None
            } else {
                self.pt_working_size()
            }
        });
        let want_drr = self.targets_ready
            && self.aa_mode == AaMode::Drr
            && self.pt_active()
            && pt_working.is_some();
        let drr_matches = self.drr.as_ref().is_some_and(|drr| {
            pt_working == Some(drr.working_size()) && drr.render_size() == self.render_size
        });
        if want_drr && !drr_matches {
            let working = pt_working.expect("DRR working size");
            self.drr = Some(super::drr::Drr::new(&self.ctx, self.render_size, working));
            self.screen_generation += 1;
        } else if !want_drr && self.drr.is_some() {
            self.drr = None;
            self.screen_generation += 1;
        }
    }

    /// Build or free the TAA passes so they exist exactly when the mode is TAA
    /// and the scene targets are allocated. Freeing a live one waits the GPU idle.
    fn sync_taa(&mut self) {
        let want = self.targets_ready && self.taa_active();
        match (want, self.taa.is_some()) {
            (true, false) => self.taa = Some(super::taa::Taa::new(&self.ctx, self.render_size)),
            (false, true) => self.taa = None,
            _ => {}
        }
    }

    /// Point this frame slot's blit set at `view`, the image the blit samples.
    /// Each slot has its own set, and only the slot being recorded writes it.
    pub(super) fn bind_blit_source(&self, frame: usize, view: vk::ImageView) {
        let source = sampled(view);
        let sampler = sampler_info(self.sampler);
        let writes = [
            image_write(self.blit_sets[frame], 0, &source),
            sampler_write(self.blit_sets[frame], 1, &sampler),
        ];
        write_sets(&self.ctx, &writes);
    }

    /// Enable or disable the temporal upscaler. Without a renderer that was
    /// built for it, enabling does nothing; see [`Self::toggle_temporal`].
    pub fn set_temporal(&mut self, enabled: bool) {
        if self.temporal != enabled {
            self.toggle_temporal();
        }
    }

    /// Turn the temporal upscaler on or off at runtime. Off blits the scene
    /// colour straight to the swapchain, which is the reference image scripted
    /// capture runs compare against.
    pub fn toggle_temporal(&mut self) {
        if !self.fsr_enabled && self.fsr.is_none() {
            eprintln!("FSR 3.1: unavailable, `aa = \"none\"` in settings");
            return;
        }
        self.temporal = !self.temporal;
        self.history_valid = false;
        if self.temporal {
            self.render_scale = 1.0;
        }
        self.write_sets();
        eprintln!(
            "FSR 3.1: {}",
            if self.temporal {
                "on"
            } else if self.render_size == self.display_size {
                "off (direct blit)"
            } else {
                "off (direct blit, upscaled from a smaller render target)"
            }
        );
    }

    fn write_sets(&self) {
        for (set, uniform) in self.scene_sets.iter().zip(self.scene_uniforms.iter()) {
            let scene_buffer = vk::DescriptorBufferInfo::default()
                .buffer(uniform.buffer)
                .range(std::mem::size_of::<ViewUniform>() as u64);
            write_sets(&self.ctx, &[uniform_write(*set, 0, &scene_buffer)]);
        }

        // The blit sets are bound per frame slot in `bind_blit_source`, when the
        // frame knows its source image.
        let display = sampled(self.display.view);
        let sampler = sampler_info(self.sampler);
        let writes = [
            image_write(self.present_set, 0, &display),
            sampler_write(self.present_set, 1, &sampler),
        ];
        write_sets(&self.ctx, &writes);

        if let Some(thumb) = self.thumb.as_ref() {
            thumb.bind_color(&self.ctx, self.targets.color.view);
        }
    }

    /// Invalidate the temporal history (teleport, cut, level change). The
    /// next frame renders as a restart and clears the upscaler's persistent
    /// accumulation state, so no stale image smears across the discontinuity.
    /// Override the per-frame sub-pixel jitter (in render pixels), for
    /// supersampled test references. Pass `None` to use the normal sequence.
    pub fn set_jitter_override(&mut self, jitter: Option<[f32; 2]>) {
        self.jitter_override = jitter;
    }

    pub fn reset_history(&mut self) {
        self.history_valid = false;
        self.jitter.reset();
        self.shadow_all_dirty = true;
        self.drop_occlusion_history();
        if let Some(pt) = self.path_trace.as_mut() {
            pt.invalidate_history();
        }
        if let Some(dsr) = self.dsr.as_mut() {
            dsr.invalidate_history();
        }
        if let Some(drr) = self.drr.as_mut() {
            drr.invalidate_history();
        }
    }

    /// The most recent occlusion grid read back from the GPU, or `None` when
    /// the feature is off, no frame has completed yet, or history was reset.
    /// It describes a frame up to three frames old: see
    /// [`crate::cull::OcclusionBuffer::frame_id`].
    pub fn occlusion(&self) -> Option<&crate::cull::OcclusionBuffer> {
        self.occlusion_data.as_deref()
    }

    /// Forget every pending and published occlusion grid. Grids recorded before
    /// this call are discarded when their slot completes.
    pub(super) fn drop_occlusion_history(&mut self) {
        self.occlusion_data = None;
        self.occlusion_generation += 1;
        self.occlusion_pending.iter_mut().for_each(|p| *p = None);
    }

    /// Build or free the Hi-Z pass so it exists exactly when occlusion is
    /// enabled, at the current render size and settings.
    pub(super) fn sync_occlusion(&mut self) {
        let want = self.render_settings.occlusion;
        let current_ok = match (&self.occlusion, want) {
            (None, None) => true,
            (Some(hiz), Some(settings)) => {
                hiz.render_size() == self.render_size && *hiz.settings() == settings
            }
            _ => false,
        };
        if current_ok {
            return;
        }
        self.occlusion = None;
        self.drop_occlusion_history();
        if let Some(settings) = want {
            self.occlusion = Some(super::hiz::HiZ::new(&self.ctx, self.render_size, settings));
        }
    }

    /// Scene-wide render settings in effect (clamped to their documented ranges).
    /// Nothing is allocated for a setting that is off.
    pub fn render_settings(&self) -> &RenderSettings {
        &self.render_settings
    }

    /// Replace the render settings. Changes apply from the next
    /// [`Self::render_scene`] frame: every cascade re-renders once, and the
    /// shadow map is rebuilt only when its size or cascade count changed. Turning
    /// shadows off frees the map. The GPU is waited idle when the map is dropped.
    pub fn set_render_settings(&mut self, settings: RenderSettings) {
        let settings = settings.sanitised();
        if settings == self.render_settings {
            return;
        }
        if settings.ray_tracing != self.render_settings.ray_tracing {
            // Path tracing traces the same scene, so it keeps the
            // registrations even when ray tracing itself turns off.
            if settings.ray_tracing.is_none() && settings.path_tracing.is_none() {
                self.clear_ray_tracing_scene();
            }
            self.reset_history();
        }
        let pt_changed = settings.path_tracing != self.render_settings.path_tracing;
        if pt_changed {
            self.reset_history();
        }
        self.render_settings = settings;
        if pt_changed && let Some(pt) = self.path_trace.as_mut() {
            pt.invalidate_history();
        }
        self.shadow_all_dirty = true;
        self.drop_stale_shadow_map();
        self.sync_screen_space();
        self.sync_sky(false);
    }

    /// Scene time in seconds, which drives the fog's noise drift.
    pub fn scene_time(&self) -> f64 {
        self.scene_time
    }

    /// Set the scene time, in seconds (for example to scrub, or to fix it for a capture).
    pub fn set_scene_time(&mut self, seconds: f64) {
        self.scene_time = if seconds.is_finite() { seconds } else { 0.0 };
    }

    /// Multiplier on the frame delta that advances the scene time. Zero pauses it.
    pub fn set_scene_time_scale(&mut self, scale: f32) {
        self.scene_time_scale = if scale.is_finite() {
            scale.clamp(0.0, 100.0)
        } else {
            1.0
        };
    }

    /// Whether a temporal upscaler exists (FSR, DSR or DRR).
    pub fn has_temporal(&self) -> bool {
        self.fsr_enabled
            || self.fsr.is_some()
            || matches!(self.aa_mode, AaMode::Dsr | AaMode::Drr)
            || self.dsr.is_some()
            || self.drr.is_some()
    }

    pub(super) fn ensure_scene_targets(&mut self) {
        if self.targets_ready {
            return;
        }
        self.targets_ready = true;
        self.targets = build_targets(&self.ctx, self.render_size);
        if self.fsr_enabled && self.fsr.is_none() {
            self.build_fsr();
        }
        self.sync_taa();
        self.sync_upscalers();
        self.sync_screen_space();
        self.write_sets();
    }

    /// Whether the scene targets (and with them the FSR upscaler, when enabled)
    /// are currently allocated. False on a UI-only renderer and after
    /// [`Self::release_scene_resources`].
    pub fn scene_resources_loaded(&self) -> bool {
        self.targets_ready
    }

    /// Free the scene targets, the FSR 3.1 upscaler and the thumbnail pass, returning the renderer to its UI-only footprint. They are rebuilt on demand the next time a frame records scene draws or a scene readback/thumbnail is requested, so releasing costs a one-off re-creation when the scene is shown again. Returns `false` and releases nothing when no scene resources exist or a thumbnail capture is queued, in flight or waiting to be taken.
    pub fn release_scene_resources(&mut self) -> bool {
        if !self.targets_ready {
            return false;
        }
        if self.thumb.as_ref().is_some_and(|thumb| thumb.busy()) {
            return false;
        }
        // Wait for all submitted GPU work without shutting down the acquire
        // worker: shutting down here would discard an acquired swapchain image
        // without presenting or recreating the swapchain.
        let submitted = self.ctx.submitted_serial();
        unsafe { self.ctx.device().device_wait_idle() }.expect("wait idle on scene release");
        self.ctx.confirm_completed(submitted);
        self.ctx.collect_retired_buffers();
        self.clear_ray_tracing_scene();
        // The device is idle, so Fsr3's Drop can skip its own wait.
        if let Some(fsr) = self.fsr.as_mut() {
            fsr.mark_idle_for_drop();
        }
        // Fsr3's and Taa's Drop destroy their own resources.
        self.fsr = None;
        self.taa = None;
        self.dsr = None;
        self.drr = None;
        self.atmosphere = None;
        self.fog = None;
        self.clouds = None;
        self.drop_screen_space();
        if let Some(thumb) = self.thumb.take() {
            thumb.destroy(self.ctx.device());
        }
        self.targets = build_targets(&self.ctx, (1, 1));
        self.targets_ready = false;
        self.history_valid = false;
        self.jitter.reset();
        // The blit set must stop pointing at the freed views.
        self.write_sets();
        true
    }

    /// Drop accumulated temporal history (scene/object changes between
    /// captures) without toggling the pipeline.
    pub fn reset_temporal_history(&mut self) {
        self.history_valid = false;
    }

    /// Whether the temporal history is currently usable (false after a
    /// restart/reset until the next frame completes).
    pub fn history_valid(&self) -> bool {
        self.history_valid
    }

    pub fn display_size(&self) -> (u32, u32) {
        self.display_size
    }

    pub fn render_size(&self) -> (u32, u32) {
        self.render_size
    }

    /// Whether the temporal upscaler is currently running.
    pub fn temporal(&self) -> bool {
        self.temporal
    }

    pub(super) fn write_uniforms(&mut self, camera: &Camera, jp: [f32; 2]) {
        let rw = self.render_size.0 as f32;
        let rh = self.render_size.1 as f32;
        let jittered = camera.jittered_view_projection(jp, [rw, rh]);
        let curr_vp = camera.view_projection();
        // Without valid history, motion is meaningless: report zero motion.
        let prev_vp = if self.history_valid {
            self.prev_view_projection
        } else {
            curr_vp
        };
        self.scene_uniforms[self.frame].write(
            0,
            bytemuck::bytes_of(&ViewUniform {
                view_projection: jittered.to_cols_array_2d(),
                curr_view_projection: curr_vp.to_cols_array_2d(),
                prev_view_projection: prev_vp.to_cols_array_2d(),
            }),
        );
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        // The worker may be inside a swapchain call; join it before the
        // device and the swapchain go away.
        self.acquire.shutdown();
        unsafe {
            let _ = self.ctx.device().device_wait_idle();
            let device = self.ctx.device();
            if let Some(p) = self.scene_pipeline {
                device.destroy_pipeline(p, None);
            }
            if let Some(p) = self.blit_pipeline {
                device.destroy_pipeline(p, None);
            }
            if let Some(p) = self.present_pipeline {
                device.destroy_pipeline(p, None);
            }
            if let Some(p) = self.shadow_scene_pipeline {
                device.destroy_pipeline(p, None);
            }
            if let Some(pipeline) = self.shadow_pulling_pipeline {
                device.destroy_pipeline(pipeline, None);
            }
            if let Some(thumb) = self.thumb.as_ref() {
                thumb.destroy(device);
            }
            device.destroy_pipeline_layout(self.scene_layout, None);
            device.destroy_pipeline_layout(self.blit_layout, None);
            device.destroy_pipeline_layout(self.present_layout, None);
            if let Some((pipeline, layout, dsl)) = self.pulling {
                device.destroy_pipeline(pipeline, None);
                device.destroy_pipeline_layout(layout, None);
                device.destroy_descriptor_set_layout(dsl, None);
            }
            device.destroy_descriptor_set_layout(self.scene_dsl, None);
            device.destroy_query_pool(self.gpu_pool, None);
            device.destroy_descriptor_set_layout(self.blit_dsl, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_command_pool(self.frame_pool, None);
            for &semaphore in &self.image_available {
                device.destroy_semaphore(semaphore, None);
            }
            for &semaphore in &self.render_finished {
                device.destroy_semaphore(semaphore, None);
            }
            for &fence in &self.in_flight {
                device.destroy_fence(fence, None);
            }
            for &fence in &self.scene_done {
                device.destroy_fence(fence, None);
            }
        }
    }
}
