mod begin;
mod compose;
mod post_chain;
mod pre_scene;
mod scene_pass;

use super::sky_frame::CloudShadowFrame;
use super::{DrawCtx, FramePhases, Renderer, SceneFrame, SurfaceError};
use crate::camera::Camera;
use crate::lighting::{Lighting, LightingEnv, ScreenSpaceViews};
use crate::render::Tonemap;
use ash::vk;
use std::sync::Arc;
use std::time::Instant;

/// Fragment push constants of the blit pipeline (`struct BlitPush` in
/// `blit.wgsl`). With `tonemap == 0` and `dither == 0` the blit is a copy.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct BlitPush {
    tonemap: u32,
    exposure: f32,
    dither: u32,
    pad: u32,
}

impl BlitPush {
    pub(super) fn from_settings(settings: &crate::render::RenderSettings) -> Self {
        let tonemap = match settings.tonemap {
            Tonemap::None => 0,
            Tonemap::Aces => 1,
            Tonemap::AgX => 2,
            Tonemap::Neutral => 3,
        };
        Self {
            tonemap,
            exposure: settings.exposure,
            dither: u32::from(settings.dither),
            pad: 0,
        }
    }
}

/// What [`Renderer::render_scene`] adds to a frame: the lighting set and the
/// sun and sky, which the shadow passes and the lighting block need.
pub(super) struct SceneRequest<'a> {
    pub(super) lighting: &'a Lighting,
    /// The environment the lit passes and the fog use (sun-driven when the atmosphere drives lighting).
    pub(super) env: LightingEnv,
    /// The caller's environment, for the sky: the atmosphere computes the sun's
    /// transmittance itself.
    pub(super) source: LightingEnv,
}

/// The values one frame's stages hand to the next, built by the begin stage
/// and carried by reference through the rest of `render_inner` (see the
/// `begin`, `pre_scene`, `scene_pass`, `post_chain` and `compose` modules).
pub(super) struct FrameRecord {
    pub(super) device: ash::Device,
    pub(super) frame: usize,
    pub(super) image_index: u32,
    pub(super) suboptimal: bool,
    pub(super) cmd: vk::CommandBuffer,
    pub(super) render_size: (u32, u32),
    pub(super) display_size: (u32, u32),
    pub(super) swapchain_extent: (u32, u32),
    pub(super) jp: [f32; 2],
    pub(super) dt: f32,
    pub(super) reset: bool,
    pub(super) curr_view_projection: glam::Mat4,
    pub(super) mark: Instant,
    pub(super) occlusion_data: Option<Arc<crate::cull::OcclusionBuffer>>,
    pub(super) occlusion_meta: Option<(u64, crate::cull::OcclusionMeta)>,
    pub(super) cloud_shadow: Option<CloudShadowFrame>,
    pub(super) scene_enabled: bool,
    pub(super) scene_viewport: vk::Viewport,
    pub(super) scene_scissor: vk::Rect2D,
    pub(super) scissor: vk::Rect2D,
    pub(super) swap_viewport: vk::Viewport,
    pub(super) swap_scissor: vk::Rect2D,
    pub(super) swapchain_image: vk::Image,
    pub(super) swapchain_view: vk::ImageView,
    pub(super) direct: bool,
    pub(super) target_view: vk::ImageView,
    pub(super) target_size: (u32, u32),
    pub(super) target_layout: vk::ImageLayout,
    pub(super) target_viewport: vk::Viewport,
    pub(super) target_scissor: vk::Rect2D,
    pub(super) scene_pipeline: vk::Pipeline,
    pub(super) scene_layout: vk::PipelineLayout,
    pub(super) scene_set: vk::DescriptorSet,
    pub(super) pulling: Option<(vk::Pipeline, vk::PipelineLayout)>,
    pub(super) frame_id: u64,
    /// Frame warp's two-submission path was chosen for this frame at begin
    /// (warp on, latch set and answering, scene enabled). The swapchain
    /// transition is then deferred to the late command buffer.
    pub(super) warp_path: bool,
    /// Frame generation chose its split path at begin (settings on,
    /// latch answering, timeline semaphores available). The swapchain
    /// transition is deferred exactly as on the warp path.
    pub(super) fg_path: bool,
    /// Reserved snapshot slot/cycle for this frame (frame generation).
    pub(super) fg_slot: usize,
    pub(super) fg_cycle: u64,
    pub(super) fg_seq: u64,
    /// The rendered camera's unjittered projection (view-projection times
    /// inverse view), for composing the latched view-projection.
    pub(super) projection: glam::Mat4,
    /// The unjittered view-projection the velocity buffer is relative to
    /// (see `write_uniforms`).
    pub(super) prev_view_projection: glam::Mat4,
    pub(super) scene_pass_begun: bool,
    pub(super) visible: usize,
    /// The image and view the blit samples, produced by the post chain in one place.
    pub(super) blit_source: (vk::Image, vk::ImageView),
}

impl Renderer {
    /// The previous frame's screen-space results as the lighting set binds them,
    /// with the generation of the chains that produced them. `None` until the
    /// shared depth has been recorded once.
    fn screen_space_views(&self) -> (Option<ScreenSpaceViews>, u64) {
        let Some(depth) = self.linear_depth.as_ref().and_then(|depth| depth.now()) else {
            return (None, 0);
        };
        // While path tracing is active its outputs take the feedback
        // bindings (the superseded chains hold no output).
        let pt = self.path_trace.as_ref().filter(|pt| !pt.is_reference());
        let views = ScreenSpaceViews {
            gi: pt
                .and_then(|pt| pt.output_diffuse())
                .or_else(|| self.indirect.as_ref().and_then(|chain| chain.output())),
            reflection: pt
                .and_then(|pt| pt.output_specular())
                .or_else(|| self.reflection.as_ref().and_then(|chain| chain.output())),
            depth,
        };
        (Some(views), self.screen_generation)
    }

    /// Render one frame with no UI overlay.
    pub fn render<F>(&mut self, camera: &Camera, draw: F) -> Result<usize, SurfaceError>
    where
        F: FnOnce(&mut DrawCtx<'_>) -> usize,
    {
        let mut draw = Some(draw);
        let mut call = |ctx: &mut DrawCtx<'_>| draw.take().map_or(0, |f| f(ctx));
        self.render_inner(camera, None, &mut call, None, true, None)
    }

    /// Render one frame with an optional [`crate::ui::draw::UiFrame`] drawn
    /// over the composed image. The overlay renders at display resolution
    /// *after* upscaling, so text stays crisp at every `upscale` preset and
    /// is immune to temporal reprojection.
    pub fn render_ui<F>(
        &mut self,
        camera: &Camera,
        scene_rect: Option<crate::ui::Rect>,
        draw: F,
        ui: Option<&crate::ui::draw::UiFrame>,
    ) -> Result<usize, SurfaceError>
    where
        F: FnOnce(&mut DrawCtx<'_>) -> usize,
    {
        let mut draw = Some(draw);
        let mut call = |ctx: &mut DrawCtx<'_>| draw.take().map_or(0, |f| f(ctx));
        self.render_inner(camera, scene_rect, &mut call, ui, true, None)
    }

    pub fn render_ui_only(
        &mut self,
        ui: Option<&crate::ui::draw::UiFrame>,
    ) -> Result<(), SurfaceError> {
        let mut none = |_: &mut DrawCtx<'_>| 0;
        self.render_inner(&Camera::default(), None, &mut none, ui, false, None)
            .map(|_| ())
    }

    /// Render one frame of a lit scene, with the sun shadow passes the current
    /// [`Self::render_settings`] ask for.
    ///
    /// `draw` runs once for each shadow cascade that updates this frame, with
    /// [`ScenePass::Shadow`](super::ScenePass::Shadow), and then once for the main pass. Its main-pass
    /// return value is what this returns. Use one `Lighting` for every
    /// `render_scene` call; it is bound to the shadow map when that map is
    /// created or rebuilt.
    pub fn render_scene<F>(
        &mut self,
        frame: &SceneFrame<'_>,
        mut draw: F,
    ) -> Result<usize, SurfaceError>
    where
        F: FnMut(&mut DrawCtx<'_>) -> usize,
    {
        self.ensure_shadow_map();
        let p = frame.camera.position;
        let mut source = frame.env;
        source.cam_pos = [p.x, p.y, p.z, 0.0];
        let mut env = self.drive_env(frame.camera, source);
        env.cam_pos = [p.x, p.y, p.z, 0.0];
        let shadow_view = self.shadows.as_ref().map(|map| map.image.view);
        frame
            .lighting
            .bind_shadow_map(shadow_view, self.shadow_generation);
        let request = SceneRequest {
            lighting: frame.lighting,
            env,
            source,
        };
        self.render_inner(
            frame.camera,
            frame.scene_rect,
            &mut draw,
            frame.ui,
            true,
            Some(&request),
        )
    }

    /// Record one frame: begin, pre-scene, scene pass, post chain, then
    /// blit, UI and present. The stages live in the child modules and hand
    /// their values on through a `FrameRecord`.
    fn render_inner(
        &mut self,
        camera: &Camera,
        scene_rect: Option<crate::ui::Rect>,
        draw: &mut dyn FnMut(&mut DrawCtx<'_>) -> usize,
        ui: Option<&crate::ui::draw::UiFrame>,
        scene_enabled: bool,
        scene: Option<&SceneRequest<'_>>,
    ) -> Result<usize, SurfaceError> {
        let mut record = self.begin_frame(camera, scene_enabled)?;
        self.pre_scene(&mut record, camera, scene, draw);
        self.scene_pass(&mut record, camera, scene_rect, scene, draw);
        self.post_chain(&mut record, camera, scene, draw);
        self.compose(&mut record, ui)
    }

    /// Segment timings of the most recent `render*` call, in microseconds --
    /// including a skipped one, whose phases show where its wait budget went.
    /// See [`FramePhases`] for how to read them.
    pub fn frame_phases(&self) -> FramePhases {
        self.phases
    }

    /// Post the acquire-ahead request for the next frame slot. Only called
    /// with no request outstanding; the worker gates the acquire on the
    /// slot's fence, so a delivered token proves the slot is free.
    fn request_acquire(&mut self) {
        let frame = self.frame;
        self.acquire.request(
            Arc::clone(&self.ctx),
            self.swapchain.swapchain,
            frame,
            self.in_flight[frame],
            self.image_available[frame],
        );
    }

    /// A frame that aborts before its submission entered the queue has
    /// already acquired its swapchain image: `image_available[frame]` is
    /// signalled but unwaited, and a binary semaphore must be waited before
    /// it can be signalled again. [`Self::reclaim_slot`] waits it out.
    fn frame_abort(&mut self, frame: usize, err: SurfaceError) -> SurfaceError {
        self.reclaim_slot(frame);
        err
    }

    /// Return an aborted frame's slot to a reusable state with an empty batch
    /// that waits `image_available[frame]` out. The batch carries the slot's
    /// fence -- reset first: the aborted frame may have reset it without
    /// submitting -- so the acquire-ahead worker's fence gate covers this
    /// wait before it can signal the semaphore again. Safe to call for any
    /// slot not currently in flight; a failed submit means none is.
    pub(super) fn reclaim_slot(&mut self, frame: usize) {
        let device = self.ctx.device().clone();
        if unsafe { device.reset_fences(&[self.in_flight[frame]]) }.is_err() {
            return; // device lost; nothing here can be salvaged
        }
        // Frame generation aborted after its copies were submitted owes
        // the UI timeline signal, or the presenter would wait it forever.
        if let Some((slot, cycle)) = self.fg_pending_ui.take()
            && let Some(handle) = &self.frame_gen
        {
            let waits = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.image_available[frame])
                .value(0)
                .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .device_index(0)];
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(handle.shared.ring.ui_ready[slot])
                .value(cycle)
                .stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .device_index(0)];
            let submit = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits)
                .signal_semaphore_infos(&signals);
            if let Ok(serial) = self.ctx.try_submit_tracked2(&submit, self.in_flight[frame]) {
                self.frame_serials[frame] = serial;
                self.scene_recorded[frame] = false;
                self.occlusion_pending[frame] = None;
            }
            return;
        }
        let wait = [self.image_available[frame]];
        let stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait)
            .wait_dst_stage_mask(&stages);
        if let Ok(serial) = self.ctx.try_submit_tracked(&submit, self.in_flight[frame]) {
            self.frame_serials[frame] = serial;
            self.scene_recorded[frame] = false;
            self.occlusion_pending[frame] = None;
        }
    }

    /// Publish the occlusion grid this slot recorded, if any. Called once the
    /// slot's fence has signalled, so the readback buffer is complete.
    fn read_occlusion(&mut self, slot: usize) {
        let Some((generation, meta)) = self.occlusion_pending[slot].take() else {
            return;
        };
        if generation != self.occlusion_generation {
            return;
        }
        let Some(hiz) = self.occlusion.as_ref() else {
            return;
        };
        let Some(values) = hiz.read(slot) else {
            return;
        };
        let (width, height) = hiz.grid();
        self.occlusion_data = Some(Arc::new(crate::cull::OcclusionBuffer::new(
            width, height, values, meta,
        )));
    }

    /// The image and view the blit samples this frame: the TAA output (or the
    /// resolved history) when TAA runs, the FSR output when FSR runs, and
    /// otherwise the scene colour.
    fn blit_source(&self) -> (vk::Image, vk::ImageView) {
        // The reference path tracer's accumulated mean replaces the
        // forward-shaded frame (the scene pass still ran, for its depth
        // and surface data and so reference needs no separate frame path).
        if let Some(source) = self
            .path_trace
            .as_ref()
            .filter(|pt| pt.is_reference())
            .and_then(|pt| pt.reference_output())
        {
            return source;
        }
        if let Some(taa) = self
            .taa
            .as_ref()
            .filter(|_| self.taa_active() && self.targets_ready)
        {
            return taa.blit_source();
        }
        match self
            .fsr
            .as_ref()
            .filter(|_| self.temporal && self.targets_ready)
        {
            Some(fsr) => (fsr.output_image(), fsr.output_view()),
            None => (self.targets.color.image, self.targets.color.view),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::BlitPush;

    #[test]
    fn blit_push_block_matches_wgsl_layout() {
        // Four 32-bit words: tonemap, exposure, dither, pad.
        assert_eq!(std::mem::size_of::<BlitPush>(), 16);
        assert_eq!(std::mem::offset_of!(BlitPush, exposure), 4);
        assert_eq!(std::mem::offset_of!(BlitPush, dither), 8);
    }
}
