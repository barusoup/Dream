//! Frame start: acquire the swapchain image, recycle the slot, read back
//! last frame's timings and occlusion, reset the slot's fence and command
//! buffer, and begin recording.

use super::super::acquire::AcquireOutcome;
use super::super::timing::elapsed_timestamp_ticks;
use super::super::{FramePhases, Renderer, SurfaceError};
use super::FrameRecord;
use crate::camera::Camera;
use ash::vk;
use std::time::Instant;

impl Renderer {
    /// Frame start (the acquire-ahead wait, slot bookkeeping, readbacks,
    /// jitter and uniforms, then the command buffer begin). `Err` is the
    /// frame's own early exit: a skipped or lost acquire, or an aborted
    /// fence, reset or begin.
    pub(super) fn begin_frame(
        &mut self,
        camera: &Camera,
        scene_enabled: bool,
    ) -> Result<FrameRecord, SurfaceError> {
        self.scene_sample = None;
        self.phases = FramePhases::default();
        self.sync_occlusion();
        // The setters keep the display image in step with `needs_display`;
        // this guards the invariant so a frame never records through the
        // 1x1 placeholder.
        if self.needs_display() && !self.display_live {
            self.ensure_display();
        }
        // Frame start. The acquire-ahead worker already waited this slot's
        // fence and reserved its swapchain image, so a ready token means the
        // slot is free and the frame renders without blocking. Within the
        // wait budget a not-yet-ready token skips the frame
        // (`SurfaceError::Timeout`) instead of freezing the app loop behind a
        // stalled presentation engine; the request stays outstanding and a
        // later frame picks the image up.
        // A token parked by a quiesce is this frame's image already.
        let parked = self.parked_token.take();
        if parked.is_none() && !self.acquire.has_request() {
            self.request_acquire();
        }
        let wait_start = Instant::now();
        let outcome = match parked {
            Some(token) => AcquireOutcome::Ready(token),
            None => self.acquire.wait(self.frame_wait_budget),
        };
        let token = match outcome {
            AcquireOutcome::Ready(token) => token,
            AcquireOutcome::Pending => {
                self.phases.token_wait_us = wait_start.elapsed().as_secs_f32() * 1e6;
                return Err(SurfaceError::Timeout);
            }
            AcquireOutcome::Failed(err) => return Err(err),
            AcquireOutcome::Lost => return Err(SurfaceError::Other),
        };
        self.phases.fence_wait_us = token.fence_wait_us;
        self.phases.acquire_us = token.acquire_us;
        self.phases.token_wait_us = wait_start.elapsed().as_secs_f32() * 1e6;
        let device = self.ctx.device().clone();
        let frame = token.slot;
        let image_index = token.image_index;
        // Track the acquired image until it presents: an abort before
        // present must return it to the pool (see `reclaim_slot`).
        self.frame_images[frame] = Some(image_index);
        let suboptimal = token.suboptimal;
        // This slot's fence signalled its serial; the in-order queue makes
        // every earlier submission complete as well.
        self.ctx.confirm_completed(self.frame_serials[frame]);
        // Buffers dropped while earlier frames were in flight can go now.
        self.ctx.collect_retired_buffers();
        self.finish_scene_thumbnail(frame);
        if self.frame_serials[frame] > 0
            && self.scene_recorded[frame]
            && self.ctx.timestamp_valid_bits() > 0
        {
            self.pass_timer.collect(frame);
            let mut ticks = [0u64; 6];
            let got = unsafe {
                device.get_query_pool_results(
                    self.gpu_pool,
                    frame as u32 * 6,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64,
                )
            };
            let bits = self.ctx.timestamp_valid_bits();
            let period_ms = self.ctx.timestamp_period() * 1e-6;
            if got.is_ok() {
                if let Some(elapsed) = elapsed_timestamp_ticks(ticks[0], ticks[1], bits) {
                    let ms = elapsed as f32 * period_ms;
                    if ms.is_finite() && ms > 0.0 {
                        self.scene_ms[frame] = ms;
                        self.scene_sample = Some((self.frame_serials[frame], ms));
                    }
                }
                if let Some(elapsed) = elapsed_timestamp_ticks(ticks[2], ticks[3], bits) {
                    let ms = elapsed as f32 * period_ms;
                    self.post_ms[frame] = if ms.is_finite() && ms > 0.0 { ms } else { 0.0 };
                }
                if let Some(elapsed) = elapsed_timestamp_ticks(ticks[4], ticks[5], bits) {
                    let ms = elapsed as f32 * period_ms;
                    self.shadow_ms[frame] = if ms.is_finite() && ms > 0.0 { ms } else { 0.0 };
                }
            }
        } else if self.frame_serials[frame] > 0 {
            self.scene_ms[frame] = 0.0;
            self.post_ms[frame] = 0.0;
            self.shadow_ms[frame] = 0.0;
        }

        // The slot's fence has signalled, so its earlier occlusion grid is
        // readable, and the copy from this slot can be read after this frame.
        self.read_occlusion(frame);
        let occlusion_data = self.occlusion_data.clone();

        unsafe {
            device
                .reset_fences(&[self.in_flight[frame]])
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
            device
                .reset_command_buffer(self.cmd[frame], vk::CommandBufferResetFlags::empty())
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
            device
                .reset_command_buffer(self.cmd_late[frame], vk::CommandBufferResetFlags::empty())
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
        }

        let cmd = self.cmd[frame];
        let render_size = self.render_size;
        let display_size = self.display_size;
        let swapchain_extent = (self.swapchain.extent.width, self.swapchain.extent.height);
        // Both FSR and TAA integrate jittered samples, so both draw with jitter.
        let jp = if let Some(jitter) = self.jitter_override {
            jitter
        } else if scene_enabled && (self.temporal || self.taa_active()) {
            self.jitter.next(render_size.0, display_size.0)
        } else {
            [0.0, 0.0]
        };
        let curr_view_projection = camera.view_projection();
        let jittered_view_projection =
            camera.jittered_view_projection(jp, [render_size.0 as f32, render_size.1 as f32]);

        let dt = self.last_frame.elapsed().as_secs_f32();
        self.last_frame = Instant::now();
        let reset = !self.history_valid;
        if scene_enabled {
            self.sync_sky(true);
            self.write_uniforms(camera, jp);
            if self.fsr_enabled
                && let Some(fsr) = self.fsr.as_mut()
            {
                fsr.update(camera, jp, dt, reset, frame);
            }
        }

        // Frame warp decides its path now, before anything is recorded: it
        // needs a scene, warp on, and a latch. The latch is also peeked
        // here (a pure snapshot; it is sampled again at the latch point) so
        // a latch answering None keeps this frame's single submission. The
        // projection and the velocity-relative previous view-projection ride
        // along for the late params write.
        let answering = scene_enabled && self.view_latch_answering();
        let warp_path = answering && self.frame_warp_settings.is_some();
        let fg_path = answering && self.frame_gen_settings.is_some() && self.frame_gen_supported();
        // Both split paths defer the swapchain transition to the late
        // command buffer.
        let warp_path = warp_path || fg_path;
        let projection = curr_view_projection * camera.view().inverse();
        let prev_view_projection = if reset {
            curr_view_projection
        } else {
            self.prev_view_projection
        };

        let mark = Instant::now();
        unsafe {
            device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
        }

        // This slot's six queries are reset before anything is timestamped, and
        // the shadow bracket opens here, ahead of the cascades.
        if self.ctx.timestamp_valid_bits() > 0 {
            unsafe {
                self.pass_timer.begin(&device, cmd, frame);
                device.cmd_reset_query_pool(cmd, self.gpu_pool, frame as u32 * 6, 6);
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.gpu_pool,
                    frame as u32 * 6 + 4,
                );
            }
        }
        Ok(FrameRecord {
            device,
            frame,
            image_index,
            suboptimal,
            cmd,
            render_size,
            display_size,
            swapchain_extent,
            jp,
            dt,
            reset,
            curr_view_projection,
            jittered_view_projection,
            mark,
            occlusion_data,
            occlusion_meta: None,
            cloud_shadow: None,
            scene_enabled,
            scene_viewport: vk::Viewport::default(),
            scene_scissor: vk::Rect2D::default(),
            scissor: vk::Rect2D::default(),
            swap_viewport: vk::Viewport::default(),
            swap_scissor: vk::Rect2D::default(),
            swapchain_image: vk::Image::null(),
            swapchain_view: vk::ImageView::null(),
            direct: false,
            target_view: vk::ImageView::null(),
            target_size: (0, 0),
            target_layout: vk::ImageLayout::GENERAL,
            target_viewport: vk::Viewport::default(),
            target_scissor: vk::Rect2D::default(),
            scene_pipeline: vk::Pipeline::null(),
            scene_layout: vk::PipelineLayout::null(),
            scene_set: vk::DescriptorSet::null(),
            pulling: None,
            frame_id: 0,
            warp_path,
            fg_path,
            fg_slot: 0,
            fg_cycle: 0,
            fg_seq: 0,
            projection,
            prev_view_projection,
            scene_pass_begun: false,
            visible: 0,
            blit_source: (vk::Image::null(), vk::ImageView::null()),
        })
    }
}
