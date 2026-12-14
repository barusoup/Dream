//! Composition: the blit of the post chain's output, the UI overlay, the
//! present pass, then submit, present and the frame bookkeeping.

use super::super::pipeline::{attachment_in, general_barrier, map_surface_error};
use super::super::vulkan;
use super::super::{Renderer, SurfaceError};
use super::{BlitPush, FrameRecord};
use ash::vk;
use std::time::Instant;

impl Renderer {
    /// The blit pass, the UI overlay and the present pass, then the end of
    /// the command buffer, the submit, the present and the bookkeeping.
    /// The `Err` paths are the frame's own: an aborted end or submit, a
    /// failed present, or a suboptimal acquire.
    pub(super) fn compose(
        &mut self,
        record: &mut FrameRecord,
        ui: Option<&crate::ui::draw::UiFrame>,
    ) -> Result<usize, SurfaceError> {
        let device = record.device.clone();
        let frame = record.frame;
        let image_index = record.image_index;
        let cmd = record.cmd;
        let mark = record.mark;
        let scene_enabled = record.scene_enabled;
        let scene_pass_begun = record.scene_pass_begun;
        let display_size = record.display_size;
        let swapchain_image = record.swapchain_image;
        let swapchain_view = record.swapchain_view;
        let direct = record.direct;
        let target_view = record.target_view;
        let target_size = record.target_size;
        let target_layout = record.target_layout;
        let target_viewport = record.target_viewport;
        let target_scissor = record.target_scissor;
        let swap_viewport = record.swap_viewport;
        let swap_scissor = record.swap_scissor;
        let dt = record.dt;
        let curr_view_projection = record.curr_view_projection;
        let suboptimal = record.suboptimal;
        let visible = record.visible;
        // The post work ends where the blit starts.
        if self.ctx.timestamp_valid_bits() > 0 {
            unsafe {
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.gpu_pool,
                    frame as u32 * 6 + 3,
                );
            }
        }

        self.pass_timer.mark(&device, cmd, frame, "blit");

        // --- Blit pass + UI overlay ---
        // When there is no scene pass and we have a UI frame, merge the
        // opaque clear directly into the UI rendering scope instead of paying
        // an extra empty clear pass and synchronization barrier.
        if scene_enabled || ui.is_none() {
            let blit_pipeline = if scene_enabled {
                self.ensure_blit_pipeline()
            } else {
                vk::Pipeline::null()
            };
            let load = if scene_enabled {
                vk::AttachmentLoadOp::DONT_CARE
            } else {
                vk::AttachmentLoadOp::CLEAR
            };
            let color = attachment_in(target_view, target_layout, load, [0.0, 0.0, 0.0, 1.0]);
            let info = vk::RenderingInfo::default()
                .render_area(target_scissor)
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&color));
            unsafe {
                device.cmd_begin_rendering(cmd, &info);
                device.cmd_set_viewport(cmd, 0, &[target_viewport]);
                device.cmd_set_scissor(cmd, 0, &[target_scissor]);
                if scene_enabled {
                    // This slot's set is free: its fence has been waited.
                    self.bind_blit_source(frame, record.blit_source.1);
                    let push = BlitPush::from_settings(&self.render_settings);
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, blit_pipeline);
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.blit_layout,
                        0,
                        &[self.blit_sets[frame]],
                        &[],
                    );
                    device.cmd_push_constants(
                        cmd,
                        self.blit_layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    device.cmd_draw(cmd, 3, 1, 0, 0);
                }
                device.cmd_end_rendering(cmd);
            }
        }

        self.pass_timer.mark(&device, cmd, frame, "ui");

        // --- UI overlay (display resolution, over the target) ---
        if let Some(ui) = ui {
            if scene_enabled && direct {
                // The blit wrote the swapchain image that the UI pass loads
                // in its own rendering scope; order the two explicitly.
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    );
                unsafe {
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::DependencyFlags::empty(),
                        std::slice::from_ref(&barrier),
                        &[],
                        &[],
                    );
                }
            }
            // The glass backdrop copies the target, so hand the UI the image behind the view. A
            // direct frame whose swapchain cannot be blitted from passes null: the capture is skipped
            // and glass shows its last backdrop.
            let target_image = if !direct {
                self.display.image
            } else if self.swapchain.supports_transfer_src() {
                swapchain_image
            } else {
                vk::Image::null()
            };
            let clear = (!scene_enabled).then_some([0.0, 0.0, 0.0, 1.0]);
            self.ui.record_in_layout_with_clear(
                cmd,
                frame,
                target_image,
                target_view,
                target_size,
                ui,
                target_layout,
                clear,
            );
        }

        if !direct {
            let present_pipeline = self.ensure_present_pipeline();
            // The composed display image holds this frame now and becomes
            // readable for the present pass.
            self.display_written = true;
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[general_barrier(
                        self.display.image,
                        vk::ImageAspectFlags::COLOR,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    )],
                );
            }

            self.pass_timer.mark(&device, cmd, frame, "present");

            // --- Present pass (display image -> swapchain) ---
            // VUID-vkCmdBeginRendering-pRenderingInfo-09592: the attachment
            // layout must match the layout the image is actually in. The
            // swapchain image was moved to COLOR_ATTACHMENT_OPTIMAL above, so
            // declare that here rather than GENERAL.
            let color = attachment_in(
                swapchain_view,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::AttachmentLoadOp::DONT_CARE,
                [0.0, 0.0, 0.0, 1.0],
            );
            let info = vk::RenderingInfo::default()
                .render_area(swap_scissor)
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&color));
            unsafe {
                device.cmd_begin_rendering(cmd, &info);
                device.cmd_set_viewport(cmd, 0, &[swap_viewport]);
                device.cmd_set_scissor(cmd, 0, &[swap_scissor]);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, present_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.present_layout,
                    0,
                    &[self.present_set],
                    &[],
                );
                let crosshair = if self.show_crosshair { 1.0 } else { 0.0 };
                let push = [display_size.0 as f32, display_size.1 as f32, crosshair];
                device.cmd_push_constants(
                    cmd,
                    self.present_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_draw(cmd, 3, 1, 0, 0);
                device.cmd_end_rendering(cmd);
            }
        }

        unsafe {
            vulkan::image_barrier(
                &device,
                cmd,
                swapchain_image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::empty(),
                vk::ImageAspectFlags::COLOR,
            );
            device
                .end_command_buffer(cmd)
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
            self.phases.record_us = mark.elapsed().as_secs_f32() * 1e6;

            let wait_semaphores = [self.image_available[frame]];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            // Keyed by swapchain image, not frame slot: see `Renderer::render_finished`
            // (VUID-vkQueueSubmit-pSignalSemaphores-00067).
            let signal_semaphores = [self.render_finished[image_index as usize]];
            let cmds = [cmd];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(&wait_semaphores)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(&cmds)
                .signal_semaphores(&signal_semaphores);
            // A failed submit gets no serial; the frame's serial slot only
            // records submissions that actually entered the queue.
            let mark = Instant::now();
            let serial = self
                .ctx
                .try_submit_tracked(&submit, self.in_flight[frame])
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
            self.phases.submit_us = mark.elapsed().as_secs_f32() * 1e6;
            self.frame_serials[frame] = serial;
            self.scene_recorded[frame] = scene_pass_begun;
            self.occlusion_pending[frame] = record.occlusion_meta.take();
            // The submitted frame owns this id now; a failed present below
            // must not reuse it for slot bookkeeping.
            self.frame_id += 1;
            self.frame = (frame + 1) % self.ctx.max_frames_in_flight();

            let swapchains = [self.swapchain.swapchain];
            let indices = [image_index];
            let present = vk::PresentInfoKHR::default()
                .wait_semaphores(&signal_semaphores)
                .swapchains(&swapchains)
                .image_indices(&indices);
            // Present on the same queue must be serialized with submits so
            // the serial tracker mirrors real queue order.
            {
                let mark = Instant::now();
                let _queue = self.ctx.queue_lock.lock().unwrap();
                // Present reports the same resize/loss conditions as
                // acquire: `OUT_OF_DATE` means the surface moved on while
                // this frame was recorded, so callers must be able to resize
                // and retry rather than see an undiagnosable `Other`.
                self.ctx
                    .swapchain_loader
                    .queue_present(self.ctx.queue(), &present)
                    .map_err(map_surface_error)?;
                self.phases.present_us = mark.elapsed().as_secs_f32() * 1e6;
            }
            // Request the next acquire only AFTER presenting. The image this
            // frame just presented is what frees the swapchain image the next
            // acquire needs: requesting earlier over-commits the pool (this
            // frame still holds its recording image, the presentation engine
            // holds the queued ones) and the acquire then throttles to the
            // compositor's latch cadence, dragging the whole loop with it.
            // The request still resolves on the worker while the app runs its
            // next update.
            self.request_acquire();
        }

        if scene_enabled {
            self.scene_time += f64::from(dt) * f64::from(self.scene_time_scale);
            self.prev_view_projection = curr_view_projection;
            self.history_valid = true;
        } else {
            self.history_valid = false;
        }

        if suboptimal {
            Err(SurfaceError::Outdated)
        } else {
            Ok(visible)
        }
    }
}
