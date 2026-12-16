//! Composition: the blit of the post chain's output, the UI overlay, the
//! present pass, then submit, present and the frame bookkeeping.
//!
//! Frame warp splits this in two: the scene half (already recorded into the
//! slot's command buffer) is submitted alone, the late half (warp dispatch,
//! this tail) is recorded into the slot's second buffer before the CPU
//! waits for the scene fence, latches the newest camera and submits it.

use super::super::pipeline::{attachment_in, general_barrier, map_surface_error};
use super::super::vulkan;
use super::super::warp::{FrameWarp, WarpCameras, WarpInputs};
use super::super::{Renderer, SurfaceError};
use super::{BlitPush, FrameRecord};
use ash::vk;
use std::time::{Duration, Instant};

/// How long the latch waits for the scene half before latching anyway. The
/// late buffer queues behind the scene half, so ordering still holds on a
/// timeout; the wait only decides how fresh the latch sample is.
const LATCH_WAIT_TIMEOUT: Duration = Duration::from_millis(100);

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
        let warp_final = record.warp_path
            && record.scene_enabled
            && record.scene_pass_begun
            && self.targets_ready
            && self.frame_warp_settings.is_some()
            && self.view_latch_set();
        let fg_final = record.fg_path
            && record.scene_enabled
            && record.scene_pass_begun
            && self.targets_ready
            && self.frame_gen_settings.is_some();
        if warp_final || fg_final {
            return self.compose_split(record, ui, warp_final, fg_final);
        }
        let device = record.device.clone();
        let frame = record.frame;
        let cmd = record.cmd;
        if record.warp_path {
            // The swapchain transition was deferred for a warp that did not
            // happen (no scene pass began); record it now, ahead of the
            // blit, in this single submission.
            self.record_swapchain_transition(&device, cmd, record.swapchain_image);
        }
        self.record_compose_tail(record, ui, cmd, false);
        let serial = unsafe {
            device
                .end_command_buffer(cmd)
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
            self.phases.record_us = record.mark.elapsed().as_secs_f32() * 1e6;

            let wait_semaphores = [self.image_available[frame]];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            // Keyed by swapchain image, not frame slot: see `Renderer::render_finished`
            // (VUID-vkQueueSubmit-pSignalSemaphores-00067).
            let signal_semaphores = [self.render_finished[record.image_index as usize]];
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
            serial
        };
        self.present_and_bookkeep(record, serial)
    }

    /// The two-submission split path (frame warp and/or frame generation):
    /// submit the recorded scene half,
    /// record the late half (head barrier, warp dispatch, swapchain
    /// transition, then the compose tail) before waiting, wait the scene
    /// fence, latch the newest camera, write the warp params and submit
    /// the late half behind the scene half.
    fn compose_split(
        &mut self,
        record: &mut FrameRecord,
        ui: Option<&crate::ui::draw::UiFrame>,
        do_warp: bool,
        do_fg_init: bool,
    ) -> Result<usize, SurfaceError> {
        let device = record.device.clone();
        let frame = record.frame;
        let image_index = record.image_index;
        let cmd = record.cmd;
        let cmd_b = self.cmd_late[frame];
        let settings = self.frame_warp_settings.unwrap_or_default();
        let do_fg = do_fg_init && self.ensure_frame_gen_presenter();
        let (_fg_seq, fg_slot, fg_cycle) = if do_fg {
            let reserved = self.frame_gen_reserve_seq().expect("presenter ensured");
            record.fg_seq = reserved.0;
            record.fg_slot = reserved.1;
            record.fg_cycle = reserved.2;
            reserved
        } else {
            (0, 0, 0)
        };
        // Warp resources at the blit-source size, rebuilt on size change
        // (the drop waits the GPU idle, so this precedes the scene submit).
        let color_size = if self.temporal && self.targets_ready {
            record.display_size
        } else {
            record.render_size
        };
        if do_warp
            && self
                .frame_warp
                .as_ref()
                .is_none_or(|warp| warp.size() != color_size)
        {
            self.frame_warp = Some(FrameWarp::new(&self.ctx, color_size));
        }
        let inputs = WarpInputs {
            color: record.blit_source.1,
            color_size,
            depth: self.targets.depth.view,
            velocity: self.targets.velocity.view,
            depth_size: record.render_size,
            jitter: record.jp,
        };

        // The pass timer's "latch gap" spans the end of the scene half to
        // the start of the late half: the GPU idles there while the CPU
        // sees the fence, latches and submits. Without this mark the gap
        // would be billed to the last post pass.
        self.pass_timer.mark(&device, cmd, frame, "latch gap");

        // Submit the scene half alone: no swapchain image, no wait on
        // `image_available`, its own fence.
        let serial_a = unsafe {
            device
                .end_command_buffer(cmd)
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
            device
                .reset_fences(&[self.scene_done[frame]])
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
            let cmds = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            self.ctx
                .try_submit_tracked(&submit, self.scene_done[frame])
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?
        };

        // Frame generation: the snapshot copies ride their own tiny
        // submission queued behind the scene half (same queue, so the
        // targets are complete when it runs). Only this submission
        // waits the slot's previous `free`; the scene half never does,
        // so a slow presenter cannot stall scene GPU work.
        if do_fg {
            let cmd_copy = self.cmd_copy[frame];
            unsafe {
                device
                    .begin_command_buffer(
                        cmd_copy,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
                self.record_snapshot_copy(
                    cmd_copy,
                    fg_slot,
                    record.blit_source.0,
                    color_size,
                    record.render_size,
                );
                device
                    .end_command_buffer(cmd_copy)
                    .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
            }
            let handle = self.frame_gen.as_ref().expect("presenter ensured");
            let waits = [vk::SemaphoreSubmitInfo::default()
                .semaphore(handle.shared.ring.free[fg_slot])
                .value(fg_cycle.saturating_sub(1))
                .stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .device_index(0)];
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(handle.shared.ring.ready[fg_slot])
                .value(fg_cycle)
                .stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .device_index(0)];
            let infos = [vk::CommandBufferSubmitInfo::default()
                .command_buffer(cmd_copy)
                .device_mask(0)];
            let copy_submit = vk::SubmitInfo2::default()
                .command_buffer_infos(&infos)
                .wait_semaphore_infos(&waits)
                .signal_semaphore_infos(&signals);
            self.ctx
                .try_submit_tracked2(&copy_submit, vk::Fence::null())
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
            self.fg_pending_ui = Some((fg_slot, fg_cycle));
        }

        // Record the late half completely before waiting, so only the
        // uniform write remains after the latch.
        unsafe {
            device
                .begin_command_buffer(
                    cmd_b,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
        }
        // Head barrier: the scene half is an earlier submission on this
        // queue (in its first synchronization scope by submission order);
        // publish its compute writes to the warp's compute reads and to the
        // blit's fragment reads. The warp dispatch's own pre-barrier covers
        // the compute side as well.
        {
            let memory = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd_b,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &memory,
                    &[],
                    &[],
                );
            }
        }
        if do_warp {
            self.pass_timer.mark(&device, cmd_b, frame, "frame warp");
            let warped = self
                .frame_warp
                .as_mut()
                .expect("warp resources just ensured")
                .record_dispatch(cmd_b, frame, &inputs);
            record.blit_source = warped;
        }
        // The swapchain transition waits for `image_available`; recorded
        // after the warp so the warp runs while the image is still being
        // acquired (the dispatch's ALL_COMMANDS pre-barrier would otherwise
        // chain it behind that wait).
        self.record_swapchain_transition(&device, cmd_b, record.swapchain_image);
        self.record_compose_tail(record, ui, cmd_b, do_fg);
        unsafe {
            device
                .end_command_buffer(cmd_b)
                .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
        }
        self.phases.record_us = record.mark.elapsed().as_secs_f32() * 1e6;

        // Wait for the scene GPU work, then latch the newest camera. On a
        // timeout (or a latch answering None) latch immediately/show the
        // frame as rendered; the late buffer still queues behind the scene
        // half, so it reads the finished buffers either way.
        let mut latch_mark = Instant::now();
        if do_warp {
            let wait_start = Instant::now();
            let waited = unsafe {
                device.wait_for_fences(
                    &[self.scene_done[frame]],
                    true,
                    LATCH_WAIT_TIMEOUT.as_nanos() as u64,
                )
            }
            .is_ok();
            if waited {
                self.ctx.confirm_completed(serial_a);
            }
            self.phases.latch_wait_us = wait_start.elapsed().as_secs_f32() * 1e6;
            latch_mark = Instant::now();
            let latched_view = self.view_latch_latest();
            let latched = match latched_view {
                Some(view) => record.projection * view,
                None => record.curr_view_projection,
            };
            let cameras = WarpCameras {
                rendered: record.curr_view_projection,
                rendered_prev: record.prev_view_projection,
                latched,
                extrapolate: settings.object_extrapolation,
                tint_generated: false,
            };
            self.frame_warp
                .as_mut()
                .expect("warp resources just ensured")
                .write_params(frame, &cameras, &settings);
        }

        let serial = {
            let mark = Instant::now();
            let serial = if do_fg {
                // Signals the UI-layer timeline as well as the usual
                // per-image render-finished semaphore.
                let handle = self.frame_gen.as_ref().expect("presenter ensured");
                let waits = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.image_available[frame])
                    .value(0)
                    .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .device_index(0)];
                let signals = [
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(self.render_finished[image_index as usize])
                        .value(0)
                        .stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                        .device_index(0),
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(handle.shared.ring.ui_ready[fg_slot])
                        .value(fg_cycle)
                        .stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                        .device_index(0),
                ];
                let infos = [vk::CommandBufferSubmitInfo::default()
                    .command_buffer(cmd_b)
                    .device_mask(0)];
                let submit = vk::SubmitInfo2::default()
                    .command_buffer_infos(&infos)
                    .wait_semaphore_infos(&waits)
                    .signal_semaphore_infos(&signals);
                let serial = self
                    .ctx
                    .try_submit_tracked2(&submit, self.in_flight[frame])
                    .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?;
                self.fg_pending_ui = None;
                serial
            } else {
                let wait_semaphores = [self.image_available[frame]];
                // Only COLOR_ATTACHMENT_OUTPUT: the warp reads offscreen targets
                // from the scene half and must not wait for the image (the
                // NVIDIA driver also faulted on an added COMPUTE_SHADER wait
                // stage here).
                let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
                let signal_semaphores = [self.render_finished[image_index as usize]];
                let cmds = [cmd_b];
                let submit = vk::SubmitInfo::default()
                    .wait_semaphores(&wait_semaphores)
                    .wait_dst_stage_mask(&wait_stages)
                    .command_buffers(&cmds)
                    .signal_semaphores(&signal_semaphores);
                self.ctx
                    .try_submit_tracked(&submit, self.in_flight[frame])
                    .map_err(|_| self.frame_abort(frame, SurfaceError::Other))?
            };
            self.phases.submit_us = mark.elapsed().as_secs_f32() * 1e6;
            serial
        };
        self.phases.latch_to_submit_us = latch_mark.elapsed().as_secs_f32() * 1e6;
        let result = self.present_and_bookkeep(record, serial);
        if do_fg && result.is_ok() {
            let dt = record.dt.clamp(0.001, 0.1);
            self.fg_real_dt = self.fg_real_dt * 0.8 + dt * 0.2;
            self.publish_frame_gen(record, color_size, self.fg_real_dt, ui.is_some());
        }
        result
    }

    /// The post-work end timestamp, the blit, the UI overlay and the
    /// present pass, ending with the swapchain image's transition to
    /// PRESENT_SRC. Recorded into `cmd` (the only buffer, or the late one
    /// on the warp path); the caller ends and submits it.
    fn record_compose_tail(
        &mut self,
        record: &FrameRecord,
        ui: Option<&crate::ui::draw::UiFrame>,
        cmd: vk::CommandBuffer,
        fg_ui: bool,
    ) {
        let device = record.device.clone();
        let frame = record.frame;
        let scene_enabled = record.scene_enabled;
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
            if fg_ui {
                // Frame generation: render the UI into the snapshot's
                // layer image (transparent clear) and composite it over
                // the target; the presenter reuses the same layer.
                let target_image = if !direct {
                    self.display.image
                } else if self.swapchain.supports_transfer_src() {
                    swapchain_image
                } else {
                    vk::Image::null()
                };
                let ui_view = self
                    .frame_gen_ui_view(record.fg_slot)
                    .expect("fg presenter ensured");
                self.ui.record_in_layout_with_clear(
                    cmd,
                    frame,
                    target_image,
                    ui_view,
                    record.display_size,
                    ui,
                    vk::ImageLayout::GENERAL,
                    Some([0.0, 0.0, 0.0, 0.0]),
                );
                self.record_frame_gen_blend(
                    cmd,
                    frame,
                    record.fg_slot,
                    target_view,
                    target_layout,
                    target_size,
                );
            } else {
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
        }
    }

    /// Bookkeeping for a frame whose submission carrying `serial` entered
    /// the queue, then the present and the next-acquire request. A failed
    /// present reports before the acquire request and the scene-time
    /// advance, exactly as the single-submission path always has.
    fn present_and_bookkeep(
        &mut self,
        record: &mut FrameRecord,
        serial: u64,
    ) -> Result<usize, SurfaceError> {
        let frame = record.frame;
        let image_index = record.image_index;
        let dt = record.dt;
        let curr_view_projection = record.curr_view_projection;
        let suboptimal = record.suboptimal;
        let visible = record.visible;
        let scene_enabled = record.scene_enabled;
        self.frame_serials[frame] = serial;
        self.scene_recorded[frame] = record.scene_pass_begun;
        self.occlusion_pending[frame] = record.occlusion_meta.take();
        // The submitted frame owns this id now; a failed present below
        // must not reuse it for slot bookkeeping.
        self.frame_id += 1;
        self.frame = (frame + 1) % self.ctx.max_frames_in_flight();

        let signal_semaphores = [self.render_finished[image_index as usize]];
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
            let presented = unsafe {
                self.ctx
                    .swapchain_loader
                    .queue_present(self.ctx.queue(), &present)
            }
            .map_err(map_surface_error);
            self.phases.present_us = mark.elapsed().as_secs_f32() * 1e6;
            // The present was attempted (went out, or the engine dropped
            // it as outdated): the image is no longer this slot's to
            // return on abort, whatever the outcome.
            self.frame_images[frame] = None;
            presented?;
        }
        self.frame_gen_record_real_present();
        // Request the next acquire only AFTER presenting. The image this
        // frame just presented is what frees the swapchain image the next
        // acquire needs: requesting earlier over-commits the pool (this
        // frame still holds its recording image, the presentation engine
        // holds the queued ones) and the acquire then throttles to the
        // compositor's latch cadence, dragging the whole loop with it.
        // The request still resolves on the worker while the app runs its
        // next update.
        self.request_acquire();

        if scene_enabled {
            self.scene_time += f64::from(dt) * f64::from(self.scene_time_scale);
            self.prev_view_projection = curr_view_projection;
            self.prev_jittered_view_projection = record.jittered_view_projection;
            self.prev_jitter = record.jp;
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
