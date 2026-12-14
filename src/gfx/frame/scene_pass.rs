//! The scene pass: its viewport and scissor, the swapchain image
//! transition, and the main draw.

use super::super::pipeline::{attachment, depth_attachment, make_viewport, scene_region};
use super::super::vulkan;
use super::super::{DrawCtx, Renderer, ScenePass};
use super::{FrameRecord, SceneRequest};
use crate::camera::Camera;
use ash::vk;

impl Renderer {
    /// Swapchain image: undefined -> color attachment (the blit overwrites
    /// every pixel, so the previous contents do not matter). The image was
    /// acquired by `image_available`, which the submit carrying this waits
    /// on at COLOR_ATTACHMENT_OUTPUT. The transition must be ordered after
    /// that wait, so its source stage has to include that stage;
    /// TOP_OF_PIPE runs before the wait (SYNC-HAZARD-WRITE-AFTER-READ vs
    /// vkAcquireNextImageKHR).
    pub(super) fn record_swapchain_transition(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        swapchain_image: vk::Image,
    ) {
        unsafe {
            vulkan::image_barrier(
                device,
                cmd,
                swapchain_image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::empty(),
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::ImageAspectFlags::COLOR,
            );
        }
    }

    /// The scene viewport and scissor, the swapchain image transition, and
    /// the main scene pass. The regions and targets the later stages draw
    /// into are kept on the record.
    pub(super) fn scene_pass(
        &mut self,
        record: &mut FrameRecord,
        camera: &Camera,
        scene_rect: Option<crate::ui::Rect>,
        scene: Option<&SceneRequest<'_>>,
        draw: &mut dyn FnMut(&mut DrawCtx<'_>) -> usize,
    ) {
        let device = record.device.clone();
        let frame = record.frame;
        let image_index = record.image_index;
        let cmd = record.cmd;
        let render_size = record.render_size;
        let display_size = record.display_size;
        let swapchain_extent = record.swapchain_extent;
        let jp = record.jp;
        let scene_enabled = record.scene_enabled;
        let dt = record.dt;
        let reset = record.reset;
        let occlusion_data = record.occlusion_data.clone();
        // The scene owns one region of the render target - the app's viewport.
        // Outside it are its panels, which are drawn later at display
        // resolution: shading those pixels would be work nobody sees. The
        // render area stays the whole target so every pixel is still cleared;
        // only the scissor is narrowed.
        let (scene_viewport, scene_scissor) = scene_region(scene_rect, render_size, display_size);
        let scissor = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: render_size.0,
                height: render_size.1,
            },
        };
        let swap_viewport = make_viewport(swapchain_extent);
        let swap_scissor = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: swapchain_extent.0,
                height: swapchain_extent.1,
            },
        };

        // Swapchain image: undefined -> color attachment (the blit overwrites
        // every pixel, so the previous contents do not matter). On the
        // frame-warp path the transition is deferred to the late command
        // buffer, which waits `image_available`; the scene half must not
        // touch the swapchain image.
        let swapchain_image = self.swapchain.images[image_index as usize];
        let swapchain_view = self.swapchain.views[image_index as usize];
        if !record.warp_path {
            self.record_swapchain_transition(&device, cmd, swapchain_image);
        }

        // Direct composition: the blit and UI passes draw into the swapchain
        // image itself, and no present pass runs. Otherwise they draw into the
        // composed display image, which the present pass then copies out.
        let direct = !self.needs_display();
        let (target_view, target_size, target_layout) = if direct {
            (
                swapchain_view,
                swapchain_extent,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            )
        } else {
            (self.display.view, display_size, vk::ImageLayout::GENERAL)
        };
        let target_viewport = make_viewport(target_size);
        let target_scissor = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: target_size.0,
                height: target_size.1,
            },
        };
        record.scene_viewport = scene_viewport;
        record.scene_scissor = scene_scissor;
        record.scissor = scissor;
        record.swap_viewport = swap_viewport;
        record.swap_scissor = swap_scissor;
        record.swapchain_image = swapchain_image;
        record.swapchain_view = swapchain_view;
        record.direct = direct;
        record.target_view = target_view;
        record.target_size = target_size;
        record.target_layout = target_layout;
        record.target_viewport = target_viewport;
        record.target_scissor = target_scissor;

        // --- Scene pass ---
        let scene_pipeline = if scene_enabled {
            if self.ctx.timestamp_valid_bits() > 0 {
                unsafe {
                    // Closes the shadow bracket opened before the cascades and
                    // opens the scene bracket.
                    device.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        self.gpu_pool,
                        frame as u32 * 6 + 5,
                    );
                    device.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        self.gpu_pool,
                        frame as u32 * 6,
                    );
                }
            }
            self.ensure_scene_pipeline()
        } else {
            vk::Pipeline::null()
        };
        let scene_layout = self.scene_layout;
        let scene_set = self.scene_sets[frame];
        let pulling = self.pulling.map(|(pipeline, layout, _)| (pipeline, layout));
        let frame_id = self.frame_id;
        let already_ready = self.targets_ready;
        record.scene_pipeline = scene_pipeline;
        record.scene_layout = scene_layout;
        record.scene_set = scene_set;
        record.pulling = pulling;
        record.frame_id = frame_id;
        let mut scene_pass_begun = false;

        let begin_scene = |this: &mut Self, begun: &mut bool| {
            if *begun {
                return;
            }
            *begun = true;
            if !this.targets_ready {
                this.ensure_scene_targets();
                if this.temporal
                    && let Some(fsr) = this.fsr.as_mut()
                {
                    fsr.update(camera, jp, dt, reset, frame);
                }
            }
            let color = attachment(
                this.targets.color.view,
                vk::AttachmentLoadOp::CLEAR,
                [0.48, 0.69, 0.89, 1.0],
            );
            let velocity = attachment(
                this.targets.velocity.view,
                vk::AttachmentLoadOp::CLEAR,
                [0.0, 0.0, 0.0, 0.0],
            );
            let surface = attachment(
                this.targets.surface.view,
                vk::AttachmentLoadOp::CLEAR,
                [0.0, 0.0, 0.0, 0.0],
            );
            let colors = [color, velocity, surface];
            let depth = depth_attachment(this.targets.depth.view, 1.0);
            let info = vk::RenderingInfo::default()
                .render_area(scissor)
                .layer_count(1)
                .color_attachments(&colors)
                .depth_attachment(&depth);
            unsafe {
                device.cmd_begin_rendering(cmd, &info);
                device.cmd_set_viewport(cmd, 0, &[scene_viewport]);
                device.cmd_set_scissor(cmd, 0, &[scene_scissor]);
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, scene_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    scene_layout,
                    0,
                    &[scene_set],
                    &[],
                );
            }
        };

        self.pass_timer.mark(&device, cmd, frame, "scene pass");

        let visible = if scene_enabled {
            if already_ready {
                begin_scene(self, &mut scene_pass_begun);
            }
            let mut starter = || {
                begin_scene(self, &mut scene_pass_begun);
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
                starter: std::cell::RefCell::new(if already_ready {
                    None
                } else {
                    Some(&mut starter)
                }),
                pass: ScenePass::Main,
                has_transparent: scene.is_some(),
                view_proj: camera
                    .jittered_view_projection(jp, [render_size.0 as f32, render_size.1 as f32]),
                occlusion: occlusion_data.as_deref(),
            };
            let visible = draw(&mut ctx);
            let _ = ctx.starter.borrow_mut().take();
            // An explicit `render_scene` owns an empty scene too: initialize
            // targets for sky/cloud/fog and post work. A legacy `render_ui`
            // call with an empty scene closure must remain UI-only and avoid
            // lazily creating 3D targets on its first frame.
            if !scene_pass_begun && scene.is_some() {
                begin_scene(self, &mut scene_pass_begun);
            }
            if scene_pass_begun {
                unsafe { device.cmd_end_rendering(cmd) };
            }
            visible
        } else {
            0
        };
        if scene_enabled && self.ctx.timestamp_valid_bits() > 0 {
            unsafe {
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.gpu_pool,
                    frame as u32 * 6 + 1,
                );
                // The post work starts where the scene pass ends.
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.gpu_pool,
                    frame as u32 * 6 + 2,
                );
            }
        }
        record.scene_pass_begun = scene_pass_begun;
        record.visible = visible;
    }
}
