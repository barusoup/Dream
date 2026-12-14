//! Frame warp: re-projects a finished, anti-aliased frame to a newer camera
//! just before it is displayed (late latch), and extrapolates object motion
//! for generated frames. See `warp.wgsl` for the algorithm.
//!
//! One compute pass at the blit source's resolution, built on [`PostPass`].
//! It reads the anti-aliased colour, the scene depth and velocity and the
//! previous warped output, and writes the new output (ping-ponged between two
//! images, so the previous output stays readable as the disocclusion and
//! edge history). The output's alpha is the warp confidence: 1 where the
//! fixed-point search converged, 0 in disocclusions and off-screen fills.

use super::post::{BindKind, PostPass, create_general_image, host_uniform_slots};
use super::vulkan::{GpuBuffer, GpuContext, GpuImage};
use crate::render::FrameWarpSettings;
use ash::vk;
use glam::Mat4;
use std::sync::Arc;

const WARP_WGSL: &str = include_str!("warp.wgsl");
const OUTPUT_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const PARAMS_SIZE: u64 = std::mem::size_of::<WarpParams>() as u64;

/// CPU mirror of `WarpParams` in `warp.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct WarpParams {
    out_size: [f32; 4],
    depth_size: [f32; 4],
    jitter: [f32; 4],
    src_clip_from_world: [[f32; 4]; 4],
    src_world_from_clip: [[f32; 4]; 4],
    src_prev_clip_from_world: [[f32; 4]; 4],
    dst_clip_from_world: [[f32; 4]; 4],
    dst_world_from_clip: [[f32; 4]; 4],
    hist_clip_from_world: [[f32; 4]; 4],
    params: [f32; 4],
    fill: [f32; 4],
}

/// The scene images the warp reads, as sampled views in `GENERAL` layout.
pub(crate) struct WarpInputs {
    /// The anti-aliased colour (the blit source without the warp).
    pub color: vk::ImageView,
    /// Resolution of `color`; the output matches it.
    pub color_size: (u32, u32),
    /// Depth aspect of the scene depth target (render resolution).
    pub depth: vk::ImageView,
    /// Scene velocity (render resolution).
    pub velocity: vk::ImageView,
    /// Resolution of `depth` and `velocity`.
    pub depth_size: (u32, u32),
    /// Jitter the scene was drawn with, in render texels.
    pub jitter: [f32; 2],
}

/// Cameras of one warp: what was rendered, and where to show it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WarpCameras {
    /// The unjittered view-projection the frame was rendered with.
    pub rendered: Mat4,
    /// The view-projection the velocity buffer is relative to (the previous
    /// frame's unjittered view-projection).
    pub rendered_prev: Mat4,
    /// The view-projection to display the frame from.
    pub latched: Mat4,
    /// Frames of object motion to extrapolate: 0 for a camera-only late latch,
    /// a fraction of a frame interval for a generated frame.
    pub extrapolate: f32,
}

/// Warp resources for one output size. Rebuilt when the size changes.
pub(crate) struct FrameWarp {
    ctx: Arc<GpuContext>,
    pass: PostPass,
    outputs: [GpuImage; 2],
    /// Output index the next record writes; the other one is the history.
    write: usize,
    /// The latched view-projection of the history image, once one exists.
    history_camera: Option<Mat4>,
    sampler: vk::Sampler,
    params: Vec<GpuBuffer>,
    size: (u32, u32),
}

impl FrameWarp {
    pub(crate) fn new(ctx: &Arc<GpuContext>, size: (u32, u32)) -> Self {
        let size = (size.0.max(1), size.1.max(1));
        let kinds = [
            BindKind::Uniform,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampler,
            BindKind::Storage(OUTPUT_FORMAT),
        ];
        let pass = PostPass::new(ctx, "frame warp", WARP_WGSL, c"main", &kinds);
        let outputs = [
            create_general_image(ctx, "frame warp output 0", size, OUTPUT_FORMAT),
            create_general_image(ctx, "frame warp output 1", size, OUTPUT_FORMAT),
        ];
        Self {
            ctx: Arc::clone(ctx),
            pass,
            outputs,
            write: 0,
            history_camera: None,
            sampler: ctx.create_sampler("frame warp sampler"),
            params: host_uniform_slots(ctx, "frame warp params", PARAMS_SIZE),
            size,
        }
    }

    pub(crate) fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Forget the history (camera cut, resize, settings change).
    pub(crate) fn reset(&mut self) {
        self.history_camera = None;
    }

    /// Record the warp for `slot`. Returns the image and view to blit from.
    /// The caller has made the colour, depth and velocity writes visible to
    /// compute reads (the post chain's barriers do).
    pub(crate) fn record(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        inputs: &WarpInputs,
        cameras: &WarpCameras,
        settings: &FrameWarpSettings,
    ) -> (vk::Image, vk::ImageView) {
        let settings = settings.sanitised();
        let (w, h) = self.size;
        let (dw, dh) = (inputs.depth_size.0.max(1), inputs.depth_size.1.max(1));
        let history_valid = self.history_camera.is_some();
        let params = WarpParams {
            out_size: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
            depth_size: [dw as f32, dh as f32, 1.0 / dw as f32, 1.0 / dh as f32],
            jitter: [inputs.jitter[0], inputs.jitter[1], 0.0, 0.0],
            src_clip_from_world: cameras.rendered.to_cols_array_2d(),
            src_world_from_clip: cameras.rendered.inverse().to_cols_array_2d(),
            src_prev_clip_from_world: cameras.rendered_prev.to_cols_array_2d(),
            dst_clip_from_world: cameras.latched.to_cols_array_2d(),
            dst_world_from_clip: cameras.latched.inverse().to_cols_array_2d(),
            hist_clip_from_world: self
                .history_camera
                .unwrap_or(cameras.latched)
                .to_cols_array_2d(),
            params: [
                cameras.extrapolate,
                if history_valid { 1.0 } else { 0.0 },
                settings.iterations as f32,
                settings.tolerance_px,
            ],
            fill: [
                settings.history_fill,
                if settings.debug_holes { 1.0 } else { 0.0 },
                settings.depth_search_texels,
                0.0,
            ],
        };
        let slots = self.params.len();
        self.params[slot % slots].write(0, bytemuck::bytes_of(&params));

        let write = self.write;
        let read = 1 - write;
        self.write = read;
        let slot_params = &self.params[slot % slots];
        self.pass.bind_uniform(slot, 0, slot_params, PARAMS_SIZE);
        self.pass.bind_sampled(slot, 1, inputs.color);
        self.pass.bind_sampled(slot, 2, inputs.depth);
        self.pass.bind_sampled(slot, 3, inputs.velocity);
        self.pass.bind_sampled(slot, 4, self.outputs[read].view);
        self.pass.bind_sampler(slot, 5, self.sampler);
        self.pass
            .bind_storage(slot, 6, self.outputs[write].view, OUTPUT_FORMAT);
        self.pass.dispatch(cmd, slot, w, h);
        self.history_camera = Some(cameras.latched);
        (self.outputs[write].image, self.outputs[write].view)
    }
}

impl Drop for FrameWarp {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device().device_wait_idle();
            self.ctx.device().destroy_sampler(self.sampler, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_warp_params_block_matches_wgsl_layout() {
        // Three vec4s, six mat4x4s, two vec4s, all 16-byte aligned.
        assert_eq!(std::mem::size_of::<WarpParams>(), 3 * 16 + 6 * 64 + 2 * 16);
        assert_eq!(std::mem::offset_of!(WarpParams, src_clip_from_world), 48);
        assert_eq!(std::mem::offset_of!(WarpParams, params), 48 + 6 * 64);
        assert_eq!(std::mem::offset_of!(WarpParams, fill), 48 + 6 * 64 + 16);
    }
}
