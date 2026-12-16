//! Dream Super Resolution (`AaMode::Dsr`).
//!
//! Two compute passes at display resolution:
//!
//! - **Resolve** (`dsr_resolve.wgsl`) reconstructs each display pixel with a
//!   smooth Gaussian over a 4x4 neighbourhood of jittered render texels (no
//!   spatial depth rejection; silhouettes blend into coverage AA). It
//!   reprojects display-resolution history with the nearest-depth scene
//!   velocity, clips history to a YCoCg variance box, rejects stale history
//!   via mismatch and box-edge trust, and blends in luminance-compressed space
//!   with a running sample count. History alpha carries linear depth for the
//!   next frame's disocclusion test.
//! - **Sharpen** (`dsr_sharpen.wgsl`) applies contrast-adaptive sharpening to
//!   the resolved image; it never writes back into the history.
//!
//! DSR renders the scene at the upscale preset's scale, like FSR 3.1, and is
//! built only while `aa_mode` is `Dsr` (or when DRR asks for the final
//! upscale).

use super::post::{BindKind, PostPass, create_general_image, host_uniform_slots};
use super::vulkan::{GpuBuffer, GpuContext, GpuImage};
use ash::vk;
use std::sync::Arc;

const RESOLVE_WGSL: &str = include_str!("dsr_resolve.wgsl");
const SHARPEN_WGSL: &str = include_str!("dsr_sharpen.wgsl");
const HISTORY_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const PARAMS_SIZE: u64 = std::mem::size_of::<DsrParams>() as u64;

/// CPU mirror of `DsrParams` in both DSR shaders (96 bytes: 6 vec4s).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DsrParams {
    pub size: [f32; 4],
    pub render: [f32; 4],
    pub jitter: [f32; 4],
    pub blend: [f32; 4],
    pub proj: [f32; 4],
    pub flags: [f32; 4],
}

/// Scene views the resolve reads (all sampled, render resolution except
/// nothing else).
pub(crate) struct DsrInputs {
    pub color: vk::ImageView,
    pub depth: vk::ImageView,
    pub velocity: vk::ImageView,
    pub surface: vk::ImageView,
}

/// DSR resources for one render/display size pair. Built lazily with the
/// scene targets.
pub(crate) struct Dsr {
    ctx: Arc<GpuContext>,
    resolve: PostPass,
    sharpen: PostPass,
    history: [GpuImage; 2],
    count: [GpuImage; 2],
    output: GpuImage,
    write: usize,
    primed: bool,
    sampler: vk::Sampler,
    params: Vec<GpuBuffer>,
    render: (u32, u32),
    display: (u32, u32),
    blit_source: (vk::Image, vk::ImageView),
}

impl Dsr {
    pub(crate) fn new(ctx: &Arc<GpuContext>, render: (u32, u32), display: (u32, u32)) -> Self {
        let render = (render.0.max(1), render.1.max(1));
        let display = (display.0.max(1), display.1.max(1));
        let resolve_kinds = [
            BindKind::Uniform,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampler,
            BindKind::Storage(HISTORY_FORMAT),
            BindKind::Sampled,
            BindKind::Storage(vk::Format::R32_SFLOAT),
        ];
        let resolve = PostPass::new(ctx, "DSR resolve", RESOLVE_WGSL, c"resolve", &resolve_kinds);
        let sharpen_kinds = [
            BindKind::Uniform,
            BindKind::Sampled,
            BindKind::Storage(HISTORY_FORMAT),
        ];
        let sharpen = PostPass::new(ctx, "DSR sharpen", SHARPEN_WGSL, c"sharpen", &sharpen_kinds);
        let history = [
            create_general_image(ctx, "DSR history 0", display, HISTORY_FORMAT),
            create_general_image(ctx, "DSR history 1", display, HISTORY_FORMAT),
        ];
        let count = [
            create_general_image(ctx, "DSR count 0", display, vk::Format::R32_SFLOAT),
            create_general_image(ctx, "DSR count 1", display, vk::Format::R32_SFLOAT),
        ];
        let output = create_general_image(ctx, "DSR output", display, HISTORY_FORMAT);
        let blit_source = (history[0].image, history[0].view);
        Self {
            ctx: Arc::clone(ctx),
            resolve,
            sharpen,
            history,
            count,
            output,
            write: 0,
            primed: false,
            sampler: ctx.create_sampler("DSR history sampler"),
            params: host_uniform_slots(ctx, "DSR params", PARAMS_SIZE),
            render,
            display,
            blit_source,
        }
    }

    pub(crate) fn blit_source(&self) -> (vk::Image, vk::ImageView) {
        self.blit_source
    }

    pub(crate) fn invalidate_history(&mut self) {
        self.primed = false;
    }

    /// Record resolve and sharpen. `jitter` is this frame's sub-pixel offset in
    /// render texels, `reset` marks history as invalid.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        inputs: &DsrInputs,
        jitter: [f32; 2],
        near: f32,
        far: f32,
        sharpness: f32,
        reset: bool,
        noisy: bool,
    ) -> (vk::Image, vk::ImageView) {
        let reset = reset || !self.primed;
        self.primed = true;
        let (dw, dh) = self.display;
        let (rw, rh) = self.render;
        let (dwf, dhf) = (dw as f32, dh as f32);
        let (rwf, rhf) = (rw as f32, rh as f32);
        let params = DsrParams {
            size: [dwf, dhf, 1.0 / dwf, 1.0 / dhf],
            render: [rwf, rhf, 1.0 / rwf, 1.0 / rhf],
            jitter: [jitter[0], jitter[1], rwf / dwf, 0.0],
            blend: [0.90, 2.4, sharpness.clamp(0.0, 1.0), 1.0],
            proj: [near, far, 0.0, 0.0],
            flags: [
                if reset { 1.0 } else { 0.0 },
                if noisy { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ],
        };
        let slots = self.params.len();
        let buffer = &mut self.params[slot % slots];
        buffer.write(0, bytemuck::bytes_of(&params));
        let slot_params = &self.params[slot % slots];

        let write = self.write;
        let read = 1 - write;
        self.write = read;

        self.resolve.bind_uniform(slot, 0, slot_params, PARAMS_SIZE);
        self.resolve.bind_sampled(slot, 1, inputs.color);
        self.resolve.bind_sampled(slot, 2, inputs.depth);
        self.resolve.bind_sampled(slot, 3, inputs.velocity);
        self.resolve.bind_sampled(slot, 4, inputs.surface);
        self.resolve.bind_sampled(slot, 5, self.history[read].view);
        self.resolve.bind_sampler(slot, 6, self.sampler);
        self.resolve
            .bind_storage(slot, 7, self.history[write].view, HISTORY_FORMAT);
        self.resolve.bind_sampled(slot, 8, self.count[read].view);
        self.resolve
            .bind_storage(slot, 9, self.count[write].view, vk::Format::R32_SFLOAT);
        self.resolve.dispatch(cmd, slot, dw, dh);

        if sharpness <= 0.0 {
            self.blit_source = (self.history[write].image, self.history[write].view);
        } else {
            self.sharpen.bind_uniform(slot, 0, slot_params, PARAMS_SIZE);
            self.sharpen.bind_sampled(slot, 1, self.history[write].view);
            self.sharpen
                .bind_storage(slot, 2, self.output.view, HISTORY_FORMAT);
            self.sharpen.dispatch(cmd, slot, dw, dh);
            self.blit_source = (self.output.image, self.output.view);
        }
        self.blit_source
    }
}

impl Drop for Dsr {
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
    fn dsr_params_block_matches_wgsl_layout() {
        assert_eq!(std::mem::size_of::<DsrParams>(), 96);
        assert_eq!(std::mem::offset_of!(DsrParams, render), 16);
        assert_eq!(std::mem::offset_of!(DsrParams, jitter), 32);
        assert_eq!(std::mem::offset_of!(DsrParams, blend), 48);
        assert_eq!(std::mem::offset_of!(DsrParams, proj), 64);
        assert_eq!(std::mem::offset_of!(DsrParams, flags), 80);
    }
}
