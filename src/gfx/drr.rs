//! Dream Ray Reconstruction (`AaMode::Drr`).
//!
//! Replaces the built-in path-tracing temporal and a-trous passes with a
//! dedicated denoising pipeline:
//!
//! 1. **Temporal** (`drr_temporal.wgsl`) accumulates the raw trace at the PT
//!    working resolution with nearest-surface reprojection, depth-checked
//!    disocclusion, a running sample count, YCoCg variance clipping and
//!    variance/neighbourhood-aware history trust on moving pixels.
//! 2. **Filter** (`drr_filter.wgsl`) runs two 3x3 edge-aware a-trous passes
//!    (steps 1 and 2) guided by full-resolution linear depth, normals and
//!    roughness, with a luminance gate against residual fireflies.
//! 3. **Upsample** (`drr_upsample.wgsl`) joint-bilaterally upscales the
//!    denoised diffuse and specular estimates to render resolution with a 2x2
//!    working-resolution footprint, weighted by full-resolution depth, normals
//!    and roughness. These full-resolution outputs feed the next frame's
//!    forward shading.
//!
//! The final display image is produced by DSR from the forward-shaded render
//! (see `dsr.rs`), so DRR and DSR together replace PT denoise + TAA.

use super::linear_depth::DepthViews;
use super::path_trace::PtParams;
use super::post::{BindKind, PostPass, create_general_image, host_uniform_slots};
use super::vulkan::{GpuBuffer, GpuContext, GpuImage};
use ash::vk;
use std::sync::Arc;

const TEMPORAL_WGSL: &str = include_str!("drr_temporal.wgsl");
const FILTER_WGSL: &str = include_str!("drr_filter.wgsl");
const UPSAMPLE_WGSL: &str = include_str!("drr_upsample.wgsl");
const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const PARAMS_SIZE: u64 = std::mem::size_of::<PtParams>() as u64;
/// A-trous filter passes recorded per frame (steps 1, 2 and 4).
pub(crate) const FILTER_PASSES: usize = 5;

/// Views DRR reads and writes that are not its own images.
pub(crate) struct DrrInputs {
    pub raw_diffuse: vk::ImageView,
    pub raw_specular: vk::ImageView,
    pub depth: DepthViews,
    pub velocity: vk::ImageView,
    pub surface: vk::ImageView,
}

pub(crate) struct Drr {
    ctx: Arc<GpuContext>,
    temporal: PostPass,
    filter: PostPass,
    upsample: PostPass,
    hist_d: [GpuImage; 2],
    hist_s: [GpuImage; 2],
    filt_d: [GpuImage; 2],
    filt_s: [GpuImage; 2],
    out_d: GpuImage,
    out_s: GpuImage,
    sampler: vk::Sampler,
    params: Vec<GpuBuffer>,
    filter_params: Vec<GpuBuffer>,
    up_params: Vec<GpuBuffer>,
    working: (u32, u32),
    render: (u32, u32),
    write: usize,
    filt_write: usize,
    primed: bool,
    /// Last frame's sun direction and colour, to detect animated lighting.
    last_light: Option<([f32; 4], [f32; 4])>,
    output_d: Option<vk::ImageView>,
    output_s: Option<vk::ImageView>,
}

impl Drr {
    pub(crate) fn new(ctx: &Arc<GpuContext>, render: (u32, u32), working: (u32, u32)) -> Self {
        let render = (render.0.max(1), render.1.max(1));
        let working = (working.0.max(1), working.1.max(1));
        let slots = ctx.max_frames_in_flight();
        let temporal_kinds = [
            BindKind::Uniform,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampler,
            BindKind::Storage(FORMAT),
            BindKind::Storage(FORMAT),
        ];
        let filter_kinds = [
            BindKind::Uniform,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Storage(FORMAT),
            BindKind::Storage(FORMAT),
        ];
        let image = |ctx: &Arc<GpuContext>, label: &str, size: (u32, u32)| {
            create_general_image(ctx, label, size, FORMAT)
        };
        Self {
            ctx: Arc::clone(ctx),
            temporal: PostPass::new(
                ctx,
                "DRR temporal",
                TEMPORAL_WGSL,
                c"accumulate_drr",
                &temporal_kinds,
            ),
            filter: PostPass::new(ctx, "DRR filter", FILTER_WGSL, c"filter_drr", &filter_kinds),
            upsample: PostPass::new(
                ctx,
                "DRR upsample",
                UPSAMPLE_WGSL,
                c"upsample_drr",
                &filter_kinds,
            ),
            hist_d: [
                image(ctx, "DRR history diffuse 0", working),
                image(ctx, "DRR history diffuse 1", working),
            ],
            hist_s: [
                image(ctx, "DRR history specular 0", working),
                image(ctx, "DRR history specular 1", working),
            ],
            filt_d: [
                image(ctx, "DRR filter diffuse 0", working),
                image(ctx, "DRR filter diffuse 1", working),
            ],
            filt_s: [
                image(ctx, "DRR filter specular 0", working),
                image(ctx, "DRR filter specular 1", working),
            ],
            out_d: image(ctx, "DRR output diffuse", render),
            out_s: image(ctx, "DRR output specular", render),
            sampler: ctx.create_sampler("DRR history sampler"),
            params: host_uniform_slots(ctx, "DRR params", PARAMS_SIZE),
            filter_params: (0..slots * FILTER_PASSES)
                .map(|i| ctx.create_host_buffer(&format!("DRR filter params {i}"), PARAMS_SIZE))
                .collect(),
            up_params: host_uniform_slots(ctx, "DRR upsample params", PARAMS_SIZE),
            working,
            render,
            write: 0,
            filt_write: 0,
            primed: false,
            last_light: None,
            output_d: None,
            output_s: None,
        }
    }

    pub(crate) fn working_size(&self) -> (u32, u32) {
        self.working
    }

    pub(crate) fn render_size(&self) -> (u32, u32) {
        self.render
    }

    pub(crate) fn output_diffuse(&self) -> Option<vk::ImageView> {
        self.output_d
    }

    pub(crate) fn output_specular(&self) -> Option<vk::ImageView> {
        self.output_s
    }

    /// Image behind the latest diffuse output (diagnostics readback).
    pub(crate) fn output_diffuse_image(&self) -> Option<(vk::Image, (u32, u32))> {
        Some((self.out_d.image, self.render))
    }

    /// Image behind the latest specular output (diagnostics readback).
    pub(crate) fn output_specular_image(&self) -> Option<(vk::Image, (u32, u32))> {
        Some((self.out_s.image, self.render))
    }

    pub(crate) fn invalidate_history(&mut self) {
        self.primed = false;
        self.last_light = None;
    }

    /// Record temporal, filter and upsample. `params` is the frame's
    /// `PtParams` (working size in `size`, render size in `full`, linear-depth
    /// grid in `depth`). The caller has recorded the trace pass first.
    pub(crate) fn record(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        inputs: &DrrInputs,
        params: &PtParams,
        reset: bool,
    ) {
        let reset = reset || !self.primed;
        self.primed = true;
        let (ww, wh) = self.working;
        let (rw, rh) = self.render;
        let slots = self.params.len();

        // 1. Temporal accumulation.
        let mut tp = *params;
        tp.denoise[1] = if reset { 1.0 } else { 0.0 };
        // Animated sun/lighting must not sit in the static running mean: tell
        // the temporal pass to use its moving-history path when the light
        // changed since the previous frame.
        let lighting_changed = self.last_light.is_some_and(|(dir, col)| {
            dir.iter()
                .zip(params.sun_direction.iter())
                .any(|(a, b)| (a - b).abs() > 1e-5)
                || col
                    .iter()
                    .zip(params.sun_color.iter())
                    .any(|(a, b)| (a - b).abs() > 1e-4)
        });
        self.last_light = Some((params.sun_direction, params.sun_color));
        tp.misc[3] = if lighting_changed { 1.0 } else { 0.0 };
        self.params[slot % slots].write(0, bytemuck::bytes_of(&tp));
        let tblock = &self.params[slot % slots];
        let write = self.write;
        let read = 1 - write;
        self.write = read;
        let hist_d_in = &self.hist_d[read];
        let hist_s_in = &self.hist_s[read];
        let hist_d_out = &self.hist_d[write];
        let hist_s_out = &self.hist_s[write];
        self.temporal.bind_uniform(slot, 0, tblock, PARAMS_SIZE);
        self.temporal.bind_sampled(slot, 1, inputs.raw_diffuse);
        self.temporal.bind_sampled(slot, 2, inputs.raw_specular);
        self.temporal.bind_sampled(slot, 3, inputs.depth.now);
        self.temporal.bind_sampled(slot, 4, inputs.depth.prev);
        self.temporal.bind_sampled(slot, 5, inputs.velocity);
        self.temporal.bind_sampled(slot, 6, hist_d_in.view);
        self.temporal.bind_sampled(slot, 7, hist_s_in.view);
        self.temporal.bind_sampler(slot, 8, self.sampler);
        self.temporal.bind_storage(slot, 9, hist_d_out.view, FORMAT);
        self.temporal
            .bind_storage(slot, 10, hist_s_out.view, FORMAT);
        self.temporal.dispatch(cmd, slot, ww, wh);

        // 2. A-trous filter passes.
        let mut src_d = hist_d_out.view;
        let mut src_s = hist_s_out.view;
        for pass in 0..FILTER_PASSES {
            let mut fp = *params;
            fp.misc[1] = (1u32 << pass) as f32;
            let index = (slot % slots) * FILTER_PASSES + pass;
            self.filter_params[index].write(0, bytemuck::bytes_of(&fp));
            let fblock = &self.filter_params[index];
            let dst_d = &self.filt_d[self.filt_write];
            let dst_s = &self.filt_s[self.filt_write];
            self.filt_write = 1 - self.filt_write;
            self.filter.bind_uniform(slot, 0, fblock, PARAMS_SIZE);
            self.filter.bind_sampled(slot, 1, src_d);
            self.filter.bind_sampled(slot, 2, src_s);
            self.filter.bind_sampled(slot, 3, inputs.depth.now);
            self.filter.bind_sampled(slot, 4, inputs.surface);
            self.filter.bind_storage(slot, 5, dst_d.view, FORMAT);
            self.filter.bind_storage(slot, 6, dst_s.view, FORMAT);
            self.filter.dispatch(cmd, slot, ww, wh);
            src_d = dst_d.view;
            src_s = dst_s.view;
        }

        // 3. Guided upsample to render resolution.
        self.up_params[slot % slots].write(0, bytemuck::bytes_of(params));
        let ublock = &self.up_params[slot % slots];
        self.upsample.bind_uniform(slot, 0, ublock, PARAMS_SIZE);
        self.upsample.bind_sampled(slot, 1, src_d);
        self.upsample.bind_sampled(slot, 2, src_s);
        self.upsample.bind_sampled(slot, 3, inputs.depth.now);
        self.upsample.bind_sampled(slot, 4, inputs.surface);
        self.upsample.bind_storage(slot, 5, self.out_d.view, FORMAT);
        self.upsample.bind_storage(slot, 6, self.out_s.view, FORMAT);
        self.upsample.dispatch(cmd, slot, rw, rh);

        self.output_d = Some(self.out_d.view);
        self.output_s = Some(self.out_s.view);
    }
}

impl Drop for Drr {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device().device_wait_idle();
            self.ctx.device().destroy_sampler(self.sampler, None);
        }
    }
}
