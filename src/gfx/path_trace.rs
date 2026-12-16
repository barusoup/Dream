//! Path tracing: multi-bounce recursive paths with next-event estimation,
//! in two modes (see [`crate::render::PathTracingSettings`]).
//!
//! **RealTime** traces from the visible surface (linear depth and surface
//! encoding) into a diffuse irradiance-over-pi estimate and a specular
//! lobe-average estimate at the configured resolution scale
//! (`pt_trace.wgsl`), accumulates them temporally with depth-checked
//! reprojection (`pt_temporal.wgsl`), then a-trous filters them guided by
//! depth, normal and roughness (`pt_spatial.wgsl`). The outputs publish
//! through the same set 3 bindings the AO/GI and reflection chains use, so
//! the next frame's forward shading consumes them with the existing
//! reprojection; there is no separate AO.
//!
//! **Reference** traces full primary rays from the unjittered camera
//! (`pt_reference.wgsl`, the same path core) and accumulates the running
//! mean in an rgba32f image (`pt_accumulate.wgsl`) while the camera and
//! scene signature are unchanged; the mean in an rgba16float image becomes
//! the blit source, so the normal tonemap applies and UI is unaffected.
//!
//! Everything here exists only while `RenderSettings::path_tracing` is
//! `Some` on a ray-tracing device; with it off, nothing is allocated or
//! dispatched and the output is unchanged.

use super::linear_depth::DepthViews;
use super::post::{BindKind, PostPass, create_general_image, host_uniform_slots};
use super::rt::RtFrameBinds;
use super::vulkan::{GpuBuffer, GpuContext, GpuImage};
use crate::render::PathTracingSettings;
use ash::vk;
use glam::{Mat4, Vec3};
use std::sync::Arc;

const TRACE_WGSL: &str = include_str!("pt_trace.wgsl");
const TEMPORAL_WGSL: &str = include_str!("pt_temporal.wgsl");
const SPATIAL_WGSL: &str = include_str!("pt_spatial.wgsl");
const REFERENCE_WGSL: &str = include_str!("pt_reference.wgsl");
const ATMO_COMMON_WGSL: &str = include_str!("atmo_common.wgsl");
const ACCUMULATE_WGSL: &str = include_str!("pt_accumulate.wgsl");
const TARGET_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const ACC_FORMAT: vk::Format = vk::Format::R32G32B32A32_SFLOAT;
/// Widest spatial filter the settings allow (`spatial_passes <= 5`).
const MAX_SPATIAL: usize = 5;

/// CPU mirror of `PtParams` in the `pt_*.wgsl` files (384 bytes: 24 vec4s).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct PtParams {
    /// Working width, height, 1/width, 1/height.
    pub size: [f32; 4],
    /// Full render width, height, 1/width, 1/height.
    pub full: [f32; 4],
    /// Linear depth width, height, 1/width, 1/height.
    pub depth: [f32; 4],
    /// Near, far, tan(fov_y / 2), aspect.
    pub proj: [f32; 4],
    pub view_from_world: [[f32; 4]; 4],
    pub world_from_view: [[f32; 4]; 4],
    pub sun_direction: [f32; 4],
    pub sun_color: [f32; 4],
    pub sky_zenith: [f32; 4],
    pub sky_horizon: [f32; 4],
    pub sky_ground: [f32; 4],
    pub env_valid: [f32; 4],
    /// x: max bounces, y: samples per pixel, z: roulette start, w: max ray distance.
    pub trace: [f32; 4],
    /// x: NEE on, y: local light samples, z: emissive on, w: firefly clamp luminance.
    pub opt: [f32; 4],
    /// x: current-frame temporal weight, y: reset, z: denoise specular, w: frame index.
    pub denoise: [f32; 4],
    /// x: local light count, y: spatial step, z: reference batch, w: unused.
    pub misc: [f32; 4],
    /// World-space camera position (reference primary rays).
    pub cam_pos: [f32; 4],
    /// x: the sky-view LUT primary sky is bound (reference mode), y: sun
    /// disk angular radius in radians (0 when there is no disk to exclude
    /// from escaped rays), z/w: unused.
    pub sky_extra: [f32; 4],
    /// xy: this frame's camera jitter in render texels; zw unused.
    pub jitter: [f32; 4],
}

/// Everything the camera, environment and settings contribute to one frame.
pub(crate) struct PtFrameSetup {
    pub view: Mat4,
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub aspect: f32,
    pub full: (u32, u32),
    pub settings: PathTracingSettings,
    pub frame: u32,
    pub reset: bool,
    pub env: crate::lighting::LightingEnv,
    pub env_valid: bool,
    pub cam_pos: Vec3,
    pub light_count: u32,
    /// The atmosphere's sky-view LUT binds are available this frame, so
    /// reference primary misses sample the sky pass's sky directly.
    pub primary_sky_lut: bool,
    /// Angular radius of the sun disk to exclude from escaped BSDF rays
    /// after a sun-NEE vertex (0 when the atmosphere draws no disk).
    pub sun_disk_radius: f32,
    /// This frame's jitter minus the previous frame's, in render texels.
    pub jitter_delta: [f32; 2],
    /// This frame's camera jitter in render texels.
    pub jitter: [f32; 2],
    /// TLAS registration radius: secondary visibility rays stop here.
    pub rt_distance: f32,
}

impl PtParams {
    /// Build the block for one frame. `working` is the trace resolution and
    /// `depth` the shared linear depth's.
    pub(crate) fn new(setup: &PtFrameSetup, working: (u32, u32), depth: (u32, u32)) -> Self {
        let (fw, fh) = (setup.full.0.max(1) as f32, setup.full.1.max(1) as f32);
        let (ww, wh) = (working.0.max(1) as f32, working.1.max(1) as f32);
        let (dw, dh) = (depth.0.max(1) as f32, depth.1.max(1) as f32);
        let s = setup.settings.sanitised();
        Self {
            size: [ww, wh, 1.0 / ww, 1.0 / wh],
            full: [fw, fh, 1.0 / fw, 1.0 / fh],
            depth: [dw, dh, 1.0 / dw, 1.0 / dh],
            proj: [
                setup.near,
                setup.far,
                (setup.fov_y * 0.5).tan(),
                setup.aspect,
            ],
            view_from_world: setup.view.to_cols_array_2d(),
            world_from_view: setup.view.inverse().to_cols_array_2d(),
            sun_direction: setup.env.sun_direction,
            sun_color: setup.env.sun_color,
            sky_zenith: setup.env.sky_zenith,
            sky_horizon: setup.env.sky_horizon,
            sky_ground: setup.env.sky_ground,
            env_valid: [
                if setup.env_valid { 1.0 } else { 0.0 },
                0.0,
                0.0,
                setup.rt_distance.max(0.0),
            ],
            trace: [
                s.max_bounces as f32,
                s.samples_per_pixel as f32,
                s.russian_roulette_start as f32,
                s.max_ray_distance,
            ],
            opt: [
                if s.next_event_estimation { 1.0 } else { 0.0 },
                s.light_samples as f32,
                if s.emissive_surfaces { 1.0 } else { 0.0 },
                s.firefly_clamp,
            ],
            denoise: [
                1.0 - s.temporal_blend,
                if setup.reset { 1.0 } else { 0.0 },
                if s.denoise_specular { 1.0 } else { 0.0 },
                (setup.frame % 65536) as f32,
            ],
            misc: [setup.light_count as f32, 1.0, 0.0, 0.0],
            cam_pos: [setup.cam_pos.x, setup.cam_pos.y, setup.cam_pos.z, 0.0],
            sky_extra: [
                if setup.primary_sky_lut { 1.0 } else { 0.0 },
                setup.sun_disk_radius.max(0.0),
                setup.jitter_delta[0],
                setup.jitter_delta[1],
            ],
            jitter: [setup.jitter[0], setup.jitter[1], 0.0, 0.0],
        }
    }
}

/// Scene targets the real-time trace reads, as views in `GENERAL` layout.
pub(crate) struct PtInputs<'a> {
    pub surface: vk::ImageView,
    pub velocity: vk::ImageView,
    /// This frame's lit scene colour (first-hit screen-space radiance reuse).
    pub colour: vk::ImageView,
    /// Shared linear depth of this frame (reference primary normals).
    pub depth: Option<vk::ImageView>,
    pub rt: RtFrameBinds<'a>,
    /// Local light records, or `None` for the zeroed dummy (count is then 0
    /// in the params, so the buffer is never read).
    pub lights: Option<&'a GpuBuffer>,
    /// The atmosphere's per-frame sky resources (reference primary sky),
    /// or `None` for the dummies (the shader then keeps the env/gradient
    /// sky, gated by `PtParams::sky_extra.x`).
    pub sky_lut: Option<PtSkyBinds<'a>>,
}

/// The atmosphere resources the reference primary sky reads: this frame's
/// `AtmoParams` block, sky-view and transmittance LUTs and their sampler
/// (the same inputs the cloud march reads).
pub(crate) struct PtSkyBinds<'a> {
    pub params: &'a GpuBuffer,
    pub skyview: vk::ImageView,
    pub transmittance: vk::ImageView,
    pub sampler: vk::Sampler,
}

/// Path-tracing resources for one working size and mode. Real-time images
/// exist only in real-time mode, reference images only in reference mode.
pub(crate) struct PathTrace {
    ctx: Arc<GpuContext>,
    trace_pass: PostPass,
    temporal_pass: PostPass,
    spatial_pass: PostPass,
    ref_trace_pass: Option<PostPass>,
    ref_acc_pass: Option<PostPass>,
    raw_diffuse: Option<GpuImage>,
    raw_specular: Option<GpuImage>,
    hist_diffuse: [Option<GpuImage>; 2],
    hist_specular: [Option<GpuImage>; 2],
    filt_diffuse: [Option<GpuImage>; 2],
    filt_specular: [Option<GpuImage>; 2],
    ref_frame: Option<GpuImage>,
    ref_acc: [Option<GpuImage>; 2],
    ref_display: Option<GpuImage>,
    sampler: vk::Sampler,
    dummy_lights: GpuBuffer,
    /// Zeroed stand-ins for the atmosphere binds, used when no atmosphere
    /// is on (the reference shader's LUT branch is then off).
    dummy_atmo: GpuBuffer,
    dummy_lut: GpuImage,
    dummy_lut_sampler: vk::Sampler,
    params: Vec<GpuBuffer>,
    spatial_params: Vec<GpuBuffer>,
    ref_trace_params: Vec<GpuBuffer>,
    ref_acc_params: Vec<GpuBuffer>,
    working: (u32, u32),
    reference: bool,
    write: usize,
    filt_write: usize,
    primed: bool,
    output_diffuse: Option<vk::ImageView>,
    output_specular: Option<vk::ImageView>,
    output_image: Option<vk::Image>,
    output_specular_image: Option<vk::Image>,
    ref_done: u32,
    ref_batch: u32,
    ref_signature: Option<u64>,
    ref_acc_write: usize,
    ref_output: Option<(vk::Image, vk::ImageView)>,
}

impl PathTrace {
    /// Build the passes and images for a `full` (render size) target tracing
    /// at `working`. Reference mode traces at `working == full`.
    pub(crate) fn new(
        ctx: &Arc<GpuContext>,
        _full: (u32, u32),
        working: (u32, u32),
        reference: bool,
    ) -> Self {
        let working = (working.0.max(1), working.1.max(1));
        let size = std::mem::size_of::<PtParams>() as u64;
        let slots = ctx.max_frames_in_flight();
        let trace_kinds = [
            BindKind::Uniform,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Storage(TARGET_FORMAT),
            BindKind::Storage(TARGET_FORMAT),
            BindKind::Accel,
            BindKind::StorageBuffer,
            BindKind::Sampled,
            BindKind::Sampler,
            BindKind::StorageBuffer,
            BindKind::StorageBuffer,
            BindKind::StorageBuffer,
            BindKind::StorageBuffer,
            BindKind::Sampled,
        ];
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
            BindKind::Storage(TARGET_FORMAT),
            BindKind::Storage(TARGET_FORMAT),
        ];
        let spatial_kinds = [
            BindKind::Uniform,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Sampled,
            BindKind::Storage(TARGET_FORMAT),
            BindKind::Storage(TARGET_FORMAT),
        ];
        let mut dummy_lights = ctx.create_host_storage_buffer("path tracing lights dummy", 64);
        dummy_lights.write(0, &[0u8; 64]);
        let atmo_size = std::mem::size_of::<super::atmosphere::AtmoParams>() as u64;
        let mut dummy_atmo = ctx.create_host_buffer("path tracing atmosphere dummy", atmo_size);
        dummy_atmo.write(0, &vec![0u8; atmo_size as usize]);
        let image = |ctx: &Arc<GpuContext>, label: &str| {
            Some(create_general_image(ctx, label, working, TARGET_FORMAT))
        };
        Self {
            ctx: Arc::clone(ctx),
            trace_pass: PostPass::new(ctx, "path trace", TRACE_WGSL, c"trace", &trace_kinds),
            temporal_pass: PostPass::new(
                ctx,
                "path trace temporal",
                TEMPORAL_WGSL,
                c"accumulate_pt",
                &temporal_kinds,
            ),
            spatial_pass: PostPass::new(
                ctx,
                "path trace spatial",
                SPATIAL_WGSL,
                c"spatial_pt",
                &spatial_kinds,
            ),
            ref_trace_pass: None,
            ref_acc_pass: None,
            raw_diffuse: if reference {
                None
            } else {
                image(ctx, "path trace raw diffuse")
            },
            raw_specular: if reference {
                None
            } else {
                image(ctx, "path trace raw specular")
            },
            hist_diffuse: [
                if reference {
                    None
                } else {
                    image(ctx, "path trace hist diffuse 0")
                },
                if reference {
                    None
                } else {
                    image(ctx, "path trace hist diffuse 1")
                },
            ],
            hist_specular: [
                if reference {
                    None
                } else {
                    image(ctx, "path trace hist specular 0")
                },
                if reference {
                    None
                } else {
                    image(ctx, "path trace hist specular 1")
                },
            ],
            filt_diffuse: [
                if reference {
                    None
                } else {
                    image(ctx, "path trace filt diffuse 0")
                },
                if reference {
                    None
                } else {
                    image(ctx, "path trace filt diffuse 1")
                },
            ],
            filt_specular: [
                if reference {
                    None
                } else {
                    image(ctx, "path trace filt specular 0")
                },
                if reference {
                    None
                } else {
                    image(ctx, "path trace filt specular 1")
                },
            ],
            ref_frame: reference
                .then(|| create_general_image(ctx, "path trace ref frame", working, TARGET_FORMAT)),
            ref_acc: [
                reference.then(|| {
                    create_general_image(ctx, "path trace ref acc 0", working, ACC_FORMAT)
                }),
                reference.then(|| {
                    create_general_image(ctx, "path trace ref acc 1", working, ACC_FORMAT)
                }),
            ],
            ref_display: reference.then(|| {
                create_general_image(ctx, "path trace ref display", working, TARGET_FORMAT)
            }),
            sampler: ctx.create_sampler("path trace history sampler"),
            dummy_lights,
            dummy_atmo,
            dummy_lut: create_general_image(
                ctx,
                "path trace lut dummy",
                (1, 1),
                super::atmosphere::LUT_FORMAT,
            ),
            dummy_lut_sampler: ctx.create_sampler("path trace lut dummy sampler"),
            params: host_uniform_slots(ctx, "path trace params", size),
            spatial_params: (0..slots * MAX_SPATIAL)
                .map(|i| ctx.create_host_buffer(&format!("path trace spatial params {i}"), size))
                .collect(),
            ref_trace_params: host_uniform_slots(ctx, "path trace ref params", size),
            ref_acc_params: host_uniform_slots(ctx, "path trace ref acc params", size),
            working,
            reference,
            write: 0,
            filt_write: 0,
            primed: false,
            output_diffuse: None,
            output_specular: None,
            output_image: None,
            output_specular_image: None,
            ref_done: 0,
            ref_batch: 0,
            ref_signature: None,
            ref_acc_write: 0,
            ref_output: None,
        }
    }

    /// Working (trace) resolution.
    pub(crate) fn working_size(&self) -> (u32, u32) {
        self.working
    }

    /// Whether this resource runs the reference estimator.
    pub(crate) fn is_reference(&self) -> bool {
        self.reference
    }

    /// The diffuse feedback view of the last real-time record (diagnostics
    /// readback image too, see [`Self::output_image`]).
    pub(crate) fn output_diffuse(&self) -> Option<vk::ImageView> {
        self.output_diffuse
    }

    /// The specular feedback view of the last real-time record.
    pub(crate) fn output_specular(&self) -> Option<vk::ImageView> {
        self.output_specular
    }

    /// The image behind the last diffuse output (diagnostics readback).
    pub(crate) fn output_image(&self) -> Option<vk::Image> {
        self.output_image
    }

    /// The image behind the last specular output (diagnostics readback).
    pub(crate) fn output_specular_image(&self) -> Option<vk::Image> {
        self.output_specular_image
    }

    /// The reference display image and view, once a reference frame ran.
    pub(crate) fn reference_output(&self) -> Option<(vk::Image, vk::ImageView)> {
        self.ref_output
    }

    /// Force the next real-time record to reset temporal history and the
    /// next reference record to restart accumulation.
    pub(crate) fn invalidate_history(&mut self) {
        self.primed = false;
        self.ref_done = 0;
        self.ref_signature = None;
    }

    fn lights_buffer<'a>(&'a self, inputs: &PtInputs<'a>) -> &'a GpuBuffer {
        inputs.lights.unwrap_or(&self.dummy_lights)
    }

    /// Record only the raw trace pass for `slot`, returning the raw diffuse
    /// and specular views (PT working resolution). Used by Dream Ray
    /// Reconstruction, which replaces the built-in temporal and spatial
    /// passes with its own denoiser.
    pub(crate) fn record_trace(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        inputs: &PtInputs<'_>,
        depth: DepthViews,
        params: &PtParams,
    ) -> (vk::ImageView, vk::ImageView, (u32, u32)) {
        let (ww, wh) = self.working;
        let slots = self.params.len();
        let size = std::mem::size_of::<PtParams>() as u64;
        self.params[slot % slots].write(0, bytemuck::bytes_of(params));
        let raw_d = self.raw_diffuse.as_ref().expect("realtime images");
        let raw_s = self.raw_specular.as_ref().expect("realtime images");
        let lights = inputs.lights.unwrap_or(&self.dummy_lights);
        let block = &self.params[slot % slots];
        self.trace_pass.bind_uniform(slot, 0, block, size);
        self.trace_pass.bind_sampled(slot, 1, depth.now);
        self.trace_pass.bind_sampled(slot, 2, inputs.surface);
        self.trace_pass
            .bind_storage(slot, 3, raw_d.view, TARGET_FORMAT);
        self.trace_pass
            .bind_storage(slot, 4, raw_s.view, TARGET_FORMAT);
        self.trace_pass.bind_accel(slot, 5, inputs.rt.tlas);
        self.trace_pass
            .bind_storage_buffer(slot, 6, inputs.rt.materials);
        self.trace_pass.bind_sampled(slot, 7, inputs.rt.env_view);
        self.trace_pass.bind_sampler(slot, 8, inputs.rt.env_sampler);
        self.trace_pass.bind_storage_buffer(slot, 9, lights);
        self.trace_pass
            .bind_storage_buffer(slot, 10, inputs.rt.normals);
        self.trace_pass
            .bind_storage_buffer(slot, 11, inputs.rt.prim_indices);
        self.trace_pass
            .bind_storage_buffer(slot, 12, inputs.rt.mesh_prims);
        self.trace_pass.bind_sampled(slot, 13, inputs.colour);
        self.trace_pass.dispatch(cmd, slot, ww, wh);
        (raw_d.view, raw_s.view, (ww, wh))
    }

    /// Record trace, temporal accumulation and a-trous spatial passes for
    /// `slot`. The caller has waited the slot's fence and recorded the
    /// shared linear depth. `spatial_passes` comes from the sanitised
    /// settings.
    pub(crate) fn record_realtime(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        inputs: &PtInputs<'_>,
        depth: DepthViews,
        params: &PtParams,
        spatial_passes: u32,
    ) {
        let mut params = *params;
        if !self.primed || params.denoise[1] > 0.5 {
            params.denoise[1] = 1.0;
        }
        let (ww, wh) = self.working;
        let slots = self.params.len();
        let size = std::mem::size_of::<PtParams>() as u64;
        self.params[slot % slots].write(0, bytemuck::bytes_of(&params));
        let block = &self.params[slot % slots];
        let raw_d = self.raw_diffuse.as_ref().expect("realtime images");
        let raw_s = self.raw_specular.as_ref().expect("realtime images");
        let lights = self.lights_buffer(inputs);

        // 1. Trace.
        self.trace_pass.bind_uniform(slot, 0, block, size);
        self.trace_pass.bind_sampled(slot, 1, depth.now);
        self.trace_pass.bind_sampled(slot, 2, inputs.surface);
        self.trace_pass
            .bind_storage(slot, 3, raw_d.view, TARGET_FORMAT);
        self.trace_pass
            .bind_storage(slot, 4, raw_s.view, TARGET_FORMAT);
        self.trace_pass.bind_accel(slot, 5, inputs.rt.tlas);
        self.trace_pass
            .bind_storage_buffer(slot, 6, inputs.rt.materials);
        self.trace_pass.bind_sampled(slot, 7, inputs.rt.env_view);
        self.trace_pass.bind_sampler(slot, 8, inputs.rt.env_sampler);
        self.trace_pass.bind_storage_buffer(slot, 9, lights);
        self.trace_pass
            .bind_storage_buffer(slot, 10, inputs.rt.normals);
        self.trace_pass
            .bind_storage_buffer(slot, 11, inputs.rt.prim_indices);
        self.trace_pass
            .bind_storage_buffer(slot, 12, inputs.rt.mesh_prims);
        self.trace_pass.bind_sampled(slot, 13, inputs.colour);
        self.trace_pass.dispatch(cmd, slot, ww, wh);

        // 2. Temporal accumulation into history[write].
        let w = self.write;
        let r = 1 - w;
        self.write = r;
        self.primed = true;
        let hist_d = self.hist_diffuse[w].as_ref().expect("realtime images");
        let hist_s = self.hist_specular[w].as_ref().expect("realtime images");
        let prev_d = self.hist_diffuse[r].as_ref().expect("realtime images");
        let prev_s = self.hist_specular[r].as_ref().expect("realtime images");
        self.temporal_pass.bind_uniform(slot, 0, block, size);
        self.temporal_pass.bind_sampled(slot, 1, raw_d.view);
        self.temporal_pass.bind_sampled(slot, 2, raw_s.view);
        self.temporal_pass.bind_sampled(slot, 3, depth.now);
        self.temporal_pass.bind_sampled(slot, 4, inputs.velocity);
        self.temporal_pass.bind_sampled(slot, 5, prev_d.view);
        self.temporal_pass.bind_sampled(slot, 6, prev_s.view);
        self.temporal_pass.bind_sampled(slot, 7, depth.prev);
        self.temporal_pass.bind_sampler(slot, 8, self.sampler);
        self.temporal_pass
            .bind_storage(slot, 9, hist_d.view, TARGET_FORMAT);
        self.temporal_pass
            .bind_storage(slot, 10, hist_s.view, TARGET_FORMAT);
        self.temporal_pass.dispatch(cmd, slot, ww, wh);

        // 3. A-trous spatial passes, ping-ponging the filtered pair. Each
        // pass index has its own uniform buffers (the slot's passes read
        // theirs at execution time, after every write below).
        let passes = spatial_passes.min(MAX_SPATIAL as u32) as usize;
        let (mut src_d, mut src_s) = (&hist_d.view, &hist_s.view);
        let mut out_image = hist_d.image;
        let mut out_image_s = hist_s.image;
        for pass in 0..passes {
            let dst_d = self.filt_diffuse[self.filt_write]
                .as_ref()
                .expect("realtime images");
            let dst_s = self.filt_specular[self.filt_write]
                .as_ref()
                .expect("realtime images");
            self.filt_write = 1 - self.filt_write;
            let mut sp = params;
            sp.misc[1] = (1u32 << pass) as f32;
            let index = (slot % slots) * MAX_SPATIAL + pass;
            self.spatial_params[index].write(0, bytemuck::bytes_of(&sp));
            let sblock = &self.spatial_params[index];
            self.spatial_pass.bind_uniform(slot, 0, sblock, size);
            self.spatial_pass.bind_sampled(slot, 1, *src_d);
            self.spatial_pass.bind_sampled(slot, 2, *src_s);
            self.spatial_pass.bind_sampled(slot, 3, depth.now);
            self.spatial_pass.bind_sampled(slot, 4, inputs.surface);
            self.spatial_pass
                .bind_storage(slot, 5, dst_d.view, TARGET_FORMAT);
            self.spatial_pass
                .bind_storage(slot, 6, dst_s.view, TARGET_FORMAT);
            self.spatial_pass.dispatch(cmd, slot, ww, wh);
            src_d = &dst_d.view;
            src_s = &dst_s.view;
            out_image = dst_d.image;
            out_image_s = dst_s.image;
        }
        self.output_diffuse = Some(*src_d);
        self.output_specular = Some(*src_s);
        self.output_image = Some(out_image);
        self.output_specular_image = Some(out_image_s);
    }

    /// Record one reference batch for `slot`: trace `spp` more samples per
    /// pixel and add them to the accumulation, unless `max_samples` is
    /// already reached and nothing reset. `signature` identifies the
    /// camera, environment, lights and instance count; a change restarts.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_reference(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        inputs: &PtInputs<'_>,
        params: &PtParams,
        signature: u64,
        force_reset: bool,
        max_samples: u32,
        spp: u32,
    ) {
        let reset = force_reset
            || !self.primed
            || self.ref_signature != Some(signature)
            || self.ref_output.is_none();
        if reset {
            self.ref_done = 0;
        }
        self.primed = true;
        self.ref_signature = Some(signature);
        if self.ref_done >= max_samples && !reset {
            return;
        }
        let added = spp.clamp(1, 8).min(max_samples - self.ref_done).max(1);
        let (ww, wh) = self.working;
        let slots = self.params.len();
        let size = std::mem::size_of::<PtParams>() as u64;
        let frame_img = self.ref_frame.as_ref().expect("reference images");
        let display = self.ref_display.as_ref().expect("reference images");

        if self.ref_trace_pass.is_none() {
            let kinds = [
                BindKind::Uniform,
                BindKind::Sampled,
                BindKind::Sampled,
                BindKind::Storage(TARGET_FORMAT),
                BindKind::Accel,
                BindKind::StorageBuffer,
                BindKind::Sampled,
                BindKind::Sampler,
                BindKind::StorageBuffer,
                BindKind::Uniform,
                BindKind::Sampled,
                BindKind::Sampled,
                BindKind::Sampler,
                BindKind::StorageBuffer,
                BindKind::StorageBuffer,
                BindKind::StorageBuffer,
            ];
            // The primary sky replicates the atmosphere sky pass, so the
            // shader takes the shared atmosphere maths, as build.rs does.
            let source = format!("{ATMO_COMMON_WGSL}\n{REFERENCE_WGSL}");
            self.ref_trace_pass = Some(PostPass::new(
                &self.ctx,
                "path trace reference",
                &source,
                c"trace_reference",
                &kinds,
            ));
        }
        if self.ref_acc_pass.is_none() {
            let kinds = [
                BindKind::Uniform,
                BindKind::Sampled,
                BindKind::Storage(ACC_FORMAT),
                BindKind::Storage(ACC_FORMAT),
                BindKind::Storage(TARGET_FORMAT),
            ];
            self.ref_acc_pass = Some(PostPass::new(
                &self.ctx,
                "path trace reference accumulate",
                ACCUMULATE_WGSL,
                c"accumulate_reference",
                &kinds,
            ));
        }
        let trace_pass = self.ref_trace_pass.as_ref().expect("created above");
        let acc_pass = self.ref_acc_pass.as_ref().expect("created above");

        let mut tp = *params;
        tp.misc[2] = self.ref_batch as f32;
        tp.denoise[1] = 0.0;
        self.ref_trace_params[slot % slots].write(0, bytemuck::bytes_of(&tp));
        let tblock = &self.ref_trace_params[slot % slots];
        // Resolved after the pass/params writes above: the dummy fallback
        // borrows `self`, which the writes mutate.
        let lights = self.lights_buffer(inputs);
        trace_pass.bind_uniform(slot, 0, tblock, size);
        trace_pass.bind_sampled(slot, 1, inputs.depth.expect("reference depth"));
        trace_pass.bind_sampled(slot, 2, inputs.surface);
        trace_pass.bind_storage(slot, 3, frame_img.view, TARGET_FORMAT);
        trace_pass.bind_accel(slot, 4, inputs.rt.tlas);
        trace_pass.bind_storage_buffer(slot, 5, inputs.rt.materials);
        trace_pass.bind_sampled(slot, 6, inputs.rt.env_view);
        trace_pass.bind_sampler(slot, 7, inputs.rt.env_sampler);
        trace_pass.bind_storage_buffer(slot, 8, lights);
        match &inputs.sky_lut {
            Some(sky) => {
                trace_pass.bind_uniform(slot, 9, sky.params, sky.params.size);
                trace_pass.bind_sampled(slot, 10, sky.skyview);
                trace_pass.bind_sampled(slot, 11, sky.transmittance);
                trace_pass.bind_sampler(slot, 12, sky.sampler);
            }
            None => {
                trace_pass.bind_uniform(slot, 9, &self.dummy_atmo, self.dummy_atmo.size);
                trace_pass.bind_sampled(slot, 10, self.dummy_lut.view);
                trace_pass.bind_sampled(slot, 11, self.dummy_lut.view);
                trace_pass.bind_sampler(slot, 12, self.dummy_lut_sampler);
            }
        }
        trace_pass.bind_storage_buffer(slot, 13, inputs.rt.normals);
        trace_pass.bind_storage_buffer(slot, 14, inputs.rt.prim_indices);
        trace_pass.bind_storage_buffer(slot, 15, inputs.rt.mesh_prims);
        trace_pass.dispatch(cmd, slot, ww, wh);

        let w = self.ref_acc_write;
        let r = 1 - w;
        self.ref_acc_write = r;
        let acc_in = self.ref_acc[r].as_ref().expect("reference images");
        let acc_out = self.ref_acc[w].as_ref().expect("reference images");
        let mut ap = *params;
        ap.misc[0] = added as f32;
        ap.misc[1] = (self.ref_done + added) as f32;
        ap.denoise[1] = if reset { 1.0 } else { 0.0 };
        self.ref_acc_params[slot % slots].write(0, bytemuck::bytes_of(&ap));
        let ablock = &self.ref_acc_params[slot % slots];
        acc_pass.bind_uniform(slot, 0, ablock, size);
        acc_pass.bind_sampled(slot, 1, frame_img.view);
        acc_pass.bind_storage(slot, 2, acc_in.view, ACC_FORMAT);
        acc_pass.bind_storage(slot, 3, acc_out.view, ACC_FORMAT);
        acc_pass.bind_storage(slot, 4, display.view, TARGET_FORMAT);
        acc_pass.dispatch(cmd, slot, ww, wh);

        self.ref_done += added;
        self.ref_batch = self.ref_batch.wrapping_add(1);
        self.ref_output = Some((display.image, display.view));
    }
}

impl Drop for PathTrace {
    fn drop(&mut self) {
        // The GPU must be idle before the images and sampler go: an in-flight
        // frame may still read them through its lighting set or blit set.
        unsafe {
            let _ = self.ctx.device().device_wait_idle();
            self.ctx.device().destroy_sampler(self.sampler, None);
            self.ctx
                .device()
                .destroy_sampler(self.dummy_lut_sampler, None);
        }
    }
}

/// Cosine-weighted direction about unit `n` for `r` in [0, 1)^2. Mirror of
/// `cosine_dir` in `pt_trace.wgsl`.
#[cfg(test)]
pub(crate) fn cosine_dir(n: Vec3, r: (f32, f32)) -> Vec3 {
    use std::f32::consts::TAU;
    let helper = if n.y.abs() > 0.95 { Vec3::X } else { Vec3::Y };
    let t = helper.cross(n).normalize();
    let b = n.cross(t);
    let radius = r.0.sqrt();
    let phi = TAU * r.1;
    (t * (radius * phi.cos()) + b * (radius * phi.sin()) + n * (1.0 - r.0).max(0.0).sqrt())
        .normalize()
}

/// Cosine density `max(dot(dir, n), 0) / pi` over the hemisphere.
#[cfg(test)]
pub(crate) fn cosine_pdf(dir: Vec3, n: Vec3) -> f32 {
    dir.dot(n).max(0.0) / std::f32::consts::PI
}

/// GGX normal distribution with `rough` the perceptual roughness (alpha is
/// roughness squared). Mirror of `d_ggx` in the shaders.
#[cfg(test)]
pub(crate) fn ggx_d(noh: f32, rough: f32) -> f32 {
    let a = (rough * rough).max(1e-4);
    let a2 = a * a;
    let d = noh * noh * (a2 - 1.0) + 1.0;
    a2 / (std::f32::consts::PI * d * d)
}

/// Exact Smith G1 for GGX. Mirror of `g1_exact`.
#[cfg(test)]
pub(crate) fn g1_exact(no: f32, rough: f32) -> f32 {
    if no <= 0.0 {
        return 0.0;
    }
    let a = rough * rough;
    2.0 * no / (no + (a * a + (1.0 - a * a) * no * no).sqrt())
}

/// Density of the VNDF-sampled reflection direction `wi` (unit, from the
/// surface toward the incident light) for view direction `v` about unit
/// `n`: `D(h) * G1(v) / (4 * (v.n))` with `h` the half vector. This is a
/// density over the whole sphere; mass below the horizon corresponds to
/// sampled half vectors whose reflection leaves under the surface.
#[cfg(test)]
pub(crate) fn vndf_pdf(wi: Vec3, v: Vec3, n: Vec3, rough: f32) -> f32 {
    let h = (v + wi).normalize_or_zero();
    let noh = n.dot(h);
    let nov = n.dot(v);
    if noh <= 0.0 || nov <= 0.0 || h.length_squared() < 0.5 {
        return 0.0;
    }
    ggx_d(noh, rough) * g1_exact(nov, rough) / (4.0 * nov)
}

/// CPU mirror of `sun_disk_pushout` in `pt_trace.wgsl`/`pt_reference.wgsl`:
/// the direction at angular distance `rad` from `sun` along the azimuth of
/// `d` (identity when `d` is already outside the disk or `rad` is 0).
#[cfg(test)]
pub(crate) fn sun_disk_pushout_dir(d: Vec3, sun: Vec3, rad: f32) -> Vec3 {
    if rad <= 0.0 {
        return d;
    }
    let sun = sun.normalize();
    let cosang = d.dot(sun);
    let cosr = rad.cos();
    if cosang <= cosr {
        return d;
    }
    let tang = d - sun * cosang;
    let tl = tang.length();
    if tl < 1e-6 {
        return d;
    }
    sun * cosr + (tang / tl) * rad.sin()
}

/// Power-heuristic MIS weight of technique `a` against technique `b`.
#[cfg(test)]
pub(crate) fn mis_weight(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    if a2 + b2 <= 0.0 {
        return 0.5;
    }
    a2 / (a2 + b2)
}

/// CPU port of `vndf_sample` in `pt_trace.wgsl`: the GGX visible-normal
/// reflection direction for view `v` about `n` (mirror fallback when the
/// reflection would leave under the surface, as in the shader).
#[cfg(test)]
pub(crate) fn vndf_dir(v: Vec3, n: Vec3, rough: f32, r: (f32, f32)) -> Vec3 {
    use std::f32::consts::TAU;
    let alpha = (rough * rough).clamp(1e-4, 1.0);
    // Duff et al. basis, as in the shader.
    let s = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let tb = Vec3::new(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bb = Vec3::new(b, s + n.y * n.y * a, -n.y);
    let ve = Vec3::new(v.dot(tb), v.dot(bb), v.dot(n));
    let vh = Vec3::new(alpha * ve.x, alpha * ve.y, ve.z).normalize();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 0.0 {
        Vec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt()
    } else {
        Vec3::X
    };
    let t2 = vh.cross(t1);
    let u1 = r.0.clamp(0.001, 0.999);
    let u2 = r.1.clamp(0.001, 0.999);
    let rad = u1.sqrt();
    let phi = TAU * u2;
    let p1 = rad * phi.cos();
    let mut p2 = rad * phi.sin();
    let hs = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - hs) * (1.0 - p1 * p1).max(0.0).sqrt() + hs * p2;
    let p3 = (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    let nh = t1 * p1 + t2 * p2 + vh * p3;
    let he = Vec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(0.0)).normalize();
    let h = (tb * he.x + bb * he.y + n * he.z).normalize();
    let dir = (-v) - h * (2.0 * (-v).dot(h));
    if dir.dot(n) <= 0.0 {
        let mirror = (-v) - n * (2.0 * (-v).dot(n));
        return mirror.normalize();
    }
    dir.normalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    /// Tiny deterministic LCG uniform in [0, 1) for the integration tests.
    struct TinyRng(u64);
    impl TinyRng {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }
    }

    fn uniform_sphere(rng: &mut TinyRng) -> Vec3 {
        use std::f32::consts::TAU;
        let z = 2.0 * rng.next() - 1.0;
        let phi = TAU * rng.next();
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * phi.cos(), r * phi.sin(), z)
    }

    #[test]
    fn path_trace_params_block_matches_wgsl_layout() {
        assert_eq!(std::mem::size_of::<PtParams>(), 400);
        assert_eq!(std::mem::offset_of!(PtParams, full), 16);
        assert_eq!(std::mem::offset_of!(PtParams, depth), 32);
        assert_eq!(std::mem::offset_of!(PtParams, proj), 48);
        assert_eq!(std::mem::offset_of!(PtParams, view_from_world), 64);
        assert_eq!(std::mem::offset_of!(PtParams, world_from_view), 128);
        assert_eq!(std::mem::offset_of!(PtParams, sun_direction), 192);
        assert_eq!(std::mem::offset_of!(PtParams, trace), 288);
        assert_eq!(std::mem::offset_of!(PtParams, opt), 304);
        assert_eq!(std::mem::offset_of!(PtParams, denoise), 320);
        assert_eq!(std::mem::offset_of!(PtParams, misc), 336);
        assert_eq!(std::mem::offset_of!(PtParams, cam_pos), 352);
        assert_eq!(std::mem::offset_of!(PtParams, sky_extra), 368);
        assert_eq!(std::mem::offset_of!(PtParams, jitter), 384);
    }

    #[test]
    fn path_trace_cosine_pdf_integrates_to_one() {
        let n = Vec3::new(0.3, 0.8, 0.5).normalize();
        let t = Vec3::Y.cross(n).normalize();
        let b = n.cross(t);
        let mut rng = TinyRng(0x1234_5678);
        let samples = 60_000;
        let mut sum = 0.0f32;
        for _ in 0..samples {
            // Uniform over the hemisphere about n.
            let z = rng.next();
            let phi = std::f32::consts::TAU * rng.next();
            let r = (1.0 - z * z).max(0.0).sqrt();
            let dir = (t * (r * phi.cos()) + b * (r * phi.sin()) + n * z).normalize();
            sum += cosine_pdf(dir, n);
        }
        let integral = 2.0 * std::f32::consts::PI * sum / samples as f32;
        assert!(
            (integral - 1.0).abs() < 0.03,
            "cosine pdf integral {integral}"
        );
        // The sampler's directions are unit and in the hemisphere.
        let mut rng = TinyRng(99);
        for _ in 0..1000 {
            let dir = cosine_dir(n, (rng.next(), rng.next()));
            assert!((dir.length() - 1.0).abs() < 1e-4);
            assert!(dir.dot(n) >= 0.0);
        }
    }

    #[test]
    fn path_trace_vndf_pdf_integrates_to_one() {
        let n = Vec3::Y;
        let views = [
            Vec3::Y,
            Vec3::new(0.5, 0.8, 0.3).normalize(),
            Vec3::new(0.9, 0.25, 0.1).normalize(),
        ];
        for rough in [0.3f32, 0.6, 1.0] {
            for v in views {
                let mut rng = TinyRng(0x9e37_79b9);
                let samples = 120_000;
                let mut sum = 0.0f32;
                for _ in 0..samples {
                    sum += vndf_pdf(uniform_sphere(&mut rng), v, n, rough);
                }
                let integral = 4.0 * std::f32::consts::PI * sum / samples as f32;
                assert!(
                    (integral - 1.0).abs() < 0.045,
                    "vndf pdf integral {integral} at rough {rough} view {v}"
                );
            }
        }
        // Sampled directions stay unit and above the surface.
        let mut rng = TinyRng(7);
        for rough in [0.05f32, 0.4, 1.0] {
            for _ in 0..2000 {
                let dir = vndf_dir(
                    Vec3::new(0.8, 0.35, 0.2).normalize(),
                    n,
                    rough,
                    (rng.next(), rng.next()),
                );
                assert!((dir.length() - 1.0).abs() < 1e-4);
                assert!(dir.dot(n) > 0.0, "dir below surface at rough {rough}");
            }
        }
    }

    #[test]
    fn path_trace_mis_weights_sum_to_one() {
        let mut rng = TinyRng(5);
        for _ in 0..1000 {
            let a = rng.next() * 4.0;
            let b = rng.next() * 4.0;
            let sum = mis_weight(a, b) + mis_weight(b, a);
            assert!((sum - 1.0).abs() < 1e-6, "mis sum {sum}");
        }
        assert_eq!(mis_weight(1.0, 0.0), 1.0);
        assert_eq!(mis_weight(0.0, 1.0), 0.0);
        assert_eq!(mis_weight(0.0, 0.0), 0.5);
    }

    #[test]
    fn path_trace_sun_disk_pushout_excludes_the_disk() {
        let sun = Vec3::Y;
        let rad = 0.00465f32;
        // Inside the disk: pushed out to exactly the disk radius, same azimuth.
        let inside = Vec3::new(0.001, 1.0, 0.002).normalize();
        let out = sun_disk_pushout_dir(inside, sun, rad);
        let angle = sun.cross(out).length().atan2(sun.dot(out));
        assert!((angle - rad).abs() < 1e-5, "pushed angle {angle}");
        assert!(out.x * inside.z - out.z * inside.x > -1e-6);
        // Outside the disk and with no radius: unchanged.
        let outside = Vec3::new(0.2, 1.0, 0.0).normalize();
        assert_eq!(sun_disk_pushout_dir(outside, sun, rad), outside);
        assert_eq!(sun_disk_pushout_dir(inside, sun, 0.0), inside);
        // Exactly toward the sun has no azimuth to push along: unchanged.
        assert_eq!(sun_disk_pushout_dir(sun, sun, rad), sun);
    }

    #[test]
    fn path_trace_russian_roulette_is_unbiased_on_toy_estimator() {
        // Estimate S = sum_k a^k (a = 0.6) with emission 1 per bounce and
        // roulette from bounce `start`: after adding term k >= start the
        // path survives with p = a and its throughput is divided by p.
        let (a, start) = (0.6f32, 2usize);
        let exact = 1.0 / (1.0 - a);
        let mut rng = TinyRng(0xdead_beef);
        let trials = 40_000;
        let mut sum = 0.0f32;
        for _ in 0..trials {
            let (mut throughput, mut estimate) = (1.0f32, 0.0f32);
            for k in 0..10_000usize {
                estimate += throughput;
                throughput *= a;
                if k >= start {
                    if rng.next() > a {
                        break;
                    }
                    throughput /= a;
                }
            }
            sum += estimate;
        }
        let mean = sum / trials as f32;
        assert!(
            (mean - exact).abs() < 0.05,
            "roulette mean {mean} vs exact {exact}"
        );
    }
}
