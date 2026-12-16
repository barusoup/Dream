//! God rays: screen-space shafts or shadow-cascade volumetric shafts, applied
//! additively to the scene colour right after the sky and fog, before the
//! transparent pass. See [`GodRaySettings`] for the developer controls.
//!
//! Screen-space mode: a compute pass builds a sun-visibility mask (sky = 1,
//! surfaces = their shadowed sun visibility, dimmed), a second compute pass
//! blurs it radially toward the sun's screen position, and the shared apply
//! pass adds the result.
//!
//! Volumetric mode: a compute pass marches each view ray through the cascade
//! shadow map with a height-falloff medium, a temporal pass reprojects the
//! previous frame's shafts with the surface velocity and clamps them to the
//! current neighbourhood, and the shared apply pass adds the result. Turning
//! the feature on makes the shared linear depth run at full resolution.

use super::SCENE_FORMAT;
use super::linear_depth::DepthViews;
use super::post::{BindKind, FullscreenTarget, PostPass, create_general_image, host_uniform_slots};
use super::vulkan::{self, GpuBuffer, GpuContext, GpuImage};
use crate::lighting::LightingFrame;
use crate::render::{GodRayMode, GodRaySettings};
use ash::vk;
use glam::{Mat4, Vec3, Vec4};
use std::sync::Arc;

const SCREEN_MASK_WGSL: &str = include_str!("god_rays_screen_mask.wgsl");
const SCREEN_BLUR_WGSL: &str = include_str!("god_rays_screen_blur.wgsl");
const VOL_TRACE_WGSL: &str = include_str!("god_rays_vol_trace.wgsl");
const VOL_TEMPORAL_WGSL: &str = include_str!("god_rays_vol_temporal.wgsl");
const APPLY_WGSL: &str = include_str!("god_rays_apply.wgsl");
/// Working image format: rgb additive light (or the mask), a = 1.
const TARGET_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const PARAMS_SIZE: u64 = std::mem::size_of::<GodRayParams>() as u64;
const LIGHTING_SIZE: u64 = std::mem::size_of::<LightingFrame>() as u64;

/// CPU mirror of `GodRayParams` in the god-ray shaders (256 bytes, all vec4s
/// and mat4s so there is no padding to track).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GodRayParams {
    /// Working width, height, 1/width, 1/height.
    pub size: [f32; 4],
    /// Render width, height, 1/width, 1/height.
    pub full: [f32; 4],
    /// Linear depth width, height, 1/width, 1/height.
    pub depth: [f32; 4],
    /// Near, far, tan(fov_y / 2), aspect.
    pub proj: [f32; 4],
    /// World-from-view transform, used to reconstruct world positions.
    pub world_from_view: [[f32; 4]; 4],
    /// xyz camera position, w unused.
    pub cam_pos: [f32; 4],
    /// xyz direction TO the sun, world space.
    pub sun_dir: [f32; 4],
    /// xyz direction TO the sun, view space.
    pub sun_view: [f32; 4],
    /// rgb sun colour * intensity * tint.
    pub sun_color: [f32; 4],
    /// xy sun screen uv (bottom-up, may sit outside 0..1), z on-screen fade.
    pub sun_uv: [f32; 4],
    /// x density, y decay, z anisotropy, w max distance.
    pub set0: [f32; 4],
    /// x occlusion, y sun size (rad), z steps, w history weight.
    pub set1: [f32; 4],
    /// x height falloff, y base height, z frame index, w history reset.
    pub set2: [f32; 4],
}

/// Everything the camera, environment and settings contribute to one frame's
/// god rays.
pub(crate) struct GodRayFrame<'a> {
    pub settings: &'a GodRaySettings,
    /// Unjittered camera view.
    pub view: Mat4,
    /// Unjittered camera view-projection.
    pub view_projection: Mat4,
    pub cam_pos: Vec3,
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub aspect: f32,
    /// Render size and linear depth size.
    pub full: (u32, u32),
    pub depth: (u32, u32),
    pub sun_dir: Vec3,
    pub sun_color: Vec3,
    pub frame: u64,
    /// History is invalid this frame.
    pub reset: bool,
}

impl GodRayParams {
    /// Build the block for `frame` at `working` resolution.
    pub(crate) fn new(frame: &GodRayFrame<'_>, working: (u32, u32)) -> Self {
        let s = frame.settings.sanitised();
        let (fw, fh) = (frame.full.0.max(1) as f32, frame.full.1.max(1) as f32);
        let (ww, wh) = (working.0.max(1) as f32, working.1.max(1) as f32);
        let (dw, dh) = (frame.depth.0.max(1) as f32, frame.depth.1.max(1) as f32);
        let sun = frame.sun_dir.normalize_or_zero();
        let sun_view = (frame.view * Vec4::new(sun.x, sun.y, sun.z, 0.0))
            .truncate()
            .normalize_or_zero();
        // Sun position at infinity on screen; fades out as it leaves the view.
        let clip = frame.view_projection * Vec4::new(sun.x, sun.y, sun.z, 0.0);
        let mut sun_uv = [0.5, 0.5, 0.0, 0.0];
        if clip.w > 1e-4 {
            let ndc = clip.truncate() / clip.w;
            let raw = [ndc.x * 0.5 + 0.5, ndc.y * 0.5 + 0.5];
            let out_x = ((raw[0] - 0.5).abs() - 0.5).max(0.0);
            let out_y = ((raw[1] - 0.5).abs() - 0.5).max(0.0);
            let outside = out_x.max(out_y);
            let t = (outside / 0.35).clamp(0.0, 1.0);
            let fade = 1.0 - t * t * (3.0 - 2.0 * t);
            sun_uv = [raw[0].clamp(-0.5, 1.5), raw[1].clamp(-0.5, 1.5), fade, 0.0];
        }
        let tint = s.color;
        let color = [
            frame.sun_color.x * s.intensity * tint[0],
            frame.sun_color.y * s.intensity * tint[1],
            frame.sun_color.z * s.intensity * tint[2],
            0.0,
        ];
        Self {
            size: [ww, wh, 1.0 / ww, 1.0 / wh],
            full: [fw, fh, 1.0 / fw, 1.0 / fh],
            depth: [dw, dh, 1.0 / dw, 1.0 / dh],
            proj: [
                frame.near,
                frame.far,
                (frame.fov_y * 0.5).tan(),
                frame.aspect,
            ],
            world_from_view: frame.view.inverse().to_cols_array_2d(),
            cam_pos: [frame.cam_pos.x, frame.cam_pos.y, frame.cam_pos.z, 0.0],
            sun_dir: [sun.x, sun.y, sun.z, 0.0],
            sun_view: [sun_view.x, sun_view.y, sun_view.z, 0.0],
            sun_color: color,
            sun_uv,
            set0: [s.density, s.decay, s.anisotropy, s.max_distance],
            set1: [
                s.occlusion,
                s.sun_size.to_radians(),
                s.steps as f32,
                s.history_weight,
            ],
            set2: [
                s.height_falloff,
                s.base_height,
                (frame.frame % 64) as f32,
                if frame.reset { 1.0 } else { 0.0 },
            ],
        }
    }
}

/// Pass inputs of [`GodRays::record`].
pub(crate) struct GodRayTargets {
    /// Scene colour (blended onto).
    pub colour: vk::ImageView,
    /// Shared linear depth now and previous frame.
    pub depth: DepthViews,
    /// Full-resolution scene velocity (prev_uv - curr_uv).
    pub velocity: vk::ImageView,
    /// Sun shadow map array, when shadows are on.
    pub shadow: Option<vk::ImageView>,
    /// Cloud shadow map of this frame slot, when clouds shadow the sun.
    pub cloud_shadow: Option<vk::ImageView>,
    /// Render region (viewport and scissor).
    pub region: (vk::Viewport, vk::Rect2D),
}

const APPLY_TARGET: FullscreenTarget = FullscreenTarget {
    colour: &[SCENE_FORMAT],
    blend: true,
    depth_equal: None,
};

/// God-ray resources for one mode, resolution and settings value.
pub(crate) struct GodRays {
    ctx: Arc<GpuContext>,
    built_for: GodRaySettings,
    mode: GodRayMode,
    working: (u32, u32),
    /// Screen-space sun-visibility mask.
    mask: Option<GpuImage>,
    /// Volumetric raw march output.
    raw: Option<GpuImage>,
    /// Volumetric history ping-pong; the last record wrote `history[1 - write]`.
    history: Option<[GpuImage; 2]>,
    /// Screen-space final shafts.
    screen_out: Option<GpuImage>,
    mask_pass: Option<PostPass>,
    blur_pass: Option<PostPass>,
    trace_pass: Option<PostPass>,
    temporal_pass: Option<PostPass>,
    apply: PostPass,
    linear: vk::Sampler,
    shadow_compare: vk::Sampler,
    dummy_shadow: GpuImage,
    dummy_cloud: GpuImage,
    params: Vec<GpuBuffer>,
    lighting: Vec<GpuBuffer>,
    write: usize,
    primed: bool,
}

impl GodRays {
    /// Build the passes and images for `settings` at the render size `full`.
    pub(crate) fn new(ctx: &Arc<GpuContext>, settings: &GodRaySettings, full: (u32, u32)) -> Self {
        let settings = settings.sanitised();
        let working = settings.resolution.size(full);
        let mode = settings.mode;
        let mut mask = None;
        let mut raw = None;
        let mut history = None;
        let mut screen_out = None;
        let mut mask_pass = None;
        let mut blur_pass = None;
        let mut trace_pass = None;
        let mut temporal_pass = None;
        match mode {
            GodRayMode::ScreenSpace => {
                mask = Some(create_general_image(
                    ctx,
                    "god rays mask",
                    working,
                    TARGET_FORMAT,
                ));
                screen_out = Some(create_general_image(
                    ctx,
                    "god rays shafts",
                    working,
                    TARGET_FORMAT,
                ));
                mask_pass = Some(PostPass::new(
                    ctx,
                    "god rays screen mask",
                    SCREEN_MASK_WGSL,
                    c"mask",
                    &[
                        BindKind::Uniform,
                        BindKind::Sampled,
                        BindKind::Sampled,
                        BindKind::ComparisonSampler,
                        BindKind::Uniform,
                        BindKind::Sampled,
                        BindKind::Sampler,
                        BindKind::Storage(TARGET_FORMAT),
                    ],
                ));
                blur_pass = Some(PostPass::new(
                    ctx,
                    "god rays screen blur",
                    SCREEN_BLUR_WGSL,
                    c"blur",
                    &[
                        BindKind::Uniform,
                        BindKind::Sampled,
                        BindKind::Sampled,
                        BindKind::Sampler,
                        BindKind::Storage(TARGET_FORMAT),
                    ],
                ));
            }
            GodRayMode::Volumetric => {
                raw = Some(create_general_image(
                    ctx,
                    "god rays raw",
                    working,
                    TARGET_FORMAT,
                ));
                history = Some([
                    create_general_image(ctx, "god rays history 0", working, TARGET_FORMAT),
                    create_general_image(ctx, "god rays history 1", working, TARGET_FORMAT),
                ]);
                trace_pass = Some(PostPass::new(
                    ctx,
                    "god rays volumetric trace",
                    VOL_TRACE_WGSL,
                    c"trace",
                    &[
                        BindKind::Uniform,
                        BindKind::Sampled,
                        BindKind::Sampled,
                        BindKind::ComparisonSampler,
                        BindKind::Uniform,
                        BindKind::Sampled,
                        BindKind::Sampler,
                        BindKind::Storage(TARGET_FORMAT),
                    ],
                ));
                temporal_pass = Some(PostPass::new(
                    ctx,
                    "god rays volumetric temporal",
                    VOL_TEMPORAL_WGSL,
                    c"temporal",
                    &[
                        BindKind::Uniform,
                        BindKind::Sampled,
                        BindKind::Sampled,
                        BindKind::Sampled,
                        BindKind::Sampled,
                        BindKind::Sampled,
                        BindKind::Sampler,
                        BindKind::Storage(TARGET_FORMAT),
                    ],
                ));
            }
        }
        let apply = PostPass::new_fullscreen(
            ctx,
            "god rays apply",
            APPLY_WGSL,
            &[BindKind::Sampled, BindKind::Sampler],
            APPLY_TARGET,
        );
        let linear = ctx.create_sampler("god rays linear sampler");
        let shadow_compare = create_shadow_compare(ctx);
        let dummy_shadow = ctx.create_image_array_mips(
            "god rays dummy shadow",
            1,
            1,
            ctx.shadow_depth_format(),
            vk::ImageUsageFlags::SAMPLED,
            1,
            1,
        );
        ctx.one_shot(|cmd| unsafe {
            vulkan::image_barrier(
                ctx.device(),
                cmd,
                dummy_shadow.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::empty(),
                vk::AccessFlags::SHADER_READ,
                vk::ImageAspectFlags::DEPTH,
            );
        });
        let dummy_cloud = create_general_image(
            ctx,
            "god rays dummy cloud shadow",
            (1, 1),
            vk::Format::R32_SFLOAT,
        );
        Self {
            ctx: Arc::clone(ctx),
            built_for: settings,
            mode,
            working,
            mask,
            raw,
            history,
            screen_out,
            mask_pass,
            blur_pass,
            trace_pass,
            temporal_pass,
            apply,
            linear,
            shadow_compare,
            dummy_shadow,
            dummy_cloud,
            params: host_uniform_slots(ctx, "god rays params", PARAMS_SIZE),
            lighting: host_uniform_slots(ctx, "god rays lighting", LIGHTING_SIZE),
            write: 0,
            primed: false,
        }
    }

    /// The settings the chain was built for (sanitised).
    pub(crate) fn built_for(&self) -> &GodRaySettings {
        &self.built_for
    }

    /// Force the next record to reset the temporal history.
    pub(crate) fn invalidate_history(&mut self) {
        self.primed = false;
    }

    /// Store this frame's shadow lighting block for `slot`: the shadow and
    /// cloud lookups read a copy of the scene's `LightingFrame`.
    pub(crate) fn upload_lighting(&mut self, slot: usize, block: &LightingFrame) {
        let slots = self.lighting.len();
        self.lighting[slot % slots].write(0, bytemuck::bytes_of(block));
    }

    /// Record the god-ray passes for `slot`, after the sky/fog pass and before
    /// the transparent pass. The apply pass runs in a rendering scope of its
    /// own over `targets.region`.
    pub(crate) fn record(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        slot: usize,
        frame: &GodRayFrame<'_>,
        targets: &GodRayTargets,
        mark: &mut dyn FnMut(&'static str),
    ) {
        let mut params = GodRayParams::new(frame, self.working);
        if !self.primed || frame.reset {
            params.set2[3] = 1.0;
        }
        let slots = self.params.len();
        let slot_idx = slot % slots;
        self.params[slot_idx].write(0, bytemuck::bytes_of(&params));
        let block = &self.params[slot_idx];
        let light = &self.lighting[slot_idx];
        let (ww, wh) = self.working;
        let shadow = targets.shadow.unwrap_or(self.dummy_shadow.view);
        let cloud = targets.cloud_shadow.unwrap_or(self.dummy_cloud.view);
        let output = match self.mode {
            GodRayMode::ScreenSpace => {
                let mask = self.mask.as_ref().expect("screen god rays mask");
                let out = self.screen_out.as_ref().expect("screen god rays output");
                let pass = self.mask_pass.as_ref().expect("screen god rays mask pass");
                mark("god rays mask");
                pass.bind_uniform(slot, 0, block, PARAMS_SIZE);
                pass.bind_sampled(slot, 1, targets.depth.now);
                pass.bind_sampled_in(slot, 2, shadow, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                pass.bind_sampler(slot, 3, self.shadow_compare);
                pass.bind_uniform(slot, 4, light, LIGHTING_SIZE);
                pass.bind_sampled(slot, 5, cloud);
                pass.bind_sampler(slot, 6, self.linear);
                pass.bind_storage(slot, 7, mask.view, TARGET_FORMAT);
                pass.dispatch(cmd, slot, ww, wh);

                let blur = self.blur_pass.as_ref().expect("screen god rays blur pass");
                mark("god rays blur");
                blur.bind_uniform(slot, 0, block, PARAMS_SIZE);
                blur.bind_sampled(slot, 1, mask.view);
                blur.bind_sampled(slot, 2, targets.depth.now);
                blur.bind_sampler(slot, 3, self.linear);
                blur.bind_storage(slot, 4, out.view, TARGET_FORMAT);
                blur.dispatch_after_compute(cmd, slot, ww, wh);
                out.view
            }
            GodRayMode::Volumetric => {
                let raw = self.raw.as_ref().expect("volumetric god rays raw");
                let history = self.history.as_ref().expect("volumetric god rays history");
                let trace = self.trace_pass.as_ref().expect("god rays trace pass");
                mark("god rays volumetric trace");
                trace.bind_uniform(slot, 0, block, PARAMS_SIZE);
                trace.bind_sampled(slot, 1, targets.depth.now);
                trace.bind_sampled_in(slot, 2, shadow, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                trace.bind_sampler(slot, 3, self.shadow_compare);
                trace.bind_uniform(slot, 4, light, LIGHTING_SIZE);
                trace.bind_sampled(slot, 5, cloud);
                trace.bind_sampler(slot, 6, self.linear);
                trace.bind_storage(slot, 7, raw.view, TARGET_FORMAT);
                trace.dispatch(cmd, slot, ww, wh);

                let temporal = self.temporal_pass.as_ref().expect("god rays temporal pass");
                let w = self.write;
                let r = 1 - w;
                mark("god rays volumetric temporal");
                temporal.bind_uniform(slot, 0, block, PARAMS_SIZE);
                temporal.bind_sampled(slot, 1, raw.view);
                temporal.bind_sampled(slot, 2, targets.depth.now);
                temporal.bind_sampled(slot, 3, targets.velocity);
                temporal.bind_sampled(slot, 4, history[r].view);
                temporal.bind_sampled(slot, 5, targets.depth.prev);
                temporal.bind_sampler(slot, 6, self.linear);
                temporal.bind_storage(slot, 7, history[w].view, TARGET_FORMAT);
                temporal.dispatch_after_compute(cmd, slot, ww, wh);
                self.write = r;
                history[w].view
            }
        };
        self.primed = true;

        mark("god rays apply");
        self.apply.bind_sampled(slot, 0, output);
        self.apply.bind_sampler(slot, 1, self.linear);
        let colour = vk::RenderingAttachmentInfo::default()
            .image_view(targets.colour)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let colours = [colour];
        let info = vk::RenderingInfo::default()
            .render_area(targets.region.1)
            .layer_count(1)
            .color_attachments(&colours);
        unsafe {
            device.cmd_begin_rendering(cmd, &info);
            device.cmd_set_viewport(cmd, 0, &[targets.region.0]);
            device.cmd_set_scissor(cmd, 0, &[targets.region.1]);
        }
        self.apply.draw_fullscreen(cmd, slot);
        unsafe { device.cmd_end_rendering(cmd) };
        super::sky_frame::barrier_all(device, cmd);
    }
}

impl Drop for GodRays {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device().device_wait_idle();
            self.ctx.device().destroy_sampler(self.linear, None);
            self.ctx.device().destroy_sampler(self.shadow_compare, None);
        }
    }
}

/// Comparison sampler for the shadow map: hardware PCF-style compare, clamped.
fn create_shadow_compare(ctx: &Arc<GpuContext>) -> vk::Sampler {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .compare_enable(true)
        .compare_op(vk::CompareOp::LESS_OR_EQUAL);
    unsafe { ctx.device().create_sampler(&info, None) }
        .unwrap_or_else(|err| panic!("god rays shadow compare sampler: {err:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn god_ray_params_block_matches_wgsl_layout() {
        assert_eq!(std::mem::size_of::<GodRayParams>(), 256);
        assert_eq!(std::mem::offset_of!(GodRayParams, size), 0);
        assert_eq!(std::mem::offset_of!(GodRayParams, full), 16);
        assert_eq!(std::mem::offset_of!(GodRayParams, depth), 32);
        assert_eq!(std::mem::offset_of!(GodRayParams, proj), 48);
        assert_eq!(std::mem::offset_of!(GodRayParams, world_from_view), 64);
        assert_eq!(std::mem::offset_of!(GodRayParams, cam_pos), 128);
        assert_eq!(std::mem::offset_of!(GodRayParams, sun_dir), 144);
        assert_eq!(std::mem::offset_of!(GodRayParams, sun_view), 160);
        assert_eq!(std::mem::offset_of!(GodRayParams, sun_color), 176);
        assert_eq!(std::mem::offset_of!(GodRayParams, sun_uv), 192);
        assert_eq!(std::mem::offset_of!(GodRayParams, set0), 208);
        assert_eq!(std::mem::offset_of!(GodRayParams, set1), 224);
        assert_eq!(std::mem::offset_of!(GodRayParams, set2), 240);
    }

    #[test]
    fn god_ray_params_follow_the_settings() {
        let settings = GodRaySettings {
            intensity: 2.0,
            color: [1.0, 0.5, 0.25],
            ..GodRaySettings::volumetric()
        };
        let view = Mat4::IDENTITY;
        let view_projection = Mat4::perspective_rh(1.0, 2.0, 0.1, 100.0);
        let frame = GodRayFrame {
            settings: &settings,
            view,
            view_projection,
            cam_pos: Vec3::ZERO,
            near: 0.1,
            far: 100.0,
            fov_y: 1.0,
            aspect: 2.0,
            full: (1280, 720),
            depth: (1280, 720),
            // Behind the camera along +z (camera looks down -z).
            sun_dir: Vec3::Z,
            sun_color: Vec3::new(1.0, 2.0, 3.0),
            frame: 70,
            reset: false,
        };
        let p = GodRayParams::new(&frame, (640, 360));
        assert_eq!(p.size, [640.0, 360.0, 1.0 / 640.0, 1.0 / 360.0]);
        assert_eq!(p.full[..2], [1280.0, 720.0]);
        assert_eq!(p.sun_color, [2.0, 2.0, 1.5, 0.0]);
        // Solar disc behind the camera: no on-screen shafts.
        assert_eq!(p.sun_uv[2], 0.0);
        assert_eq!(p.set1[2], 48.0);
        assert_eq!(p.set2[2], 6.0);
        let mut front = frame;
        front.sun_dir = Vec3::new(0.0, 0.0, -1.0);
        let p = GodRayParams::new(&front, (640, 360));
        assert!((p.sun_uv[0] - 0.5).abs() < 1e-5);
        assert!((p.sun_uv[1] - 0.5).abs() < 1e-5);
        assert!((p.sun_uv[2] - 1.0).abs() < 1e-5);
    }
}
