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

use super::post::{BindKind, PostPass, create_general_image, host_uniform_slots_sized};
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
    /// Tint the whole output cyan (generated-frame verification). Rides in
    /// `fill.w`, which late-latch warps leave at 0.
    pub tint_generated: bool,
}

/// What [`FrameWarp::record_dispatch`] bound for the dispatch, kept so
/// [`FrameWarp::write_params`] can build the block after the latch.
struct PendingWarp {
    depth_size: (u32, u32),
    jitter: [f32; 2],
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
    pending: Option<PendingWarp>,
}

impl FrameWarp {
    pub(crate) fn new(ctx: &Arc<GpuContext>, size: (u32, u32)) -> Self {
        Self::new_sized(ctx, size, ctx.max_frames_in_flight())
    }

    /// [`Self::new`] with an explicit pipeline slot count (the
    /// frame-generation presenter rings deeper than frames in flight).
    pub(crate) fn new_sized(ctx: &Arc<GpuContext>, size: (u32, u32), slots: usize) -> Self {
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
        let pass = PostPass::new_sized(ctx, "frame warp", WARP_WGSL, c"main", &kinds, slots);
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
            params: host_uniform_slots_sized(ctx, "frame warp params", PARAMS_SIZE, slots),
            size,
            pending: None,
        }
    }

    pub(crate) fn size(&self) -> (u32, u32) {
        self.size
    }

    /// Forget the history (camera cut, resize, settings change).
    pub(crate) fn reset(&mut self) {
        self.history_camera = None;
    }

    /// Record the warp dispatch for `slot` and return the image and view to
    /// blit from. The uniform block is not written here: the latched camera
    /// is only known later, so [`Self::write_params`] fills the slot's block
    /// after the latch and before the command buffer is submitted (the
    /// buffers are host-coherent). The caller has made the colour, depth and
    /// velocity writes visible to compute reads (a barrier at the head of
    /// the late command buffer does).
    pub(crate) fn record_dispatch(
        &mut self,
        cmd: vk::CommandBuffer,
        slot: usize,
        inputs: &WarpInputs,
    ) -> (vk::Image, vk::ImageView) {
        debug_assert_eq!(inputs.color_size, self.size, "warp output size");
        let (w, h) = self.size;
        let write = self.write;
        let read = 1 - write;
        self.write = read;
        self.pending = Some(PendingWarp {
            depth_size: inputs.depth_size,
            jitter: inputs.jitter,
        });
        let slots = self.params.len();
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
        (self.outputs[write].image, self.outputs[write].view)
    }

    /// Write `slot`'s uniform block for the dispatch
    /// [`Self::record_dispatch`] recorded, from the latched `cameras`.
    /// Must run before that command buffer is submitted.
    pub(crate) fn write_params(
        &mut self,
        slot: usize,
        cameras: &WarpCameras,
        settings: &FrameWarpSettings,
    ) {
        let Some(pending) = self.pending.as_ref() else {
            debug_assert!(false, "frame warp params written without a dispatch");
            return;
        };
        let settings = settings.sanitised();
        let (w, h) = self.size;
        let (dw, dh) = (pending.depth_size.0.max(1), pending.depth_size.1.max(1));
        let history_valid = self.history_camera.is_some();
        let params = WarpParams {
            out_size: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
            depth_size: [dw as f32, dh as f32, 1.0 / dw as f32, 1.0 / dh as f32],
            jitter: [pending.jitter[0], pending.jitter[1], 0.0, 0.0],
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
                if cameras.tint_generated { 1.0 } else { 0.0 },
            ],
        };
        let slots = self.params.len();
        self.params[slot % slots].write(0, bytemuck::bytes_of(&params));
        self.history_camera = Some(cameras.latched);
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
    use glam::{Vec2, Vec3, Vec4};

    #[test]
    fn frame_warp_params_block_matches_wgsl_layout() {
        // Three vec4s, six mat4x4s, two vec4s, all 16-byte aligned.
        assert_eq!(std::mem::size_of::<WarpParams>(), 3 * 16 + 6 * 64 + 2 * 16);
        assert_eq!(std::mem::offset_of!(WarpParams, src_clip_from_world), 48);
        assert_eq!(std::mem::offset_of!(WarpParams, params), 48 + 6 * 64);
        assert_eq!(std::mem::offset_of!(WarpParams, fill), 48 + 6 * 64 + 16);
    }

    // --- CPU reference of warp.wgsl (extrapolation off, history unused). ---
    // Mirrors depth_texel/world_at/project_uv/warp/solve and the two-seed
    // choice in main, over a synthetic depth field: a back plane at z = -20
    // with a box face at z = -5 in front of it, seen by a camera at the
    // origin looking down -Z, so depth texels are exact analytic values.

    const RW: usize = 96;
    const RH: usize = 72;
    const BOX_HALF: f32 = 1.2;
    const BOX_Z: f32 = -5.0;
    const PLANE_Z: f32 = -20.0;

    fn ref_projection() -> Mat4 {
        Mat4::perspective_rh(70f32.to_radians(), RW as f32 / RH as f32, 0.1, 100.0)
    }

    fn ref_vp(position: Vec3, forward: Vec3) -> Mat4 {
        ref_projection() * Mat4::look_to_rh(position, forward, Vec3::Y)
    }

    fn ref_ray(inv_vp: Mat4, uv: Vec2) -> (Vec3, Vec3) {
        let ndc = uv * 2.0 - Vec2::ONE;
        let a = inv_vp * Vec4::new(ndc.x, ndc.y, 0.0, 1.0);
        let b = inv_vp * Vec4::new(ndc.x, ndc.y, 1.0, 1.0);
        let (a, b) = (a.truncate() / a.w, b.truncate() / b.w);
        (a, (b - a).normalize())
    }

    /// Nearest of the back plane and the box face along the ray.
    fn ref_intersect(origin: Vec3, dir: Vec3) -> Option<(f32, Vec3, bool)> {
        let plane = |z: f32| (z - origin.z) / dir.z;
        let tp = plane(PLANE_Z);
        let mut best = (tp, origin + dir * tp, false);
        let tb = plane(BOX_Z);
        if tb > 0.0 {
            let p = origin + dir * tb;
            if p.x.abs() <= BOX_HALF && p.y.abs() <= BOX_HALF {
                best = (tb, p, true);
            }
        }
        (best.0 > 0.0).then_some(best)
    }

    fn ref_depth_of(vp: Mat4, point: Vec3) -> f32 {
        let c = vp * point.extend(1.0);
        c.z / c.w
    }

    fn ref_project(vp: Mat4, point: Vec3) -> Vec2 {
        let c = vp * point.extend(1.0);
        (c.truncate() / c.w).truncate() * 0.5 + Vec2::splat(0.5)
    }

    /// The synthetic scene's depth texels for the source camera.
    fn ref_depth_field(src_pos: Vec3, src_vp: Mat4) -> Vec<f32> {
        let inv = src_vp.inverse();
        let mut depth = vec![1.0f32; RW * RH];
        for j in 0..RH {
            for i in 0..RW {
                let uv = Vec2::new((i as f32 + 0.5) / RW as f32, (j as f32 + 0.5) / RH as f32);
                let (_, dir) = ref_ray(inv, uv);
                let (_, point, _) = ref_intersect(src_pos, dir).expect("plane hit");
                depth[j * RW + i] = ref_depth_of(src_vp, point);
            }
        }
        depth
    }

    #[derive(Clone, Copy)]
    struct RefSolve {
        p: Vec2,
        depth: f32,
        err: f32,
    }

    struct RefWarp {
        depth: Vec<f32>,
        src_vp: Mat4,
        src_inv: Mat4,
        dst_vp: Mat4,
        dst_inv: Mat4,
        iterations: u32,
        tolerance: f32,
        search_texels: f32,
        jitter: Vec2,
    }

    impl RefWarp {
        fn depth_at(&self, uv: Vec2) -> f32 {
            let t = uv * Vec2::new(RW as f32, RH as f32) - 0.5 - self.jitter;
            let x = t.x.round().clamp(0.0, (RW - 1) as f32) as usize;
            let y = t.y.round().clamp(0.0, (RH - 1) as f32) as usize;
            self.depth[y * RW + x]
        }

        fn world_at(&self, uv: Vec2, depth: f32) -> Vec3 {
            let h = self.src_inv * Vec4::new(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, depth, 1.0);
            h.truncate() / h.w
        }

        fn project_uv(m: Mat4, world: Vec3) -> (Vec2, bool) {
            let c = m * world.extend(1.0);
            let w = c.w.max(1e-6);
            (Vec2::new(c.x / w, c.y / w) * 0.5 + 0.5, c.w > 1e-6)
        }

        /// warp(p) with extrapolate = 0.
        fn warp(&self, p: Vec2) -> (Vec2, f32, bool) {
            let d = self.depth_at(p);
            let world = self.world_at(p, d);
            let (uv, front) = Self::project_uv(self.dst_vp, world);
            (uv, d, front)
        }

        fn solve(&self, q: Vec2, seed: Vec2) -> RefSolve {
            let out = Vec2::new(RW as f32, RH as f32);
            let mut s = RefSolve {
                p: seed,
                depth: 1.0,
                err: 1e9,
            };
            let mut done = false;
            for i in 0..self.iterations {
                let (uv, d, front) = self.warp(s.p);
                s.depth = d;
                if !front {
                    s.err = 1e9;
                    done = true;
                    break;
                }
                let e = q - uv;
                s.err = (e * out).length();
                if s.err < self.tolerance * 0.25 {
                    done = true;
                    break;
                }
                s.p += e * if i > 3 { 0.7 } else { 1.0 };
            }
            if !done {
                let (uv, d, front) = self.warp(s.p);
                s.depth = d;
                s.err = if front {
                    ((q - uv) * out).length()
                } else {
                    1e9
                };
            }
            s
        }

        fn dst_direction(&self, q: Vec2) -> Vec3 {
            let ndc = q * 2.0 - Vec2::ONE;
            let a = self.dst_inv * Vec4::new(ndc.x, ndc.y, 0.0, 1.0);
            let b = self.dst_inv * Vec4::new(ndc.x, ndc.y, 1.0, 1.0);
            ((b.truncate() / b.w) - (a.truncate() / a.w)).normalize()
        }

        fn infinity_uv(&self, dir: Vec3) -> (Vec2, bool) {
            let c = self.src_vp * dir.extend(0.0);
            let w = c.w.max(1e-6);
            (Vec2::new(c.x / w, c.y / w) * 0.5 + 0.5, c.w > 1e-6)
        }

        /// The shader's two-seed choice; returns the chosen source uv and
        /// whether it converged (confidence 1 in the shader's terms).
        fn solve_pixel(&self, q: Vec2) -> (Vec2, bool) {
            let dir = self.dst_direction(q);
            let (inf, inf_front) = self.infinity_uv(dir);
            let a = self.solve(q, if inf_front { inf } else { q });
            let r = self.search_texels / RW as f32;
            let ry = self.search_texels / (RH as f32);
            let mut near_d = 1.0f32;
            for dj in -1..=1 {
                for di in -1..=1 {
                    near_d =
                        near_d.min(self.depth_at(a.p + Vec2::new(di as f32 * r, dj as f32 * ry)));
                }
            }
            let mut seed_b = a.p;
            if near_d < 1.0 {
                let ndc = q * 2.0 - Vec2::ONE;
                let n0 = self.dst_inv * Vec4::new(ndc.x, ndc.y, 0.0, 1.0);
                let origin = n0.truncate() / n0.w;
                let guess = self.world_at(a.p, near_d);
                let dist = guess.distance(origin);
                let (s_uv, front) = Self::project_uv(self.src_vp, origin + dir * dist);
                if front {
                    seed_b = s_uv;
                }
            }
            let b = self.solve(q, seed_b);
            let a_ok = a.err < self.tolerance;
            let b_ok = b.err < self.tolerance;
            let mut chosen = a;
            let mut converged = true;
            if a_ok && b_ok {
                if b.depth < a.depth {
                    chosen = b;
                }
            } else if b_ok {
                chosen = b;
            } else if !a_ok {
                if b.depth > a.depth {
                    chosen = b;
                }
                converged = false;
            }
            (chosen.p, converged)
        }
    }

    fn ref_warp(src_pos: Vec3, src_dir: Vec3, dst_pos: Vec3, dst_dir: Vec3) -> RefWarp {
        let src_vp = ref_vp(src_pos, src_dir);
        RefWarp {
            depth: ref_depth_field(src_pos, src_vp),
            src_inv: src_vp.inverse(),
            src_vp,
            dst_vp: ref_vp(dst_pos, dst_dir),
            dst_inv: ref_vp(dst_pos, dst_dir).inverse(),
            iterations: 6,
            tolerance: 0.75,
            search_texels: 2.0,
            jitter: Vec2::ZERO,
        }
    }

    fn out_uv(i: usize, j: usize) -> Vec2 {
        Vec2::new((i as f32 + 0.5) / RW as f32, (j as f32 + 0.5) / RH as f32)
    }

    #[test]
    fn frame_warp_cpu_identity_latch_maps_every_pixel_to_itself() {
        let w = ref_warp(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO, Vec3::NEG_Z);
        let mut max_err_px = 0.0f32;
        let mut converged = 0usize;
        for j in 0..RH {
            for i in 0..RW {
                let q = out_uv(i, j);
                let (p, ok) = w.solve_pixel(q);
                max_err_px = max_err_px.max((p - q).x.abs() * RW as f32);
                max_err_px = max_err_px.max((p - q).y.abs() * RH as f32);
                converged += usize::from(ok);
            }
        }
        assert_eq!(
            converged,
            RW * RH,
            "identity latch must converge everywhere"
        );
        assert!(
            max_err_px < 0.05,
            "identity latch moved a pixel by {max_err_px}px"
        );
    }

    #[test]
    fn frame_warp_cpu_yaw_matches_rotation_homography() {
        // Latched camera yawed 3 degrees from the rendered one, same centre:
        // every depth must land on the rotation homography.
        let yaw = (-90.0f32 + 3.0).to_radians();
        let dir = Vec3::new(yaw.cos(), 0.0, yaw.sin());
        let w = ref_warp(Vec3::ZERO, Vec3::NEG_Z, Vec3::ZERO, dir);
        let mut checked = 0usize;
        let mut max_err_px = 0.0f32;
        for j in 2..RH - 2 {
            for i in 2..RW - 2 {
                let q = out_uv(i, j);
                let expected = w.infinity_uv(w.dst_direction(q)).0;
                if expected.x < 0.02 || expected.x > 0.98 || expected.y < 0.02 || expected.y > 0.98
                {
                    continue;
                }
                let (p, ok) = w.solve_pixel(q);
                assert!(ok, "yaw solve did not converge at {q}");
                let err = ((p - expected) * Vec2::new(RW as f32, RH as f32)).length();
                max_err_px = max_err_px.max(err);
                checked += 1;
            }
        }
        assert!(checked > 5000, "checked only {checked} pixels");
        assert!(
            max_err_px < 1.0,
            "yaw solve off the homography by {max_err_px}px"
        );
    }

    #[test]
    fn frame_warp_cpu_strafe_parallax_and_disocclusion() {
        let dst_pos = Vec3::new(0.3, 0.0, 0.0);
        let w = ref_warp(Vec3::ZERO, Vec3::NEG_Z, dst_pos, Vec3::NEG_Z);
        // Analytic classification per output pixel: occluded from the
        // rendered camera if its ray meets other geometry first.
        let mut occluded = vec![false; RW * RH];
        let mut on_box = vec![false; RW * RH];
        let mut expected = vec![Vec2::ZERO; RW * RH];
        for j in 0..RH {
            for i in 0..RW {
                let q = out_uv(i, j);
                let (_, ray) = ref_ray(w.dst_inv, q);
                let (_, point, box_hit) = ref_intersect(dst_pos, ray).expect("plane hit");
                let (_, first_point, _) =
                    ref_intersect(Vec3::ZERO, point.normalize()).expect("plane hit");
                occluded[j * RW + i] = (first_point - point).length() > 1e-3;
                on_box[j * RW + i] = box_hit;
                expected[j * RW + i] = ref_project(w.src_vp, point);
            }
        }
        let interior = |i: usize, j: usize| {
            i > 0 && j > 0 && i + 1 < RW && j + 1 < RH && {
                let v = occluded[j * RW + i];
                occluded[j * RW + i - 1] == v
                    && occluded[j * RW + i + 1] == v
                    && occluded[(j - 1) * RW + i] == v
                    && occluded[(j + 1) * RW + i] == v
            }
        };
        let mut visible = 0usize;
        let mut visible_bad = 0usize;
        let mut max_err_px = 0.0f32;
        let mut disoccluded = 0usize;
        let mut disoccluded_interior_converged = 0usize;
        let mut box_shift = Vec2::ZERO;
        let mut plane_shift = Vec2::ZERO;
        for j in 0..RH {
            for i in 0..RW {
                let q = out_uv(i, j);
                let (p, ok) = w.solve_pixel(q);
                let idx = j * RW + i;
                if occluded[idx] {
                    disoccluded += 1;
                    // Pixels on the strip boundary may legitimately converge
                    // onto the box-edge texel (within tolerance there); the
                    // strip interior must not.
                    if ok && interior(i, j) {
                        disoccluded_interior_converged += 1;
                    }
                } else {
                    visible += 1;
                    let err = ((p - expected[idx]) * Vec2::new(RW as f32, RH as f32)).length();
                    max_err_px = max_err_px.max(err);
                    if interior(i, j) && (!ok || err > 1.5) {
                        visible_bad += 1;
                    }
                    // Parallax samples: the box at the image centre, the
                    // plane well away from it.
                    if (i as f32 - RW as f32 / 2.0).abs() < 2.0
                        && (j as f32 - RH as f32 / 2.0).abs() < 2.0
                        && on_box[idx]
                    {
                        box_shift = p - q;
                    }
                    if i < 8 && (j as f32 - RH as f32 / 2.0).abs() < 2.0 && !on_box[idx] {
                        plane_shift = p - q;
                    }
                }
            }
        }
        assert!(disoccluded > 20, "strafe exposed no disocclusion strip");
        assert_eq!(
            disoccluded_interior_converged, 0,
            "{disoccluded_interior_converged} interior disoccluded pixels claim convergence"
        );
        assert!(
            visible_bad * 100 < visible,
            "{visible_bad} of {visible} visible pixels unconverged or off by >1.5px (max {max_err_px}px)"
        );
        // Parallax: the box (5 m) shifts far more than the plane (20 m) for
        // the same 0.3 m sideways move, and both shift against the move.
        let box_px = (box_shift * Vec2::new(RW as f32, RH as f32)).length();
        let plane_px = (plane_shift * Vec2::new(RW as f32, RH as f32)).length();
        assert!(
            box_px > 2.0 * plane_px && plane_px > 0.1,
            "box shift {box_px}px, plane shift {plane_px}px"
        );
    }
}
