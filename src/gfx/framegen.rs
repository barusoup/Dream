//! Frame generation: a presenter thread that warps the newest finished
//! real frame to the newest latched camera and presents the result
//! between real frames (extrapolation; no frame is held back).
//!
//! The render thread copies each finished real frame's colour, depth and
//! velocity into a double-buffered snapshot ring in the scene half of the
//! split submission and renders the UI into a matching layer image in the
//! late half. Timeline semaphores publish both halves (`ready` after the
//! copies, `ui_ready` after the late submission); the presenter waits
//! them, so it reads a consistent snapshot without ever blocking the
//! render thread. When the presenter is done with a slot it signals
//! `free`, which the next copy into that slot waits on the GPU.
//!
//! The presenter submits and presents on its own queue (when the device
//! offered a second one) so generated frames never queue behind the
//! scene submission; otherwise it submits on the main queue through the
//! serial tracker like any other work.

use super::frame::{BlitPush, FrameRecord};
use super::pipeline::{attachment_in, make_viewport, new_fence};
use super::post::general_layout;
use super::vulkan::{self, GpuContext, GpuImage};
use super::warp::{FrameWarp, WarpCameras, WarpInputs};
use super::{DEPTH_FORMAT, Renderer, SCENE_FORMAT, VELOCITY_FORMAT};
use crate::latency::ViewLatch;
use crate::render::{FrameGenSettings, FrameGenStats, RenderSettings};
use ash::vk;
use glam::Mat4;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const UI_BLEND_WGSL: &str = include_str!("ui_blend.wgsl");
/// Timestamp query pairs kept for the generated-warp GPU mean.
const QUERY_PAIRS: u32 = 16;
/// Presenter command-ring depth (snapshot ring stays double-buffered):
/// lets generated submits queue ahead instead of blocking on fences.
const PRESENT_RING: usize = 4;
/// Present instants kept for interval statistics.
const PRESENT_WINDOW: usize = 512;

/// One snapshot slot: the copied real-frame inputs plus the UI layer
/// rendered over it. All images stay in `GENERAL` layout.
struct SnapshotSlot {
    color: GpuImage,
    depth: GpuImage,
    velocity: GpuImage,
    ui: GpuImage,
}

/// The double-buffered snapshot ring and its timeline semaphores. Values
/// are per-slot cycles (`seq / 2 + 1`), strictly increasing per slot.
pub(super) struct SnapshotRing {
    slots: [SnapshotSlot; 2],
    /// Signalled by the render thread's scene half after the copies.
    pub(super) ready: [vk::Semaphore; 2],
    /// Signalled by the render thread's late half after the UI layer.
    pub(super) ui_ready: [vk::Semaphore; 2],
    /// Signalled by the presenter when it stops reading the slot.
    pub(super) free: [vk::Semaphore; 2],
}

/// What one published snapshot carries to the presenter.
#[derive(Clone)]
pub(super) struct SnapshotMeta {
    seq: u64,
    cycle: u64,
    slot: usize,
    rendered: Mat4,
    rendered_prev: Mat4,
    projection: Mat4,
    jitter: [f32; 2],
    color_size: (u32, u32),
    depth_size: (u32, u32),
    render_time: Instant,
    latch_time: Instant,
    real_dt_s: f32,
    has_ui: bool,
    /// The real frame composed directly into its swapchain image (no
    /// display image/present pass), so generated frames can too.
    direct: bool,
    settings: FrameGenSettings,
    blit_pipeline: vk::Pipeline,
    present_pipeline: vk::Pipeline,
    crosshair: bool,
    render_settings: RenderSettings,
}

#[derive(Default)]
struct GenStatsInner {
    presents: VecDeque<Instant>,
    real: u64,
    generated: u64,
    skipped: u64,
    cpu_us: f64,
    cpu_n: u64,
    latch_us: f64,
    latch_n: u64,
}

struct GenState {
    latest: Option<SnapshotMeta>,
    settings: FrameGenSettings,
    real_dt_s: f32,
    shutdown: bool,
}

/// Everything the presenter thread owns or shares with the render thread.
pub(super) struct GenShared {
    ctx: Arc<GpuContext>,
    pub(super) ring: SnapshotRing,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    render_finished: Vec<vk::Semaphore>,
    present_queue: Option<vk::Queue>,
    latch: Arc<Mutex<Option<Box<dyn ViewLatch>>>>,
    state: Mutex<GenState>,
    cvar: Condvar,
    shutdown: AtomicBool,
    stats: Mutex<GenStatsInner>,
    /// Presenter-only warp resources; the lock is uncontended (the render
    /// thread never touches this warp), it exists for `&mut` access.
    presenter_warp: Mutex<FrameWarp>,
    cmd_pool: vk::CommandPool,
    cmds: [vk::CommandBuffer; PRESENT_RING],
    fences: [vk::Fence; PRESENT_RING],
    acquire_sems: [vk::Semaphore; PRESENT_RING],
    display: GpuImage,
    blit_layout: vk::PipelineLayout,
    present_layout: vk::PipelineLayout,
    blend_pipeline: vk::Pipeline,
    blend_layout: vk::PipelineLayout,
    blend_dsl: vk::DescriptorSetLayout,
    /// Per-ring-slot sets: each is updated only after its own slot fence.
    blit_sets: [vk::DescriptorSet; PRESENT_RING],
    present_set: vk::DescriptorSet,
    blend_sets: [vk::DescriptorSet; PRESENT_RING],
    pools: Vec<vk::DescriptorPool>,
    query_pool: vk::QueryPool,
}

/// The render-thread half of the presenter: the shared state, the thread,
/// and the per-frame-slot blend sets the real-frame path composites with.
pub(super) struct PresenterHandle {
    pub(super) shared: Arc<GenShared>,
    thread: Option<JoinHandle<()>>,
    /// Next snapshot sequence to reserve (render thread only).
    next_seq: u64,
    /// Last sequence actually published (render thread only).
    published_seq: Option<u64>,
    /// Blend pipeline and layout (Copy handles; the presenter holds its
    /// own copies in `GenShared`).
    blend_pipeline: vk::Pipeline,
    blend_layout: vk::PipelineLayout,
    /// Per-frame-slot blend sets for the real-frame path.
    blend_sets_real: Vec<vk::DescriptorSet>,
    blend_pool: vk::DescriptorPool,
}

impl PresenterHandle {
    fn join(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut state = self.shared.state.lock().unwrap();
            state.shutdown = true;
            self.shared.cvar.notify_all();
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for PresenterHandle {
    fn drop(&mut self) {
        self.join();
        unsafe {
            let device = self.shared.ctx.device();
            // The real-frame blend sets in this pool may still be
            // referenced by queued late submissions; idle before freeing.
            let _ = device.device_wait_idle();
            device.destroy_descriptor_pool(self.blend_pool, None);
        }
    }
}

impl Drop for GenShared {
    fn drop(&mut self) {
        // The presenter thread has joined by now, but its last empty
        // timeline signalling may still be queued; idle first so no
        // semaphore or image below is destroyed under pending work.
        unsafe {
            let device = self.ctx.device();
            let _ = device.device_wait_idle();
            for sem in self
                .ring
                .ready
                .iter()
                .chain(&self.ring.ui_ready)
                .chain(&self.ring.free)
            {
                device.destroy_semaphore(*sem, None);
            }
            for sem in self.acquire_sems {
                device.destroy_semaphore(sem, None);
            }
            for fence in self.fences {
                device.destroy_fence(fence, None);
            }
            device.destroy_pipeline(self.blend_pipeline, None);
            device.destroy_pipeline_layout(self.blend_layout, None);
            device.destroy_descriptor_set_layout(self.blend_dsl, None);
            for pool in &self.pools {
                device.destroy_descriptor_pool(*pool, None);
            }
            device.destroy_command_pool(self.cmd_pool, None);
            device.destroy_query_pool(self.query_pool, None);
        }
    }
}

fn timeline_semaphore(ctx: &GpuContext, label: &str) -> vk::Semaphore {
    let mut ty = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let info = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
    unsafe { ctx.device().create_semaphore(&info, None) }
        .unwrap_or_else(|err| panic!("{label}: timeline semaphore: {err:?}"))
}

fn snapshot_image(
    ctx: &Arc<GpuContext>,
    label: &str,
    size: (u32, u32),
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> GpuImage {
    let image = ctx.create_image(
        label,
        size.0.max(1),
        size.1.max(1),
        format,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    );
    general_layout(ctx, image.image, aspect);
    image
}

fn write_sampled(device: &ash::Device, set: vk::DescriptorSet, binding: u32, view: vk::ImageView) {
    let info = [vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::GENERAL)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .image_info(&info);
    unsafe { device.update_descriptor_sets(&[write], &[]) };
}

fn write_sampler(device: &ash::Device, set: vk::DescriptorSet, binding: u32, sampler: vk::Sampler) {
    let info = [vk::DescriptorImageInfo::default().sampler(sampler)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::SAMPLER)
        .image_info(&info);
    unsafe { device.update_descriptor_sets(&[write], &[]) };
}

/// One descriptor pool + set over the blit DSL (sampled image + sampler)
/// for the presenter thread's blit, present and blend binds.
fn presenter_set(
    ctx: &Arc<GpuContext>,
    dsl: vk::DescriptorSetLayout,
    label: &str,
) -> (vk::DescriptorPool, vk::DescriptorSet) {
    let device = ctx.device();
    let sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLER)
            .descriptor_count(1),
    ];
    let pool = unsafe {
        device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&sizes),
            None,
        )
    }
    .unwrap_or_else(|err| panic!("{label}: descriptor pool: {err:?}"));
    let set = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&[dsl]),
        )
    }
    .unwrap_or_else(|err| panic!("{label}: descriptor set: {err:?}"))[0];
    (pool, set)
}

/// The UI-layer composite pipeline: fullscreen triangle, premultiplied
/// `ONE / ONE_MINUS_SRC_ALPHA` blending (see `ui_blend.wgsl`).
fn create_blend_pipeline(
    ctx: &Arc<GpuContext>,
    layout: vk::PipelineLayout,
    format: vk::Format,
) -> vk::Pipeline {
    let device = ctx.device();
    let module = ctx.compile_shader(UI_BLEND_WGSL, "ui blend");
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(module)
            .name(c"vs_main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(module)
            .name(c"fs_main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::ONE)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let formats = [format];
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&formats)
        .depth_attachment_format(vk::Format::UNDEFINED);
    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering)];
    let pipeline = unsafe { device.create_graphics_pipelines(ctx.pipeline_cache(), &info, None) }
        .unwrap_or_else(|(_, err)| panic!("ui blend pipeline: {err:?}"))[0];
    unsafe { device.destroy_shader_module(module, None) };
    pipeline
}

/// Presenter-thread-local ring state.
struct GenLocal {
    ring: usize,
    /// Serials of this thread's main-queue submits (fallback queue only).
    serials: [Option<u64>; PRESENT_RING],
    query: u32,
    /// EMA of latch-to-present duration (µs), fired early by pacing.
    gen_latency_ema_us: f64,
}

fn slot_cycle(seq: u64) -> (usize, u64) {
    ((seq % 2) as usize, seq / 2 + 1)
}

/// Signal `free` for one snapshot sequence (empty submit). Called exactly
/// once per published sequence, plus once per skipped sequence so the
/// render thread's next copy into that slot never waits on a value that
/// will never come.
fn signal_free(shared: &GenShared, seq: u64) {
    let (slot, cycle) = slot_cycle(seq);
    let device = shared.ctx.device();
    let signals = [vk::SemaphoreSubmitInfo::default()
        .semaphore(shared.ring.free[slot])
        .value(cycle)
        .stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
        .device_index(0)];
    let submit = vk::SubmitInfo2::default().signal_semaphore_infos(&signals);
    unsafe {
        match shared.present_queue {
            Some(queue) => {
                let _lock = shared.ctx.presenter_queue_lock.lock().unwrap();
                let _ = device.queue_submit2(queue, &[submit], vk::Fence::null());
            }
            None => {
                // Untracked on purpose: an empty submit between tracked
                // ones needs no serial, and every later tracked confirm
                // (in-order queue) covers it.
                let _lock = shared.ctx.queue_lock.lock().unwrap();
                let _ = device.queue_submit2(shared.ctx.queue(), &[submit], vk::Fence::null());
            }
        }
    }
}

fn wait_fence(shared: &GenShared, fence: vk::Fence) -> bool {
    let device = shared.ctx.device();
    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            return false;
        }
        match unsafe { device.wait_for_fences(&[fence], true, 50_000_000) } {
            Ok(()) => return true,
            Err(vk::Result::TIMEOUT) => continue,
            Err(_) => return false,
        }
    }
}

/// Submit on the presenter queue (or the tracked main queue as fallback).
fn submit_presenter(
    shared: &GenShared,
    local: &mut GenLocal,
    ring: usize,
    submit: &vk::SubmitInfo2,
    fence: vk::Fence,
) -> bool {
    let device = shared.ctx.device();
    unsafe {
        match shared.present_queue {
            Some(queue) => {
                let _lock = shared.ctx.presenter_queue_lock.lock().unwrap();
                device.queue_submit2(queue, &[*submit], fence).is_ok()
            }
            None => match shared.ctx.try_submit_tracked2(submit, fence) {
                Ok(serial) => {
                    local.serials[ring] = Some(serial);
                    true
                }
                Err(_) => false,
            },
        }
    }
}

impl GenShared {
    pub(super) fn lock_settings(&self, settings: FrameGenSettings) {
        self.state.lock().unwrap().settings = settings;
    }

    fn record_present(&self, generated: bool, cpu_us: f64, latch_us: f64) {
        let mut stats = self.stats.lock().unwrap();
        if generated {
            stats.generated += 1;
            stats.cpu_us += cpu_us;
            stats.cpu_n += 1;
            stats.latch_us += latch_us;
            stats.latch_n += 1;
        } else {
            stats.real += 1;
        }
        stats.presents.push_back(Instant::now());
        while stats.presents.len() > PRESENT_WINDOW {
            stats.presents.pop_front();
        }
    }

    fn record_skip(&self) {
        self.stats.lock().unwrap().skipped += 1;
    }

    pub(super) fn stats_snapshot(&self) -> FrameGenStats {
        let stats = self.stats.lock().unwrap();
        let mut intervals: Vec<f32> = Vec::new();
        let mut prev: Option<Instant> = None;
        for at in &stats.presents {
            if let Some(p) = prev {
                intervals.push(at.duration_since(p).as_secs_f32() * 1e3);
            }
            prev = Some(*at);
        }
        // Drop the enable ramp (first presents after the presenter
        // starts, before the pacing EMA settles) from the statistics.
        if intervals.len() > 32 {
            intervals.drain(..16);
        }
        let (mean, stddev) = if intervals.is_empty() {
            (0.0, 0.0)
        } else {
            let m = intervals.iter().sum::<f32>() / intervals.len() as f32;
            let var =
                intervals.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / intervals.len() as f32;
            (m, var.sqrt())
        };
        FrameGenStats {
            real_presented: stats.real,
            generated_presented: stats.generated,
            generated_skipped: stats.skipped,
            present_interval_mean_ms: mean,
            present_interval_stddev_ms: stddev,
            generated_cpu_mean_ms: if stats.cpu_n > 0 {
                (stats.cpu_us / stats.cpu_n as f64 / 1e3) as f32
            } else {
                0.0
            },
            generated_latch_to_present_mean_ms: if stats.latch_n > 0 {
                (stats.latch_us / stats.latch_n as f64 / 1e3) as f32
            } else {
                0.0
            },
            generated_gpu_mean_ms: self.gpu_mean_ms(),
        }
    }

    fn gpu_mean_ms(&self) -> f32 {
        let bits = self.ctx.timestamp_valid_bits();
        if bits == 0 {
            return 0.0;
        }
        let device = self.ctx.device();
        let period_ms = self.ctx.timestamp_period() * 1e-6;
        let mut sum = 0f32;
        let mut n = 0u32;
        // TYPE_64 only: one u64 per query, NOT_READY skips the pair.
        let mut results = [0u64; 2];
        for pair in 0..QUERY_PAIRS {
            let got = unsafe {
                device.get_query_pool_results(
                    self.query_pool,
                    pair * 2,
                    &mut results,
                    vk::QueryResultFlags::TYPE_64,
                )
            };
            if got.is_err() {
                continue;
            }
            if let Some(ticks) =
                super::timing::elapsed_timestamp_ticks(results[0], results[1], bits)
            {
                let ms = ticks as f32 * period_ms;
                if ms.is_finite() && ms > 0.0 && ms < 50.0 {
                    sum += ms;
                    n += 1;
                }
            }
        }
        if n > 0 { sum / n as f32 } else { 0.0 }
    }
}

/// Outcome of one generation attempt.
#[derive(PartialEq)]
enum GenOutcome {
    /// Presented.
    Presented,
    /// Submitted (GPU work queued, snapshot reads included in the
    /// submission) but the present call failed.
    Submitted,
    /// Never submitted; the caller must free the snapshot separately.
    Skipped,
}

/// Present an acquired image whose generation failed after acquire
/// (record, end or submit failure), return it to the pool instead of
/// stranding it: a never-presented image pins the old swapchain and
/// can block the next `vkCreateSwapchainKHR(oldSwapchain)` resize
/// indefinitely. Transition-only submit waiting the ring's acquire
/// semaphore and signalling the image's render-finished, then a
/// best-effort present; if even recording fails, an empty submit
/// still balances the acquire semaphore. The caller records the skip
/// and frees the snapshot slot itself.
fn present_abandoned(shared: &GenShared, local: &mut GenLocal, ring: usize, image_index: u32) {
    let device = shared.ctx.device();
    let image = shared.images[image_index as usize];
    let cmd = shared.cmds[ring];
    let recorded = unsafe {
        device
            .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
            .is_ok()
            && device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .is_ok()
    };
    let ended = recorded
        && unsafe {
            vulkan::image_barrier(
                device,
                cmd,
                image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::AccessFlags::empty(),
                vk::AccessFlags::empty(),
                vk::ImageAspectFlags::COLOR,
            );
            device.end_command_buffer(cmd).is_ok()
        };
    let waits = [vk::SemaphoreSubmitInfo::default()
        .semaphore(shared.acquire_sems[ring])
        .value(0)
        .stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
        .device_index(0)];
    let signals = [vk::SemaphoreSubmitInfo::default()
        .semaphore(shared.render_finished[image_index as usize])
        .value(0)
        .stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
        .device_index(0)];
    let infos = [vk::CommandBufferSubmitInfo::default()
        .command_buffer(cmd)
        .device_mask(0)];
    let submit = if ended {
        vk::SubmitInfo2::default()
            .command_buffer_infos(&infos)
            .wait_semaphore_infos(&waits)
            .signal_semaphore_infos(&signals)
    } else {
        vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .signal_semaphore_infos(&signals)
    };
    if !submit_presenter(shared, local, ring, &submit, shared.fences[ring]) {
        return;
    }
    let wait_sems = [shared.render_finished[image_index as usize]];
    let swapchains = [shared.swapchain];
    let indices = [image_index];
    let present_info = vk::PresentInfoKHR::default()
        .wait_semaphores(&wait_sems)
        .swapchains(&swapchains)
        .image_indices(&indices);
    let _ = unsafe {
        match shared.present_queue {
            Some(queue) => {
                let _lock = shared.ctx.presenter_queue_lock.lock().unwrap();
                shared
                    .ctx
                    .swapchain_loader
                    .queue_present(queue, &present_info)
            }
            None => {
                let _lock = shared.ctx.queue_lock.lock().unwrap();
                shared
                    .ctx
                    .swapchain_loader
                    .queue_present(shared.ctx.queue(), &present_info)
            }
        }
    };
}

/// Generate and present one frame from `meta`. When `free_after`, the
/// submission itself signals the slot's `free` timeline (GPU-side, at
/// submission end) so the render thread's next copy waits GPU reads,
/// not this thread's loop.
fn generate_one(
    shared: &GenShared,
    meta: &SnapshotMeta,
    local: &mut GenLocal,
    free_after: bool,
    latest_useful: Instant,
) -> GenOutcome {
    let device = shared.ctx.device();
    let cpu_start = Instant::now();
    // Latch newest: this sample is the whole point of generating late.
    let latch_mark = Instant::now();
    let latched_view = {
        let mut latch = shared.latch.lock().unwrap();
        latch.as_mut().and_then(|l| l.latest_view())
    };
    let latched = latched_view.map_or(meta.rendered, |view| meta.projection * view);
    let elapsed = latch_mark
        .duration_since(meta.render_time)
        .as_secs_f32()
        .min(10.0);
    let extrapolate = meta.settings.extrapolation_factor(elapsed, meta.real_dt_s);

    if latch_mark > latest_useful {
        // Already past the slot this frame was meant to fill; presenting
        // it now would space worse than skipping to the next snapshot.
        shared.record_skip();
        return GenOutcome::Skipped;
    }
    let ring = local.ring;
    local.ring = (ring + 1) % PRESENT_RING;
    if !wait_fence(shared, shared.fences[ring]) {
        shared.record_skip();
        return GenOutcome::Skipped;
    }
    if let Some(serial) = local.serials[ring].take() {
        shared.ctx.confirm_completed(serial);
    }
    // Acquire with a short, polite poll: the render thread's acquire
    // worker is the primary producer; a stepped-on real frame or a full
    // swapchain skips this generated frame instead of blocking pacing.
    let mut image_index: Option<u32> = None;
    for _ in 0..3 {
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        match unsafe {
            shared.ctx.swapchain_loader.acquire_next_image(
                shared.swapchain,
                0,
                shared.acquire_sems[ring],
                vk::Fence::null(),
            )
        } {
            Ok((index, _suboptimal)) => {
                image_index = Some(index);
                break;
            }
            Err(vk::Result::NOT_READY | vk::Result::TIMEOUT) => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(_) => break,
        }
    }
    let Some(image_index) = image_index else {
        shared.record_skip();
        return GenOutcome::Skipped;
    };
    let image_index_usize = image_index as usize;
    let swap_image = shared.images[image_index_usize];
    let swap_view = shared.views[image_index_usize];
    let (dw, dh) = meta.color_size;
    let cmd = shared.cmds[ring];
    let timestamps = shared.ctx.timestamp_valid_bits() > 0;
    let query = (local.query % QUERY_PAIRS) * 2;
    local.query += 1;
    unsafe {
        if device.reset_fences(&[shared.fences[ring]]).is_err()
            || device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .is_err()
            || device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .is_err()
        {
            present_abandoned(shared, local, ring, image_index);
            shared.record_skip();
            return GenOutcome::Skipped;
        }
    }
    // Acquired images arrive in no defined layout for our purposes; the
    // transition discards previous contents (the blit overwrites).
    unsafe {
        vulkan::image_barrier(
            device,
            cmd,
            swap_image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags::empty(),
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::ImageAspectFlags::COLOR,
        );
    }
    let snap = &shared.ring.slots[meta.slot];
    let warped_view;
    {
        let mut warp = shared.presenter_warp.lock().unwrap();
        if timestamps {
            unsafe {
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    shared.query_pool,
                    query,
                );
            }
        }
        let inputs = WarpInputs {
            color: snap.color.view,
            color_size: meta.color_size,
            depth: snap.depth.view,
            velocity: snap.velocity.view,
            depth_size: meta.depth_size,
            jitter: meta.jitter,
        };
        let (_image, view) = warp.record_dispatch(cmd, ring, &inputs);
        warped_view = view;
        warp.write_params(
            ring,
            &WarpCameras {
                rendered: meta.rendered,
                rendered_prev: meta.rendered_prev,
                latched,
                extrapolate,
                tint_generated: meta.settings.debug_tint_generated,
            },
            &meta.settings.warp,
        );
        if timestamps {
            unsafe {
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    shared.query_pool,
                    query + 1,
                );
            }
        }
    }
    // Blit the warped frame into the canvas: the swapchain image itself
    // on the direct path (skips the display copy), else the presenter
    // display image.
    let (canvas_view, canvas_layout) = if meta.direct {
        (swap_view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
    } else {
        (shared.display.view, vk::ImageLayout::GENERAL)
    };
    {
        write_sampled(device, shared.blit_sets[ring], 0, warped_view);
        let color = attachment_in(
            canvas_view,
            canvas_layout,
            vk::AttachmentLoadOp::DONT_CARE,
            [0.0, 0.0, 0.0, 1.0],
        );
        let info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: dw,
                    height: dh,
                },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color));
        let viewport = make_viewport(meta.color_size);
        unsafe {
            device.cmd_begin_rendering(cmd, &info);
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D {
                        width: dw,
                        height: dh,
                    },
                }],
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, meta.blit_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                shared.blit_layout,
                0,
                &[shared.blit_sets[ring]],
                &[],
            );
            let push = BlitPush::from_settings(&meta.render_settings);
            device.cmd_push_constants(
                cmd,
                shared.blit_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_rendering(cmd);
        }
    }
    // Composite the snapshot's UI layer (unwarped) over the frame.
    if meta.has_ui {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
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
            write_sampled(device, shared.blend_sets[ring], 0, snap.ui.view);
            let color = attachment_in(
                canvas_view,
                canvas_layout,
                vk::AttachmentLoadOp::LOAD,
                [0.0, 0.0, 0.0, 1.0],
            );
            let info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D {
                        width: dw,
                        height: dh,
                    },
                })
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&color));
            device.cmd_begin_rendering(cmd, &info);
            device.cmd_set_viewport(cmd, 0, &[make_viewport(meta.color_size)]);
            device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D {
                        width: dw,
                        height: dh,
                    },
                }],
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, shared.blend_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                shared.blend_layout,
                0,
                &[shared.blend_sets[ring]],
                &[],
            );
            let scale: [f32; 1] = [1.0];
            device.cmd_push_constants(
                cmd,
                shared.blend_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&scale),
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_rendering(cmd);
        }
    }
    // Present pass: presenter display -> swapchain image (indirect only;
    // the direct path already blitted into the swapchain image).
    if !meta.direct {
        let color = attachment_in(
            swap_view,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::AttachmentLoadOp::DONT_CARE,
            [0.0, 0.0, 0.0, 1.0],
        );
        let info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: dw,
                    height: dh,
                },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color));
        unsafe {
            device.cmd_begin_rendering(cmd, &info);
            device.cmd_set_viewport(cmd, 0, &[make_viewport(meta.color_size)]);
            device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D {
                        width: dw,
                        height: dh,
                    },
                }],
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, meta.present_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                shared.present_layout,
                0,
                &[shared.present_set],
                &[],
            );
            let crosshair = if meta.crosshair { 1.0 } else { 0.0 };
            let push = [dw as f32, dh as f32, crosshair];
            device.cmd_push_constants(
                cmd,
                shared.present_layout,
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
            device,
            cmd,
            swap_image,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::AccessFlags::empty(),
            vk::ImageAspectFlags::COLOR,
        );
        if device.end_command_buffer(cmd).is_err() {
            present_abandoned(shared, local, ring, image_index);
            shared.record_skip();
            return GenOutcome::Skipped;
        }
    }
    let waits = [
        vk::SemaphoreSubmitInfo::default()
            .semaphore(shared.ring.ready[meta.slot])
            .value(meta.cycle)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .device_index(0),
        vk::SemaphoreSubmitInfo::default()
            .semaphore(shared.ring.ui_ready[meta.slot])
            .value(meta.cycle)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .device_index(0),
        vk::SemaphoreSubmitInfo::default()
            .semaphore(shared.acquire_sems[ring])
            .value(0)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .device_index(0),
    ];
    let mut signals = vec![
        vk::SemaphoreSubmitInfo::default()
            .semaphore(shared.render_finished[image_index_usize])
            .value(0)
            .stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
            .device_index(0),
    ];
    if free_after {
        signals.push(
            vk::SemaphoreSubmitInfo::default()
                .semaphore(shared.ring.free[meta.slot])
                .value(meta.cycle)
                .stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .device_index(0),
        );
    }
    let infos = [vk::CommandBufferSubmitInfo::default()
        .command_buffer(cmd)
        .device_mask(0)];
    let submit = vk::SubmitInfo2::default()
        .command_buffer_infos(&infos)
        .wait_semaphore_infos(&waits)
        .signal_semaphore_infos(&signals);
    if !submit_presenter(shared, local, ring, &submit, shared.fences[ring]) {
        present_abandoned(shared, local, ring, image_index);
        shared.record_skip();
        return GenOutcome::Skipped;
    }
    let cpu_us = cpu_start.elapsed().as_secs_f64() * 1e6;
    let wait_sems = [shared.render_finished[image_index_usize]];
    let swapchains = [shared.swapchain];
    let indices = [image_index];
    let present_info = vk::PresentInfoKHR::default()
        .wait_semaphores(&wait_sems)
        .swapchains(&swapchains)
        .image_indices(&indices);
    let present_once = || unsafe {
        match shared.present_queue {
            Some(queue) => {
                let _lock = shared.ctx.presenter_queue_lock.lock().unwrap();
                shared
                    .ctx
                    .swapchain_loader
                    .queue_present(queue, &present_info)
            }
            None => {
                let _lock = shared.ctx.queue_lock.lock().unwrap();
                shared
                    .ctx
                    .swapchain_loader
                    .queue_present(shared.ctx.queue(), &present_info)
            }
        }
    };
    let mut presented = present_once();
    if presented.is_err() {
        // One retry: a transient present failure would otherwise strand
        // the acquired image (submitted, render-finished signalled,
        // never presented) and pin the swapchain.
        presented = present_once();
    }
    if presented.is_err() {
        shared.record_skip();
        return GenOutcome::Submitted;
    }
    let latch_us = latch_mark.elapsed().as_secs_f64() * 1e6;
    shared.record_present(true, cpu_us, latch_us);
    GenOutcome::Presented
}

/// Sleep until `target` unless shut down or a newer snapshot than `seq`
/// is published. Returns true when the target time was reached current.
/// The last 1 ms spin: condvar wake latency on Windows is coarser
/// than the sub-millisecond pacing generated frames need at high
/// multipliers (the presenter also raises the timer resolution).
fn wait_until(shared: &GenShared, target: Instant, seq: u64) -> bool {
    let mut state = shared.state.lock().unwrap();
    loop {
        if state.shutdown || shared.shutdown.load(Ordering::Acquire) {
            return false;
        }
        if state.latest.as_ref().is_some_and(|m| m.seq > seq) {
            return false;
        }
        let now = Instant::now();
        if now >= target {
            return true;
        }
        let remaining = target - now;
        if remaining <= Duration::from_millis(1) {
            drop(state);
            while Instant::now() < target {
                std::hint::spin_loop();
                if shared.shutdown.load(Ordering::Acquire) {
                    return false;
                }
            }
            return !shared
                .state
                .lock()
                .unwrap()
                .latest
                .as_ref()
                .is_some_and(|m| m.seq > seq);
        }
        let (guard, _) = shared
            .cvar
            .wait_timeout(state, remaining - Duration::from_millis(1))
            .unwrap();
        state = guard;
    }
}

/// Raise the Windows timer resolution to 1 ms for the presenter's
/// lifetime: the default 15.6 ms granularity would let pacing wakes
/// overshoot their targets by several milliseconds (past the
/// stale-generation tolerance), while generated-frame spacing needs
/// sub-millisecond wakes. No-op off Windows.
fn presenter_loop(shared: Arc<GenShared>) {
    #[cfg(windows)]
    {
        #[link(name = "winmm")]
        unsafe extern "C" {
            fn timeBeginPeriod(period_ms: u32) -> u32;
            fn timeEndPeriod(period_ms: u32) -> u32;
        }
        let begun = unsafe { timeBeginPeriod(1) == 0 };
        presenter_loop_inner(shared);
        if begun {
            unsafe { timeEndPeriod(1) };
        }
    }
    #[cfg(not(windows))]
    presenter_loop_inner(shared);
}

fn presenter_loop_inner(shared: Arc<GenShared>) {
    let mut local = GenLocal {
        ring: 0,
        serials: [None; PRESENT_RING],
        query: 0,
        gen_latency_ema_us: 250.0,
    };
    let mut last_done: Option<u64> = None;
    loop {
        let meta = {
            let mut state = shared.state.lock().unwrap();
            loop {
                if state.shutdown || shared.shutdown.load(Ordering::Acquire) {
                    return;
                }
                if let Some(m) = &state.latest
                    && last_done.is_none_or(|done| m.seq != done)
                {
                    break m.clone();
                }
                state = shared.cvar.wait(state).unwrap();
            }
        };
        // Free skipped sequences (aborted publishes) so per-slot free
        // waits keep their strictly increasing values covered.
        let first_skipped = last_done.map_or(0, |done| done + 1);
        for skipped in first_skipped..meta.seq {
            signal_free(&shared, skipped);
        }
        let generated = meta.settings.generated_per_real(meta.real_dt_s);
        let offsets = meta.settings.schedule_offsets(meta.real_dt_s, generated);
        let mut freed = false;
        for (index, offset) in offsets.iter().enumerate() {
            // Fire early by the measured generate latency so the present
            // lands on the target, not after it.
            let target = meta.latch_time + Duration::from_secs_f32(*offset)
                - Duration::from_micros(local.gen_latency_ema_us as u64);
            if !wait_until(&shared, target, meta.seq) {
                signal_free(&shared, meta.seq);
                freed = true;
                break;
            }
            let free_after = index + 1 == offsets.len();
            let latest_useful = meta.latch_time
                + Duration::from_secs_f32(*offset)
                + Duration::from_secs_f32(meta.real_dt_s * 0.25);
            let gen_start = Instant::now();
            let outcome = generate_one(&shared, &meta, &mut local, free_after, latest_useful);
            if outcome == GenOutcome::Presented {
                let us = gen_start.elapsed().as_secs_f64() * 1e6;
                local.gen_latency_ema_us = local.gen_latency_ema_us * 0.8 + us * 0.2;
            }
            if free_after && outcome != GenOutcome::Skipped {
                freed = true;
            }
        }
        if !freed {
            signal_free(&shared, meta.seq);
        }
        last_done = Some(meta.seq);
    }
}

impl Renderer {
    /// Whether a view latch is set and currently answers a view (a pure
    /// snapshot; sampled again at the latch/presenter points).
    pub(super) fn view_latch_answering(&self) -> bool {
        let mut latch = self.view_latch_shared.lock().unwrap();
        latch.as_mut().is_some_and(|l| l.latest_view().is_some())
    }

    /// Whether a view latch is currently set (answering or not).
    pub(super) fn view_latch_set(&self) -> bool {
        self.view_latch_shared.lock().unwrap().is_some()
    }

    /// Sample the newest view from the shared latch, if one is set.
    pub(super) fn view_latch_latest(&self) -> Option<Mat4> {
        let mut latch = self.view_latch_shared.lock().unwrap();
        latch.as_mut().and_then(|l| l.latest_view())
    }

    /// Whether frame generation can run on this device at all.
    pub(super) fn frame_gen_supported(&self) -> bool {
        self.ctx.timeline_semaphores_supported()
    }

    /// Stop the presenter thread, if running (joined before any
    /// swapchain or size change destroys what it touches).
    pub(super) fn stop_frame_gen_presenter(&mut self) {
        if let Some(mut handle) = self.frame_gen.take() {
            handle.join();
        }
    }

    /// Create the snapshot ring and presenter thread at the current
    /// sizes. Called lazily from the first frame-generation frame,
    /// when the targets (and therefore the blit-source size) exist.
    /// Returns false only when timeline semaphores are unavailable.
    pub(super) fn ensure_frame_gen_presenter(&mut self) -> bool {
        if self.frame_gen.is_some() {
            return true;
        }
        if !self.frame_gen_supported() {
            eprintln!("frame generation: timeline semaphores unavailable; inactive");
            return false;
        }
        self.ensure_blit_pipeline();
        self.ensure_present_pipeline();
        let ctx = Arc::clone(&self.ctx);
        let device = ctx.device();
        let color_size = if self.temporal && self.targets_ready {
            self.display_size
        } else {
            self.render_size
        };
        let depth_size = self.render_size;
        let display_size = self.display_size;
        let make_slot = |index: usize| SnapshotSlot {
            color: snapshot_image(
                &ctx,
                &format!("fg snapshot color {index}"),
                color_size,
                SCENE_FORMAT,
                vk::ImageAspectFlags::COLOR,
            ),
            depth: snapshot_image(
                &ctx,
                &format!("fg snapshot depth {index}"),
                depth_size,
                DEPTH_FORMAT,
                vk::ImageAspectFlags::DEPTH,
            ),
            velocity: snapshot_image(
                &ctx,
                &format!("fg snapshot velocity {index}"),
                depth_size,
                VELOCITY_FORMAT,
                vk::ImageAspectFlags::COLOR,
            ),
            ui: snapshot_image(
                &ctx,
                &format!("fg ui layer {index}"),
                display_size,
                self.display_fmt,
                vk::ImageAspectFlags::COLOR,
            ),
        };
        let ring = SnapshotRing {
            slots: [make_slot(0), make_slot(1)],
            ready: [
                timeline_semaphore(&ctx, "fg ready 0"),
                timeline_semaphore(&ctx, "fg ready 1"),
            ],
            ui_ready: [
                timeline_semaphore(&ctx, "fg ui ready 0"),
                timeline_semaphore(&ctx, "fg ui ready 1"),
            ],
            free: [
                timeline_semaphore(&ctx, "fg free 0"),
                timeline_semaphore(&ctx, "fg free 1"),
            ],
        };
        // Blend layout over the blit DSL (sampled image + sampler).
        let blend_dsl = {
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            ];
            unsafe {
                device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
            }
            .expect("fg blend descriptor layout")
        };
        let blend_push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(4);
        let blend_layout = super::pipeline::create_pipeline_layout(
            &ctx,
            "fg ui blend",
            &[blend_dsl],
            &[blend_push],
        );
        let blend_pipeline = create_blend_pipeline(&ctx, blend_layout, self.display_fmt);
        // Presenter display image (its own, so real-frame capture and
        // direct composition are never touched by generated frames).
        let display = super::pipeline::build_display(&ctx, display_size, self.display_fmt);
        let mut pools: Vec<vk::DescriptorPool> = Vec::new();
        let mut blit_sets = [vk::DescriptorSet::null(); PRESENT_RING];
        let mut blend_sets = [vk::DescriptorSet::null(); PRESENT_RING];
        for i in 0..PRESENT_RING {
            let (pool, set) = presenter_set(&ctx, self.blit_dsl, &format!("fg blit {i}"));
            write_sampler(device, set, 1, self.sampler);
            pools.push(pool);
            blit_sets[i] = set;
            let (pool, set) = presenter_set(&ctx, blend_dsl, &format!("fg blend {i}"));
            write_sampler(device, set, 1, self.sampler);
            pools.push(pool);
            blend_sets[i] = set;
        }
        let (present_pool, present_set) = presenter_set(&ctx, self.blit_dsl, "fg present");
        write_sampler(device, present_set, 1, self.sampler);
        write_sampled(device, present_set, 0, display.view);
        pools.push(present_pool);
        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.queue_family())
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .expect("fg presenter command pool");
        let cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(PRESENT_RING as u32),
            )
        }
        .expect("fg presenter command buffers");
        let fences: [vk::Fence; PRESENT_RING] = std::array::from_fn(|_| new_fence(&ctx));
        let acquire_sems: [vk::Semaphore; PRESENT_RING] =
            std::array::from_fn(|_| super::pipeline::new_semaphore(&ctx));
        let query_pool = unsafe {
            device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(QUERY_PAIRS * 2),
                None,
            )
        }
        .expect("fg timestamp pool");
        let settings = self
            .frame_gen_settings
            .expect("presenter ensured with settings on");
        let shared = Arc::new(GenShared {
            ctx: Arc::clone(&ctx),
            ring,
            swapchain: self.swapchain.swapchain,
            images: self.swapchain.images.clone(),
            views: self.swapchain.views.clone(),
            render_finished: self.render_finished.clone(),
            present_queue: ctx.presenter_queue(),
            latch: Arc::clone(&self.view_latch_shared),
            state: Mutex::new(GenState {
                latest: None,
                settings,
                real_dt_s: 1.0 / 60.0,
                shutdown: false,
            }),
            cvar: Condvar::new(),
            shutdown: AtomicBool::new(false),
            stats: Mutex::new(GenStatsInner::default()),
            presenter_warp: Mutex::new(FrameWarp::new_sized(&ctx, color_size, PRESENT_RING)),
            cmd_pool,
            cmds: std::array::from_fn(|i| cmds[i]),
            fences,
            acquire_sems,
            display,
            blit_layout: self.blit_layout,
            present_layout: self.present_layout,
            blend_pipeline,
            blend_layout,
            blend_dsl,
            blit_sets,
            present_set,
            blend_sets,
            pools,
            query_pool,
        });
        // Real-frame blend sets, one per frame slot.
        let slot_count = ctx.max_frames_in_flight();
        let blend_pool = {
            let sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(slot_count as u32),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::SAMPLER)
                    .descriptor_count(slot_count as u32),
            ];
            unsafe {
                device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(slot_count as u32)
                        .pool_sizes(&sizes),
                    None,
                )
            }
            .expect("fg real blend pool")
        };
        let blend_sets_real = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(blend_pool)
                    .set_layouts(&vec![blend_dsl; slot_count]),
            )
        }
        .expect("fg real blend sets");
        for set in &blend_sets_real {
            write_sampler(device, *set, 1, self.sampler);
        }
        let thread_shared = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("dream-presenter".to_string())
            .spawn(move || presenter_loop(thread_shared))
            .expect("spawn dream-presenter thread");
        self.frame_gen = Some(PresenterHandle {
            shared,
            thread: Some(thread),
            next_seq: 0,
            published_seq: None,
            blend_pipeline,
            blend_layout,
            blend_sets_real,
            blend_pool,
        });
        eprintln!(
            "frame generation: presenter on {}",
            if self.ctx.presenter_queue().is_some() {
                "dedicated queue"
            } else {
                "main queue (no second queue offered)"
            }
        );
        true
    }

    /// Reserve the next snapshot sequence, returning `(seq, slot, cycle)`.
    /// Reservation happens when the copies are recorded, so an aborted
    /// frame wastes its number instead of re-signalling a timeline value.
    pub(super) fn frame_gen_reserve_seq(&mut self) -> Option<(u64, usize, u64)> {
        let handle = self.frame_gen.as_mut()?;
        let seq = handle.next_seq;
        handle.next_seq += 1;
        Some((seq, slot_cycle(seq).0, slot_cycle(seq).1))
    }

    /// Record the snapshot copies at the tail of the scene-half command
    /// buffer: blit source, depth and velocity into `slot`. The caller
    /// signals `ready` from the same submission.
    pub(super) fn record_snapshot_copy(
        &self,
        cmd: vk::CommandBuffer,
        slot: usize,
        color_image: vk::Image,
        color_size: (u32, u32),
        depth_size: (u32, u32),
    ) {
        let Some(handle) = &self.frame_gen else {
            return;
        };
        let device = self.ctx.device();
        let snap = &handle.shared.ring.slots[slot];
        let copy = |_dst: vk::Image, aspect: vk::ImageAspectFlags, extent: (u32, u32)| {
            vk::ImageCopy::default()
                .src_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .dst_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(aspect)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .extent(vk::Extent3D {
                    width: extent.0,
                    height: extent.1,
                    depth: 1,
                })
        };
        let regions = [
            (
                color_image,
                snap.color.image,
                vk::ImageAspectFlags::COLOR,
                copy(color_image, vk::ImageAspectFlags::COLOR, color_size),
            ),
            (
                self.targets.depth.image,
                snap.depth.image,
                vk::ImageAspectFlags::DEPTH,
                copy(
                    self.targets.depth.image,
                    vk::ImageAspectFlags::DEPTH,
                    depth_size,
                ),
            ),
            (
                self.targets.velocity.image,
                snap.velocity.image,
                vk::ImageAspectFlags::COLOR,
                copy(
                    self.targets.velocity.image,
                    vk::ImageAspectFlags::COLOR,
                    depth_size,
                ),
            ),
        ];
        unsafe {
            for (src, _dst, aspect, _region) in &regions {
                vulkan::image_barrier(
                    device,
                    cmd,
                    *src,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    *aspect,
                );
            }
            for (src, dst, _aspect, region) in &regions {
                device.cmd_copy_image(
                    cmd,
                    *src,
                    vk::ImageLayout::GENERAL,
                    *dst,
                    vk::ImageLayout::GENERAL,
                    std::slice::from_ref(region),
                );
            }
            for (_src, dst, aspect, _region) in &regions {
                vulkan::image_barrier(
                    device,
                    cmd,
                    *dst,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags::TRANSFER,
                    ALL_READ_STAGES,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    *aspect,
                );
            }
        }
    }

    /// Publish the reserved snapshot to the presenter after the real
    /// frame presented. `render_time`/`record` carry the cameras and
    /// sizes; the EMA real interval rides along for pacing.
    pub(super) fn publish_frame_gen(
        &mut self,
        record: &FrameRecord,
        color_size: (u32, u32),
        real_dt_s: f32,
        has_ui: bool,
    ) {
        let (seq, slot, cycle) = (record.fg_seq, record.fg_slot, record.fg_cycle);
        let (shared, settings) = match (&self.frame_gen, &self.frame_gen_settings) {
            (Some(handle), Some(settings)) => (Arc::clone(&handle.shared), *settings),
            _ => return,
        };
        let meta = SnapshotMeta {
            seq,
            cycle,
            slot,
            rendered: record.curr_view_projection,
            rendered_prev: record.prev_view_projection,
            projection: record.projection,
            jitter: record.jp,
            color_size,
            depth_size: record.render_size,
            render_time: record.mark,
            latch_time: Instant::now(),
            real_dt_s: real_dt_s.clamp(0.001, 0.1),
            has_ui,
            direct: record.direct,
            settings,
            blit_pipeline: self.blit_pipeline.expect("blit ensured for fg frame"),
            present_pipeline: self.present_pipeline.expect("present ensured for fg frame"),
            crosshair: self.show_crosshair,
            render_settings: self.render_settings.clone(),
        };
        {
            let mut state = shared.state.lock().unwrap();
            state.settings = settings;
            state.real_dt_s = meta.real_dt_s;
            state.latest = Some(meta);
            shared.cvar.notify_all();
        }
        if let Some(handle) = &mut self.frame_gen {
            handle.published_seq = Some(seq);
        }
    }

    /// Recorded-present bookkeeping for real frames (presenter stats).
    pub(super) fn frame_gen_record_real_present(&self) {
        if let Some(handle) = &self.frame_gen {
            handle.shared.record_present(false, 0.0, 0.0);
        }
    }

    /// The UI layer view for a snapshot slot, for the real-frame path.
    pub(super) fn frame_gen_ui_view(&self, slot: usize) -> Option<vk::ImageView> {
        self.frame_gen
            .as_ref()
            .map(|h| h.shared.ring.slots[slot].ui.view)
    }

    /// Composite the snapshot UI layer over the real frame's target.
    /// Recorded in the late half after the UI recorded into the layer.
    pub(super) fn record_frame_gen_blend(
        &mut self,
        cmd: vk::CommandBuffer,
        frame_slot: usize,
        fg_slot: usize,
        target_view: vk::ImageView,
        target_layout: vk::ImageLayout,
        target_size: (u32, u32),
    ) {
        let (pipeline, layout, set, ui_view) = match &self.frame_gen {
            Some(handle) => {
                let set = handle.blend_sets_real[frame_slot % handle.blend_sets_real.len()];
                (
                    handle.blend_pipeline,
                    handle.blend_layout,
                    set,
                    handle.shared.ring.slots[fg_slot].ui.view,
                )
            }
            None => return,
        };
        let device = self.ctx.device().clone();
        write_sampled(&device, set, 0, ui_view);
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            );
        let color = attachment_in(
            target_view,
            target_layout,
            vk::AttachmentLoadOp::LOAD,
            [0.0, 0.0, 0.0, 1.0],
        );
        let info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D {
                    width: target_size.0,
                    height: target_size.1,
                },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color));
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
            device.cmd_begin_rendering(cmd, &info);
            device.cmd_set_viewport(cmd, 0, &[make_viewport(target_size)]);
            device.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D::default(),
                    extent: vk::Extent2D {
                        width: target_size.0,
                        height: target_size.1,
                    },
                }],
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[set],
                &[],
            );
            let scale: [f32; 1] = [1.0];
            device.cmd_push_constants(
                cmd,
                layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&scale),
            );
            device.cmd_draw(cmd, 3, 1, 0, 0);
            device.cmd_end_rendering(cmd);
        }
    }
}

/// Stages that may read a snapshot after its copy (warp compute, blit and
/// blend fragment reads, transfer readbacks).
const ALL_READ_STAGES: vk::PipelineStageFlags = vk::PipelineStageFlags::ALL_COMMANDS;
