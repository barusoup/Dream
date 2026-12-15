//! Native Vulkan (ash) context: instance, device, allocator, swapchain, and the
//! buffer/image handles the engine and game share.
//!
//! Everything here is deliberately low-level. Higher-level orchestration lives in
//! `gfx.rs`. Nothing in this module knows about cameras, passes, or shaders
//! beyond compiling WGSL to SPIR-V.

use crate::gfx::shader;
use ash::vk::Handle as _;
use ash::{Entry, Instance, khr, vk};
use gpu_allocator::vulkan::{Allocation, Allocator, AllocatorCreateDesc};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::ffi::{CStr, c_char};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use winit::window::Window;

mod barriers;
mod mesh;
mod resources;
mod shared;
mod submission;
mod swapchain;

pub use crate::gfx::present::GpuPreference;
pub use barriers::{
    buffer_barrier, image_barrier, image_barrier_full, image_barrier_mips, is_depth, is_srgb,
};
pub use mesh::{DynamicBuffers, PulledMesh};
pub use shared::TextureObjectStats;
pub use swapchain::{PresentMode, Swapchain, SwapchainOptions};

/// Frames the CPU may have in flight at once. Three slots give the loop
/// enough slack to ride out a presentation-engine hiccup (an older frame's
/// fence still pending) without blocking on `wait_for_fences`. The swapchain
/// image count tracks it (`frames in flight + 1`), and every per-slot
/// resource sizes itself through [`GpuContext::max_frames_in_flight`].
const MAX_FRAMES_IN_FLIGHT: usize = 3;

/// Owns the Vulkan device. Cheaply shareable via `Arc`: buffers and images keep
/// it alive, so they can free their own memory on drop without ordering hazards.
pub struct GpuContext {
    /// Only held so the Vulkan loader stays loaded for the process lifetime;
    /// dropping it would unload the library the device still needs.
    _entry: Entry,
    /// When created through `new_owned`, keeps the window alive until after
    /// `Drop` destroys the surface that was created on it. Fields release
    /// after `Drop::drop` runs, so this stays alive long enough.
    _window: Option<Arc<Window>>,
    instance: Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    /// Second queue from the same family for the frame-generation
    /// presenter thread, created only when the family offers one. The
    /// presenter never waits behind scene submissions on `queue`.
    presenter_queue: Option<vk::Queue>,
    /// Serializes submissions on `presenter_queue` (external sync is per
    /// queue; this lock mirrors `queue_lock` for the second queue).
    pub presenter_queue_lock: Mutex<()>,
    /// Timeline semaphores were supported and enabled at device creation
    /// (frame generation synchronises its snapshot ring with them).
    timeline_semaphores: bool,
    queue_family: u32,
    surface: vk::SurfaceKHR,
    surface_loader: khr::surface::Instance,
    pub swapchain_loader: khr::swapchain::Device,
    // `Option` so the teardown can free the allocator before the device goes
    // away: `gpu-allocator` touches the device on drop, and doing that after
    // `vkDestroyDevice` crashes.
    allocator: Mutex<Option<Allocator>>,
    /// Frame resources we allocate once and cycle through.
    transient_pool: vk::CommandPool,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// Whether dynamic rendering is core (1.3) or the KHR extension.
    pub core_1_3: bool,
    /// Monotonic counters advanced by `submit_tracked`/`confirm_completed`.
    /// On this in-order queue, confirming serial N implies every earlier
    /// submission finished, so `fetch_max` is sound.
    submitted_serial: AtomicU64,
    completed_serial: AtomicU64,
    blocking_submissions: AtomicU64,
    /// Serializes every queue submission AND presentation -- serial order
    /// must match queue order. Raw `queue_submit`/`queue_present` calls
    /// outside `submit_tracked`/`present_tracked` must hold this lock.
    pub queue_lock: Mutex<()>,
    /// `depthClamp` was enabled on the device: shadow casters beyond a light
    /// box's near plane still rasterise (see [`Self::depth_clamp`]).
    depth_clamp: bool,
    /// `textureCompressionBC` was enabled and BC7 (sRGB and UNORM) can be
    /// sampled with linear filtering (see [`Self::supports_bc7`]).
    bc7: bool,
    /// Depth format of the sun shadow map: `D16_UNORM` when the device can
    /// render, sample and linearly filter it, else `D32_SFLOAT`.
    shadow_depth_format: vk::Format,
    /// Guards `transient_pool`: command-buffer alloc/reset/free on a shared
    /// pool is not externally synchronized in Vulkan.
    transient_lock: Mutex<()>,
    /// Small ring of command buffer + fence pairs for submissions the caller
    /// does not wait on. Reused; a full ring means backpressure, not a wait.
    async_ring: Mutex<AsyncRing>,
    /// Queue capability flags picked at device selection (GRAPHICS+PRESENT
    /// guaranteed; COMPUTE only on some devices).
    queue_flags: vk::QueueFlags,
    /// Non-zero when the queue family supports timestamp queries.
    timestamp_valid_bits: u32,
    /// Nanoseconds per timestamp tick (constant for the device).
    timestamp_period: f32,
    /// Limits used for clamping arena pages/descriptor ranges.
    max_storage_buffer_range: u32,
    /// Shared device pipeline cache (seeded from and persisted to disk).
    pipeline_cache: vk::PipelineCache,
    pipeline_cache_path: Option<std::path::PathBuf>,
    pipeline_cache_seed_len: usize,
    /// Samplers, texture set layouts and descriptor pool chunks shared by all
    /// textures of this context (see the `shared` module).
    shared_textures: Mutex<shared::SharedTextureObjects>,
    /// Buffers dropped while submitted work might still use them. Destroyed
    /// once `completed_serial` reaches the serial recorded at drop; see
    /// [`GpuContext::retire_buffer`].
    retired_buffers: Mutex<Vec<RetiredBuffer>>,
    /// Hardware ray tracing (acceleration structures and ray queries), present
    /// only when the adapter supports every required extension and feature and
    /// they were enabled at device creation. See [`RtDevice`].
    rt: Option<RtDevice>,
}

/// Loader and limits of the ray-tracing tier, created only when the device
/// supports it. Everything else in the engine works without it.
pub(crate) struct RtDevice {
    /// `VK_KHR_acceleration_structure` entry points.
    pub(crate) accel: khr::acceleration_structure::Device,
    /// `minAccelerationStructureScratchOffsetAlignment`.
    pub(crate) scratch_alignment: u64,
}

/// Ray-tracing extensions, all required together.
const RT_DEVICE_EXTENSIONS: [&CStr; 5] = [
    c"VK_KHR_acceleration_structure",
    c"VK_KHR_ray_query",
    c"VK_KHR_deferred_host_operations",
    c"VK_KHR_ray_tracing_position_fetch",
    c"VK_KHR_buffer_device_address",
];

/// Whether `physical_device` exposes every ray-tracing extension and the four
/// features the tier uses (acceleration structures, ray queries, position
/// fetch, buffer device addresses).
fn ray_tracing_available(instance: &Instance, physical_device: vk::PhysicalDevice) -> bool {
    let Ok(exts) = (unsafe { instance.enumerate_device_extension_properties(physical_device) })
    else {
        return false;
    };
    let has_ext = |want: &CStr| {
        exts.iter()
            .any(|e| e.extension_name_as_c_str().is_ok_and(|name| name == want))
    };
    if !RT_DEVICE_EXTENSIONS.iter().all(|want| has_ext(want)) {
        return false;
    }
    let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut position = vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default();
    let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut accel)
        .push_next(&mut ray_query)
        .push_next(&mut position)
        .push_next(&mut vk12);
    unsafe { instance.get_physical_device_features2(physical_device, &mut features) };
    accel.acceleration_structure == vk::TRUE
        && ray_query.ray_query == vk::TRUE
        && position.ray_tracing_position_fetch == vk::TRUE
        && vk12.buffer_device_address == vk::TRUE
}

/// A dropped buffer waiting for the submissions that may reference it.
struct RetiredBuffer {
    /// Last submission serial at drop time; the buffer is free to destroy
    /// once `GpuContext::submission_complete(serial)` holds.
    serial: u64,
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
}

struct AsyncSlot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    serial: Option<u64>,
}

const ASYNC_RING_SLOTS: usize = 3;

#[derive(Default)]
struct AsyncRing {
    slots: [Option<AsyncSlot>; ASYNC_RING_SLOTS],
}

// Safety: Vulkan queues/devices are externally synchronized. We only mutate the
// allocator behind a mutex and treat the rest as read-only after init.
unsafe impl Send for GpuContext {}
unsafe impl Sync for GpuContext {}

/// A built Vulkan instance and device with no surface yet: everything
/// [`GpuContext::build_device_parts`] creates before [`GpuContext::finish`]
/// attaches the surface, loaders and allocator. The prewarm thread builds
/// one of these while the window is created.
struct DeviceParts {
    entry: Entry,
    instance: Instance,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    presenter_queue: Option<vk::Queue>,
    timeline_semaphores: bool,
    queue_family: u32,
    transient_pool: vk::CommandPool,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    depth_clamp: bool,
    bc7: bool,
    shadow_depth_format: vk::Format,
    queue_flags: vk::QueueFlags,
    timestamp_valid_bits: u32,
    timestamp_period: f32,
    max_storage_buffer_range: u32,
    pipeline_cache: vk::PipelineCache,
    pipeline_cache_path: Option<std::path::PathBuf>,
    pipeline_cache_seed_len: usize,
    rt: Option<RtDevice>,
}

impl DeviceParts {
    /// Destroy a prewarmed device nobody claimed (wrong preference, or the
    /// queue family could not present to the real surface), in the same
    /// order `GpuContext::drop` destroys a live context's device objects:
    /// pool and pipeline cache first, then the device, then the instance.
    /// The prewarm thread built no allocator, so none is dropped here.
    fn teardown(self) {
        let DeviceParts {
            entry,
            instance,
            device,
            transient_pool,
            pipeline_cache,
            pipeline_cache_path,
            pipeline_cache_seed_len,
            ..
        } = self;
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_command_pool(transient_pool, None);
            if pipeline_cache != vk::PipelineCache::null() {
                if let Some(path) = &pipeline_cache_path
                    && let Ok(data) = device.get_pipeline_cache_data(pipeline_cache)
                    && !data.is_empty()
                    && (data.len() != pipeline_cache_seed_len || !path.exists())
                {
                    persist_pipeline_cache(path, &data);
                }
                device.destroy_pipeline_cache(pipeline_cache, None);
            }
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
        // The loader stays loaded until the instance is gone.
        drop(entry);
    }
}

/// A device being built on the prewarm thread, with the preference it was
/// built for. [`GpuContext::prewarm`] fills the slot; the next context
/// creation claims it through [`GpuContext::take_prewarmed`].
static PREWARM: Mutex<Option<Prewarm>> = Mutex::new(None);

struct Prewarm {
    preference: GpuPreference,
    handle: std::thread::JoinHandle<Option<DeviceParts>>,
}

impl GpuContext {
    /// Create a context on `window`. The caller must keep the window alive
    /// until this context and every resource it owns (buffers, images,
    /// surfaces) have been dropped; use [`Self::new_owned`] to hand that
    /// lifetime over instead.
    pub fn new(window: &Window) -> Arc<Self> {
        Self::new_with_preference(window, GpuPreference::default())
    }

    /// Create a context on `window` with an explicit [`GpuPreference`].
    pub fn new_with_preference(window: &Window, preference: GpuPreference) -> Arc<Self> {
        unsafe { Self::new_unchecked(window, preference) }
    }

    /// `new` for callers handing the window over: the context keeps the
    /// handle alive until its own `Drop` has destroyed the surface built on
    /// it, so resources can't outlive the native window.
    pub fn new_owned(window: Arc<Window>) -> Arc<Self> {
        Self::new_owned_with_preference(window, GpuPreference::default())
    }

    /// [`Self::new_owned`] with an explicit [`GpuPreference`].
    pub fn new_owned_with_preference(window: Arc<Window>, preference: GpuPreference) -> Arc<Self> {
        let mut ctx = Self::new_with_preference(&window, preference);
        // The fresh Arc is uniquely owned, so the field can be attached here.
        Arc::get_mut(&mut ctx).expect("fresh context")._window = Some(window);
        ctx
    }

    unsafe fn new_unchecked(window: &Window, preference: GpuPreference) -> Arc<Self> {
        // A device prewarmed on a background thread (see [`Self::prewarm`])
        // only needs its surface created and verified here; anything else
        // falls through to the full initialisation below.
        if let Some(parts) = Self::take_prewarmed(preference) {
            let surface = unsafe { create_window_surface(&parts.entry, &parts.instance, window) };
            crate::startup_trace::mark("vk surface");
            let surface_loader = khr::surface::Instance::new(&parts.entry, &parts.instance);
            let present_ok = unsafe {
                surface_loader.get_physical_device_surface_support(
                    parts.physical_device,
                    parts.queue_family,
                    surface,
                )
            }
            .unwrap_or(false);
            if present_ok {
                return Self::finish(parts, surface, surface_loader);
            }
            // The prewarmed queue family cannot present to this surface (the
            // Win32 presentation check disagreed): tear the prewarmed device
            // down and initialise from scratch against the surface.
            eprintln!(
                "Vulkan: prewarmed device cannot present to the window surface; reinitialising"
            );
            unsafe { surface_loader.destroy_surface(surface, None) };
            parts.teardown();
        }

        let (entry, loader_note) = load_vulkan_entry();
        eprintln!("Vulkan loader: {loader_note}");
        crate::startup_trace::mark("vk loader");

        let surface_exts =
            ash_window::enumerate_required_extensions(window.display_handle().unwrap().as_raw())
                .expect("query required surface extensions");
        let instance = create_vulkan_instance(&entry, surface_exts);

        let surface = unsafe { create_window_surface(&entry, &instance, window) };
        crate::startup_trace::mark("vk surface");

        let surface_loader = khr::surface::Instance::new(&entry, &instance);

        let (physical_device, queue_family, portability_subset) = unsafe {
            pick_physical_device(&instance, preference, &mut |device, family| {
                surface_loader
                    .get_physical_device_surface_support(device, family, surface)
                    .unwrap_or(false)
            })
        };
        crate::startup_trace::mark("vk physical device");

        let parts = Self::build_device_parts(
            entry,
            instance,
            physical_device,
            queue_family,
            portability_subset,
        );
        Self::finish(parts, surface, surface_loader)
    }

    /// Everything after physical-device selection that does not need the
    /// window surface: logical device, queue, transient pool and pipeline
    /// cache. Shared by the full initialisation in [`Self::new_unchecked`]
    /// and the background prewarm in [`Self::prewarm`].
    fn build_device_parts(
        entry: Entry,
        instance: Instance,
        physical_device: vk::PhysicalDevice,
        queue_family: u32,
        portability_subset: bool,
    ) -> DeviceParts {
        let mut device_ext_names = vec![c"VK_KHR_swapchain".as_ptr()];
        // Required on MoltenVK: the subset extension gates the non-portable
        // features we use. It is only ever enabled when the device lists it.
        if portability_subset {
            device_ext_names.push(c"VK_KHR_portability_subset".as_ptr());
        }
        // The ray-tracing tier is enabled only when the adapter has all of it.
        let rt_available = ray_tracing_available(&instance, physical_device);
        crate::startup_trace::mark("vk rt query");
        if rt_available {
            device_ext_names.extend(RT_DEVICE_EXTENSIONS.iter().map(|name| name.as_ptr()));
        }
        // A second queue for the frame-generation presenter, only when
        // the family offers one. The presenter gets the higher priority
        // so a generated frame is not starved behind scene work; the
        // main queue keeps enough priority to stay responsive.
        let family_props_early =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) }
                [queue_family as usize];
        let two_queues = family_props_early.queue_count >= 2;
        let priorities: &[f32] = if two_queues { &[0.4, 1.0] } else { &[1.0] };
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(priorities);
        let queue_infos = [queue_info];
        // Timeline semaphores (frame generation's snapshot ring) are a
        // Vulkan 1.2 feature: enable when the adapter offers them.
        let timeline_supported = {
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
            unsafe { instance.get_physical_device_features2(physical_device, &mut feats2) };
            f12.timeline_semaphore == vk::TRUE
        };
        // Anisotropy is opt-in per sampler (texture::SamplerDesc); enable the
        // feature only when the adapter supports it so those samplers are
        // valid to create.
        let supported_features = unsafe { instance.get_physical_device_features(physical_device) };
        crate::startup_trace::mark("vk features query");
        // Block-compressed textures (prepared `.d3m` textures) are enabled
        // when the adapter has the feature and filters BC7 in both spaces.
        let bc7_supported = supported_features.texture_compression_bc == vk::TRUE
            && [vk::Format::BC7_SRGB_BLOCK, vk::Format::BC7_UNORM_BLOCK]
                .iter()
                .all(|&format| {
                    let props = unsafe {
                        instance.get_physical_device_format_properties(physical_device, format)
                    };
                    props.optimal_tiling_features.contains(
                        vk::FormatFeatureFlags::SAMPLED_IMAGE
                            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
                            | vk::FormatFeatureFlags::TRANSFER_DST,
                    )
                });
        let base_features = vk::PhysicalDeviceFeatures::default()
            .texture_compression_bc(bc7_supported)
            .sampler_anisotropy(supported_features.sampler_anisotropy == vk::TRUE)
            // The scene pass blends colour attachment 0 while leaving the
            // velocity attachment unblended, which requires a different blend
            // state per attachment. Without this feature those pipelines are
            // invalid to create; pick_physical_device already rejects
            // adapters that lack it.
            .independent_blend(true)
            // Shadow casters can extend past their light box's near plane;
            // clamping keeps them in the map instead of clipping them away.
            .depth_clamp(supported_features.depth_clamp == vk::TRUE);

        // Dynamic rendering is required from Vulkan 1.3 core — device
        // selection already rejected anything that cannot provide it.
        let mut features_13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let mut features_12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut rt_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true);
        let mut rt_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let mut rt_position = vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default()
            .ray_tracing_position_fetch(true);
        features_12 = features_12
            .timeline_semaphore(timeline_supported)
            .buffer_device_address(rt_available);
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_ext_names)
            .enabled_features(&base_features)
            .push_next(&mut features_13)
            .push_next(&mut features_12);
        if rt_available {
            device_info = device_info
                .push_next(&mut rt_accel)
                .push_next(&mut rt_query)
                .push_next(&mut rt_position);
        }

        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .expect("create logical device");
        crate::startup_trace::mark("vk device");
        let device_depth_clamp = supported_features.depth_clamp == vk::TRUE;
        let shadow_format = pick_shadow_format(&instance, physical_device);
        crate::startup_trace::mark("vk shadow format");
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let presenter_queue = two_queues
            .then(|| unsafe { device.get_device_queue(queue_family, 1) })
            .filter(|q| !q.is_null());

        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let rt = rt_available.then(|| {
            let accel = khr::acceleration_structure::Device::new(&instance, &device);
            let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut as_props);
            unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
            RtDevice {
                accel,
                scratch_alignment: as_props.min_acceleration_structure_scratch_offset_alignment
                    as u64,
            }
        });
        eprintln!(
            "Vulkan ray tracing: {}",
            if rt.is_some() {
                "available"
            } else {
                "not available"
            }
        );

        // The allocator is created in `finish`, on the thread that owns the
        // context: it stays off the prewarm thread's transfer path.

        // RESET_COMMAND_BUFFER is required because submit_async resets buffers allocated here.
        let transient_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(queue_family)
                    .flags(
                        vk::CommandPoolCreateFlags::TRANSIENT
                            | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    ),
                None,
            )
        }
        .expect("create transient command pool");
        crate::startup_trace::mark("vk transient pool");

        let family_props =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) }
                [queue_family as usize];
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let limits = props.limits;
        let pipeline_cache_path = pipeline_cache_file(&props);
        let seed_bytes = pipeline_cache_path
            .as_deref()
            .and_then(read_pipeline_cache_seed)
            .unwrap_or_default();
        let pipeline_cache_seed_len = seed_bytes.len();
        crate::startup_trace::mark("vk cache seed read");
        let pipeline_cache = create_device_pipeline_cache(&device, &seed_bytes);
        crate::startup_trace::mark("vk pipeline cache");

        DeviceParts {
            entry,
            instance,
            physical_device,
            device,
            queue,
            presenter_queue,
            timeline_semaphores: timeline_supported,
            queue_family,
            transient_pool,
            memory_properties,
            depth_clamp: device_depth_clamp,
            bc7: bc7_supported,
            shadow_depth_format: shadow_format,
            queue_flags: family_props.queue_flags,
            timestamp_valid_bits: family_props.timestamp_valid_bits,
            timestamp_period: limits.timestamp_period,
            max_storage_buffer_range: limits.max_storage_buffer_range,
            pipeline_cache,
            pipeline_cache_path,
            pipeline_cache_seed_len,
            rt,
        }
    }

    /// Assemble the context around built device parts and a verified
    /// surface: the surface loaders, the allocator, and the fresh locks and
    /// counters. The last step of both initialisation paths.
    fn finish(
        parts: DeviceParts,
        surface: vk::SurfaceKHR,
        surface_loader: khr::surface::Instance,
    ) -> Arc<Self> {
        let DeviceParts {
            entry,
            instance,
            physical_device,
            device,
            queue,
            presenter_queue,
            timeline_semaphores: timeline_supported,
            queue_family,
            transient_pool,
            memory_properties,
            depth_clamp: device_depth_clamp,
            bc7,
            shadow_depth_format,
            queue_flags,
            timestamp_valid_bits,
            timestamp_period,
            max_storage_buffer_range,
            pipeline_cache,
            pipeline_cache_path,
            pipeline_cache_seed_len,
            rt,
        } = parts;
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device,
            debug_settings: Default::default(),
            // Acceleration-structure inputs and storage need device addresses.
            buffer_device_address: rt.is_some(),
            allocation_sizes: gpu_allocator::AllocationSizes::new(4 * 1024 * 1024, 1024 * 1024),
        })
        .expect("create GPU allocator");
        crate::startup_trace::mark("vk allocator");
        let swapchain_loader = khr::swapchain::Device::new(&instance, &device);
        let ctx = Arc::new(Self {
            _entry: entry,
            _window: None,
            instance,
            physical_device,
            device,
            queue,
            presenter_queue,
            presenter_queue_lock: Mutex::new(()),
            timeline_semaphores: timeline_supported,
            queue_family,
            surface,
            surface_loader,
            swapchain_loader,
            allocator: Mutex::new(Some(allocator)),
            transient_pool,
            memory_properties,
            // Vulkan 1.3 is a hard requirement: see `pick_physical_device`.
            core_1_3: true,
            submitted_serial: AtomicU64::new(0),
            completed_serial: AtomicU64::new(0),
            blocking_submissions: AtomicU64::new(0),
            queue_lock: Mutex::new(()),
            depth_clamp: device_depth_clamp,
            bc7,
            shadow_depth_format,
            transient_lock: Mutex::new(()),
            async_ring: Mutex::new(AsyncRing::default()),
            queue_flags,
            timestamp_valid_bits,
            timestamp_period,
            max_storage_buffer_range,
            pipeline_cache,
            pipeline_cache_path,
            pipeline_cache_seed_len,
            shared_textures: Default::default(),
            retired_buffers: Mutex::new(Vec::new()),
            rt,
        });
        ctx.print_adapter();
        crate::startup_trace::mark("gpu context");
        ctx
    }

    /// Start building the Vulkan instance and logical device on a
    /// background thread, so the loader, instance and device creation
    /// (together the slowest part of start-up) overlap the event loop and
    /// window creation on the calling thread. Windows only: the surface
    /// extensions are known statically there, and queue-family present
    /// support can be checked without a surface
    /// (`vkGetPhysicalDeviceWin32PresentationSupportKHR`). The next
    /// context created with the same [`GpuPreference`] claims the result
    /// (after verifying present support against its real surface) in
    /// [`Self::new_unchecked`]; on any other platform, or when no context
    /// follows, this does nothing and creation runs in full as before.
    pub(crate) fn prewarm(preference: GpuPreference) {
        #[cfg(not(windows))]
        {
            let _ = preference;
        }
        #[cfg(windows)]
        {
            let mut pending = PREWARM.lock().unwrap();
            if pending.is_some() {
                return;
            }
            let spawned = std::thread::Builder::new()
                .name("dream-vulkan-prewarm".to_string())
                .spawn(move || Self::prewarm_device(preference));
            if let Ok(handle) = spawned {
                *pending = Some(Prewarm { preference, handle });
            }
        }
    }

    /// The prewarm thread's work: instance and device with no surface.
    #[cfg(windows)]
    fn prewarm_device(preference: GpuPreference) -> Option<DeviceParts> {
        let (entry, loader_note) = load_vulkan_entry();
        eprintln!("Vulkan loader: {loader_note}");
        crate::startup_trace::mark("vk loader");
        // The Win32 surface extensions, exactly what
        // `ash_window::enumerate_required_extensions` returns for a
        // Windows display handle, known before any window exists.
        let exts: [*const c_char; 2] = [
            khr::surface::NAME.as_ptr(),
            khr::win32_surface::NAME.as_ptr(),
        ];
        let instance = create_vulkan_instance(&entry, &exts);
        let win32 = khr::win32_surface::Instance::new(&entry, &instance);
        let (physical_device, queue_family, portability_subset) = unsafe {
            pick_physical_device(&instance, preference, &mut |device, family| {
                win32.get_physical_device_win32_presentation_support(device, family)
            })
        };
        crate::startup_trace::mark("vk physical device");
        Some(Self::build_device_parts(
            entry,
            instance,
            physical_device,
            queue_family,
            portability_subset,
        ))
    }

    /// Claim the prewarmed device built for `preference`, waiting for the
    /// prewarm thread to finish. A device built for another preference is
    /// torn down and reported as absent, as is a panicked thread: the
    /// caller then runs the full initialisation (which panics with the
    /// original error if the failure was real, like no GPU at all).
    fn take_prewarmed(preference: GpuPreference) -> Option<DeviceParts> {
        let pending = PREWARM.lock().unwrap().take()?;
        let parts = pending.handle.join().ok().flatten();
        match parts {
            Some(parts) if pending.preference == preference => Some(parts),
            Some(parts) => {
                parts.teardown();
                None
            }
            None => None,
        }
    }

    fn print_adapter(&self) {
        let props = unsafe {
            self.instance
                .get_physical_device_properties(self.physical_device)
        };
        let name = props
            .device_name_as_c_str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "unknown".to_string());
        let version = (props.api_version >> 22) & 0x7f;
        let minor = (props.api_version >> 12) & 0x3ff;
        let patch = props.api_version & 0xfff;
        eprintln!(
            "GPU: {name} (Vulkan {version}.{minor}.{patch}, {:?}, queue flags {:?})",
            props.device_type, self.queue_flags
        );
    }

    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// Live GPU allocation bytes and count, from the allocator's own books.
    pub fn gpu_allocation_stats(&self) -> (u64, usize) {
        let allocator = self.allocator.lock().unwrap();
        allocator.as_ref().map_or((0, 0), |a| {
            let report = a.generate_report();
            let count = report.allocations.len();
            (report.total_allocated_bytes, count)
        })
    }

    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    pub fn queue(&self) -> vk::Queue {
        self.queue
    }

    /// The presenter queue (frame generation), when the queue family
    /// offered a second queue at device creation.
    pub fn presenter_queue(&self) -> Option<vk::Queue> {
        self.presenter_queue
    }

    /// Whether timeline semaphores are supported and were enabled at
    /// device creation.
    pub fn timeline_semaphores_supported(&self) -> bool {
        self.timeline_semaphores
    }

    /// Capability flags of the single device queue (GRAPHICS+PRESENT always;
    /// COMPUTE on compute-capable adapters).
    pub fn queue_flags(&self) -> vk::QueueFlags {
        self.queue_flags
    }

    /// `vkPhysicalDeviceLimits::timestampValidBits` -- 0 means timestamps
    /// are unsupported on this queue.
    pub fn timestamp_valid_bits(&self) -> u32 {
        self.timestamp_valid_bits
    }

    /// `vkPhysicalDeviceLimits::maxStorageBufferRange`.
    pub fn max_storage_buffer_range(&self) -> u32 {
        self.max_storage_buffer_range
    }

    /// Nanoseconds per timestamp tick, for converting query results.
    pub fn timestamp_period(&self) -> f32 {
        self.timestamp_period
    }

    /// Shared device pipeline cache for graphics and compute pipeline creation.
    pub fn pipeline_cache(&self) -> vk::PipelineCache {
        self.pipeline_cache
    }

    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    pub fn surface(&self) -> vk::SurfaceKHR {
        self.surface
    }

    pub fn surface_loader(&self) -> &khr::surface::Instance {
        &self.surface_loader
    }

    /// Whether `depthClamp` was enabled on the device.
    pub(crate) fn depth_clamp(&self) -> bool {
        self.depth_clamp
    }

    /// Whether the device samples BC7 textures natively (the
    /// `textureCompressionBC` feature, with linear filtering in sRGB and
    /// UNORM). Without it, BC7 textures are decoded on the CPU at upload.
    pub fn supports_bc7(&self) -> bool {
        self.bc7
    }

    /// Depth format used by sun shadow maps; see the field docs.
    pub(crate) fn shadow_depth_format(&self) -> vk::Format {
        self.shadow_depth_format
    }

    pub fn max_frames_in_flight(&self) -> usize {
        MAX_FRAMES_IN_FLIGHT
    }

    /// Whether the device supports the hardware ray-tracing tier (acceleration
    /// structures and ray queries), and it was enabled at device creation.
    pub fn ray_tracing_supported(&self) -> bool {
        self.rt.is_some()
    }

    /// Ray-tracing entry points and limits, when the tier is supported.
    pub(crate) fn rt_device(&self) -> Option<&RtDevice> {
        self.rt.as_ref()
    }

    /// Extra usage for vertex and index buffers that acceleration structures
    /// are built from: empty when the device has no ray tracing, so existing
    /// buffers are unchanged there.
    pub fn rt_geometry_usage(&self) -> vk::BufferUsageFlags {
        if self.rt.is_some() {
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
        } else {
            vk::BufferUsageFlags::empty()
        }
    }

    pub fn create_shader_module(&self, spv: &[u32], label: &str) -> vk::ShaderModule {
        let code = vk::ShaderModuleCreateInfo::default().code(spv);
        unsafe { self.device.create_shader_module(&code, None) }
            .unwrap_or_else(|err| panic!("{label}: create shader module: {err:?}"))
    }

    /// Compile WGSL source and upload it as a shader module.
    pub fn compile_shader(&self, source: &str, label: &str) -> vk::ShaderModule {
        if let Some(spv) = shader::precompiled_wgsl(source) {
            return self.create_shader_module(spv, label);
        }
        let spv = shader::compile_wgsl(source, label);
        self.create_shader_module(&spv, label)
    }

    pub fn create_sampler(&self, label: &str) -> vk::Sampler {
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        unsafe { self.device.create_sampler(&info, None) }
            .unwrap_or_else(|err| panic!("{label}: create sampler: {err:?}"))
    }

    /// Upload packed quad data into a storage buffer and bind it for vertex
    /// pulling. `data` must be exactly `quad_count * 8` bytes.
    pub fn create_pulled_mesh(
        self: &Arc<Self>,
        label: &str,
        data: &[u8],
        quad_count: u32,
    ) -> PulledMesh {
        assert_eq!(
            data.len(),
            quad_count as usize * 8,
            "{label}: packed quads are 8 bytes each"
        );
        let quads = Arc::new(self.upload_buffer(label, data, vk::BufferUsageFlags::STORAGE_BUFFER));
        PulledMesh::new(self, quads, quad_count)
    }

    /// Bind an existing storage buffer (for example compute output) for
    /// vertex pulling without re-uploading it to the device.
    pub fn create_pulled_mesh_from_buffer(
        self: &Arc<Self>,
        buffer: Arc<GpuBuffer>,
        quad_count: u32,
    ) -> PulledMesh {
        assert!(
            Arc::ptr_eq(&buffer.ctx, self),
            "pulled mesh buffer belongs to a different GpuContext"
        );
        PulledMesh::new(self, buffer, quad_count)
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            // Idle device: every retired buffer's last use has completed, so
            // they can all go before the allocator and device do.
            let retired = std::mem::take(self.retired_buffers.get_mut().unwrap());
            for entry in retired {
                self.device.destroy_buffer(entry.buffer, None);
                if let Some(allocation) = entry.allocation
                    && let Some(allocator) = self.allocator.get_mut().unwrap().as_mut()
                {
                    let _ = allocator.free(allocation);
                }
            }
            // Async ring slots own their fences; the command pool destroys
            // the buffers, but every slot's fence needs an explicit
            // destroy before the device goes away.
            for slot in self.async_ring.lock().unwrap().slots.iter_mut().flatten() {
                self.device.destroy_fence(slot.fence, None);
            }
            self.device.destroy_command_pool(self.transient_pool, None);
            if self.pipeline_cache != vk::PipelineCache::null() {
                if let Some(path) = &self.pipeline_cache_path
                    && let Ok(data) = self.device.get_pipeline_cache_data(self.pipeline_cache)
                    && !data.is_empty()
                    && (data.len() != self.pipeline_cache_seed_len || !path.exists())
                {
                    persist_pipeline_cache(path, &data);
                }
                self.device
                    .destroy_pipeline_cache(self.pipeline_cache, None);
            }
            self.destroy_shared_texture_objects();
            // The allocator must release its blocks before the device goes away.
            drop(self.allocator.get_mut().expect("allocator lock").take());
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}

fn pipeline_cache_file(props: &vk::PhysicalDeviceProperties) -> Option<std::path::PathBuf> {
    #[cfg(windows)]
    let dir = std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(|d| std::path::PathBuf::from(d).join("dream"))?;
    #[cfg(not(windows))]
    let dir: std::path::PathBuf = return None;

    let mut uuid_hex = String::with_capacity(props.pipeline_cache_uuid.len() * 2);
    for byte in props.pipeline_cache_uuid {
        use std::fmt::Write;
        let _ = write!(uuid_hex, "{byte:02x}");
    }
    Some(dir.join(format!(
        "vk-pipeline-cache-{:04x}-{:04x}-{uuid_hex}.bin",
        props.vendor_id, props.device_id
    )))
}

fn read_pipeline_cache_seed(path: &std::path::Path) -> Option<Vec<u8>> {
    const MAX_SEED_BYTES: u64 = 64 * 1024 * 1024;
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() == 0 || meta.len() > MAX_SEED_BYTES {
        return None;
    }
    std::fs::read(path).ok()
}

fn create_device_pipeline_cache(device: &ash::Device, seed: &[u8]) -> vk::PipelineCache {
    if !seed.is_empty() {
        let info = vk::PipelineCacheCreateInfo::default().initial_data(seed);
        if let Ok(cache) = unsafe { device.create_pipeline_cache(&info, None) } {
            return cache;
        }
    }
    unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
        .unwrap_or(vk::PipelineCache::null())
}

fn persist_pipeline_cache(path: &std::path::Path, data: &[u8]) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("bin.tmp");
    if std::fs::write(&tmp, data).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

/// Create the Vulkan instance with `surface_exts` enabled, enabling
/// portability enumeration when the loader advertises it (MoltenVK).
/// Shared by the full initialisation and the prewarm thread, which passes
/// the statically known Windows surface extensions.
fn create_vulkan_instance(entry: &Entry, surface_exts: &[*const c_char]) -> Instance {
    crate::startup_trace::mark("vk surface exts");
    let mut ext_ptrs: Vec<*const c_char> = surface_exts.to_vec();

    // MoltenVK on macOS enumerates through portability mode: ask for it
    // only when the loader advertises the extension, so other loaders
    // are unaffected.
    let mut instance_flags = vk::InstanceCreateFlags::empty();
    let instance_exts =
        unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
    let portability = instance_exts.iter().any(|ext| {
        ext.extension_name_as_c_str()
            .map(|name| name == c"VK_KHR_portability_enumeration")
            .unwrap_or(false)
    });
    if portability {
        ext_ptrs.push(c"VK_KHR_portability_enumeration".as_ptr());
        instance_flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        eprintln!("Vulkan: VK_KHR_portability_enumeration enabled");
    }

    crate::startup_trace::mark("vk ext query");
    let app_name = c"Dream";
    let engine_name = c"Dream Engine";
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .engine_name(engine_name)
        .api_version(vk::make_api_version(0, 1, 3, 0));
    let instance_info = vk::InstanceCreateInfo::default()
        .flags(instance_flags)
        .application_info(&app_info)
        .enabled_extension_names(&ext_ptrs);
    let instance =
        unsafe { entry.create_instance(&instance_info, None) }.expect("create Vulkan instance");
    crate::startup_trace::mark("vk instance");
    instance
}

/// Create the window surface for `window` on `instance`.
unsafe fn create_window_surface(
    entry: &Entry,
    instance: &Instance,
    window: &Window,
) -> vk::SurfaceKHR {
    unsafe {
        ash_window::create_surface(
            entry,
            instance,
            window.display_handle().unwrap().as_raw(),
            window.window_handle().unwrap().as_raw(),
            None,
        )
    }
    .expect("create window surface")
}

/// Load the Vulkan loader: an explicit `DREAM_VULKAN_LIBRARY` override
/// first, then the system library. Returns the entry plus a note naming where
/// it came from for diagnostics.
fn load_vulkan_entry() -> (Entry, String) {
    let mut tried = Vec::new();
    // An explicit override wins over every default: a host pointing at a
    // specific loader gets exactly that one or a clear error.
    if let Ok(override_path) = std::env::var("DREAM_VULKAN_LIBRARY") {
        let path = std::path::PathBuf::from(&override_path);
        tried.push(override_path.clone());
        if let Ok(entry) = unsafe { Entry::load_from(&path) } {
            return (entry, override_path);
        }
    }
    tried.push("system loader".to_string());
    if let Ok(entry) = unsafe { Entry::load() } {
        return (entry, "system loader".to_string());
    }
    panic!("no Vulkan loader found (tried: {})", tried.join(", "));
}

/// Pick the physical device and its graphics+compute+present queue family.
/// `present_support(device, family)` answers whether the family can present:
/// against a real surface on the full path, or via
/// `vkGetPhysicalDeviceWin32PresentationSupportKHR` on the prewarm thread,
/// which has no surface yet (the full path re-verifies against the surface).
unsafe fn pick_physical_device(
    instance: &Instance,
    preference: GpuPreference,
    present_support: &mut dyn FnMut(vk::PhysicalDevice, u32) -> bool,
) -> (vk::PhysicalDevice, u32, bool) {
    let devices = unsafe { instance.enumerate_physical_devices() }.expect("enumerate GPUs");
    let mut rejected = Vec::new();
    let mut fallback = None;
    for physical_device in devices {
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let name = props
            .device_name_as_c_str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "unknown".to_string());
        // Vulkan 1.3 is a hard requirement: dynamic rendering is issued
        // through the core entry points everywhere in the engine, so a 1.2
        // adapter would need a separate dispatch path we deliberately do
        // not pretend to support.
        if props.api_version < vk::make_api_version(0, 1, 3, 0) {
            rejected.push(format!("{name}: Vulkan < 1.3"));
            continue;
        }
        // dynamicRendering must actually be supported, not just implied by
        // the version number.
        let mut features_13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut features_13);
        unsafe { instance.get_physical_device_features2(physical_device, &mut features) };
        if features_13.dynamic_rendering != vk::TRUE {
            rejected.push(format!("{name}: no dynamicRendering feature"));
            continue;
        }

        let families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let mut chosen = None;
        for (index, family) in families.iter().enumerate() {
            // The thumbnail pass is compute: the queue must do graphics,
            // compute AND present.
            let capable = family
                .queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE);
            let present = present_support(physical_device, index as u32);
            if capable && present {
                chosen = Some(index as u32);
                break;
            }
        }
        let Some(family) = chosen else {
            rejected.push(format!("{name}: no graphics+compute+present queue"));
            continue;
        };
        // The scene pass needs per-attachment blend state: colour blends for
        // blended materials while the velocity attachment must stay unblended.
        let features = unsafe { instance.get_physical_device_features(physical_device) };
        if features.independent_blend != vk::TRUE {
            rejected.push(format!("{name}: no independentBlend"));
            continue;
        }
        // MoltenVK requires VK_KHR_portability_subset at device creation;
        // enable it when (and only when) the device lists it.
        let portability_subset = unsafe {
            instance
                .enumerate_device_extension_properties(physical_device)
                .map(|exts| {
                    exts.iter().any(|e| {
                        e.extension_name_as_c_str()
                            .map(|n| n == c"VK_KHR_portability_subset")
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false)
        };

        let preferred = match preference {
            GpuPreference::HighPerformance => {
                props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
            }
            GpuPreference::LowPower => props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
        };
        let candidate = (physical_device, family, portability_subset);
        if preferred {
            for why in &rejected {
                eprintln!("GPU candidate rejected: {why}");
            }
            return candidate;
        }
        fallback.get_or_insert(candidate);
    }
    let reasons = if rejected.is_empty() {
        "none enumerated".to_string()
    } else {
        rejected.join("; ")
    };
    fallback.unwrap_or_else(|| {
        panic!("no suitable Vulkan 1.3 device (graphics+compute+present, dynamicRendering, independentBlend). Rejected: {reasons}")
    })
}

// --- Handles ---------------------------------------------------------------

/// A game- or engine-owned buffer. Frees its Vulkan memory on drop.
pub struct GpuBuffer {
    ctx: Arc<GpuContext>,
    pub buffer: vk::Buffer,
    allocation: Option<Allocation>,
    pub size: u64,
}

/// An engine-owned image with a view. Frees its Vulkan memory on drop.
pub struct GpuImage {
    ctx: Arc<GpuContext>,
    pub image: vk::Image,
    pub view: vk::ImageView,
    allocation: Option<Allocation>,
}

impl GpuImage {
    /// Bytes the allocator gave this image's backing allocation.
    pub fn allocation_size(&self) -> u64 {
        self.allocation.as_ref().map(|a| a.size()).unwrap_or(0)
    }
}

/// `D16_UNORM` when the device can render, sample and linearly filter it (the
/// shadow comparison sampler needs the last); `D32_SFLOAT` otherwise.
fn pick_shadow_format(instance: &Instance, physical_device: vk::PhysicalDevice) -> vk::Format {
    let need = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
        | vk::FormatFeatureFlags::SAMPLED_IMAGE
        | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
    let props = unsafe {
        instance.get_physical_device_format_properties(physical_device, vk::Format::D16_UNORM)
    };
    if props.optimal_tiling_features.contains(need) {
        vk::Format::D16_UNORM
    } else {
        vk::Format::D32_SFLOAT
    }
}

/// Find a memory type index for a resource. Retained for future explicit
/// allocations; gpu-allocator currently picks types on our behalf.
pub fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_filter: u32,
    flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        let supported = type_filter & (1 << i) != 0;
        let has = props.memory_types[i as usize]
            .property_flags
            .contains(flags);
        supported && has
    })
}

/// Convenience for building a null-terminated name pointer list.
pub fn ext_names(names: &[&CStr]) -> Vec<*const c_char> {
    names.iter().map(|n| n.as_ptr()).collect()
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
pub(crate) fn align_up(value: u64, align: u64) -> u64 {
    value.div_ceil(align) * align
}

/// Whether an allocation failure justifies growing another descriptor pool
/// chunk. Only pool-local exhaustion does; device loss or real OOM must fail
/// loudly instead of looping forever.
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub(crate) fn pool_exhaustion_is_growable(err: vk::Result) -> bool {
    matches!(
        err,
        vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL
    )
}

#[cfg(test)]
mod tests {
    use ash::vk;

    #[test]
    fn only_pool_exhaustion_is_growable() {
        for err in [
            vk::Result::ERROR_OUT_OF_POOL_MEMORY,
            vk::Result::ERROR_FRAGMENTED_POOL,
        ] {
            assert!(super::pool_exhaustion_is_growable(err), "{err:?}");
        }
        for err in [
            vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            vk::Result::ERROR_DEVICE_LOST,
            vk::Result::ERROR_UNKNOWN,
        ] {
            assert!(!super::pool_exhaustion_is_growable(err), "{err:?}");
        }
    }
}
