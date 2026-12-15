//! Local point/spot lights: the renderer's light list, the clustered
//! culling pass that assigns lights to screen clusters, and the per-slot GPU
//! buffers the lit passes and the fog read. Everything here is created lazily
//! on the first frame with lights, so UI-only apps pay nothing.

use super::Renderer;
use super::post::{BindKind, PostPass, host_uniform_slots};
use super::vulkan::{GpuBuffer, GpuContext};
use crate::camera::Camera;
use crate::lighting::{
    CLUSTER_COUNT, CLUSTER_FAR_MAX, LightRecord, Lighting, LocalLight, MAX_LIGHTS_PER_CLUSTER,
    MAX_LOCAL_LIGHTS,
};
use ash::vk;
use std::sync::Arc;

const CLUSTER_WGSL: &str = include_str!("light_cluster.wgsl");
/// Invocation count of the cluster shader's workgroup (`light_cluster.wgsl`).
const CLUSTER_WORKGROUP: u32 = 64;
/// Size of the `ClusterParams` block in `light_cluster.wgsl`.
const PARAMS_SIZE: u64 = std::mem::size_of::<ClusterParams>() as u64;
/// Bytes of one slot's cluster buffer: a `(offset, count)` header pair per
/// cluster, then [`MAX_LIGHTS_PER_CLUSTER`] indices per cluster.
const CLUSTER_BYTES: u64 =
    (CLUSTER_COUNT as u64 * 2 + CLUSTER_COUNT as u64 * MAX_LIGHTS_PER_CLUSTER as u64) * 4;
/// Bytes of one light record (see [`LightRecord`]).
const RECORD_BYTES: u64 = std::mem::size_of::<LightRecord>() as u64;

/// CPU mirror of `ClusterParams` in `light_cluster.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ClusterParams {
    inv_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    /// Render width, height.
    screen: [f32; 4],
    /// Near, far, light count, frame index.
    range: [f32; 4],
}

/// GPU side of the renderer's local lights: the cluster compute pass and the
/// per-slot light/cluster buffers. Created lazily on the first lit frame.
pub(super) struct LocalLightGpu {
    pass: PostPass,
    params: Vec<GpuBuffer>,
    /// Per slot host-visible light records, grown on demand.
    lights: Vec<GpuBuffer>,
    lights_capacity: Vec<usize>,
    /// Per slot device-local cluster index buffer.
    clusters: Vec<GpuBuffer>,
}

impl LocalLightGpu {
    fn new(ctx: &Arc<GpuContext>) -> Self {
        let pass = PostPass::new(
            ctx,
            "light clusters",
            CLUSTER_WGSL,
            c"main",
            &[
                BindKind::Uniform,
                BindKind::StorageBuffer,
                BindKind::StorageBufferRw,
            ],
        );
        let slots = ctx.max_frames_in_flight();
        let params = host_uniform_slots(ctx, "light cluster params", PARAMS_SIZE);
        let mut lights = Vec::with_capacity(slots);
        let mut lights_capacity = Vec::with_capacity(slots);
        for slot in 0..slots {
            lights.push(
                ctx.create_host_storage_buffer(&format!("local lights {slot}"), RECORD_BYTES),
            );
            lights_capacity.push(1);
        }
        let clusters: Vec<_> = (0..slots)
            .map(|slot| ctx.create_storage_buffer(&format!("light clusters {slot}"), CLUSTER_BYTES))
            .collect();
        Self {
            pass,
            params,
            lights,
            lights_capacity,
            clusters,
        }
    }

    /// Grow `slot`'s lights buffer until it holds `count` records. The slot's
    /// fence has signalled at record time, so replacing its buffer cannot
    /// race a submission still reading the old one (and the retired buffer's
    /// free is deferred regardless).
    fn ensure_lights(&mut self, ctx: &Arc<GpuContext>, slot: usize, count: usize) {
        let slot = slot % self.lights.len();
        if count <= self.lights_capacity[slot] {
            return;
        }
        let capacity = count
            .max(self.lights_capacity[slot] * 2)
            .min(MAX_LOCAL_LIGHTS);
        self.lights[slot] = ctx.create_host_storage_buffer(
            &format!("local lights {slot}"),
            capacity as u64 * RECORD_BYTES,
        );
        self.lights_capacity[slot] = capacity;
    }

    /// The light records buffer of `slot`, for the path-tracing passes.
    pub(super) fn lights_buffer(&self, slot: usize) -> &GpuBuffer {
        &self.lights[slot % self.lights.len()]
    }

    /// The `(lights, clusters)` buffers of `slot`, for the fog passes.
    pub(super) fn slot_buffers(&self, slot: usize) -> (vk::Buffer, vk::Buffer) {
        (
            self.lights[slot % self.lights.len()].buffer,
            self.clusters[slot % self.clusters.len()].buffer,
        )
    }
}

impl Renderer {
    /// Replace the local lights shaded by the next frames. The list is
    /// sanitised (see [`LocalLight`]) and truncated to
    /// [`MAX_LOCAL_LIGHTS`]; it stays in effect until replaced. With no
    /// lights nothing is allocated or dispatched.
    pub fn set_local_lights(&mut self, lights: &[LocalLight]) {
        self.local_lights = lights
            .iter()
            .take(MAX_LOCAL_LIGHTS)
            .map(LocalLight::sanitised)
            .collect();
    }

    /// The local lights currently set (sanitised), as last passed to
    /// [`Self::set_local_lights`].
    pub fn local_lights(&self) -> &[LocalLight] {
        &self.local_lights
    }

    /// Upload this frame's light records and record the cluster culling pass
    /// into `cmd`, ahead of the scene pass. No-op (and no allocation) with no
    /// lights. The pass's post-barrier (compute to compute and fragment)
    /// makes the cluster buffer readable by the scene and fog passes.
    pub(super) fn record_light_clusters(
        &mut self,
        cmd: vk::CommandBuffer,
        frame: usize,
        camera: &Camera,
        lighting: &Lighting,
    ) {
        if self.local_lights.is_empty() {
            return;
        }
        let ctx = Arc::clone(&self.ctx);
        let count = self.local_lights.len();
        let (near, far_cam) = camera.clip_planes();
        let far = far_cam.min(CLUSTER_FAR_MAX).max(near * 1.001);
        let gpu = self
            .local_light_gpu
            .get_or_insert_with(|| LocalLightGpu::new(&ctx));
        gpu.ensure_lights(&ctx, frame, count);
        let slot = frame % gpu.lights.len();
        let records: Vec<LightRecord> = self.local_lights.iter().map(LocalLight::record).collect();
        gpu.lights[slot].write(0, bytemuck::cast_slice(&records));
        let size = [self.render_size.0 as f32, self.render_size.1 as f32];
        let params = ClusterParams {
            inv_proj: camera
                .jittered_projection([0.0, 0.0], size)
                .inverse()
                .to_cols_array_2d(),
            view: camera.view().to_cols_array_2d(),
            screen: [size[0], size[1], 0.0, 0.0],
            range: [near, far, count as f32, self.frame_id as f32],
        };
        gpu.params[slot].write(0, bytemuck::bytes_of(&params));
        gpu.pass
            .bind_uniform(frame, 0, &gpu.params[slot], PARAMS_SIZE);
        gpu.pass.bind_storage_buffer(frame, 1, &gpu.lights[slot]);
        gpu.pass
            .bind_storage_buffer_rw(frame, 2, &gpu.clusters[slot]);
        gpu.pass.dispatch_groups(
            cmd,
            frame,
            (CLUSTER_COUNT.div_ceil(CLUSTER_WORKGROUP), 1, 1),
        );
        lighting.bind_local_lights(frame, &gpu.lights[slot], &gpu.clusters[slot]);
    }
}
