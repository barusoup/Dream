//! Hardware ray tracing: one bottom-level acceleration structure (BLAS) per
//! static mesh, and one top-level structure (TLAS) per frame slot, rebuilt in
//! that slot's command buffer every frame from the scene's instances.
//!
//! Compute passes read the TLAS through ray queries (`rt_*.wgsl`); no
//! ray-tracing pipelines are used. Everything here exists only when
//! [`GpuContext::ray_tracing_supported`] is true. Without it, the screen-space
//! passes run unchanged and no RT buffer or structure is created.
//!
//! Per-slot ownership: a slot's TLAS, instance, scratch and material buffers
//! are written and built only while that slot's fence has signalled, so the
//! GPU never reads them while they change.

use super::vulkan::RtDevice;
use super::{GpuBuffer, GpuContext, GpuImage};
use ash::vk;
use glam::Mat4;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Largest instance count the TLAS is sized for (one instance per draw of a
/// model's chosen level). Above it the surplus instances are not traced.
const MAX_INSTANCES: usize = 1 << 20;
/// Bytes of one `VkAccelerationStructureInstanceKHR`.
const INSTANCE_BYTES: usize = 64;
/// Bytes of one [`RtMaterial`] as the shaders read it (three `vec4`s).
const MATERIAL_BYTES: usize = 48;
/// Bytes of one vertex normal as the shaders read it (`vec4`: xyz, unused w).
const NORMAL_BYTES: usize = 16;
/// Bytes of one per-mesh primitive record (`vec4<u32>`: normal and index
/// offsets into the scene-wide buffers, `u32::MAX` when a mesh has none).
const MESH_PRIM_BYTES: usize = 16;
/// Offset sentinel for a mesh registered without vertex normals.
const NO_NORMALS: u32 = u32::MAX;

/// Shading values of a mesh, used when a ray hits it: the rays do not sample
/// textures. Built from the glTF material factors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtMaterial {
    /// Base colour, linear RGB.
    pub base_color: [f32; 3],
    /// Perceptual roughness, `0..=1`.
    pub roughness: f32,
    /// Emitted radiance, linear RGB (factor times strength).
    pub emissive: [f32; 3],
    /// Metalness, `0..=1`.
    pub metallic: f32,
}

impl Default for RtMaterial {
    fn default() -> Self {
        Self {
            base_color: [0.8, 0.8, 0.8],
            roughness: 0.5,
            emissive: [0.0; 3],
            metallic: 0.0,
        }
    }
}

impl RtMaterial {
    /// The GPU record: `base` (rgb), `emissive` (rgb), `params` (roughness, metallic).
    fn bytes(&self) -> [u8; MATERIAL_BYTES] {
        let mut out = [0.0_f32; 12];
        out[0..3].copy_from_slice(&self.base_color);
        out[4..7].copy_from_slice(&self.emissive);
        out[8] = self.roughness;
        out[9] = self.metallic;
        let mut bytes = [0u8; MATERIAL_BYTES];
        for (chunk, value) in bytes.chunks_exact_mut(4).zip(out) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

/// A mesh registered with a [`RayTracingScene`]. Valid for that scene only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtMeshHandle {
    scene: u64,
    index: u32,
}

/// One placed copy of a registered mesh for the frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtInstance {
    /// The mesh to place.
    pub mesh: RtMeshHandle,
    /// Object to world.
    pub transform: Mat4,
}

/// Descriptor inputs of the ray-traced passes for one frame slot.
pub(crate) struct RtFrameBinds<'a> {
    pub tlas: vk::AccelerationStructureKHR,
    pub materials: &'a GpuBuffer,
    pub env_view: vk::ImageView,
    pub env_sampler: vk::Sampler,
    /// Per-vertex normals of the registered meshes that supplied them
    /// (`vec4` records, scene-wide concatenation).
    pub normals: &'a GpuBuffer,
    /// Per-mesh triangle indices (scene-wide concatenation).
    pub prim_indices: &'a GpuBuffer,
    /// Per-mesh [`MESH_PRIM_BYTES`] records indexing the two buffers above.
    pub mesh_prims: &'a GpuBuffer,
}

/// A bottom-level structure: one static mesh.
struct Blas {
    ctx: Arc<GpuContext>,
    handle: vk::AccelerationStructureKHR,
    address: u64,
    _buffer: GpuBuffer,
}

impl Drop for Blas {
    fn drop(&mut self) {
        // In-flight frames may still trace this structure: wait before it goes.
        unsafe {
            let _ = self.ctx.device().device_wait_idle();
            if let Some(rt) = self.ctx.rt_device() {
                rt.accel.destroy_acceleration_structure(self.handle, None);
            }
        }
    }
}

/// A registered mesh; its shading record lives in the scene's material bytes.
struct MeshEntry {
    blas: Blas,
    /// First vertex of this mesh in the scene-wide normal buffer, or
    /// [`NO_NORMALS`] when it was registered without vertex normals.
    normal_offset: u32,
    /// First index of this mesh in the scene-wide index buffer (valid
    /// exactly when `normal_offset` is).
    index_offset: u32,
}

/// Per-slot TLAS, instance, scratch and material storage. Grown on demand and
/// reused, never shrunk.
#[derive(Default)]
struct TlasSlot {
    handle: Option<vk::AccelerationStructureKHR>,
    tlas_buffer: Option<GpuBuffer>,
    /// Instance capacity the TLAS and scratch were sized for.
    capacity: usize,
    instances: Option<GpuBuffer>,
    scratch: Option<GpuBuffer>,
    materials: Option<GpuBuffer>,
    material_capacity: usize,
    material_count: usize,
    normals: Option<GpuBuffer>,
    prim_indices: Option<GpuBuffer>,
    mesh_prims: Option<GpuBuffer>,
    normals_capacity: usize,
    indices_capacity: usize,
    mesh_prims_capacity: usize,
    /// Mesh count whose normal/index/table bytes this slot already holds.
    normals_written: usize,
}

/// The ray-traced scene: registered meshes, the instances placed this frame,
/// and the per-slot TLAS. Create it through
/// [`super::Renderer::ray_tracing_scene_mut`]. Registrations are cached until
/// [`super::Renderer::clear_ray_tracing_scene`] or RT is disabled.
pub struct RayTracingScene {
    ctx: Arc<GpuContext>,
    id: u64,
    meshes: Vec<MeshEntry>,
    staged: Vec<RtInstance>,
    slots: Vec<TlasSlot>,
    env_sampler: vk::Sampler,
    dummy_env: GpuImage,
    instance_bytes: Vec<u8>,
    material_bytes: Vec<u8>,
    /// Scene-wide vertex normals (`vec4` records) of meshes registered
    /// with them, in registration order.
    normals_cpu: Vec<[f32; 4]>,
    /// Scene-wide triangle indices of the same meshes, same order.
    indices_cpu: Vec<u32>,
    /// Instances traced in the last recorded build, and that build's CPU time.
    last_instances: usize,
    last_build_us: f32,
}

impl RayTracingScene {
    /// An empty scene on `ctx`. Only call this on a device that supports ray
    /// tracing (see [`GpuContext::ray_tracing_supported`]).
    pub(crate) fn new(ctx: &Arc<GpuContext>) -> Self {
        debug_assert!(ctx.ray_tracing_supported());
        let env_sampler = {
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::REPEAT)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
            unsafe { ctx.device().create_sampler(&info, None) }.expect("ray tracing env sampler")
        };
        let dummy_env = super::post::create_general_image(
            ctx,
            "ray tracing dummy environment",
            (1, 1),
            vk::Format::R16G16B16A16_SFLOAT,
        );
        Self {
            ctx: Arc::clone(ctx),
            id: {
                static NEXT_SCENE: AtomicU64 = AtomicU64::new(1);
                NEXT_SCENE.fetch_add(1, Ordering::Relaxed)
            },
            meshes: Vec::new(),
            staged: Vec::new(),
            slots: (0..ctx.max_frames_in_flight())
                .map(|_| TlasSlot::default())
                .collect(),
            env_sampler,
            dummy_env,
            instance_bytes: Vec::new(),
            material_bytes: Vec::new(),
            normals_cpu: Vec::new(),
            indices_cpu: Vec::new(),
            last_instances: 0,
            last_build_us: 0.0,
        }
    }

    /// Register a static triangle mesh: a bottom-level structure is built now,
    /// synchronously. `vertices` must hold the position as the first three
    /// floats of each `vertex_stride`-byte vertex; `indices` are `u32`. Both
    /// buffers need the usage from [`GpuContext::rt_geometry_usage`]. Returns
    /// `None` for empty meshes, invalid strides or counts exceeding the buffers.
    /// Index values must be less than `vertex_count`.
    pub fn add_mesh(
        &mut self,
        vertices: &GpuBuffer,
        vertex_stride: u32,
        vertex_count: u32,
        indices: &GpuBuffer,
        index_count: u32,
        material: RtMaterial,
    ) -> Option<RtMeshHandle> {
        self.add_mesh_impl(
            vertices,
            vertex_stride,
            vertex_count,
            indices,
            index_count,
            material,
            None,
        )
    }

    /// [`Self::add_mesh`] plus the mesh's CPU vertex normals and triangle
    /// indices, so ray-query passes can shade secondary hits with
    /// interpolated vertex normals instead of the flat triangle normal.
    /// `normals` holds one `[f32; 3]` per vertex and `prim_indices` is the
    /// same `index_count` u32s the index buffer holds; when either does
    /// not match the mesh (wrong length, an index out of range, a
    /// non-finite normal) the mesh registers without normals and hits
    /// keep the flat normal.
    #[allow(clippy::too_many_arguments)]
    pub fn add_mesh_with_normals(
        &mut self,
        vertices: &GpuBuffer,
        vertex_stride: u32,
        vertex_count: u32,
        indices: &GpuBuffer,
        index_count: u32,
        material: RtMaterial,
        normals: &[[f32; 3]],
        prim_indices: &[u32],
    ) -> Option<RtMeshHandle> {
        self.add_mesh_impl(
            vertices,
            vertex_stride,
            vertex_count,
            indices,
            index_count,
            material,
            Some((normals, prim_indices)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn add_mesh_impl(
        &mut self,
        vertices: &GpuBuffer,
        vertex_stride: u32,
        vertex_count: u32,
        indices: &GpuBuffer,
        index_count: u32,
        material: RtMaterial,
        normals: Option<(&[[f32; 3]], &[u32])>,
    ) -> Option<RtMeshHandle> {
        if vertex_count == 0
            || vertex_stride < 12
            || !vertex_stride.is_multiple_of(4)
            || u64::from(vertex_count) * u64::from(vertex_stride) > vertices.size
            || u64::from(index_count) * 4 > indices.size
            || index_count < 3
            || !index_count.is_multiple_of(3)
        {
            return None;
        }
        let blas = build_blas(
            &self.ctx,
            vertices,
            vertex_stride,
            vertex_count,
            indices,
            index_count,
        );
        let index = self.meshes.len() as u32;
        self.material_bytes.extend_from_slice(&material.bytes());
        let (normal_offset, index_offset) = match normals {
            Some((normals, prim_indices))
                if valid_normal_data(normals, prim_indices, vertex_count, index_count) =>
            {
                let normal_offset = self.normals_cpu.len() as u32;
                let index_offset = self.indices_cpu.len() as u32;
                self.normals_cpu
                    .extend(normals.iter().map(|n| [n[0], n[1], n[2], 0.0]));
                self.indices_cpu.extend_from_slice(prim_indices);
                (normal_offset, index_offset)
            }
            _ => (NO_NORMALS, NO_NORMALS),
        };
        self.meshes.push(MeshEntry {
            blas,
            normal_offset,
            index_offset,
        });
        Some(RtMeshHandle {
            scene: self.id,
            index,
        })
    }

    /// The instances for the next frame (replaces the previous list). Instances
    /// of unknown handles, non-affine matrices and singular transforms are skipped.
    pub fn set_instances(&mut self, instances: &[RtInstance]) {
        self.staged.clear();
        self.staged.extend_from_slice(instances);
    }

    /// Instances staged for the next frame.
    pub fn instance_count(&self) -> usize {
        self.staged.len()
    }

    /// Instances traced by the last recorded TLAS build.
    pub fn last_instances(&self) -> usize {
        self.last_instances
    }

    /// Content hash of the staged instances (mesh and transform of each
    /// instance the TLAS build would place, in order). Path tracing's
    /// reference accumulation mixes this into its scene signature, so a
    /// moved object restarts the accumulation even when the instance
    /// count is unchanged.
    pub(crate) fn instances_content_hash(&self) -> u64 {
        hash_rt_instances(&self.staged, self.id, self.meshes.len())
    }

    /// CPU time of the last recorded TLAS build, in microseconds (recording
    /// and host writes; the GPU time is the `TLAS build` pass timer).
    pub fn last_build_us(&self) -> f32 {
        self.last_build_us
    }

    /// Identity used to invalidate World registrations after a scene reset.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Record the TLAS build for `slot` at the current point of `cmd`, from
    /// the staged instances. Call only once the slot's previous frame is done.
    pub(crate) fn record_build(&mut self, cmd: vk::CommandBuffer, slot: usize) {
        let started = Instant::now();
        let rt = self.ctx.rt_device().expect("ray tracing device");
        let slot_index = slot % self.slots.len();
        let instance_count = self.staged.len().min(MAX_INSTANCES);
        let mesh_count = self.meshes.len();

        // Instance records: 3x4 row-major transform, custom index = mesh index
        // (the material slot), mask 0xff, force-opaque, the BLAS address.
        self.instance_bytes.clear();
        let mut placed = 0usize;
        for instance in &self.staged[..instance_count] {
            let m = instance.mesh.index as usize;
            if instance.mesh.scene != self.id
                || m >= mesh_count
                || !valid_transform(instance.transform)
            {
                continue;
            }
            let t = instance.transform;
            for row in 0..3 {
                for col in 0..4 {
                    let v = t.col(col)[row];
                    self.instance_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            let custom = (m as u32) & 0x00ff_ffff;
            let mask = 0xffu32 << 24;
            self.instance_bytes
                .extend_from_slice(&(custom | mask).to_le_bytes());
            let sbt_and_flags = 0x04u32 << 24; // VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR
            self.instance_bytes
                .extend_from_slice(&sbt_and_flags.to_le_bytes());
            self.instance_bytes
                .extend_from_slice(&self.meshes[m].blas.address.to_le_bytes());
            placed += 1;
        }
        debug_assert_eq!(self.instance_bytes.len(), placed * INSTANCE_BYTES);
        if placed == 0 {
            self.last_instances = 0;
            self.last_build_us = started.elapsed().as_secs_f32() * 1e6;
            return;
        }

        let s = &mut self.slots[slot_index];
        // Vulkan does not permit a TLAS build with zero instances. Leave a
        // previously built slot intact; it is not bound while the scene is
        // empty and will be rebuilt before its next use.
        if placed == 0 {
            self.last_instances = 0;
            self.last_build_us = started.elapsed().as_secs_f32() * 1e6;
            return;
        }
        let wanted = placed.max(64).next_power_of_two();
        if s.capacity < wanted {
            if let Some(handle) = s.handle.take() {
                unsafe { rt.accel.destroy_acceleration_structure(handle, None) };
            }
            s.tlas_buffer = None;
            s.scratch = None;
            s.instances = None;
            let sizes = tlas_sizes(rt, instance_geometry(0), wanted as u32);
            let tlas_buffer = self.ctx.create_rt_buffer(
                "ray tracing TLAS",
                sizes.acceleration_structure_size,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                false,
            );
            let info = vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(tlas_buffer.buffer)
                .offset(0)
                .size(sizes.acceleration_structure_size)
                .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
            let handle = unsafe { rt.accel.create_acceleration_structure(&info, None) }
                .expect("create TLAS");
            s.handle = Some(handle);
            s.tlas_buffer = Some(tlas_buffer);
            s.scratch = Some(self.ctx.create_rt_buffer(
                "ray tracing TLAS scratch",
                sizes.build_scratch_size + rt.scratch_alignment,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                false,
            ));
            s.instances = Some(self.ctx.create_rt_buffer(
                "ray tracing instances",
                (wanted * INSTANCE_BYTES) as u64,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                true,
            ));
            s.capacity = wanted;
        }
        if s.material_capacity < mesh_count.max(1) {
            let cap = mesh_count.max(16).next_power_of_two();
            s.materials = Some(self.ctx.create_host_storage_buffer(
                "ray tracing materials",
                (cap * MATERIAL_BYTES) as u64,
            ));
            s.material_capacity = cap;
        }
        if placed > 0 {
            s.instances
                .as_mut()
                .expect("instance buffer")
                .write(0, &self.instance_bytes);
        }
        if mesh_count > 0 && s.material_count != mesh_count {
            s.materials
                .as_mut()
                .expect("material buffer")
                .write(0, &self.material_bytes);
            s.material_count = mesh_count;
        }
        // Vertex normals, indices and the per-mesh table the ray-query
        // passes read for interpolated secondary normals. Grown like the
        // materials; rewritten when the mesh list changes (registrations
        // only append, so a slot that has written the current mesh count
        // at a fitting capacity already holds the bytes).
        let want_normals = self.normals_cpu.len().max(1).next_power_of_two();
        if s.normals_capacity < want_normals {
            s.normals = Some(self.ctx.create_host_storage_buffer(
                "ray tracing normals",
                (want_normals * NORMAL_BYTES) as u64,
            ));
            s.normals_capacity = want_normals;
            s.normals_written = 0;
        }
        let want_indices = self.indices_cpu.len().max(1).next_power_of_two();
        if s.indices_capacity < want_indices {
            s.prim_indices = Some(self.ctx.create_host_storage_buffer(
                "ray tracing primitive indices",
                (want_indices * 4) as u64,
            ));
            s.indices_capacity = want_indices;
            s.normals_written = 0;
        }
        let want_prims = mesh_count.max(1).next_power_of_two();
        if s.mesh_prims_capacity < want_prims {
            s.mesh_prims = Some(self.ctx.create_host_storage_buffer(
                "ray tracing mesh primitives",
                (want_prims * MESH_PRIM_BYTES) as u64,
            ));
            s.mesh_prims_capacity = want_prims;
            s.normals_written = 0;
        }
        if mesh_count > 0 && s.normals_written != mesh_count {
            let mut normal_bytes = Vec::with_capacity(self.normals_cpu.len() * NORMAL_BYTES);
            for n in &self.normals_cpu {
                for value in n {
                    normal_bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            if !normal_bytes.is_empty() {
                s.normals
                    .as_mut()
                    .expect("normals buffer")
                    .write(0, &normal_bytes);
            }
            if !self.indices_cpu.is_empty() {
                let mut index_bytes = Vec::with_capacity(self.indices_cpu.len() * 4);
                for index in &self.indices_cpu {
                    index_bytes.extend_from_slice(&index.to_le_bytes());
                }
                s.prim_indices
                    .as_mut()
                    .expect("primitive indices buffer")
                    .write(0, &index_bytes);
            }
            let mut prim_bytes = Vec::with_capacity(mesh_count * MESH_PRIM_BYTES);
            for mesh in &self.meshes {
                for value in [mesh.normal_offset, mesh.index_offset, 0, 0] {
                    prim_bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            s.mesh_prims
                .as_mut()
                .expect("mesh primitives buffer")
                .write(0, &prim_bytes);
            s.normals_written = mesh_count;
        }

        let instances_addr = self
            .ctx
            .buffer_address(s.instances.as_ref().expect("instance buffer").buffer);
        let scratch = s.scratch.as_ref().expect("scratch buffer");
        let scratch_addr = align_up(
            self.ctx.buffer_address(scratch.buffer),
            rt.scratch_alignment,
        );
        let geometries = [instance_geometry(instances_addr)];
        let handle = s.handle.expect("TLAS handle");
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .dst_acceleration_structure(handle)
            .geometries(&geometries)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_addr,
            });
        let range =
            vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(placed as u32);
        let ranges = [range];
        unsafe {
            let device = self.ctx.device();
            // Host writes to the instance and material buffers, then the build
            // and the shader reads of the materials.
            let host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags::SHADER_READ,
                );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[host],
                &[],
                &[],
            );
            rt.accel
                .cmd_build_acceleration_structures(cmd, &[info], &[&ranges]);
            let built = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(
                    vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags::SHADER_READ,
                );
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[built],
                &[],
                &[],
            );
        }
        self.last_instances = placed;
        self.last_build_us = started.elapsed().as_secs_f32() * 1e6;
    }

    /// The TLAS handle of the last recorded build for `slot`, when the scene
    /// placed any instance. Used to bind the structure for ray-traced shadow
    /// rays in the forward scene pass.
    pub(crate) fn tlas_handle(&self, slot: usize) -> Option<vk::AccelerationStructureKHR> {
        if self.last_instances == 0 {
            return None;
        }
        self.slots[slot % self.slots.len()].handle
    }

    /// Descriptor inputs of the ray-traced passes for `slot`. `env` is the sky
    /// environment map of the previous frame, when there is one.
    pub(crate) fn binds(
        &self,
        slot: usize,
        env: Option<(u64, vk::ImageView)>,
    ) -> Option<RtFrameBinds<'_>> {
        if self.last_instances == 0 {
            return None;
        }
        let s = &self.slots[slot % self.slots.len()];
        let handle = s.handle?;
        let materials = s.materials.as_ref()?;
        let normals = s.normals.as_ref()?;
        let prim_indices = s.prim_indices.as_ref()?;
        let mesh_prims = s.mesh_prims.as_ref()?;
        let env_view = env.map_or(self.dummy_env.view, |(_, view)| view);
        Some(RtFrameBinds {
            tlas: handle,
            materials,
            env_view,
            env_sampler: self.env_sampler,
            normals,
            prim_indices,
            mesh_prims,
        })
    }
}

/// A tiny valid TLAS holding one triangle a kilometre below the origin,
/// built so the lighting set's binding 13 is always complete on RT devices
/// even when no scene is registered. Rays against it miss any real scene.
pub(crate) struct DummyTlas {
    ctx: Arc<GpuContext>,
    handle: vk::AccelerationStructureKHR,
    _blas: Blas,
    _buffers: Vec<GpuBuffer>,
}

impl DummyTlas {
    pub(crate) fn handle(&self) -> vk::AccelerationStructureKHR {
        self.handle
    }
}

impl Drop for DummyTlas {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device().device_wait_idle();
            if let Some(rt) = self.ctx.rt_device() {
                rt.accel.destroy_acceleration_structure(self.handle, None);
            }
        }
    }
}

/// Build the [`DummyTlas`] described above on `ctx`, synchronously.
pub(crate) fn create_dummy_tlas(ctx: &Arc<GpuContext>) -> DummyTlas {
    let rt = ctx.rt_device().expect("ray tracing device");
    let usage = vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    let mut vertices = ctx.create_rt_buffer("rt shadow dummy vertices", 36, usage, true);
    vertices.write(
        0,
        bytemuck::cast_slice(&[0.0f32, -1000.0, 0.0, 1.0, -1000.0, 0.0, 0.0, -999.0, 0.0]),
    );
    let mut indices = ctx.create_rt_buffer("rt shadow dummy indices", 12, usage, true);
    indices.write(0, bytemuck::cast_slice(&[0u32, 1, 2]));
    let blas = build_blas(ctx, &vertices, 12, 3, &indices, 3);

    // One identity instance of the dummy BLAS.
    let mut record = [0u8; INSTANCE_BYTES];
    let identity_rows: [[f32; 4]; 3] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    for (row, values) in identity_rows.iter().enumerate() {
        for (col, value) in values.iter().enumerate() {
            let at = (row * 4 + col) * 4;
            record[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    record[48..52].copy_from_slice(&(0xffu32 << 24).to_le_bytes());
    record[52..56].copy_from_slice(&(0x04u32 << 24).to_le_bytes());
    record[56..64].copy_from_slice(&blas.address.to_le_bytes());
    let mut instances = ctx.create_rt_buffer(
        "rt shadow dummy instances",
        INSTANCE_BYTES as u64,
        usage,
        true,
    );
    instances.write(0, &record);

    let sizes = tlas_sizes(rt, instance_geometry(0), 1);
    let tlas_buffer = ctx.create_rt_buffer(
        "rt shadow dummy TLAS",
        sizes.acceleration_structure_size,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        false,
    );
    let info = vk::AccelerationStructureCreateInfoKHR::default()
        .buffer(tlas_buffer.buffer)
        .offset(0)
        .size(sizes.acceleration_structure_size)
        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
    let handle =
        unsafe { rt.accel.create_acceleration_structure(&info, None) }.expect("create dummy TLAS");
    let scratch = ctx.create_rt_buffer(
        "rt shadow dummy scratch",
        sizes.build_scratch_size + rt.scratch_alignment,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        false,
    );
    let instances_addr = ctx.buffer_address(instances.buffer);
    let scratch_addr = align_up(ctx.buffer_address(scratch.buffer), rt.scratch_alignment);
    let geometries = [instance_geometry(instances_addr)];
    let build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .dst_acceleration_structure(handle)
        .geometries(&geometries)
        .scratch_data(vk::DeviceOrHostAddressKHR {
            device_address: scratch_addr,
        });
    let range = vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(1);
    let ranges = [range];
    ctx.one_shot(|cmd| unsafe {
        let device = ctx.device();
        let host = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::DependencyFlags::empty(),
            &[host],
            &[],
            &[],
        );
        rt.accel
            .cmd_build_acceleration_structures(cmd, &[build], &[&ranges]);
        let built = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::DependencyFlags::empty(),
            &[built],
            &[],
            &[],
        );
    });

    DummyTlas {
        ctx: Arc::clone(ctx),
        handle,
        _blas: blas,
        _buffers: vec![vertices, indices, instances, tlas_buffer, scratch],
    }
}

impl Drop for RayTracingScene {
    fn drop(&mut self) {
        // In-flight frames may still trace these structures.
        unsafe {
            let _ = self.ctx.device().device_wait_idle();
            if let Some(rt) = self.ctx.rt_device() {
                for slot in &mut self.slots {
                    if let Some(handle) = slot.handle.take() {
                        rt.accel.destroy_acceleration_structure(handle, None);
                    }
                }
            }
            self.ctx.device().destroy_sampler(self.env_sampler, None);
        }
    }
}

/// Geometry description of a TLAS whose instance records are at `address`.
fn instance_geometry(address: u64) -> vk::AccelerationStructureGeometryKHR<'static> {
    vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .flags(vk::GeometryFlagsKHR::OPAQUE)
        .geometry(vk::AccelerationStructureGeometryDataKHR {
            instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(false)
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: address,
                }),
        })
}

/// Sizes for a TLAS of up to `max_instances` instances described by `geometry`.
fn tlas_sizes(
    rt: &RtDevice,
    geometry: vk::AccelerationStructureGeometryKHR<'_>,
    max_instances: u32,
) -> vk::AccelerationStructureBuildSizesInfoKHR<'static> {
    let geometries = [geometry];
    let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geometries);
    query_sizes(rt, &info, &[max_instances])
}

/// Size query of `info` for the given primitive counts.
fn query_sizes(
    rt: &RtDevice,
    info: &vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    counts: &[u32],
) -> vk::AccelerationStructureBuildSizesInfoKHR<'static> {
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe {
        rt.accel.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            info,
            counts,
            &mut sizes,
        );
    }
    sizes
}

fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment <= 1 {
        value
    } else {
        value.div_ceil(alignment) * alignment
    }
}

/// Whether CPU normal/index data may back a mesh's shader-side records:
/// one finite normal per vertex and one in-range index per index slot.
fn valid_normal_data(
    normals: &[[f32; 3]],
    prim_indices: &[u32],
    vertex_count: u32,
    index_count: u32,
) -> bool {
    normals.len() as u64 == u64::from(vertex_count)
        && prim_indices.len() as u64 == u64::from(index_count)
        && normals
            .iter()
            .all(|n| n.iter().all(|v| v.is_finite()))
        && prim_indices.iter().all(|i| *i < vertex_count)
}

/// FNV-1a hash of the instances a TLAS build would place from `staged`
/// (the same validity filter as [`RayTracingScene::record_build`]), in
/// order: mesh index and every transform matrix element, so moving,
/// swapping or re-meshing an instance changes the hash.
fn hash_rt_instances(staged: &[RtInstance], scene_id: u64, mesh_count: usize) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |value: u64| {
        hash ^= value.wrapping_add(0x9e37_79b9_7f4a_7c15);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    let mut placed: u64 = 0;
    for instance in staged {
        let mesh = instance.mesh.index as usize;
        if instance.mesh.scene != scene_id || mesh >= mesh_count {
            continue;
        }
        if !valid_transform(instance.transform) {
            continue;
        }
        placed += 1;
        mix(mesh as u64);
        for value in instance.transform.to_cols_array() {
            mix(u64::from(value.to_bits()));
        }
    }
    mix(placed);
    hash
}

// A zero scale can hide raster geometry, but Vulkan instances must be invertible.
fn valid_transform(transform: Mat4) -> bool {
    let determinant = transform.determinant();
    transform.is_finite()
        && determinant.is_finite()
        && determinant != 0.0
        && transform.row(3).abs_diff_eq(glam::Vec4::W, 1e-6)
}

/// Build the bottom-level structure of an indexed triangle list, to completion.
fn build_blas(
    ctx: &Arc<GpuContext>,
    vertices: &GpuBuffer,
    vertex_stride: u32,
    vertex_count: u32,
    indices: &GpuBuffer,
    index_count: u32,
) -> Blas {
    let rt = ctx.rt_device().expect("ray tracing device");
    let vertex_addr = ctx.buffer_address(vertices.buffer);
    let index_addr = ctx.buffer_address(indices.buffer);
    let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_data(vk::DeviceOrHostAddressConstKHR {
            device_address: vertex_addr,
        })
        .vertex_stride(vertex_stride as u64)
        .max_vertex(vertex_count - 1)
        .index_type(vk::IndexType::UINT32)
        .index_data(vk::DeviceOrHostAddressConstKHR {
            device_address: index_addr,
        });
    let geometry = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .flags(vk::GeometryFlagsKHR::OPAQUE)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles });
    let geometries = [geometry];
    let primitive_count = index_count / 3;
    let base_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
        // Position-fetch ray queries are used to recover hit normals. Vulkan
        // requires this build flag before the geometry data can be fetched.
        .flags(
            vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                | vk::BuildAccelerationStructureFlagsKHR::ALLOW_DATA_ACCESS,
        )
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geometries);
    let sizes = query_sizes(rt, &base_info, &[primitive_count]);
    let buffer = ctx.create_rt_buffer(
        "ray tracing BLAS",
        sizes.acceleration_structure_size,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        false,
    );
    let create = vk::AccelerationStructureCreateInfoKHR::default()
        .buffer(buffer.buffer)
        .offset(0)
        .size(sizes.acceleration_structure_size)
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
    let handle =
        unsafe { rt.accel.create_acceleration_structure(&create, None) }.expect("create BLAS");
    let scratch = ctx.create_rt_buffer(
        "ray tracing BLAS scratch",
        sizes.build_scratch_size + rt.scratch_alignment,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        false,
    );
    let scratch_addr = align_up(ctx.buffer_address(scratch.buffer), rt.scratch_alignment);
    let info =
        base_info
            .dst_acceleration_structure(handle)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_addr,
            });
    let range =
        vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(primitive_count);
    let ranges = [range];
    ctx.one_shot(|cmd| unsafe {
        rt.accel
            .cmd_build_acceleration_structures(cmd, &[info], &[&ranges]);
        let built = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_access_mask(
                vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR
                    | vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR,
            );
        ctx.device().cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[built],
            &[],
            &[],
        );
    });
    let address = unsafe {
        rt.accel.get_acceleration_structure_device_address(
            &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                .acceleration_structure(handle),
        )
    };
    Blas {
        ctx: Arc::clone(ctx),
        handle,
        address,
        _buffer: buffer,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MATERIAL_BYTES, RtInstance, RtMaterial, RtMeshHandle, hash_rt_instances,
        valid_normal_data, valid_transform,
    };
    use glam::{Mat4, Vec3};

    #[test]
    fn rt_transforms_reject_noninvertible_or_projective_instances() {
        assert!(valid_transform(Mat4::IDENTITY));
        assert!(valid_transform(Mat4::from_scale(Vec3::new(-2.0, 0.5, 3.0))));
        assert!(!valid_transform(Mat4::from_scale(Vec3::new(1.0, 0.0, 1.0))));
        assert!(!valid_transform(Mat4::from_translation(Vec3::splat(
            f32::NAN
        ))));
        assert!(!valid_transform(Mat4::perspective_rh(1.0, 1.0, 0.1, 100.0)));
    }

    #[test]
    fn path_trace_material_record_layout_matches_shaders() {
        // The record the path-tracing shaders read: base rgb at 0, emissive
        // rgb at 16, roughness/metallic in params at 32/36 (three vec4s).
        assert_eq!(MATERIAL_BYTES, 48);
        let mat = RtMaterial {
            base_color: [0.25, 0.5, 0.75],
            roughness: 0.3,
            emissive: [1.0, 2.0, 3.0],
            metallic: 0.9,
        };
        let bytes = mat.bytes();
        let word =
            |offset: usize| f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        assert_eq!([word(0), word(4), word(8)], [0.25, 0.5, 0.75]);
        assert_eq!(word(12), 0.0);
        assert_eq!([word(16), word(20), word(24)], [1.0, 2.0, 3.0]);
        assert_eq!(word(28), 0.0);
        assert_eq!(word(32), 0.3);
        assert_eq!(word(36), 0.9);
        assert_eq!([word(40), word(44)], [0.0, 0.0]);
    }

    #[test]
    fn rt_instances_content_hash_detects_a_moved_instance() {
        // The reference-accumulation signature must restart when an object
        // moves within the same instance count (and mesh list).
        let handle = |index: u32| RtMeshHandle {
            scene: 7,
            index,
        };
        let placed = |mesh: RtMeshHandle, transform: Mat4| RtInstance { mesh, transform };
        let still = [
            placed(handle(0), Mat4::IDENTITY),
            placed(handle(1), Mat4::from_translation(Vec3::X)),
        ];
        let moved = [
            placed(handle(0), Mat4::IDENTITY),
            placed(handle(1), Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0))),
        ];
        let remeshed = [
            placed(handle(0), Mat4::IDENTITY),
            placed(handle(0), Mat4::from_translation(Vec3::X)),
        ];
        let swapped = [still[1], still[0]];
        let base = hash_rt_instances(&still, 7, 2);
        assert_eq!(base, hash_rt_instances(&still, 7, 2));
        assert_ne!(base, hash_rt_instances(&moved, 7, 2));
        assert_ne!(base, hash_rt_instances(&remeshed, 7, 2));
        assert_ne!(base, hash_rt_instances(&swapped, 7, 2));
        assert_ne!(base, hash_rt_instances(&still[..1], 7, 2));
        // Instances the TLAS build would skip do not move the hash.
        let foreign = [
            still[0],
            placed(
                RtMeshHandle {
                    scene: 8,
                    index: 0,
                },
                Mat4::from_translation(Vec3::new(9.0, 9.0, 9.0)),
            ),
            placed(handle(0), Mat4::from_scale(Vec3::ZERO)),
        ];
        assert_eq!(
            hash_rt_instances(&foreign, 7, 2),
            hash_rt_instances(&still[..1], 7, 2)
        );
    }

    #[test]
    fn rt_normal_data_validation_accepts_only_matching_finite_data() {
        let normals = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let indices = [0, 1, 2];
        assert!(valid_normal_data(&normals, &indices, 3, 3));
        // Wrong lengths, out-of-range indices and non-finite normals are
        // rejected so the mesh keeps its flat triangle normal.
        assert!(!valid_normal_data(&normals[..2], &indices, 3, 3));
        assert!(!valid_normal_data(&normals, &indices[..2], 3, 3));
        assert!(!valid_normal_data(&normals, &[0, 1, 3], 3, 3));
        assert!(!valid_normal_data(
            &[[0.0, f32::NAN, 0.0], normals[1], normals[2]],
            &indices,
            3,
            3
        ));
    }
}
