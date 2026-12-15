//! A plug-and-play scene: models with levels of detail and impostors,
//! instances, culling and drawing, behind one `render` call.
//!
//! Each frame, [`World::render`]:
//!
//! 1. updates every instance exactly once (animation and motion history);
//! 2. frustum-tests every instance against the camera, and decides each one's
//!    mesh level and impostor state from its screen coverage, once, before any
//!    pass runs (so shadow passes cannot change what the main pass shows);
//! 3. renders the sun shadow passes: frustum-tested against each cascade,
//!    drawing the shadow mesh of every caster;
//! 4. renders the main pass: occlusion-tests the frustum survivors against the
//!    previous frames' depth, then draws meshes grouped by model and level and
//!    impostors batched once per asset.
//!
//! The pieces stay usable on their own: [`crate::cull`] for the tests,
//! [`crate::impostor::LodPolicy`] for the thresholds, and
//! [`crate::model::render::ModelRenderer`] / [`crate::impostor::ImpostorRenderer`]
//! for drawing without a world.
//!
//! Instances of a model whose level is opaque and not animating are drawn
//! together: a level with two or more of them is one instanced draw per mesh
//! (see [`WorldSettings::instancing`]).
//!
//! A LoD switch crossfades for `lod::CROSSFADE_SECONDS` (0.25 s) and then
//! settles: a still camera has no crossfading placements at all. During the
//! transition the mesh and the impostor both draw in the main pass, each
//! keeping the pixels a per-pixel dither threshold assigns to it
//! (`lod_dither` in `lighting.wgsl`), so the two tile the object without
//! blending: depth, velocity and surface are written as for any opaque
//! object, and the fade is a stipple that TAA integrates. Crossfading
//! placements draw one by one. Only models with alpha-blended materials draw
//! in the transparent pass, after the sky and fog; a blended model that is
//! crossfading is dithered in the main pass like any other.
//!
//! # Usage
//!
//! ```no_run
//! use dream::camera::Camera;
//! use dream::gfx::Renderer;
//! use dream::model::shapes;
//! use dream::world::{LodModel, World};
//! use glam::{Mat4, Vec3};
//! use std::sync::Arc;
//!
//! fn setup(renderer: &Renderer) -> World {
//!     let mut world = World::new(renderer);
//!     let rock = Arc::new(shapes::uv_sphere(1.0, 32, 16, Default::default()));
//!     // Add a mesh model with a coarser level and a baked impostor when far away:
//!     // `.lod(..)` and `.impostor(..)` on the builder.
//!     let model = world
//!         .add_model(LodModel::builder(rock).build())
//!         .expect("model");
//!     world.spawn(model, Mat4::from_translation(Vec3::new(0.0, 1.0, -5.0)));
//!     world
//! }
//!
//! // Once per frame: `dt` in seconds, `ui` the UI frame or `None`.
//! fn frame(world: &mut World, renderer: &mut Renderer, camera: &Camera, dt: f32) {
//!     let stats = world
//!         .render(renderer, camera, dt, None, None)
//!         .expect("frame");
//!     assert!(stats.instances >= stats.frustum_culled);
//! }
//! ```

mod cache;
mod draw;
mod lod;
mod rt_instances;
mod visibility;

pub use lod::{ImpostorSource, LodModel, LodModelBuilder};

use crate::camera::Camera;
use crate::cull::Bounds;
use crate::gfx::{
    DEPTH_FORMAT, DrawCtx, Renderer, RtInstance, RtMeshHandle, SCENE_COLOR_FORMATS, SceneFrame,
    SurfaceError,
};
use crate::impostor::{
    BakeSettings, FallbackReason, ImpostorAsset, ImpostorAssetError, ImpostorAssetLimits,
    ImpostorBaker, ImpostorBounds, ImpostorInstance, ImpostorRenderer, LodChoice, LodPolicy,
    static_capture_supported,
};
use crate::lighting::{Lighting, LightingEnv};
use crate::model::render::{InstanceTransform, ModelGpu, ModelRenderer};
use crate::model::{Model, ModelInstance};
use crate::ui::Rect;
use crate::ui::draw::UiFrame;
use glam::{Mat4, Vec3};
use std::path::PathBuf;
use std::sync::Arc;
use visibility::CullView;

/// Handle of a model added with [`World::add_model`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ModelHandle(u32);

/// Handle of a spawned instance. Stale after [`World::despawn`]: every
/// accessor then ignores it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InstanceHandle {
    index: u32,
    generation: u32,
}

/// Switches for the world's culling and LOD.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldSettings {
    /// Skip instances outside the camera frustum (and outside each shadow
    /// cascade). Default `true`.
    pub frustum_culling: bool,
    /// Skip instances hidden behind last frames' depth. Effective only when
    /// [`crate::render::RenderSettings::occlusion`] is set. Default `true`.
    pub occlusion_culling: bool,
    /// Scales screen coverage before the LOD decision: above 1 keeps finer
    /// levels longer. Default `1.0`.
    pub lod_bias: f32,
    /// Debug: keep culling and LOD against the camera from the frame this was
    /// switched on. Default `false`.
    pub freeze_culling: bool,
    /// Draw every model level that has two or more opaque, non-animated
    /// placements with one instanced draw per mesh (main and shadow passes).
    /// Off, every placement is its own draw. Default `true`.
    pub instancing: bool,
    /// Impostors whose projected diameter is below this many pixels take the
    /// far path: one baked view, no ray march. `0.0` disables it. Default
    /// [`crate::impostor::DEFAULT_FAR_PX`].
    pub impostor_far_px: f32,
}

impl Default for WorldSettings {
    fn default() -> Self {
        Self {
            frustum_culling: true,
            occlusion_culling: true,
            lod_bias: 1.0,
            freeze_culling: false,
            instancing: true,
            impostor_far_px: crate::impostor::DEFAULT_FAR_PX,
        }
    }
}

/// What one [`World::render`] call did. Counts are per frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldStats {
    /// Live instances.
    pub instances: u32,
    /// Instances outside the camera frustum.
    pub frustum_culled: u32,
    /// Instances behind the occlusion grid (main pass, two consecutive tests).
    pub occlusion_culled: u32,
    /// Instances beyond their model's `max_distance`.
    pub distance_culled: u32,
    /// Main-pass mesh draws per level (levels 3 and up share the last slot).
    pub mesh_draws: [u32; 4],
    /// Main-pass instances drawn as impostors, including crossfades.
    pub impostor_draws: u32,
    /// Instances drawn as a mesh and an impostor at once.
    pub crossfading: u32,
    /// Shadow-pass mesh draws, all cascades.
    pub shadow_draws: u32,
    /// Mesh draw calls issued in the main pass: an instanced draw counts once
    /// per mesh, a per-instance draw once per mesh. Impostors are not included.
    pub draw_calls: u32,
    /// Mesh draw calls issued in shadow passes, all cascades.
    pub shadow_draw_calls: u32,
    /// Placements drawn in the transparent pass, after the sky and fog: only
    /// models with alpha-blended materials at full mesh weight. Crossfades are
    /// opaque (dithered) and count in [`Self::mesh_draws`] instead.
    pub transparent_draws: u32,
    /// CPU time of the culling work: bounds, frustum, LOD, instance updates
    /// before the passes, plus the occlusion test in the main pass. Microseconds.
    pub cull_us: f32,
}

/// Errors from [`World::add_model`].
#[derive(Debug)]
pub enum WorldError {
    /// The impostor could not be baked (see [`FallbackReason`]) and
    /// [`LodModelBuilder::impostor_optional`] was not set.
    Impostor(FallbackReason),
    /// A baked impostor file could not be read or written.
    Asset(ImpostorAssetError),
    /// Writing the impostor cache failed.
    Io(std::io::Error),
    /// Mesh levels are not in decreasing-detail order, or a threshold is not
    /// a positive finite number. `level` is the offending index.
    InvalidLod { level: usize },
}

impl std::fmt::Display for WorldError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorldError::Impostor(reason) => write!(f, "impostor bake failed: {reason}"),
            WorldError::Asset(e) => write!(f, "impostor asset: {e}"),
            WorldError::Io(e) => write!(f, "impostor cache: {e}"),
            WorldError::InvalidLod { level } => {
                write!(
                    f,
                    "mesh level {level} is out of order or has an invalid threshold"
                )
            }
        }
    }
}

impl std::error::Error for WorldError {}

/// One mesh level of a model on the GPU.
struct LevelGpu {
    model: Arc<Model>,
    gpu: ModelGpu,
    rt_meshes: Option<Vec<Option<RtMeshHandle>>>,
    below: f32,
}

/// A model added to the world.
struct ModelSlot {
    /// Some level has an alpha-blended material: its meshes draw in the
    /// transparent pass.
    has_blend: bool,
    levels: Vec<LevelGpu>,
    /// `levels[k].below`, kept as a flat array for the LOD search.
    belows: Vec<f32>,
    impostor: Option<ImpostorAsset>,
    /// Object-space box enclosing every level and the impostor.
    local: ImpostorBounds,
    policy: LodPolicy,
    cast_shadows: bool,
    shadow_lod: Option<usize>,
    max_distance: Option<f32>,
    fallback: Option<FallbackReason>,
}

/// One placed object.
struct Instance {
    model: u32,
    transform: Mat4,
    /// Transform latched by the last update, and the one before it: the
    /// current and previous impostor matrices.
    last_transform: Mat4,
    prev_transform: Mat4,
    bounds: Bounds,
    bounds_for: Mat4,
    bounds_valid: bool,
    impostor_capable: bool,
    /// Per level: the animated instance drawn at that level, created on first use.
    levels: Vec<Option<ModelInstance>>,
    /// Hysteresis state of the mesh level and of the impostor.
    mesh_level: u8,
    /// The representation the policy settles on (`Mesh` or `Impostor`). The
    /// hand-over thresholds live here; `choice` is what gets drawn.
    settled: LodChoice,
    /// Mesh weight moving toward `settled` over `lod::CROSSFADE_SECONDS`;
    /// `None` before the first frame.
    mesh_weight: Option<f32>,
    choice: LodChoice,
    /// Consecutive main-pass occlusion tests that found the instance hidden.
    occ_streak: u8,
    // Decisions made in this frame's pre-pass and main pass.
    main_visible: bool,
    distance_culled: bool,
    occluded: bool,
    shadow_level: u8,
}

struct Slot {
    generation: u32,
    instance: Option<Instance>,
}

/// Content hash of everything the sun shadow cascades draw: each active
/// instance's model, shadow level, transform and culling state. `None` while
/// any active instance is animating, because its vertices can change without
/// a transform change; the renderer then skips the cascade cache for the frame.
fn shadow_scene_hash(active: &[u32], slots: &[Slot]) -> Option<u64> {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ (active.len() as u64);
    let mut mix = |value: u64| {
        hash ^= value;
        hash = hash.wrapping_mul(0x1000_0000_01b3);
        hash ^= hash >> 29;
    };
    for &s in active {
        let inst = slots[s as usize].instance.as_ref()?;
        if inst.levels.iter().flatten().any(|mi| mi.is_animating()) {
            return None;
        }
        mix(inst.model as u64);
        mix(inst.shadow_level as u64);
        mix(inst.distance_culled as u64);
        for value in inst.last_transform.to_cols_array() {
            mix(value.to_bits() as u64);
        }
    }
    Some(hash)
}

/// The scene container. See the [module documentation](self).
pub struct World {
    ctx: Arc<crate::gfx::GpuContext>,
    settings: WorldSettings,
    env: LightingEnv,
    lighting: Lighting,
    model_renderer: ModelRenderer,
    impostor_renderer: ImpostorRenderer,
    models: Vec<ModelSlot>,
    slots: Vec<Slot>,
    free: Vec<u32>,
    baker: Option<ImpostorBaker>,
    /// Impostor bakes performed, and impostors loaded from the cache.
    bakes: u32,
    cache_loads: u32,
    /// Culling view kept while `freeze_culling` is on.
    frozen: Option<CullView>,
    stats: WorldStats,
    // Per-frame scratch, reused so the frame path does not allocate.
    active: Vec<u32>,
    spheres: Vec<[f32; 4]>,
    visible: Vec<u32>,
    shadow_visible: Vec<u32>,
    jobs: Vec<u64>,
    transforms: Vec<InstanceTransform>,
    impostor_scratch: Vec<ImpostorInstance>,
    rt_scratch: Vec<RtInstance>,
    rt_scene_id: u64,
}

/// Per-frame scratch and state shared by the render stages (`visibility`,
/// `rt_instances`, `draw`): the world's reused scratch buffers, borrowed
/// disjointly so the frame path does not allocate, plus this frame's
/// settings snapshot, culling view and accumulated culling time.
struct Frame<'a> {
    models: &'a mut Vec<ModelSlot>,
    slots: &'a mut Vec<Slot>,
    active: &'a mut Vec<u32>,
    spheres: &'a mut Vec<[f32; 4]>,
    visible: &'a mut Vec<u32>,
    shadow_visible: &'a mut Vec<u32>,
    jobs: &'a mut Vec<u64>,
    transforms: &'a mut Vec<InstanceTransform>,
    impostor_scratch: &'a mut Vec<ImpostorInstance>,
    rt_scratch: &'a mut Vec<RtInstance>,
    rt_scene_id: &'a mut u64,
    model_renderer: &'a mut ModelRenderer,
    impostor_renderer: &'a mut ImpostorRenderer,
    lighting: &'a Lighting,
    stats: &'a mut WorldStats,
    settings: WorldSettings,
    cull: CullView,
    lod_bias: f32,
    screen_px: f32,
    /// CPU time of this frame's culling work (pre-pass plus occlusion test).
    cull_us: f32,
}

impl World {
    /// An empty world for `renderer`'s device.
    pub fn new(renderer: &Renderer) -> Self {
        let ctx = Arc::clone(renderer.context());
        let lighting = Lighting::new(&ctx);
        let model_renderer = ModelRenderer::new(&ctx, &SCENE_COLOR_FORMATS, DEPTH_FORMAT);
        let impostor_renderer =
            ImpostorRenderer::new(&ctx, &SCENE_COLOR_FORMATS, DEPTH_FORMAT, &lighting);
        Self {
            ctx,
            settings: WorldSettings::default(),
            env: LightingEnv::default(),
            lighting,
            model_renderer,
            impostor_renderer,
            models: Vec::new(),
            slots: Vec::new(),
            free: Vec::new(),
            baker: None,
            bakes: 0,
            cache_loads: 0,
            frozen: None,
            stats: WorldStats::default(),
            active: Vec::new(),
            spheres: Vec::new(),
            visible: Vec::new(),
            shadow_visible: Vec::new(),
            jobs: Vec::new(),
            transforms: Vec::new(),
            impostor_scratch: Vec::new(),
            rt_scratch: Vec::new(),
            rt_scene_id: 0,
        }
    }

    /// Upload the model's levels and bake or load its impostor.
    pub fn add_model(&mut self, model: LodModel) -> Result<ModelHandle, WorldError> {
        let ctx = Arc::clone(&self.ctx);
        let mut previous = f32::INFINITY;
        for (level, mesh) in model.levels.iter().enumerate() {
            let ok = if level == 0 {
                mesh.below_coverage == f32::INFINITY
            } else {
                mesh.below_coverage.is_finite()
                    && mesh.below_coverage > 0.0
                    && mesh.below_coverage < previous
            };
            if !ok {
                return Err(WorldError::InvalidLod { level });
            }
            previous = mesh.below_coverage;
        }

        let policy = model.policy.sanitised();
        let base = Arc::clone(&model.levels[0].model);
        let mut fallback = None;
        let mut impostor = None;
        if let Some(source) = model.impostor {
            match self.impostor_from(&ctx, &base, source) {
                Ok(asset) => impostor = Some(asset),
                Err(WorldError::Impostor(reason)) if model.impostor_optional => {
                    fallback = Some(reason);
                }
                Err(e) => return Err(e),
            }
        }

        let mut local_min = Vec3::splat(f32::INFINITY);
        let mut local_max = Vec3::splat(f32::NEG_INFINITY);
        let mut levels = Vec::with_capacity(model.levels.len());
        for mesh in &model.levels {
            let (lo, hi) = mesh.model.static_bounds();
            local_min = local_min.min(lo);
            local_max = local_max.max(hi);
            levels.push(LevelGpu {
                gpu: ModelGpu::upload(&ctx, &mesh.model),
                model: Arc::clone(&mesh.model),
                rt_meshes: None,
                below: mesh.below_coverage,
            });
        }
        if let Some(asset) = &impostor {
            local_min = local_min.min(asset.bounds.min);
            local_max = local_max.max(asset.bounds.max);
        }
        let belows = levels.iter().map(|l| l.below).collect();
        let has_blend = model.levels.iter().any(|level| {
            level
                .model
                .materials
                .iter()
                .any(|m| m.alpha_mode == crate::model::AlphaMode::Blend)
        });
        let handle = ModelHandle(self.models.len() as u32);
        self.models.push(ModelSlot {
            has_blend,
            levels,
            belows,
            impostor,
            local: ImpostorBounds {
                min: local_min,
                max: local_max,
            },
            policy,
            cast_shadows: model.cast_shadows,
            shadow_lod: model.shadow_lod,
            max_distance: model.max_distance,
            fallback,
        });
        Ok(handle)
    }

    fn impostor_from(
        &mut self,
        ctx: &Arc<crate::gfx::GpuContext>,
        model: &Arc<Model>,
        source: ImpostorSource,
    ) -> Result<ImpostorAsset, WorldError> {
        match source {
            ImpostorSource::Asset(asset) => Ok(asset),
            ImpostorSource::Baked(path) => {
                ImpostorAsset::load_baked(ctx, &path, ImpostorAssetLimits::default())
                    .map_err(WorldError::Asset)
            }
            ImpostorSource::Bake(settings) => self.bake(ctx, model, settings),
            ImpostorSource::BakeCached { dir, settings } => {
                let key = cache::bake_key(model, &settings);
                let path: PathBuf = dir.join(cache::file_name(key));
                if path.is_file()
                    && let Ok(asset) =
                        ImpostorAsset::load_baked(ctx, &path, ImpostorAssetLimits::default())
                {
                    self.cache_loads += 1;
                    return Ok(asset);
                }
                let asset = self.bake(ctx, model, settings)?;
                std::fs::create_dir_all(&dir).map_err(WorldError::Io)?;
                asset.write_baked(&path).map_err(WorldError::Asset)?;
                Ok(asset)
            }
        }
    }

    fn bake(
        &mut self,
        ctx: &Arc<crate::gfx::GpuContext>,
        model: &Arc<Model>,
        settings: BakeSettings,
    ) -> Result<ImpostorAsset, WorldError> {
        static_capture_supported(model).map_err(WorldError::Impostor)?;
        if self.baker.is_none() {
            self.baker = Some(ImpostorBaker::new(ctx));
        }
        let baker = self.baker.as_ref().expect("baker was just created");
        self.bakes += 1;
        baker.bake(model, settings).map_err(WorldError::Impostor)
    }

    /// Impostor bakes performed by this world, and impostors loaded from the
    /// cache instead. Lets a caller prove a cache hit.
    pub fn impostor_cache_counts(&self) -> (u32, u32) {
        (self.bakes, self.cache_loads)
    }

    /// Why a model's impostor is missing, when it was optional and could not
    /// be produced.
    pub fn impostor_fallback(&self, model: ModelHandle) -> Option<&FallbackReason> {
        self.models.get(model.0 as usize)?.fallback.as_ref()
    }

    /// Place an instance of `model`.
    ///
    /// # Panics
    /// If `model` did not come from this world's [`Self::add_model`].
    pub fn spawn(&mut self, model: ModelHandle, transform: Mat4) -> InstanceHandle {
        let slot_model = self
            .models
            .get(model.0 as usize)
            .expect("ModelHandle from another world");
        let count = slot_model.levels.len();
        let mut levels: Vec<Option<ModelInstance>> = (0..count).map(|_| None).collect();
        // Level 0 always exists: it is the instance `instance_mut` returns.
        let mut first = ModelInstance::new(Arc::clone(&slot_model.levels[0].model));
        first.set_transform(transform);
        first.update(0.0);
        levels[0] = Some(first);
        let instance = Instance {
            model: model.0,
            transform,
            last_transform: transform,
            prev_transform: transform,
            bounds: Bounds::from_aabb(Vec3::ZERO, Vec3::ZERO),
            bounds_for: transform,
            bounds_valid: false,
            impostor_capable: false,
            levels,
            mesh_level: 0,
            settled: LodChoice::Mesh,
            mesh_weight: None,
            choice: LodChoice::Mesh,
            occ_streak: 0,
            main_visible: false,
            distance_culled: false,
            occluded: false,
            shadow_level: 0,
        };
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.instance = Some(instance);
            InstanceHandle {
                index,
                generation: slot.generation,
            }
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(Slot {
                generation: 0,
                instance: Some(instance),
            });
            InstanceHandle {
                index,
                generation: 0,
            }
        }
    }

    fn live_mut(&mut self, handle: InstanceHandle) -> Option<&mut Instance> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        slot.instance.as_mut()
    }

    /// Move an instance. Ignored for a stale handle.
    pub fn set_transform(&mut self, instance: InstanceHandle, transform: Mat4) {
        if let Some(inst) = self.live_mut(instance) {
            inst.transform = transform;
        }
    }

    /// Remove an instance. Its handle becomes stale.
    pub fn despawn(&mut self, instance: InstanceHandle) {
        let Some(slot) = self.slots.get_mut(instance.index as usize) else {
            return;
        };
        if slot.generation != instance.generation || slot.instance.is_none() {
            return;
        }
        slot.instance = None;
        slot.generation = slot.generation.wrapping_add(1);
        self.free.push(instance.index);
    }

    /// The instance's level-0 animation state, for playing clips or reading
    /// the pose. Other levels do not share it: see [`Self::spawn`].
    pub fn instance_mut(&mut self, instance: InstanceHandle) -> Option<&mut ModelInstance> {
        self.live_mut(instance)?.levels[0].as_mut()
    }

    /// The lighting environment the scene is drawn with.
    pub fn set_environment(&mut self, env: LightingEnv) {
        self.env = env;
    }

    /// The lighting environment the scene is drawn with.
    pub fn environment(&self) -> &LightingEnv {
        &self.env
    }

    pub fn settings_mut(&mut self) -> &mut WorldSettings {
        &mut self.settings
    }

    /// Statistics of the last [`Self::render_with`] call.
    pub fn stats(&self) -> &WorldStats {
        &self.stats
    }

    /// The lighting set the world draws with.
    pub fn lighting(&self) -> &Lighting {
        &self.lighting
    }

    /// The mesh renderer, for drawing extra geometry with the same pipelines.
    pub fn models(&mut self) -> &mut ModelRenderer {
        &mut self.model_renderer
    }

    /// Render one frame. See [`Self::render_with`].
    pub fn render(
        &mut self,
        renderer: &mut Renderer,
        camera: &Camera,
        dt: f32,
        ui: Option<&UiFrame>,
        scene_rect: Option<Rect>,
    ) -> Result<WorldStats, SurfaceError> {
        self.render_with(renderer, camera, dt, ui, scene_rect, |_| {})
    }

    /// [`Self::render`] plus `extra`, called in every pass after the world's
    /// own draws: custom geometry goes there, and it is drawn in shadow passes
    /// too when it casts shadows (check [`DrawCtx::is_shadow_pass`]). The sun
    /// shadow cascade cache hashes only the world's instances, so call
    /// [`crate::gfx::Renderer::invalidate_shadows`] when the extra geometry
    /// moves or changes shape.
    pub fn render_with<F>(
        &mut self,
        renderer: &mut Renderer,
        camera: &Camera,
        dt: f32,
        ui: Option<&UiFrame>,
        scene_rect: Option<Rect>,
        mut extra: F,
    ) -> Result<WorldStats, SurfaceError>
    where
        F: FnMut(&mut DrawCtx<'_>),
    {
        let screen_px = renderer.render_size().1 as f32;
        let live = CullView::of(camera);
        let cull = if self.settings.freeze_culling {
            *self.frozen.get_or_insert(live)
        } else {
            self.frozen = None;
            live
        };
        let settings = self.settings;
        let lod_bias = if settings.lod_bias.is_finite() {
            settings.lod_bias.max(0.0)
        } else {
            1.0
        };
        let env = self.env;

        let World {
            models,
            slots,
            active,
            spheres,
            visible,
            shadow_visible,
            jobs,
            transforms,
            impostor_scratch,
            rt_scratch,
            rt_scene_id,
            model_renderer,
            impostor_renderer,
            lighting,
            stats,
            ..
        } = self;

        let mut frame = Frame {
            models,
            slots,
            active,
            spheres,
            visible,
            shadow_visible,
            jobs,
            transforms,
            impostor_scratch,
            rt_scratch,
            rt_scene_id,
            model_renderer,
            impostor_renderer,
            lighting,
            stats,
            settings,
            cull,
            lod_bias,
            screen_px,
            cull_us: 0.0,
        };

        visibility::prepare(&mut frame, dt);
        // Let the renderer's sun shadow cascade cache skip layers whose fit,
        // sun direction and scene content did not change this frame.
        let shadow_hash = shadow_scene_hash(frame.active, frame.slots);
        renderer.set_shadow_scene_hash(shadow_hash);
        rt_instances::build(&mut frame, renderer);
        let scene = SceneFrame {
            camera,
            lighting: frame.lighting,
            env,
            scene_rect,
            ui,
        };
        let result = renderer.render_scene(&scene, |ctx: &mut DrawCtx<'_>| {
            draw::record(&mut frame, ctx, &mut extra)
        });
        frame.stats.cull_us = frame.cull_us;
        result.map(|_| *frame.stats)
    }
}
