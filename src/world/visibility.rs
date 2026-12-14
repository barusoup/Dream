//! Culling and LOD selection for a [`super::World`]: the per-frame pre-pass
//! (bounds, frustum tests, mesh level and impostor state, one animation
//! update per instance) and the main-pass occlusion test against previous
//! frames' depth. The pre-pass runs once, before any pass, so shadow passes
//! cannot change what the main pass shows.

use super::lod;
use super::{Frame, WorldStats};
use crate::camera::Camera;
use crate::cull::{Bounds, Frustum};
use crate::gfx::DrawCtx;
use crate::impostor::{ImpostorBounds, ImpostorInstance, LodChoice, LodPolicy};
use crate::model::ModelInstance;
use glam::{Mat4, Vec3};
use std::sync::Arc;
use std::time::Instant;

/// Camera data culling and LOD use: the unjittered matrix, position and the
/// vertical half field-of-view tangent of the camera.
#[derive(Clone, Copy, Debug)]
pub(super) struct CullView {
    pub(super) vp: Mat4,
    pub(super) position: Vec3,
    pub(super) half_fov_tan: f32,
}

impl CullView {
    pub(super) fn of(camera: &Camera) -> Self {
        Self {
            vp: camera.view_projection(),
            position: camera.position,
            half_fov_tan: (camera.fov_y() * 0.5).tan(),
        }
    }
}

/// The pre-pass: bounds, frustum, LOD, then one update per instance. Fills
/// `frame.active` (live slot indices), `frame.spheres` (their bounds) and
/// `frame.visible` (frustum survivors, indices into `active`), and sets each
/// instance's per-frame decisions.
pub(super) fn prepare(frame: &mut Frame<'_>, dt: f32) {
    let cull_us = &mut frame.cull_us;
    let models = &mut *frame.models;
    let slots = &mut *frame.slots;
    let active = &mut *frame.active;
    let spheres = &mut *frame.spheres;
    let visible = &mut *frame.visible;
    let stats = &mut *frame.stats;
    let settings = frame.settings;
    let cull = frame.cull;
    let lod_bias = frame.lod_bias;
    let cull_start = Instant::now();
    *stats = WorldStats::default();
    active.clear();
    spheres.clear();
    for (index, slot) in slots.iter_mut().enumerate() {
        let Some(inst) = slot.instance.as_mut() else {
            continue;
        };
        let model = &models[inst.model as usize];
        if !inst.bounds_valid || inst.bounds_for != inst.transform {
            inst.bounds = Bounds::from_local(model.local.min, model.local.max, inst.transform);
            inst.bounds_for = inst.transform;
            inst.bounds_valid = true;
            inst.impostor_capable = model.impostor.is_some()
                && ImpostorInstance::try_new(inst.transform, inst.transform, 1.0).is_ok();
        }
        let c = inst.bounds.centre;
        spheres.push([c.x, c.y, c.z, inst.bounds.radius]);
        active.push(index as u32);
        inst.main_visible = false;
        inst.occluded = false;
        inst.distance_culled = false;
    }
    stats.instances = active.len() as u32;

    let frustum = Frustum::from_view_projection(cull.vp);
    visible.clear();
    if settings.frustum_culling {
        frustum.cull_spheres(spheres, visible);
    } else {
        visible.extend(0..active.len() as u32);
    }
    stats.frustum_culled = active.len() as u32 - visible.len() as u32;
    for &a in visible.iter() {
        let slot = active[a as usize] as usize;
        if let Some(inst) = slots[slot].instance.as_mut() {
            inst.main_visible = true;
        }
    }

    for &s in active.iter() {
        let Some(inst) = slots[s as usize].instance.as_mut() else {
            continue;
        };
        let model = &models[inst.model as usize];
        let bounds = inst.bounds;
        let distance = (bounds.centre - cull.position).length();
        if !inst.main_visible {
            inst.occ_streak = 0;
        }
        if model
            .max_distance
            .is_some_and(|limit| distance - bounds.radius > limit)
        {
            inst.distance_culled = true;
            inst.occ_streak = 0;
            stats.distance_culled += 1;
            inst.choice = LodChoice::Mesh;
            inst.settled = LodChoice::Mesh;
            inst.mesh_weight = None;
            continue;
        }
        let coverage =
            LodPolicy::screen_coverage_fov(bounds.radius, distance, cull.half_fov_tan) * lod_bias;
        let inside = ImpostorBounds {
            min: bounds.aabb_min,
            max: bounds.aabb_max,
        }
        .contains(cull.position);

        // Impostor state. The hand-over is the policy's hysteresis, with
        // its max-distance rule applied as `LodPolicy::select` applies it.
        // That decides the settled representation; the mesh weight then
        // moves to it over `CROSSFADE_SECONDS`, so a crossfade is a timed
        // transition and a still camera draws one representation.
        let capable = inst.impostor_capable;
        if capable && !inside {
            let policy = model.policy;
            let synthetic = (policy.impostor_below as f64 * policy.max_distance as f64
                / distance.max(1e-3) as f64) as f32;
            // `fade: 0` makes the coverage decision a pure hand-over.
            inst.settled = LodPolicy {
                fade: 0.0,
                ..policy
            }
            .select_coverage(coverage.min(synthetic.max(0.0)), inst.settled);
            inst.choice = lod::timed_choice(&mut inst.mesh_weight, inst.settled, dt);
        } else {
            inst.settled = LodChoice::Mesh;
            inst.mesh_weight = Some(1.0);
            inst.choice = LodChoice::Mesh;
        }

        let level = lod::pick_level(&model.belows, inst.mesh_level as usize, coverage);
        inst.mesh_level = level as u8;
        let last = model.levels.len() - 1;
        let shadow_level =
            model
                .shadow_lod
                .map(|l| l.min(last))
                .unwrap_or(if inst.choice.draws_mesh() {
                    level
                } else {
                    last
                });
        inst.shadow_level = shadow_level as u8;
    }

    // Create the animated instances this frame needs, then update each
    // exactly once (new ones were initialised at level zero time).
    for &s in active.iter() {
        let Some(inst) = slots[s as usize].instance.as_mut() else {
            continue;
        };
        if inst.distance_culled {
            continue;
        }
        let model = &models[inst.model as usize];
        let mut wanted = [usize::MAX; 2];
        if inst.choice.draws_mesh() {
            wanted[0] = inst.mesh_level as usize;
        }
        if model.cast_shadows {
            wanted[1] = inst.shadow_level as usize;
        }
        for level in wanted.into_iter().filter(|&l| l != usize::MAX) {
            if inst.levels[level].is_none() {
                let mut created = ModelInstance::new(Arc::clone(&model.levels[level].model));
                created.set_transform(inst.transform);
                created.update(0.0);
                inst.levels[level] = Some(created);
            }
        }
    }
    for &s in active.iter() {
        let Some(inst) = slots[s as usize].instance.as_mut() else {
            continue;
        };
        inst.prev_transform = inst.last_transform;
        inst.last_transform = inst.transform;
        for level in inst.levels.iter_mut().flatten() {
            level.set_transform(inst.transform);
            level.update(dt);
        }
    }
    *cull_us = cull_start.elapsed().as_secs_f32() * 1e6;
}

/// The main-pass occlusion test: the grid is last frames' depth, tested from
/// where the camera was. Two consecutive hidden results are needed to cull.
/// Returns whether a grid was available. The test time is added to
/// `frame.cull_us`.
pub(super) fn apply_occlusion(frame: &mut Frame<'_>, ctx: &DrawCtx<'_>) -> bool {
    let cull_us = &mut frame.cull_us;
    let slots = &mut *frame.slots;
    let active = &mut *frame.active;
    let visible = &mut *frame.visible;
    let settings = frame.settings;
    let cull = frame.cull;
    // Occlusion: the grid is last frames' depth, tested from where the
    // camera was. Two consecutive hidden results are needed to cull.
    let occlusion_start = Instant::now();
    let grid = if settings.occlusion_culling {
        ctx.occlusion()
    } else {
        None
    };
    if let Some(grid) = grid {
        let motion = grid.camera_motion(cull.position);
        for &a in visible.iter() {
            let s = active[a as usize] as usize;
            let Some(inst) = slots[s].instance.as_mut() else {
                continue;
            };
            if inst.distance_culled {
                continue;
            }
            // Camera motion since the grid, times three, plus a quarter of
            // the radius. Nearer occluders shift more than the tested box
            // does, so motion alone leaves slivers at silhouettes: with 1x
            // the world_check culling diff reached 0.109% strong pixels
            // (limit 0.05%), 2x 0.041%, 3x 0.024%.
            let extra_size = 3.0 * motion + 0.25 * inst.bounds.radius;
            let hidden = grid.is_occluded_inflated(&inst.bounds, extra_size);
            inst.occ_streak = if hidden {
                inst.occ_streak.saturating_add(1)
            } else {
                0
            };
            inst.occluded = hidden && inst.occ_streak >= 2;
        }
    }
    *cull_us += occlusion_start.elapsed().as_secs_f32() * 1e6;
    grid.is_some()
}
