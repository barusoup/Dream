//! Building the ray-tracing instance list for a [`super::World`] frame.

use super::Frame;
use crate::gfx::{Renderer, RtInstance};

/// Refresh the renderer's ray-tracing scene from this frame's world: the
/// mesh LOD chosen by the pre-pass, for every live instance within the
/// configured distance (impostors never enter the TLAS).
pub(super) fn build(frame: &mut Frame<'_>, renderer: &mut Renderer) {
    let models = &mut *frame.models;
    let slots = &mut *frame.slots;
    let active = &mut *frame.active;
    let rt_scratch = &mut *frame.rt_scratch;
    let rt_scene_id = &mut *frame.rt_scene_id;
    let cull = frame.cull;
    // Build a distance-limited RT instance list from all live world
    // objects, including those outside the camera frustum or occluded in
    // screen space. Keep the mesh LOD chosen above; impostors never enter
    // the TLAS. Only static opaque geometry has a supported BLAS.
    let render_settings = renderer.render_settings();
    // Path tracing registers instances too, using the ray-tracing
    // registration radius (or its default when ray tracing is not also on).
    let rt_active = render_settings.ray_tracing.filter(|rt| {
        (rt.reflections && render_settings.reflections.is_some())
            || (rt.ambient && (render_settings.ao.is_some() || render_settings.gi.is_some()))
            || rt.shadows.is_some_and(|shadows| shadows.active())
    });
    let rt_active = match (rt_active, render_settings.path_tracing) {
        (Some(rt), _) => Some(rt),
        (None, Some(_)) => Some(
            render_settings
                .ray_tracing
                .unwrap_or_default(),
        ),
        (None, None) => None,
    };
    if let Some(rt_settings) = rt_active
        && let Some(rt_scene) = renderer.ray_tracing_scene_mut()
    {
        if *rt_scene_id != rt_scene.id() {
            for model in models.iter_mut() {
                for level in &mut model.levels {
                    level.rt_meshes = None;
                }
            }
            *rt_scene_id = rt_scene.id();
        }
        rt_scratch.clear();
        let max_distance = rt_settings.distance.clamp(10.0, 2000.0);
        for &slot_index in active.iter() {
            let Some(inst) = slots[slot_index as usize].instance.as_ref() else {
                continue;
            };
            if inst.distance_culled {
                continue;
            }
            let model = &models[inst.model as usize];
            let distance = (inst.bounds.centre - cull.position).length();
            if !distance.is_finite() || distance - inst.bounds.radius > max_distance {
                continue;
            }
            let level_index = (inst.mesh_level as usize).min(model.levels.len() - 1);
            let level = &mut models[inst.model as usize].levels[level_index];
            if level.rt_meshes.is_none() {
                level.rt_meshes = Some(level.gpu.register_rt_meshes(rt_scene));
            }
            let Some(handles) = level.rt_meshes.as_ref() else {
                continue;
            };
            for (mesh_index, handle) in handles.iter().enumerate() {
                let Some(mesh) = handle else { continue };
                let node = level.model.mesh_node_transform(mesh_index);
                rt_scratch.push(RtInstance {
                    mesh: *mesh,
                    transform: inst.transform * node,
                });
            }
        }
        rt_scene.set_instances(rt_scratch);
    }
}
