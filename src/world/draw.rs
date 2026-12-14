//! Recording a [`super::World`] frame's draws, one function per pass: the
//! sun shadow cascades, the transparent pass (after the sky and fog) and the
//! main pass (meshes grouped by model and level, then impostors batched
//! once per asset).

use super::visibility;
use super::{Frame, Instance, Slot};
use crate::cull::Frustum;
use crate::gfx::{DrawCtx, ScenePass};
use crate::impostor::{AssetDebug, ImpostorInstance};
use crate::lighting::Lighting;
use crate::model::render::{InstanceTransform, ModelGpu, ModelRenderer};

/// Record one pass of the frame: shadow cascades, then the transparent pass,
/// then the main pass. `extra` runs after the world's own draws in shadow
/// and main passes, never in the transparent pass. Returns the drawn count
/// the scene pass reports (0 for shadow passes).
pub(super) fn record<F>(frame: &mut Frame<'_>, ctx: &mut DrawCtx<'_>, extra: &mut F) -> usize
where
    F: FnMut(&mut DrawCtx<'_>),
{
    if ctx.is_shadow_pass() {
        shadow_pass(frame, ctx, extra);
        0
    } else if ctx.pass() == ScenePass::Transparent {
        transparent_pass(frame, ctx)
    } else {
        main_pass(frame, ctx, extra)
    }
}

/// One shadow cascade: every caster frustum-tested against the cascade, no
/// occlusion, drawing the shadow mesh of every caster.
fn shadow_pass<F>(frame: &mut Frame<'_>, ctx: &mut DrawCtx<'_>, extra: &mut F)
where
    F: FnMut(&mut DrawCtx<'_>),
{
    let models = &mut *frame.models;
    let slots = &mut *frame.slots;
    let active = &mut *frame.active;
    let spheres = &mut *frame.spheres;
    let shadow_visible = &mut *frame.shadow_visible;
    let jobs = &mut *frame.jobs;
    let transforms = &mut *frame.transforms;
    let model_renderer = &mut *frame.model_renderer;
    let lighting = frame.lighting;
    let stats = &mut *frame.stats;
    let settings = frame.settings;
    // --- Shadow cascade: every caster in this cascade, no occlusion ---
    let cascade = Frustum::from_view_projection(ctx.view_projection());
    shadow_visible.clear();
    if settings.frustum_culling {
        cascade.cull_spheres(spheres, shadow_visible);
    } else {
        shadow_visible.extend(0..active.len() as u32);
    }
    jobs.clear();
    for &a in shadow_visible.iter() {
        let s = active[a as usize] as usize;
        let Some(inst) = slots[s].instance.as_ref() else {
            continue;
        };
        if inst.distance_culled || !models[inst.model as usize].cast_shadows {
            continue;
        }
        let level = inst.shadow_level as u64;
        jobs.push(((inst.model as u64) << 40) | (level << 32) | s as u64);
    }
    jobs.sort_unstable();
    let calls_before = model_renderer.draw_calls();
    for_each_group(&jobs[..], |group| {
        let level = group_level(group);
        let model = group_model(group);
        let placed = draw_mesh_group(
            model_renderer,
            ctx,
            &mut models[model].levels[level].gpu,
            lighting,
            group,
            slots,
            transforms,
            settings.instancing,
            true,
        );
        stats.shadow_draws += placed.drawn;
    });
    stats.shadow_draw_calls += (model_renderer.draw_calls() - calls_before) as u32;
    extra(ctx);
}

/// The transparent pass: after the sky and fog, the placements of models
/// whose materials alpha-blend, at full mesh weight. Their per-frame state
/// (LOD, occlusion, instance transforms) was decided by the main pass;
/// nothing here updates it again. Crossfades are opaque and dithered in the
/// main pass instead.
fn transparent_pass(frame: &mut Frame<'_>, ctx: &mut DrawCtx<'_>) -> usize {
    let models = &mut *frame.models;
    let slots = &mut *frame.slots;
    let active = &mut *frame.active;
    let visible = &mut *frame.visible;
    let jobs = &mut *frame.jobs;
    let model_renderer = &mut *frame.model_renderer;
    let lighting = frame.lighting;
    let stats = &mut *frame.stats;
    jobs.clear();
    for &a in visible.iter() {
        let s = active[a as usize] as usize;
        let Some(inst) = slots[s].instance.as_ref() else {
            continue;
        };
        if inst.distance_culled
            || inst.occluded
            || !inst.choice.draws_mesh()
            || inst.choice.mesh_weight() < 1.0
        {
            continue;
        }
        if models[inst.model as usize].has_blend {
            let level = inst.mesh_level as u64;
            jobs.push(((inst.model as u64) << 40) | (level << 32) | s as u64);
        }
    }
    jobs.sort_unstable();
    let mut placed = 0u32;
    for_each_group(&jobs[..], |group| {
        let level = group_level(group);
        let model = group_model(group);
        for &key in group {
            let inst = job_instance(slots, key);
            let mi = inst.levels[level].as_ref().expect("main level created");
            model_renderer.draw_pbr_with_opacity(
                ctx,
                &mut models[model].levels[level].gpu,
                mi,
                lighting,
                1.0,
            );
            placed += 1;
        }
    });
    stats.transparent_draws = placed;
    placed as usize
}

/// The main pass: occlusion-test the frustum survivors against previous
/// frames' depth, then draw meshes grouped by model and level and impostors
/// batched once per asset.
fn main_pass<F>(frame: &mut Frame<'_>, ctx: &mut DrawCtx<'_>, extra: &mut F) -> usize
where
    F: FnMut(&mut DrawCtx<'_>),
{
    let has_grid = visibility::apply_occlusion(frame, ctx);
    let models = &mut *frame.models;
    let slots = &mut *frame.slots;
    let active = &mut *frame.active;
    let visible = &mut *frame.visible;
    let jobs = &mut *frame.jobs;
    let transforms = &mut *frame.transforms;
    let impostor_scratch = &mut *frame.impostor_scratch;
    let model_renderer = &mut *frame.model_renderer;
    let impostor_renderer = &mut *frame.impostor_renderer;
    let lighting = frame.lighting;
    let stats = &mut *frame.stats;
    let settings = frame.settings;
    let screen_px = frame.screen_px;
    let cull = frame.cull;
    let mut drawn = 0u32;
    jobs.clear();
    for &a in visible.iter() {
        let s = active[a as usize] as usize;
        let Some(inst) = slots[s].instance.as_ref() else {
            continue;
        };
        if inst.distance_culled || inst.occluded {
            continue;
        }
        // Blended models at full weight draw in the transparent pass.
        // Crossfades of any model are dithered opaque here.
        let crossfade = inst.choice.mesh_weight() < 1.0;
        let blended = models[inst.model as usize].has_blend;
        if inst.choice.draws_mesh() && (crossfade || !blended) {
            let level = inst.mesh_level as u64;
            jobs.push(((inst.model as u64) << 40) | (level << 32) | s as u64);
        }
    }
    if has_grid {
        stats.occlusion_culled = visible
            .iter()
            .filter(|&&a| {
                slots[active[a as usize] as usize]
                    .instance
                    .as_ref()
                    .is_some_and(|i| i.occluded)
            })
            .count() as u32;
    }
    jobs.sort_unstable();
    let calls_before = model_renderer.draw_calls();
    for_each_group(&jobs[..], |group| {
        let level = group_level(group);
        let model = group_model(group);
        let placed = draw_mesh_group(
            model_renderer,
            ctx,
            &mut models[model].levels[level].gpu,
            lighting,
            group,
            slots,
            transforms,
            settings.instancing,
            false,
        );
        stats.mesh_draws[level.min(3)] += placed.drawn;
        // Mesh and impostor both drawn this frame: a crossfade.
        stats.crossfading += placed.crossfading;
        drawn += placed.drawn;
    });
    stats.draw_calls = (model_renderer.draw_calls() - calls_before) as u32;

    // Impostors: one draw per asset, with every instance using it.
    jobs.clear();
    for &a in visible.iter() {
        let s = active[a as usize] as usize;
        let Some(inst) = slots[s].instance.as_ref() else {
            continue;
        };
        if inst.distance_culled || inst.occluded || !inst.choice.draws_impostor() {
            continue;
        }
        if models[inst.model as usize].impostor.is_some() {
            jobs.push(((inst.model as u64) << 32) | s as u64);
        }
    }
    jobs.sort_unstable();
    let mut i = 0;
    while i < jobs.len() {
        let model = (jobs[i] >> 32) as usize;
        let mut end = i;
        impostor_scratch.clear();
        while end < jobs.len() && (jobs[end] >> 32) as usize == model {
            let slot = (jobs[end] & 0xffff_ffff) as usize;
            let inst = slots[slot].instance.as_ref().expect("job is live");
            let alpha = inst.choice.impostor_weight();
            if let Ok(instance) =
                ImpostorInstance::try_new(inst.last_transform, inst.prev_transform, alpha)
            {
                impostor_scratch.push(instance);
                stats.impostor_draws += 1;
                drawn += 1;
            }
            end += 1;
        }
        if !impostor_scratch.is_empty()
            && let Some(asset) = models[model].impostor.as_mut()
        {
            impostor_renderer.far_px = settings.impostor_far_px;
            impostor_renderer.draw(
                ctx,
                asset,
                impostor_scratch,
                lighting,
                screen_px,
                cull.half_fov_tan,
                AssetDebug::Final,
            );
        }
        i = end;
    }

    extra(ctx);
    drawn as usize
}

/// Result of [`draw_mesh_group`].
#[derive(Clone, Copy, Debug, Default)]
struct GroupDraw {
    /// Placements drawn, instanced or not (zero-opacity ones count too, as the
    /// per-instance statistics always did).
    drawn: u32,
    /// Placements drawn as a mesh and an impostor at once.
    crossfading: u32,
}

/// Job key layout: `model << 40 | level << 32 | slot`. Jobs sorted by key come
/// out grouped by model and level.
fn group_model(group: &[u64]) -> usize {
    (group[0] >> 40) as usize
}

fn group_level(group: &[u64]) -> usize {
    ((group[0] >> 32) & 0xff) as usize
}

/// Calls `f` once per run of keys sharing a model and level.
fn for_each_group(keys: &[u64], mut f: impl FnMut(&[u64])) {
    let mut start = 0;
    while start < keys.len() {
        let group = keys[start] >> 32;
        let len = keys[start..]
            .iter()
            .take_while(|&&key| key >> 32 == group)
            .count();
        f(&keys[start..start + len]);
        start += len;
    }
}

/// The placed level instance of a job key, which must be live.
fn job_instance(slots: &[Slot], key: u64) -> &Instance {
    let slot = (key & 0xffff_ffff) as usize;
    slots[slot].instance.as_ref().expect("job is live")
}

/// Whether a placement's level may join an instanced draw: opaque (the mesh
/// weight is one, always in shadow passes) and not animated.
fn instanceable(inst: &Instance, level: usize, shadow: bool) -> bool {
    let opaque = shadow || inst.choice.mesh_weight() >= 1.0;
    let animated = inst.levels[level]
        .as_ref()
        .is_some_and(|mi| mi.is_animating());
    opaque && !animated
}

/// Draw one (model, level) group of placements. Two or more instanceable
/// placements go out as one instanced draw; everything else is drawn one by
/// one, as before instancing existed.
#[allow(clippy::too_many_arguments)]
fn draw_mesh_group(
    renderer: &mut ModelRenderer,
    ctx: &mut DrawCtx<'_>,
    gpu: &mut ModelGpu,
    lighting: &Lighting,
    group: &[u64],
    slots: &[Slot],
    scratch: &mut Vec<InstanceTransform>,
    instancing: bool,
    shadow: bool,
) -> GroupDraw {
    let level = group_level(group);
    let mut out = GroupDraw::default();
    let instanceable_count = if instancing {
        group
            .iter()
            .filter(|&&key| instanceable(job_instance(slots, key), level, shadow))
            .count()
    } else {
        0
    };
    let use_instanced = instanceable_count >= 2;
    if use_instanced {
        scratch.clear();
        for &key in group {
            let inst = job_instance(slots, key);
            if !instanceable(inst, level, shadow) {
                continue;
            }
            let mi = inst.levels[level].as_ref().expect("level created");
            let (model, prev_model) = mi.motion_matrices();
            scratch.push(InstanceTransform {
                model: model.to_cols_array_2d(),
                prev_model: prev_model.to_cols_array_2d(),
            });
        }
        renderer.draw_pbr_instanced(ctx, gpu, scratch, lighting);
        out.drawn += instanceable_count as u32;
    }
    for &key in group {
        let inst = job_instance(slots, key);
        if use_instanced && instanceable(inst, level, shadow) {
            continue;
        }
        let mi = inst.levels[level].as_ref().expect("level created");
        // Shadow passes always cast the full mesh. A crossfade in the main pass
        // is the mesh's dithered share of the pixels; the impostor takes the rest.
        let weight = inst.choice.mesh_weight();
        if shadow || weight >= 1.0 {
            renderer.draw_pbr_with_opacity(ctx, gpu, mi, lighting, 1.0);
        } else {
            renderer.draw_pbr_dithered(ctx, gpu, mi, lighting, weight);
        }
        out.drawn += 1;
        if !shadow && inst.choice.draws_impostor() {
            out.crossfading += 1;
        }
    }
    out
}
