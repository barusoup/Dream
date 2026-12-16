//! Frame-generation extrapolation check: a real frame rendered at t0
//! (object moving, camera yawing) is warped to t0 + dt/2 with and
//! without object extrapolation and compared against a direct render
//! at t0 + dt/2. Extrapolation must be clearly closer on the moving
//! object. Images go to `target/scene-check/`. Runs last, after every
//! other case, so its frame-indexed noise cannot disturb earlier ones.

use super::{EYE, H, OUT_DIR, Object, W, build_scene, camera_at, save};
use dream::camera::Camera;
use dream::gfx::{GpuContext, Renderer, SceneFrame};
use dream::latency::ViewLatch;
use dream::lighting::{Lighting, LightingEnv};
use dream::model::render::{ModelGpu, ModelRenderer};
use dream::model::shapes;
use dream::model::{Material, ModelInstance};
use dream::render::{FrameWarpSettings, RenderSettings};
use dream::settings::AaMode;
use glam::{Mat4, Vec3};
use std::path::Path;
use std::sync::Arc;

/// Sun of the check: azimuth, elevation (radians) and intensity.
const SUN: (f32, f32, f32) = (2.2, 0.6, 3.0);
/// Object motion per real frame interval, world X metres.
const STEP_X: f32 = 0.9;
/// Cube centre at offset 0 (world): clear foreground ground, away from
/// the built scene's cluster at the origin.
const CUBE_BASE: [f32; 3] = [3.2, 0.55, 3.4];
/// Camera yaw rate per interval: generated camera is half a step on.
const YAW_STEP: f32 = 2.0;
/// Columns excluded at the right edge (content the generated camera
/// sees that the rendered frame never had).
const EDGE_EXCLUDE_PX: u32 = 48;

struct FixedLatch {
    view: Option<Mat4>,
}

impl ViewLatch for FixedLatch {
    fn latest_view(&mut self) -> Option<Mat4> {
        self.view
    }
}

fn moving_cube(ctx: &Arc<GpuContext>) -> Object {
    let material = Material {
        base_color: [0.85, 0.25, 0.15, 1.0],
        metallic_factor: 0.0,
        roughness_factor: 0.45,
        emissive_factor: [0.35, 0.05, 0.02],
        emissive_strength: 1.0,
        ..Material::default()
    };
    let model = std::sync::Arc::new(shapes::cuboid([1.1, 1.1, 1.1], material));
    let gpu = ModelGpu::upload(ctx, &model);
    let mut instance = ModelInstance::new(model);
    instance.set_transform(Mat4::from_translation(Vec3::from(CUBE_BASE)));
    instance.update(0.0);
    Object {
        gpu,
        instance,
        base_transform: Mat4::from_translation(Vec3::from(CUBE_BASE)),
        probe: None,
        rt_handles: None,
    }
}

fn set_cube_x(object: &mut Object, x: f32) {
    object
        .instance
        .set_transform(Mat4::from_translation(Vec3::new(
            CUBE_BASE[0] + x,
            CUBE_BASE[1],
            CUBE_BASE[2],
        )));
}

/// Render the cube moving one step per frame under `camera` and capture
/// the last frame, whose velocity buffer therefore holds one step of
/// object motion (the warp history primes over the first frames).
#[allow(clippy::too_many_arguments)]
fn render_motion(
    renderer: &mut Renderer,
    models: &mut ModelRenderer,
    lighting: &Lighting,
    objects: &mut [Object],
    cube: &mut Object,
    camera: &Camera,
) -> Vec<u8> {
    let env = LightingEnv {
        cam_pos: camera.position.extend(0.0).to_array(),
        ..LightingEnv::with_sun(SUN.0, SUN.1, SUN.2)
    };
    let frame = SceneFrame {
        camera,
        lighting,
        env,
        scene_rect: None,
        ui: None,
    };
    let mut last = Vec::new();
    for x in [-2.0 * STEP_X, -STEP_X, 0.0] {
        set_cube_x(cube, x);
        for object in objects.iter_mut() {
            object.instance.update(0.0);
        }
        cube.instance.update(0.0);
        renderer
            .render_scene(&frame, |draw| {
                for object in objects.iter_mut() {
                    if object.probe.is_none() {
                        models.draw_pbr(draw, &mut object.gpu, &object.instance, lighting);
                    }
                }
                models.draw_pbr(draw, &mut cube.gpu, &cube.instance, lighting);
                objects.len() + 1
            })
            .expect("frame gen check frame");
        last = renderer.capture_rgba8().0;
    }
    last
}

/// Render stills of the whole scene at one pose (ground truth).
fn render_still_at(
    renderer: &mut Renderer,
    models: &mut ModelRenderer,
    lighting: &Lighting,
    objects: &mut [Object],
    cube: &mut Object,
    camera: &Camera,
    cube_x: f32,
) -> Vec<u8> {
    let env = LightingEnv {
        cam_pos: camera.position.extend(0.0).to_array(),
        ..LightingEnv::with_sun(SUN.0, SUN.1, SUN.2)
    };
    let frame = SceneFrame {
        camera,
        lighting,
        env,
        scene_rect: None,
        ui: None,
    };
    set_cube_x(cube, cube_x);
    let mut last = Vec::new();
    for _ in 0..4 {
        for object in objects.iter_mut() {
            object.instance.update(0.0);
        }
        cube.instance.update(0.0);
        renderer
            .render_scene(&frame, |draw| {
                for object in objects.iter_mut() {
                    if object.probe.is_none() {
                        models.draw_pbr(draw, &mut object.gpu, &object.instance, lighting);
                    }
                }
                models.draw_pbr(draw, &mut cube.gpu, &cube.instance, lighting);
                objects.len() + 1
            })
            .expect("frame gen reference frame");
        last = renderer.capture_rgba8().0;
    }
    last
}

/// Abs diff of two frames, amplified x4 and clamped for visibility.
fn diff_image(a: &[u8], b: &[u8]) -> Vec<u8> {
    let mut out = vec![255u8; a.len()];
    for i in (0..a.len()).step_by(4) {
        for c in 0..3 {
            let d = u32::from(a[i + c].abs_diff(b[i + c])) * 4;
            out[i + c] = d.min(255) as u8;
        }
    }
    out
}

/// Mean abs diff over RGB in a pixel box (already edge-excluded by the
/// caller choosing the box inside the kept width).
fn mean_diff_box(a: &[u8], b: &[u8], x0: u32, x1: u32, y0: u32, y1: u32) -> f64 {
    let (mut sum, mut n) = (0u64, 0u64);
    for y in y0..y1.min(H) {
        for x in x0..x1.min(W) {
            let i = ((y * W + x) * 4) as usize;
            for c in 0..3 {
                sum += u64::from(a[i + c].abs_diff(b[i + c]));
                n += 1;
            }
        }
    }
    sum as f64 / n.max(1) as f64
}

fn prepare(renderer: &mut Renderer) {
    renderer.set_aa_mode(AaMode::None);
    renderer.set_scene_time_scale(0.0);
    renderer.set_scene_time(0.0);
    let mut settings = RenderSettings::default();
    settings.shadows = None;
    renderer.set_render_settings(settings);
    renderer.reset_history();
}

/// Mean abs diff over RGB on the pixels of `mask` (row-major booleans).
fn mean_diff_masked(a: &[u8], b: &[u8], mask: &[bool]) -> (f64, usize) {
    let (mut sum, mut n) = (0u64, 0u64);
    for (i, &on) in mask.iter().enumerate() {
        if !on {
            continue;
        }
        for c in 0..3 {
            sum += u64::from(a[i * 4 + c].abs_diff(b[i * 4 + c]));
            n += 1;
        }
    }
    (
        sum as f64 / n.max(1) as f64,
        mask.iter().filter(|m| **m).count(),
    )
}

/// Run the extrapolation check. Returns false when extrapolation is not
/// clearly better on the moving object.
pub fn run(
    renderer: &mut Renderer,
    models: &mut ModelRenderer,
    lighting: &Lighting,
    ctx: &Arc<GpuContext>,
) -> bool {
    let mut objects = build_scene(ctx);
    let mut cube = moving_cube(ctx);
    let dir = Path::new(OUT_DIR);
    let eye = Vec3::from(EYE);
    let base_camera = camera_at(eye);
    let mut curr_camera = camera_at(eye);
    curr_camera.set_look(
        base_camera.yaw() + YAW_STEP.to_radians(),
        base_camera.pitch(),
    );
    let mut gen_camera = camera_at(eye);
    gen_camera.set_look(
        curr_camera.yaw() + YAW_STEP.to_radians() * 0.5,
        curr_camera.pitch(),
    );

    // Generated frame with object extrapolation (factor 0.5).
    prepare(renderer);
    let mut on_settings = FrameWarpSettings::default();
    on_settings.object_extrapolation = 0.5;
    renderer.set_frame_warp(Some(on_settings));
    renderer.set_view_latch(Some(Box::new(FixedLatch {
        view: Some(gen_camera.view()),
    })));
    let warped_on = render_motion(
        renderer,
        models,
        lighting,
        &mut objects,
        &mut cube,
        &curr_camera,
    );

    // Same warp without object extrapolation.
    let mut off_settings = FrameWarpSettings::default();
    off_settings.object_extrapolation = 0.0;
    renderer.set_frame_warp(Some(off_settings));
    let warped_off = render_motion(
        renderer,
        models,
        lighting,
        &mut objects,
        &mut cube,
        &curr_camera,
    );
    renderer.set_frame_warp(None);
    renderer.set_view_latch(None);

    // Ground truth at t0 + dt/2: generated camera, object half a step on.
    prepare(renderer);
    let reference = render_still_at(
        renderer,
        models,
        lighting,
        &mut objects,
        &mut cube,
        &gen_camera,
        STEP_X * 0.5,
    );

    // Same pose with the cube far out of view: reference minus this is
    // the cube's silhouette, the moving-object region for the metric.
    let without = render_still_at(
        renderer,
        models,
        lighting,
        &mut objects,
        &mut cube,
        &gen_camera,
        -40.0,
    );

    save(&dir.join("frame_gen_extrapolate.png"), &warped_on);
    save(&dir.join("frame_gen_extrapolate_off.png"), &warped_off);
    save(&dir.join("frame_gen_extrapolate_ref.png"), &reference);
    save(
        &dir.join("frame_gen_extrapolate_diff.png"),
        &diff_image(&warped_on, &reference),
    );
    save(
        &dir.join("frame_gen_extrapolate_diff_off.png"),
        &diff_image(&warped_off, &reference),
    );

    let keep_w = W - EDGE_EXCLUDE_PX;
    let on_all = mean_diff_box(&warped_on, &reference, 0, keep_w, 0, H);
    let off_all = mean_diff_box(&warped_off, &reference, 0, keep_w, 0, H);
    // Moving-object region: the cube silhouette (plus a margin via the
    // diff threshold), outside the excluded edge band.
    let mut mask = vec![false; (W * H) as usize];
    for y in 0..H {
        for x in 0..keep_w {
            let i = ((y * W + x) * 4) as usize;
            let d = (0..3)
                .map(|c| u32::from(reference[i + c].abs_diff(without[i + c])))
                .max()
                .unwrap_or(0);
            if d > 8 {
                mask[(y * W + x) as usize] = true;
            }
        }
    }
    let (on_obj, pixels) = mean_diff_masked(&warped_on, &reference, &mask);
    let (off_obj, _) = mean_diff_masked(&warped_off, &reference, &mask);
    println!(
        "frame_gen_extrapolate: mean diff outside edge band on {on_all:.3}/255 off {off_all:.3}/255; \
         object region ({pixels} px) on {on_obj:.3}/255 off {off_obj:.3}/255"
    );
    // Extrapolation must be clearly better where the object moved.
    pixels > 1000 && on_obj < off_obj * 0.75 && on_obj < off_obj - 0.25
}
