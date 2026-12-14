//! Frame-warp checks: a finished frame re-projected to a newer camera by a
//! fixed test latch. The identity latch must reproduce the unwarped frame;
//! a 3-degree yaw and a 0.3 m strafe are compared against the same pose
//! rendered directly. Images go to `target/scene-check/`.

use super::{EYE, H, OUT_DIR, Object, W, build_scene, camera_at, save};
use dream::camera::Camera;
use dream::gfx::{GpuContext, Renderer, SceneFrame};
use dream::latency::ViewLatch;
use dream::lighting::{Lighting, LightingEnv};
use dream::model::render::ModelRenderer;
use dream::render::{FrameWarpSettings, RenderSettings};
use dream::settings::AaMode;
use glam::{Mat4, Vec3};
use std::path::Path;
use std::sync::Arc;

/// Sun of the warp checks: azimuth, elevation (radians) and intensity.
const SUN: (f32, f32, f32) = (2.2, 0.6, 3.0);
/// Frames per render: enough for the warp history to prime.
const FRAMES: usize = 4;
/// Identity warp must stay this close to the unwarped frame (mean abs diff,
/// 8-bit units): the only error allowed is resampling at p ~= q.
const MAX_IDENTITY_MEAN: f64 = 1.5;
/// Warped-vs-direct mean abs diff inside the frame (outside the excluded
/// band): resampling and edge fills make it larger than identity's.
const MAX_WARP_MEAN: f64 = 8.0;
/// Columns excluded at the right edge for yaw/strafe, where the latched
/// camera sees content the rendered frame never had. The 3-degree yaw
/// moves about 27 px at this size; 48 covers it with margin.
const EDGE_EXCLUDE_PX: u32 = 48;

/// A latch that always answers the same view (or None).
struct FixedLatch {
    view: Option<Mat4>,
}

impl ViewLatch for FixedLatch {
    fn latest_view(&mut self) -> Option<Mat4> {
        self.view
    }
}

/// Render `frames` still frames of `objects` under `camera`, read back the
/// last. Settings and AA mode are the caller's; the caller also owns the
/// warp/latch toggles.
fn render_still(
    renderer: &mut Renderer,
    models: &mut ModelRenderer,
    lighting: &Lighting,
    objects: &mut [Object],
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
    for _ in 0..FRAMES {
        for object in objects.iter_mut() {
            object.instance.update(0.0);
        }
        renderer
            .render_scene(&frame, |draw| {
                for object in objects.iter_mut() {
                    if object.probe.is_none() {
                        models.draw_pbr(draw, &mut object.gpu, &object.instance, lighting);
                    }
                }
                objects.len()
            })
            .expect("frame warp check frame");
        last = renderer.capture_rgba8().0;
    }
    last
}

/// Abs diff of two frames, amplified x4 and clamped for visibility.
fn diff_image(a: &[u8], b: &[u8]) -> Vec<u8> {
    let mut out = vec![255u8; a.len()];
    for (o, (x, y)) in out
        .chunks_exact_mut(4)
        .zip(a.chunks_exact(4).zip(b.chunks_exact(4)))
    {
        for c in 0..3 {
            o[c] = (x[c].abs_diff(y[c]) * 4).min(255);
        }
    }
    out
}

/// (max, mean) abs diff over RGB, optionally excluding the rightmost
/// `exclude_right` columns.
fn diff_stats(a: &[u8], b: &[u8], exclude_right: u32) -> (u32, f64) {
    let keep_w = W - exclude_right.min(W);
    let (mut max, mut sum, mut n) = (0u32, 0u64, 0u64);
    for y in 0..H {
        for x in 0..keep_w {
            let i = ((y * W + x) * 4) as usize;
            for c in 0..3 {
                let d = u32::from(a[i + c].abs_diff(b[i + c]));
                max = max.max(d);
                sum += u64::from(d);
                n += 1;
            }
        }
    }
    (max, sum as f64 / n.max(1) as f64)
}

/// Set up the quiet still-camera renderer these checks share.
fn prepare(renderer: &mut Renderer) {
    renderer.set_aa_mode(AaMode::None);
    renderer.set_scene_time_scale(0.0);
    renderer.set_scene_time(0.0);
    renderer.set_render_settings(RenderSettings::default());
    renderer.reset_history();
}

/// Run all frame-warp checks. Returns false when a bound is exceeded.
pub fn run(
    renderer: &mut Renderer,
    models: &mut ModelRenderer,
    lighting: &Lighting,
    ctx: &Arc<GpuContext>,
) -> bool {
    let mut objects = build_scene(ctx);
    let dir = Path::new(OUT_DIR);
    let eye = Vec3::from(EYE);
    let base_camera = camera_at(eye);
    let mut passed = true;

    // Identity: the latch answers the rendered view itself.
    prepare(renderer);
    renderer.set_frame_warp(Some(FrameWarpSettings::default()));
    renderer.set_view_latch(Some(Box::new(FixedLatch {
        view: Some(base_camera.view()),
    })));
    let warped = render_still(renderer, models, lighting, &mut objects, &base_camera);
    renderer.set_frame_warp(None);
    renderer.set_view_latch(None);
    let reference = render_still(renderer, models, lighting, &mut objects, &base_camera);
    save(&dir.join("frame_warp_identity.png"), &warped);
    save(&dir.join("frame_warp_identity_ref.png"), &reference);
    let (max, mean) = diff_stats(&warped, &reference, 0);
    println!("frame_warp_identity: max diff {max}/255, mean diff {mean:.3}/255");
    if mean > MAX_IDENTITY_MEAN {
        eprintln!("frame_warp_identity: mean diff {mean:.3} above {MAX_IDENTITY_MEAN}");
        passed = false;
    }

    // Yaw: rendered at yaw0, latched to yaw0 + 3 degrees, against a direct
    // render at yaw0 + 3 degrees.
    let yaw_deg = 3.0f32.to_radians();
    let mut yaw_camera = camera_at(eye);
    yaw_camera.set_look(base_camera.yaw() + yaw_deg, base_camera.pitch());
    prepare(renderer);
    renderer.set_frame_warp(Some(FrameWarpSettings::default()));
    renderer.set_view_latch(Some(Box::new(FixedLatch {
        view: Some(yaw_camera.view()),
    })));
    let warped = render_still(renderer, models, lighting, &mut objects, &base_camera);
    renderer.set_frame_warp(None);
    renderer.set_view_latch(None);
    let reference = render_still(renderer, models, lighting, &mut objects, &yaw_camera);
    save(&dir.join("frame_warp_yaw.png"), &warped);
    save(&dir.join("frame_warp_yaw_ref.png"), &reference);
    save(
        &dir.join("frame_warp_yaw_diff.png"),
        &diff_image(&warped, &reference),
    );
    let (_, mean) = diff_stats(&warped, &reference, EDGE_EXCLUDE_PX);
    let (_, whole) = diff_stats(&warped, &reference, 0);
    println!(
        "frame_warp_yaw: mean diff {mean:.3}/255 excluding right {EDGE_EXCLUDE_PX}px band \
         (whole frame {whole:.3}/255)"
    );
    if mean > MAX_WARP_MEAN {
        eprintln!("frame_warp_yaw: mean diff {mean:.3} above {MAX_WARP_MEAN}");
        passed = false;
    }

    // Strafe: latched 0.3 m sideways along the camera right vector.
    let forward = (Vec3::from(super::TARGET) - eye).normalize();
    let right = forward.cross(Vec3::Y).normalize();
    let mut strafe_camera = camera_at(eye);
    strafe_camera.position = eye + right * 0.3;
    prepare(renderer);
    renderer.set_frame_warp(Some(FrameWarpSettings::default()));
    renderer.set_view_latch(Some(Box::new(FixedLatch {
        view: Some(strafe_camera.view()),
    })));
    let warped = render_still(renderer, models, lighting, &mut objects, &base_camera);
    // Same warp with hole tinting, for the debug image.
    let mut debug_settings = FrameWarpSettings::default();
    debug_settings.debug_holes = true;
    renderer.set_frame_warp(Some(debug_settings));
    let debug = render_still(renderer, models, lighting, &mut objects, &base_camera);
    renderer.set_frame_warp(None);
    renderer.set_view_latch(None);
    let reference = render_still(renderer, models, lighting, &mut objects, &strafe_camera);
    save(&dir.join("frame_warp_strafe.png"), &warped);
    save(&dir.join("frame_warp_strafe_ref.png"), &reference);
    save(
        &dir.join("frame_warp_strafe_diff.png"),
        &diff_image(&warped, &reference),
    );
    save(&dir.join("frame_warp_strafe_debug_holes.png"), &debug);
    let (_, mean) = diff_stats(&warped, &reference, EDGE_EXCLUDE_PX);
    let (_, whole) = diff_stats(&warped, &reference, 0);
    println!(
        "frame_warp_strafe: mean diff {mean:.3}/255 excluding right {EDGE_EXCLUDE_PX}px band \
         (whole frame {whole:.3}/255)"
    );
    if mean > MAX_WARP_MEAN {
        eprintln!("frame_warp_strafe: mean diff {mean:.3} above {MAX_WARP_MEAN}");
        passed = false;
    }

    passed
}
