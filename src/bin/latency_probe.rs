//! Frame-warp latency probe: a GPU-heavy scene (ultra preset with clouds at
//! 2560x1440) rendered with and without frame warp, under FIFO and
//! IMMEDIATE present modes. Reports mean frame time, mean CPU latch wait,
//! mean latch-to-present CPU time (the warp parameters write and late
//! submit, plus the `queue_present` call) and the warp pass GPU time from
//! the pass timer.
//!
//! Run `cargo run --release --bin latency_probe [-- --frames 300] [--preset
//! low]` (`off`, `low`, `medium`, `high` or `ultra`, the default). Heavy
//! presets need free VRAM: when other processes hold most of it, the driver
//! pages resources mid-frame and every pass timing inflates. The
//! latch is the real [`MouseLookLatch`] over a [`RawMouse`] when raw input
//! starts; the camera holds still, so it latches an identity view and the
//! numbers are the warp's cost, not its visual benefit.

use dream::camera::Camera;
use dream::gfx::{
    DEPTH_FORMAT, GpuContext, PresentMode, Renderer, SCENE_COLOR_FORMATS, SceneFrame,
};
use dream::latency::{MouseLookHandle, MouseLookLatch, RawMouse, ViewLatch};
use dream::lighting::{Lighting, LightingEnv};
use dream::model::render::{ModelGpu, ModelRenderer};
use dream::model::shapes;
use dream::model::{Material, Model, ModelInstance};
use dream::render::{FrameWarpSettings, RenderSettings};
use dream::settings::{AaMode, Settings, UpscalePreset};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

const W: u32 = 2560;
const H: u32 = 1440;
const WARMUP: usize = 20;
const DEFAULT_FRAMES: usize = 300;

/// A latch that always answers the rendered view (identity warp), used when
/// raw input cannot start.
struct IdentityLatch {
    view: Option<Mat4>,
}

impl ViewLatch for IdentityLatch {
    fn latest_view(&mut self) -> Option<Mat4> {
        self.view
    }
}

struct Object {
    gpu: ModelGpu,
    instance: ModelInstance,
}

fn pbr(rgb: [f32; 3], metallic: f32, roughness: f32) -> Material {
    Material {
        base_color: [rgb[0], rgb[1], rgb[2], 1.0],
        metallic_factor: metallic,
        roughness_factor: roughness,
        ..Material::default()
    }
}

fn build_objects(ctx: &Arc<GpuContext>) -> Vec<Object> {
    let mut objects = Vec::new();
    let mut add = |model: Model, at: Vec3| {
        let model = Arc::new(model);
        let gpu = ModelGpu::upload(ctx, &model);
        let mut instance = ModelInstance::new(model);
        instance.set_transform(Mat4::from_translation(at));
        instance.update(0.0);
        objects.push(Object { gpu, instance });
    };
    add(
        shapes::plane_rect(160.0, 160.0, pbr([0.35, 0.36, 0.38], 0.0, 0.9)),
        Vec3::ZERO,
    );
    let sphere = shapes::uv_sphere(1.2, 32, 16, pbr([0.7, 0.4, 0.3], 0.1, 0.5));
    for j in 0..6 {
        for i in 0..8 {
            let model = sphere.clone();
            add(
                model,
                Vec3::new((i as f32 - 3.5) * 4.0, 1.2, -8.0 - j as f32 * 4.0),
            );
        }
    }
    let cube = shapes::cuboid([1.5, 1.5, 1.5], pbr([0.3, 0.5, 0.7], 0.2, 0.4));
    for i in 0..5 {
        add(cube.clone(), Vec3::new((i as f32 - 2.0) * 6.0, 0.75, -4.0));
    }
    objects
}

struct Totals {
    frames: usize,
    frame_us: f64,
    latch_wait_us: f64,
    latch_to_present_us: f64,
    warp_ms: f64,
    warp_samples: usize,
    /// Per-pass GPU time sums over the measured frames: (label, ms, frames).
    passes: Vec<(&'static str, f64, usize)>,
}

fn run(loop_: &ActiveEventLoop) -> bool {
    let window = Arc::new(
        loop_
            .create_window(
                Window::default_attributes()
                    .with_title("Dream Latency Probe")
                    .with_visible(false)
                    .with_inner_size(winit::dpi::PhysicalSize::new(W, H)),
            )
            .expect("create hidden window"),
    );
    let mut renderer = Renderer::new(
        Arc::clone(&window),
        dream::DEFAULT_SCENE_WGSL,
        Settings {
            aa: AaMode::Taa,
            upscale: UpscalePreset::Native,
            sharpness: 0.6,
        },
    );
    let ctx = renderer.context().clone();
    let lighting = Lighting::new(&ctx);
    let mut models = ModelRenderer::new(&ctx, &SCENE_COLOR_FORMATS, DEPTH_FORMAT);
    let mut objects = build_objects(&ctx);

    let mut camera = Camera::default();
    camera.set_aspect(W as f32 / H as f32);
    camera.position = Vec3::new(0.0, 3.0, 14.0);
    camera.set_look(-std::f32::consts::FRAC_PI_2, 0.02);
    let env = LightingEnv {
        cam_pos: camera.position.extend(0.0).to_array(),
        ..LightingEnv::with_sun(2.2, 0.6, 3.0)
    };
    let frame = SceneFrame {
        camera: &camera,
        lighting: &lighting,
        env,
        scene_rect: None,
        ui: None,
    };

    let preset = std::env::args()
        .skip_while(|a| a != "--preset")
        .nth(1)
        .unwrap_or_else(|| "ultra".to_string());
    let settings = match preset.as_str() {
        "off" => RenderSettings::off(),
        "low" => RenderSettings::low(),
        "medium" => RenderSettings::medium(),
        "high" => RenderSettings::high(),
        "ultra" => RenderSettings::ultra(),
        other => {
            eprintln!("unknown preset {other}; use off, low, medium, high or ultra");
            return false;
        }
    };
    renderer.set_render_settings(settings);
    renderer.set_scene_time_scale(0.0);
    renderer.set_scene_time(10.0);

    // The latch: the real mouse latch when raw input starts, else a fixed
    // identity latch. Either way the camera holds still. Installed once;
    // the warp on/off setting alone switches the path between configs.
    let mouse = RawMouse::start().map(Arc::new);
    let look: Option<MouseLookHandle> = match &mouse {
        Some(raw) => {
            let (latch, look) = MouseLookLatch::new(Arc::clone(raw), 0.0025);
            renderer.set_view_latch(Some(Box::new(latch)));
            Some(look)
        }
        None => {
            renderer.set_view_latch(Some(Box::new(IdentityLatch {
                view: Some(camera.view()),
            })));
            None
        }
    };
    println!(
        "latency probe: {W}x{H} {preset}, latch = {}",
        if look.is_some() {
            "MouseLookLatch"
        } else {
            "fixed identity"
        }
    );

    let frames: usize = std::env::args()
        .skip_while(|a| a != "--frames")
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_FRAMES);

    let mut rows: Vec<(String, bool, Totals)> = Vec::new();
    for mode in [PresentMode::Fifo, PresentMode::Immediate] {
        renderer.set_present_mode(mode);
        for warp in [false, true] {
            renderer.set_frame_warp(warp.then_some(FrameWarpSettings::default()));
            let mut totals = Totals {
                frames: 0,
                frame_us: 0.0,
                latch_wait_us: 0.0,
                latch_to_present_us: 0.0,
                warp_ms: 0.0,
                warp_samples: 0,
                passes: Vec::new(),
            };
            // Loop until the warmup and measured counts fill: skipped
            // frames (acquire timeouts at this scene's frame time) and
            // suboptimal acquires retry like a game loop would.
            let (mut warm, mut measured) = (0usize, 0usize);
            while warm < WARMUP || measured < frames {
                if warp && let (Some(handle), Some(raw)) = (&look, &mouse) {
                    handle.rendered(camera.position, camera.yaw(), camera.pitch(), raw.totals());
                }
                let start = Instant::now();
                match renderer.render_scene(&frame, |draw| {
                    for object in objects.iter_mut() {
                        models.draw_pbr(draw, &mut object.gpu, &object.instance, &lighting);
                    }
                    objects.len()
                }) {
                    Ok(_) => {}
                    Err(dream::gfx::SurfaceError::Timeout) => continue,
                    Err(dream::gfx::SurfaceError::Outdated) => {
                        renderer.recreate_swapchain();
                        continue;
                    }
                    Err(err) => panic!("latency probe frame: {err:?}"),
                }
                let elapsed = start.elapsed().as_secs_f64() * 1e6;
                if warm < WARMUP {
                    warm += 1;
                } else {
                    measured += 1;
                    let phases = renderer.frame_phases();
                    totals.frames += 1;
                    totals.frame_us += elapsed;
                    totals.latch_wait_us += f64::from(phases.latch_wait_us);
                    totals.latch_to_present_us +=
                        f64::from(phases.latch_to_submit_us + phases.present_us);
                    for (label, ms) in renderer.pass_gpu_ms() {
                        match totals.passes.iter_mut().find(|(l, _, _)| *l == label) {
                            Some(entry) => {
                                entry.1 += f64::from(ms);
                                entry.2 += 1;
                            }
                            None => totals.passes.push((label, f64::from(ms), 1)),
                        }
                    }
                }
                if warp
                    && let Some((_, ms)) = renderer
                        .pass_gpu_ms()
                        .iter()
                        .find(|(label, _)| *label == "frame warp")
                {
                    totals.warp_ms += f64::from(*ms);
                    totals.warp_samples += 1;
                }
            }
            rows.push((format!("{mode:?}"), warp, totals));
        }
    }

    println!("present     warp  frame_ms  latch_wait_us  latch_to_present_us  warp_gpu_ms");
    for (mode, warp, t) in &rows {
        let n = t.frames.max(1) as f64;
        let warp_gpu = if t.warp_samples > 0 {
            format!("{:.3}", t.warp_ms / t.warp_samples as f64)
        } else {
            "-".to_string()
        };
        println!(
            "{mode:<11} {:<5} {:8.3} {:13.1} {:21.1} {warp_gpu}",
            if *warp { "on" } else { "off" },
            t.frame_us / n / 1e3,
            t.latch_wait_us / n,
            t.latch_to_present_us / n,
        );
    }
    for (mode, warp, t) in &rows {
        let mut passes: Vec<(&str, f64)> = t
            .passes
            .iter()
            .map(|(label, ms, n)| (*label, ms / (*n).max(1) as f64))
            .collect();
        passes.sort_by(|a, b| b.1.total_cmp(&a.1));
        let list: Vec<String> = passes
            .iter()
            .take(10)
            .map(|(label, ms)| format!("{label} {ms:.3}"))
            .collect();
        println!(
            "passes {mode} warp {}: {}",
            if *warp { "on" } else { "off" },
            list.join(", ")
        );
    }
    println!("note: IMMEDIATE falls back to FIFO when the surface does not offer it.");
    println!("note: latch_to_present = latch_to_submit + present_us (FramePhases).");
    true
}

struct App {
    finished: bool,
    passed: bool,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.passed = run(event_loop);
        event_loop.exit();
    }

    fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: winit::event::WindowEvent) {}
}

fn main() {
    let mut app = App {
        finished: false,
        passed: false,
    };
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut app)
        .expect("latency probe");
    if !app.passed {
        std::process::exit(1);
    }
}
