//! Frame-generation probe: a GPU scene at up to 2560x1440 (medium preset
//! by default) rendered with frame generation off, 2x and 3x under FIFO
//! and MAILBOX. Reports real fps, presented fps, present-interval
//! mean/stddev, generated-frame CPU and GPU cost, and latch-to-present
//! time for generated frames (from `Renderer::frame_generation_stats`).
//!
//! Run `cargo run --release --bin framegen_probe [-- --frames 240]
//! [--preset medium] [--width 2560 --height 1440]`. The camera yaws
//! continuously; the latch answers the yaw for the sample instant, so
//! generated frames warp to a genuinely newer camera. Heavy sizes need
//! free VRAM: measure alongside `nvidia-smi` and prefer the minimum or
//! median of several runs over any single inflated number.

use dream::camera::Camera;
use dream::gfx::{
    DEPTH_FORMAT, GpuContext, PresentMode, Renderer, SCENE_COLOR_FORMATS, SceneFrame,
};
use dream::latency::ViewLatch;
use dream::lighting::{Lighting, LightingEnv};
use dream::model::render::{ModelGpu, ModelRenderer};
use dream::model::shapes;
use dream::model::{Material, Model, ModelInstance};
use dream::render::{FrameGenSettings, RenderSettings};
use dream::settings::{AaMode, Settings, UpscalePreset};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

const WARMUP: usize = 20;
const DEFAULT_FRAMES: usize = 240;
const PITCH: f32 = 0.02;
/// Camera yaw rate, radians per second.
const YAW_RATE: f32 = 0.6;

fn arg(name: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != name).nth(1)
}

fn arg_num(name: &str, default: u32) -> u32 {
    arg(name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// A latch answering the analytically advancing camera yaw.
struct AdvancingLatch {
    start: Instant,
    position: Vec3,
}

impl ViewLatch for AdvancingLatch {
    fn latest_view(&mut self) -> Option<Mat4> {
        let yaw = -std::f32::consts::FRAC_PI_2 + YAW_RATE * self.start.elapsed().as_secs_f32();
        Some(look_view(self.position, yaw))
    }
}

fn look_view(position: Vec3, yaw: f32) -> Mat4 {
    let forward = Vec3::new(
        yaw.cos() * PITCH.cos(),
        PITCH.sin(),
        yaw.sin() * PITCH.cos(),
    )
    .normalize();
    Mat4::look_to_rh(position, forward, Vec3::Y)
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
            add(
                sphere.clone(),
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

fn run(loop_: &ActiveEventLoop) -> bool {
    let width = arg_num("--width", 2560);
    let height = arg_num("--height", 1440);
    let window = Arc::new(
        loop_
            .create_window(
                Window::default_attributes()
                    .with_title("Dream FrameGen Probe")
                    .with_visible(false)
                    .with_inner_size(winit::dpi::PhysicalSize::new(width, height)),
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

    let preset = arg("--preset").unwrap_or_else(|| "medium".to_string());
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

    let start = Instant::now();
    let position = Vec3::new(0.0, 3.0, 14.0);
    renderer.set_view_latch(Some(Box::new(AdvancingLatch { start, position })));
    println!(
        "framegen probe: {width}x{height} {preset}, dedicated presenter queue: {}",
        renderer.context().presenter_queue().is_some()
    );

    let frames: usize = arg("--frames")
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_FRAMES);

    let mut rows: Vec<String> = Vec::new();
    for mode in [PresentMode::Fifo, PresentMode::Mailbox] {
        renderer.set_present_mode(mode);
        for multiplier in [0u32, 2, 3] {
            let fg = (multiplier > 0).then(|| {
                let mut s = FrameGenSettings::default();
                s.multiplier = multiplier;
                s
            });
            renderer.set_frame_generation(fg);
            if multiplier == 0 {
                // A fresh presenter per config keeps counters attributable.
                renderer.frame_generation_stats();
            }
            let before = renderer.frame_generation_stats();
            let (mut warm, mut measured) = (0usize, 0usize);
            let loop_start = Instant::now();
            let mut first_measured_at: Option<Instant> = None;
            while warm < WARMUP || measured < frames {
                let yaw = -std::f32::consts::FRAC_PI_2 + YAW_RATE * start.elapsed().as_secs_f32();
                let mut camera = Camera::default();
                camera.set_aspect(width as f32 / height as f32);
                camera.position = position;
                camera.set_look(yaw, PITCH);
                let env = LightingEnv {
                    cam_pos: position.extend(0.0).to_array(),
                    ..LightingEnv::with_sun(2.2, 0.6, 3.0)
                };
                let frame = SceneFrame {
                    camera: &camera,
                    lighting: &lighting,
                    env,
                    scene_rect: None,
                    ui: None,
                };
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
                    Err(err) => panic!("framegen probe frame: {err:?}"),
                }
                if warm < WARMUP {
                    warm += 1;
                } else {
                    if first_measured_at.is_none() {
                        first_measured_at = Some(Instant::now());
                    }
                    measured += 1;
                }
            }
            let measured_span = first_measured_at
                .map(|at| at.elapsed())
                .unwrap_or_else(|| loop_start.elapsed());
            // Let the presenter drain its last snapshot briefly.
            std::thread::sleep(Duration::from_millis(50));
            let after = renderer.frame_generation_stats();
            let secs = measured_span.as_secs_f64().max(1e-9);
            let real = after.real_presented.saturating_sub(before.real_presented);
            let generated = after
                .generated_presented
                .saturating_sub(before.generated_presented);
            let skipped = after
                .generated_skipped
                .saturating_sub(before.generated_skipped);
            let label = if multiplier == 0 {
                "off".to_string()
            } else {
                format!("{multiplier}x")
            };
            rows.push(format!(
                "{mode:?} fg={label} real_fps={:.1} presented_fps={:.1} gen_fps={:.1} \
                 interval_mean_ms={:.3} interval_std_ms={:.3} gen_cpu_ms={:.3} \
                 gen_latch_present_ms={:.3} gen_gpu_ms={:.3} skipped={skipped} (real delta {real})",
                measured as f64 / secs,
                (measured as u64 + generated) as f64 / secs,
                generated as f64 / secs,
                after.present_interval_mean_ms,
                after.present_interval_stddev_ms,
                after.generated_cpu_mean_ms,
                after.generated_latch_to_present_mean_ms,
                after.generated_gpu_mean_ms,
            ));
        }
    }
    for row in &rows {
        println!("{row}");
    }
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
        .expect("framegen probe");
    if !app.passed {
        std::process::exit(1);
    }
}
