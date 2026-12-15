//! GPU check for `.d3m` textures and geometry: renders the DamagedHelmet
//! fixture from its GLB and from `.d3m` encodes (BC7 and RGBA8), close up and
//! far away, and compares the frames. PNGs go to `target/d3m-check/`.
//!
//! `cargo run --release --bin d3m_check`

use dream::camera::Camera;
use dream::gfx::{DEPTH_FORMAT, Renderer, SCENE_COLOR_FORMATS};
use dream::lighting::{Lighting, LightingEnv};
use dream::model::d3m::{TextureEncoding, WriteOptions};
use dream::model::render::{ModelGpu, ModelRenderer};
use dream::model::{Model, ModelInstance};
use dream::settings::{AaMode, Settings, UpscalePreset};
use glam::{Mat4, Vec3};
use std::path::PathBuf;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::Window;

const W: u32 = 960;
const H: u32 = 640;
const SCENE: &str = r#"
struct In { @location(0) p: vec3<f32>, @location(1) c: vec4<f32> };
struct V { @builtin(position) p: vec4<f32>, @location(0) c: vec4<f32> };
struct F { @location(0) c: vec4<f32>, @location(1) v: vec2<f32>, @location(2) s: vec4<f32> };
@vertex fn vs_main(i: In) -> V { return V(vec4<f32>(i.p, 1.0), i.c); }
@fragment fn fs_main(i: V) -> F { return F(i.c, vec2<f32>(0.0), vec4<f32>(0.0)); }
"#;

/// Smallest PSNR (dB) a `.d3m` frame may have against the GLB frame.
const BC7_FLOOR: f64 = 32.0;
const RGBA8_FLOOR: f64 = 38.0;

fn run(event_loop: &ActiveEventLoop) -> bool {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/d3m-check");
    std::fs::create_dir_all(&dir).expect("output directory");
    let window = Arc::new(
        event_loop
            .create_window(
                Window::default_attributes()
                    .with_title("Dream d3m check")
                    .with_inner_size(winit::dpi::PhysicalSize::new(W, H)),
            )
            .expect("window"),
    );
    let mut renderer = Renderer::new(
        window,
        SCENE,
        Settings {
            aa: AaMode::None,
            upscale: UpscalePreset::Native,
            sharpness: 0.0,
        },
    );
    renderer.set_frame_capture(true);
    let ctx = renderer.context().clone();
    println!("[d3m] device BC7 sampling: {}", ctx.supports_bc7());
    let lighting = Lighting::new(&ctx);
    let mut models = ModelRenderer::new(&ctx, &SCENE_COLOR_FORMATS, DEPTH_FORMAT);
    let mut camera = Camera::default();
    camera.set_aspect(W as f32 / H as f32);

    let glb = Model::load_gltf_file(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/DamagedHelmet.glb"
    ))
    .expect("helmet fixture");
    let mut variants = vec![("glb", glb.clone(), 0.0)];
    for (name, textures, floor) in [
        ("bc7", TextureEncoding::Bc7, BC7_FLOOR),
        ("rgba8", TextureEncoding::Rgba8, RGBA8_FLOOR),
    ] {
        let options = WriteOptions {
            textures,
            ..WriteOptions::default()
        };
        let bytes = glb.to_d3m(&options).expect("encode");
        variants.push((name, Model::load_d3m(&bytes).expect("load"), floor));
    }

    let (lo, hi) = glb.static_bounds();
    let fit = Mat4::from_scale(Vec3::splat(2.0 / (hi - lo).max_element()))
        * Mat4::from_translation(-(lo + hi) * 0.5);
    let poses = [
        ("near", 0.6f32, 0.2f32, 1.15f32),
        ("mid", 2.2, 0.35, 2.6),
        ("far", 4.0, 0.1, 9.0),
    ];
    let mut ok = true;
    for (pose, az, el, distance) in poses {
        camera.position = Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos()) * distance;
        let f = (-camera.position).normalize();
        camera.set_look(f.z.atan2(f.x), f.y.asin());
        let env = LightingEnv {
            cam_pos: camera.position.extend(0.0).to_array(),
            ..LightingEnv::default()
        };
        let mut reference: Option<Vec<u8>> = None;
        for (name, model, floor) in &variants {
            let mut gpu = ModelGpu::upload(&ctx, model);
            let mut instance = ModelInstance::new(model.clone());
            instance.set_transform(fit);
            instance.update(0.0);
            renderer.reset_history();
            for _ in 0..3 {
                renderer
                    .render(&camera, |draw| {
                        lighting.upload(draw.frame_slot(), &env);
                        models.draw_pbr(draw, &mut gpu, &instance, &lighting);
                        model.meshes.len()
                    })
                    .expect("render");
            }
            let (pixels, _, _) = renderer.capture_rgba8();
            std::fs::write(
                dir.join(format!("{pose}-{name}.png")),
                dream::png::encode(W, H, &pixels),
            )
            .expect("write png");
            match &reference {
                None => reference = Some(pixels),
                Some(reference) => {
                    let psnr = psnr(reference, &pixels);
                    let pass = psnr >= *floor;
                    ok &= pass;
                    println!(
                        "[d3m] {pose:<4} {name:<5} PSNR vs glb {psnr:6.2} dB (floor {floor}) {}",
                        if pass { "ok" } else { "FAIL" }
                    );
                }
            }
        }
    }
    println!("[d3m] images in {}", dir.display());
    println!("[d3m] result={}", if ok { "PASS" } else { "FAIL" });
    ok
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            let d = f64::from(x[c]) - f64::from(y[c]);
            sum += d * d;
        }
        n += 3;
    }
    let mse = sum / n.max(1) as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }
}

#[derive(Default)]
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

    fn window_event(
        &mut self,
        _: &ActiveEventLoop,
        _: winit::window::WindowId,
        _: winit::event::WindowEvent,
    ) {
    }
}

fn main() {
    let mut app = App::default();
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut app)
        .expect("d3m check");
    if !app.passed {
        std::process::exit(1);
    }
}
