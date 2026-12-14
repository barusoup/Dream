//! Cost of presenting a UI frame at a chosen rate.
//!
//! ```text
//! cargo run --release --bin ui_present_probe -- --hz 60 --seconds 10 --content heavy
//! ```
//!
//! Opens a visible window, builds one static [`UiFrame`], then presents it at
//! `--hz` for `--seconds` and reports the CPU cost. Run it while sampling
//! `\GPU Engine(*)\Utilization Percentage` per process to get the GPU figure:
//! this binary deliberately does not read GPU counters (that is Task Manager's
//! attribution, not an engine concern).
//!
//! `--hz 0` presents as fast as the driver allows, which measures throughput
//! rather than the idle-animation cost. `--content light|heavy` changes how
//! much geometry the frame carries, so the marginal cost of UI complexity can
//! be separated from the fixed cost of presenting a full-screen window.

use dream::gfx::Renderer;
use dream::settings::Settings;
use dream::ui::app::{AppContext, AppOptions, RunError, UiApp, run};
use dream::ui::atlas::AtlasConfig;
use dream::ui::draw::UiFrame;
use dream::ui::font::{FontId, Fonts};
use dream::ui::layout::Style;
use dream::ui::widgets::adapters::Text;
use dream::ui::widgets::{ButtonStyle, Ui, UiInput};
use dream::ui::{Color, Rect};
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::Window;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Content {
    Light,
    Heavy,
    /// Almost nothing: one small bar, no full-screen fill. Separates the
    /// cost of drawing the UI from the cost of presenting the window.
    Minimal,
}

struct Options {
    hz: f64,
    seconds: f32,
    width: u32,
    height: u32,
    content: Content,
    /// `--runner`: drive the same app through `dream::ui::app::run` instead of
    /// presenting a prebuilt frame, which exercises the runner's pacing.
    runner: bool,
    /// `--cap <hz|none>`: the runner's animation cap.
    cap: Option<f32>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            hz: 60.0,
            seconds: 8.0,
            width: 2560,
            height: 1440,
            content: Content::Light,
            runner: false,
            cap: Some(120.0),
        }
    }
}

fn parse_args() -> Options {
    let mut options = Options::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--hz" => {
                if let Some(value) = args.next() {
                    options.hz = value.parse().unwrap_or(options.hz);
                }
            }
            "--seconds" => {
                if let Some(value) = args.next() {
                    options.seconds = value.parse().unwrap_or(options.seconds);
                }
            }
            "--size" => {
                if let Some(value) = args.next()
                    && let Some((w, h)) = value.split_once('x')
                {
                    options.width = w.parse().unwrap_or(options.width);
                    options.height = h.parse().unwrap_or(options.height);
                }
            }
            "--content" => {
                options.content = match args.next().as_deref() {
                    Some("heavy") => Content::Heavy,
                    Some("minimal") => Content::Minimal,
                    _ => Content::Light,
                };
            }
            "--runner" => options.runner = true,
            "--cap" => {
                options.cap = match args.next().as_deref() {
                    Some("none") => None,
                    Some(hz) => Some(hz.parse().unwrap_or(120.0)),
                    None => Some(120.0),
                };
            }
            _ => {}
        }
    }
    options
}

fn make_frame(size: (u32, u32), content: Content) -> UiFrame {
    let fonts = Fonts::bundled();
    let mut ui = Ui::new(fonts, AtlasConfig::default());
    let (w, h) = (size.0 as f32, size.1 as f32);
    ui.begin(UiInput::default(), (w, h));
    if content == Content::Minimal {
        ui.rect(Rect::new(24.0, 24.0, 120.0, 6.0), Color::rgb(90, 160, 220));
        return ui.end();
    }
    ui.rect(Rect::new(0.0, 0.0, w, h), Color::rgb(18, 20, 24));
    // A realistic app frame: a sidebar, a header, a body of text rows, and a
    // footer transport bar. `Heavy` multiplies the body rows and adds chrome
    // so the marginal geometry cost shows up against the fixed present cost.
    let rows = if content == Content::Heavy { 240 } else { 24 };
    let sidebar = Rect::new(0.0, 0.0, 240.0, h);
    ui.rect(sidebar, Color::rgb(24, 26, 32));
    for i in 0..12 {
        ui.button(
            &format!("Library {i}"),
            Rect::new(16.0, 60.0 + i as f32 * 36.0, 208.0, 28.0),
            ButtonStyle::new(FontId(0)),
        );
    }
    let content_x = 264.0;
    let width = (w - content_x - 24.0).max(80.0);
    for i in 0..rows {
        let y = 24.0 + (i % 40) as f32 * 30.0;
        let col = i % 3;
        let x = content_x + col as f32 * (width / 3.0);
        if y + 26.0 > h - 80.0 {
            break;
        }
        ui.button(
            &format!("Track {i:03}"),
            Rect::new(x, y, width / 3.0 - 12.0, 26.0),
            ButtonStyle::new(FontId(0)),
        );
    }
    let footer = Rect::new(0.0, h - 72.0, w, 72.0);
    ui.rect(footer, Color::rgb(22, 24, 29));
    ui.draw_list_mut().gradient(
        Rect::new(0.0, h - 72.0, w, 3.0),
        Color::rgb(40, 90, 160),
        Color::rgb(90, 160, 220),
        dream::ui::draw::GradientAxis::LeftToRight,
    );
    for i in 0..8 {
        ui.button(
            &format!("{i}"),
            Rect::new(24.0 + i as f32 * 44.0, h - 56.0, 40.0, 32.0),
            ButtonStyle::new(FontId(0)),
        );
    }
    ui.end()
}

struct Probe {
    options: Options,
}

impl ApplicationHandler for Probe {
    fn window_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _window_id: winit::window::WindowId,
        _event: winit::event::WindowEvent,
    ) {
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Dream UI present probe")
                        .with_inner_size(PhysicalSize::new(self.options.width, self.options.height))
                        .with_visible(true),
                )
                .expect("probe window"),
        );
        let mut renderer = Renderer::new(
            window,
            include_str!("../app/scene.wgsl"),
            Settings::default(),
        );
        let size = renderer.display_size();
        let frame = make_frame(size, self.options.content);
        // Warm up: atlas upload, pipeline compile, first swapchain images.
        for _ in 0..30 {
            renderer.render_ui_only(Some(&frame)).expect("warmup");
        }
        let period = if self.options.hz > 0.0 {
            Some(Duration::from_secs_f64(1.0 / self.options.hz))
        } else {
            None
        };
        let started = Instant::now();
        let mut next = started;
        let mut costs: Vec<Duration> = Vec::new();
        let mut records: Vec<f32> = Vec::new();
        while started.elapsed().as_secs_f32() < self.options.seconds {
            let at = Instant::now();
            match renderer.render_ui_only(Some(&frame)) {
                Ok(()) => {}
                Err(err) => {
                    eprintln!("present failed: {err:?}");
                    break;
                }
            }
            costs.push(at.elapsed());
            records.push(renderer.frame_phases().record_us);
            let Some(period) = period else { continue };
            next += period;
            let now = Instant::now();
            if next > now {
                std::thread::sleep(next - now);
            } else if now.duration_since(next) > period {
                // A long stall (driver hitch, window drag) resets the grid
                // instead of burning through a backlog of missed slots.
                next = now;
            }
        }
        let elapsed = started.elapsed().as_secs_f32();
        costs.sort_unstable();
        records.sort_by(f32::total_cmp);
        let q = |v: &[Duration], f: f32| {
            v.get(((v.len().saturating_sub(1)) as f32 * f) as usize)
                .map_or(0.0, |d| d.as_secs_f64() * 1e3)
        };
        let r = |f: f32| records.get((records.len().saturating_sub(1) as f32 * f) as usize);
        println!(
            "hz={:.0} content={} size={}x{} frames={} elapsed={:.2}s fps={:.1} cpu_p50_ms={:.2} cpu_p95_ms={:.2} cpu_max_ms={:.2} record_p50_us={:.0} record_p95_us={:.0} vertices={} cmds={}",
            self.options.hz,
            match self.options.content {
                Content::Heavy => "heavy",
                Content::Light => "light",
                Content::Minimal => "minimal",
            },
            size.0,
            size.1,
            costs.len(),
            elapsed,
            costs.len() as f32 / elapsed,
            q(&costs, 0.5),
            q(&costs, 0.95),
            q(&costs, 1.0),
            r(0.5).copied().unwrap_or(0.0),
            r(0.95).copied().unwrap_or(0.0),
            frame.vertices.len(),
            frame.cmds.len(),
        );
        event_loop.exit();
    }
}

/// A runner-driven app whose only motion is a looping indicator and a
/// progress bar — the shape of a music player at rest during playback. The
/// loop keeps [`Ui::animating`] true, so the runner presents continuously at
/// whatever rate its pacing (and animation cap) allows. Frames are counted so
/// the achieved rate is reported on exit: the GPU figure alone cannot tell a
/// capped run from an uncapped one that happened to be idle.
struct Animated;

static FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static STARTED: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

impl Drop for Animated {
    fn drop(&mut self) {
        let frames = FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(started) = STARTED.get() {
            let seconds = started.elapsed().as_secs_f32();
            println!(
                "runner frames={frames} elapsed={seconds:.2}s fps={:.1}",
                frames as f32 / seconds
            );
        }
    }
}

impl UiApp for Animated {
    fn view(&mut self, ui: &mut dream::ui::widgets::Ui, cx: &mut AppContext<'_>) {
        FRAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let phase = ui.anim_loop_f32("probe-pulse", 1.0);
        let accent = cx.theme().accent;
        let muted = cx.theme().muted;
        ui.layout_root(cx.screen(), Style::column().pad(24.0).gap(10.0), |ui| {
            ui.add(Text::new("Now playing"));
            ui.add(Text::new("A track title that does not change"));
            for i in 0..6 {
                ui.add(Text::new(&format!("Row {i}")));
            }
        });
        let screen = cx.screen();
        let width = (screen.w - 48.0).max(40.0);
        let y = screen.h - 40.0;
        ui.rect(
            dream::ui::Rect::new(24.0, y, width, 6.0),
            muted.with_alpha(90),
        );
        ui.rect(dream::ui::Rect::new(24.0, y, width * phase, 6.0), accent);
    }
}

fn run_animated(options: &Options) -> Result<(), RunError> {
    let _ = STARTED.set(Instant::now());
    // Self-identify: GPU counters are per PID, and a background shell's PID is
    // not this process's. Sampling reads this file so a measurement can never
    // be attributed to a stale instance of the probe.
    let _ = std::fs::write(
        "target/tmp/ui_present_probe.pid",
        std::process::id().to_string(),
    );
    run(
        AppOptions::new("Dream animation probe")
            .size(options.width as f32, options.height as f32)
            .animation_hz_cap(options.cap),
        Animated,
    )
}

fn main() {
    let options = parse_args();
    if options.runner {
        run_animated(&options).expect("animation probe");
        return;
    }
    let event_loop = EventLoop::new().expect("event loop");
    event_loop
        .run_app(&mut Probe { options })
        .expect("probe event loop");
}
