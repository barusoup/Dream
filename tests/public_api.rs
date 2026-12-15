use std::mem::size_of;
use std::sync::Arc;

use glam::Mat4;

use dream::bedframe::pacing::FramePacing;
use dream::bedframe::widgets::{
    ButtonStyle, Key, KeyFeed, LabelStyle, MenuItem, MenuStyle, NavInput, PanelStyle, ScrollAlign,
    ScrollBehavior, ScrollConfig, ScrollIntoViewOptions, ScrollMetrics, ScrollToOptions,
    SegmentedStyle, SliderStyle, TextFieldStyle, Toast, ToastKind, Toasts, Ui, UiInput,
};
use dream::fsr3::JitterSequence as Fsr3Jitter;
use dream::gfx::ColorVertex;
use dream::gfx::vulkan::{DynamicBuffers, GpuBuffer, GpuContext, GpuImage, PulledMesh, Swapchain};
use dream::model::render::{ModelVertex, PbrVertex, SkinnedVertex};
use dream::model::{AlphaMode, Material, Model, ModelInstance, TexelFilter, UvTransform, Wrap};
use dream::temporal::JitterSequence as TemporalJitter;
use dream::texture::{
    AddressMode, DecodedTexture, Filter, MipFilter, SamplerDesc, TextureFormat, TextureId,
    TextureManager, TextureOptions, TextureStats, decode_rgba8, mip_levels_for,
};

#[test]
fn opaque_gpu_types_referenced() {
    let _ = size_of::<GpuContext>();
    let _ = size_of::<GpuBuffer>();
    let _ = size_of::<GpuImage>();
    let _ = size_of::<DynamicBuffers>();
    let _ = size_of::<PulledMesh>();
    let _ = size_of::<Swapchain>();
    let _ = size_of::<Ui>();
    let _ = size_of::<dream::ui::widgets::Ui>();
    let _ = size_of::<dream::bedframe::widgets::Ui>();
    let _ = size_of::<TextureManager>();
    let _ = size_of::<TextureStats>();
    let _ = size_of::<TextureId>();
    let _ = size_of::<DecodedTexture>();
    let _ = size_of::<UiInput>();
    let _ = size_of::<NavInput>();
    let _ = size_of::<LabelStyle>();
    let _ = size_of::<ButtonStyle>();
    let _ = size_of::<TextFieldStyle>();
    let _ = size_of::<PanelStyle>();
    let _ = size_of::<SliderStyle>();
    let _ = size_of::<MenuItem>();
    let _ = size_of::<MenuStyle>();
    let _ = size_of::<dream::bedframe::widgets::ScrollbarStyle>();
    let _ = size_of::<ScrollConfig>();
    let _ = size_of::<ScrollMetrics>();
    let _ = ScrollToOptions::smooth(0.0).behavior;
    let _ = ScrollIntoViewOptions::default().block;
    let _ = ScrollBehavior::Auto;
    let _ = ScrollAlign::Nearest;
    let _ = ScrollConfig::no_momentum();
    // The `ui` alias resolves the same scroll paths.
    let _ = size_of::<dream::ui::widgets::ScrollConfig>();
    let _ = dream::ui::widgets::ScrollBehavior::Smooth;
    let _ = size_of::<dream::bedframe::tokens::Tokens>();
    let _ = size_of::<dream::bedframe::tokens::Space>();
    let _ = size_of::<dream::bedframe::tokens::Radius>();
    let _ = size_of::<dream::bedframe::tokens::ControlSize>();
    let _ = size_of::<dream::bedframe::tokens::Density>();
    let _ = size_of::<dream::bedframe::tokens::TypeRole>();
    let _ = size_of::<dream::bedframe::tokens::Elevation>();
    // The `ui` alias must resolve the same paths.
    let _ = size_of::<dream::ui::tokens::Tokens>();
    let _ = size_of::<dream::ui::theme::Theme>();
    let _ = dream::ui::theme::Theme::default();
    let _ = dream::ui::widgets::ScrollbarStyle::default();
    let _ = size_of::<Toast>();
    let _ = size_of::<ToastKind>();
    let _ = size_of::<Toasts>();
    let _ = TextureFormat::Srgb;
    let _ = TextureOptions::default();
    let _ = SamplerDesc::PIXEL;
    let _ = SamplerDesc::ANISOTROPIC;
    let _ = Filter::Nearest;
    let _ = MipFilter::Nearest;
    let _ = AddressMode::Repeat;
    let _ = AlphaMode::Opaque;
    let _ = Wrap::Repeat;
    let _ = TexelFilter::Nearest;
    let _ = UvTransform::default();
    let _ = Material::default();
}

#[test]
fn jitter_sequence_matches_halton_2_3() {
    let mut seq = TemporalJitter::default();
    let first = seq.next(100, 100);
    assert!((first[0] - 0.0).abs() < 1e-6);
    assert!((first[1] - (-1.0 / 6.0)).abs() < 1e-6);
    let second = seq.next(100, 100);
    assert!((second[0] - (-0.25)).abs() < 1e-6);
    assert!((second[1] - (1.0 / 6.0)).abs() < 1e-6);
}

#[test]
fn jitter_paths_agree_for_40_frames() {
    let mut a = Fsr3Jitter::default();
    let mut b = TemporalJitter::default();
    for _ in 0..40 {
        let ja = a.next(100, 200);
        let jb = b.next(100, 200);
        assert_eq!(ja, jb);
    }
}

#[test]
fn jitter_reset_reproduces_initial_sample() {
    let mut seq = TemporalJitter::default();
    let initial = seq.next(100, 100);
    for _ in 0..5 {
        seq.next(100, 100);
    }
    seq.reset();
    assert_eq!(seq.next(100, 100), initial);
}

#[test]
fn jitter_repeats_after_eight_native_phases() {
    let mut seq = TemporalJitter::default();
    let initial = seq.next(100, 100);
    for _ in 1..8 {
        seq.next(100, 100);
    }
    assert_eq!(seq.next(100, 100), initial);
}

#[test]
fn png_roundtrip_and_mip_counts() {
    let rgba: Vec<u8> = (0..16).map(|i| i as u8 * 16).collect();
    let png = dream::png::encode(2, 2, &rgba);
    let decoded = decode_rgba8(&png).expect("decodes");
    assert_eq!(decoded.width, 2);
    assert_eq!(decoded.height, 2);
    assert_eq!(decoded.pixels, rgba);
    assert_eq!(mip_levels_for(1, 1), 1);
    assert_eq!(mip_levels_for(1, 256), 9);
}

#[test]
fn model_instance_tracks_motion() {
    let model = Arc::new(Model {
        meshes: Vec::new(),
        materials: Vec::new(),
        nodes: Vec::new(),
        skins: Vec::new(),
        clips: Vec::new(),
        roots: Vec::new(),
    });
    let mut instance = ModelInstance::new(model);
    let (current, previous) = instance.motion_matrices();
    assert_eq!(current, Mat4::IDENTITY);
    assert_eq!(previous, Mat4::IDENTITY);
    instance.set_transform(Mat4::from_translation(glam::Vec3::new(5.0, 0.0, 0.0)));
    instance.update(0.0);
    let (current, previous) = instance.motion_matrices();
    assert_eq!(
        current,
        Mat4::from_translation(glam::Vec3::new(5.0, 0.0, 0.0))
    );
    assert_eq!(previous, Mat4::IDENTITY);
}

#[test]
fn renderer_ui_only_signature() {
    use dream::gfx::{Renderer, SurfaceError};
    let _f: fn(&mut Renderer, Option<&dream::ui::draw::UiFrame>) -> Result<(), SurfaceError> =
        Renderer::render_ui_only;
}

#[test]
fn public_vertex_layouts() {
    assert_eq!(size_of::<ColorVertex>(), 16);
    assert_eq!(size_of::<ModelVertex>(), 32);
    assert_eq!(size_of::<SkinnedVertex>(), 56);
    assert_eq!(size_of::<PbrVertex>(), 56);
}

#[test]
fn default_styles_and_pacing() {
    let _ = UiInput::default();
    let _ = NavInput::default();
    let _ = size_of::<Key>();
    let _ = size_of::<KeyFeed>();
    let _ = KeyFeed::default();
    let _ = Key::Tab;
    let _ = Toasts::default();
    let _ = PanelStyle::default();
    let _ = dream::ui::theme::Theme::default().segmented(dream::ui::font::FontId(0));
    let _: SegmentedStyle =
        dream::ui::theme::Theme::default().segmented(dream::ui::font::FontId(0));
    let _ = size_of::<dream::bedframe::widgets::SegmentedStyle>();
    let _ = dream::ui::widgets::headless::State::default();
    let _ = dream::bedframe::widgets::headless::State::default();
    let _ = MenuItem::new("x");
    let mut pacing = FramePacing::default();
    pacing.display_hz = Some(360.0);
    pacing.cap_hz = Some(120.0);
    assert_eq!(pacing.target_hz(), Some(120.0));
    let unknown = FramePacing::default();
    assert_eq!(unknown.target_hz(), None);
}

/// Regression: `SegmentedBehavior::update` keeps its original 7-argument
/// public signature (the pooled view-layer path uses `update_with_cells`).
#[test]
fn segmented_behavior_public_update_signature() {
    use dream::bedframe::Rect;
    use dream::bedframe::widgets::Response;
    use dream::bedframe::widgets::headless::{SegmentedBehavior, State};
    use dream::ui::atlas::AtlasConfig;
    use dream::ui::font::Fonts;

    let mut ui = Ui::new(Fonts::new(), AtlasConfig::default());
    let mut selected = 0usize;
    let mut out: Vec<(Rect, Response, State)> = Vec::new();
    ui.begin(UiInput::default(), (400.0, 300.0));
    let _picked = SegmentedBehavior::new("s", &["a", "b"]).update(
        &mut ui,
        Rect::new(0.0, 0.0, 200.0, 24.0),
        &mut selected,
        1.0,
        2.0,
        &mut out,
    );
    ui.end();
    assert_eq!(out.len(), 2);
}

#[test]
fn hooks_and_presence_public_paths() {
    use dream::bedframe::widgets::{Presence, PresencePhase, State};
    let state: dream::ui::widgets::State<u32> = State::new(3);
    let mut ui = Ui::new(Default::default(), Default::default());
    ui.begin(Default::default(), (200.0, 100.0));
    ui.with_context(&state, |ui| {
        ui.use_context::<u32>().unwrap().set(4);
    });
    assert_eq!(state.get(), 4);
    let hook = ui.use_state("value", || 7u32);
    assert_eq!(hook.get(), 7);
    let presence: Presence = ui.presence("popup", false, 0.2);
    assert_eq!(presence.phase, PresencePhase::Hidden);
    ui.end();
}

#[test]
fn memory_paths_are_public() {
    let _ = dream::memory::trim_working_set;
    let _ = dream::memory::resident_bytes;
    let _ = dream::memory::IdleTrim::new();
}

#[test]
fn font_static_loading_paths_are_public() {
    let _ = dream::ui::font::Fonts::load_static;
    let _: fn(&'static str, &'static [u8]) -> Result<dream::ui::font::Font, String> =
        dream::ui::font::Font::from_static;
}

#[test]
fn presentation_and_capture_paths_are_public() {
    use dream::gfx::{GpuPreference, PresentMode, Renderer};
    let _ = size_of::<PresentMode>();
    let _ = size_of::<GpuPreference>();
    #[cfg(not(target_os = "macos"))]
    {
        let _ = dream::gfx::vulkan::SwapchainOptions::default();
        let _: dream::gfx::vulkan::PresentMode = PresentMode::Mailbox;
    }
    let _: fn(&mut Renderer, PresentMode) = Renderer::set_present_mode;
    let _: fn(&Renderer) -> PresentMode = Renderer::present_mode;
    let _: fn(&mut Renderer, bool) = Renderer::set_frame_capture;
    let _: fn(&Renderer) -> bool = Renderer::frame_capture;
    let _: fn(&mut Renderer) = Renderer::trim_memory;
    #[cfg(not(target_os = "macos"))]
    {
        let _: fn(
            &Arc<GpuContext>,
            u32,
            u32,
            ash::vk::SwapchainKHR,
            dream::gfx::vulkan::SwapchainOptions,
        ) -> Swapchain = Swapchain::new_with;
    }
}

#[test]
fn shape_and_radius_full_paths_are_public() {
    use dream::bedframe::view::Paint;
    use dream::bedframe::widgets::adapters::Shape;
    let _ = Shape::circle(24.0)
        .fill(dream::ui::Color::WHITE)
        .stroke(2.0, dream::ui::Color::BLACK);
    let _ = Shape::rect(8.0, 8.0);
    let _ = Shape::rounded(8.0, 8.0, 2.0);
    let _ = Shape::pill(64.0, 20.0).radius(4.0);
    let _ = Shape::ring(32.0, 3.0);
    let _ = Shape::arc(32.0, 3.0, 0.0, 1.0);
    let _: Paint = Paint::new().radius_full();
}

#[test]
fn app_runner_paths_are_public() {
    use dream::ui::app::{AppContext, AppOptions, RunError, ThemeMode, UiApp, run};
    use dream::ui::widgets::Ui;

    struct Noop;
    impl UiApp for Noop {
        fn view(&mut self, _ui: &mut Ui, _cx: &mut AppContext<'_>) {}
    }
    let _: fn(AppOptions, Noop) -> Result<(), RunError> = run::<Noop>;
    let _ = |cx: &AppContext<'_>| -> dream::ui::app::AppWaker { cx.waker() };
    let _: fn(&dream::ui::app::AppWaker) = dream::ui::app::AppWaker::wake;
    fn assert_handle<T: Send + Sync + Clone>() {}
    assert_handle::<dream::ui::app::AppWaker>();
    let options = AppOptions::new("paths").size(320.0, 200.0);
    assert_eq!(options.size, (320.0, 200.0));
    assert!(matches!(options.theme, ThemeMode::System));
    let theme = dream::ui::theme::Theme::light();
    assert!(matches!(ThemeMode::Custom(theme), ThemeMode::Custom(_)));
    assert_eq!(
        RunError::EventLoop(String::from("boom")).to_string(),
        "event loop error: boom"
    );
}

#[test]
fn local_light_paths_are_public() {
    use dream::gfx::Renderer;
    use dream::lighting::{LightShape, LocalLight, MAX_LOCAL_LIGHTS};
    assert_eq!(MAX_LOCAL_LIGHTS, 4096);
    let point = LocalLight::point(glam::Vec3::ONE, [1.0, 0.5, 0.25], 10.0, 8.0);
    assert_eq!(point.shape, LightShape::Point);
    assert!(point.shadows);
    assert_eq!(point.volumetric, 1.0);
    let spot = LocalLight::spot(
        glam::Vec3::ZERO,
        glam::Vec3::NEG_Y,
        [1.0; 3],
        20.0,
        12.0,
        0.2,
        0.5,
    );
    assert_eq!(
        spot.shape,
        LightShape::Spot {
            inner: 0.2,
            outer: 0.5
        }
    );
    let _: fn(&mut Renderer, &[LocalLight]) = Renderer::set_local_lights;
    let _: fn(&Renderer) -> &[LocalLight] = Renderer::local_lights;
}

#[test]
fn rt_shadow_paths_are_public() {
    use dream::render::{RayTracingSettings, RtShadowSettings};
    let defaults = RtShadowSettings::default();
    assert!(defaults.sun && defaults.local_lights);
    assert_eq!(defaults.sun_angular_radius_deg, 0.27);
    let _ = RtShadowSettings::low();
    let _ = RtShadowSettings::medium();
    let _ = RtShadowSettings::high();
    let mut rt = RayTracingSettings::default();
    assert!(rt.shadows.is_none());
    rt.shadows = Some(RtShadowSettings::medium());
    assert!(rt.shadows.is_some_and(|s| s.sun));
}

#[test]
fn fog_volume_paths_are_public() {
    use dream::gfx::Renderer;
    use dream::render::{FogVolume, FogVolumeShape, MAX_FOG_VOLUMES};
    assert_eq!(MAX_FOG_VOLUMES, 256);
    let boxed = FogVolume::boxed(glam::Vec3::ONE, glam::Vec3::new(2.0, 1.0, 3.0));
    assert_eq!(boxed.shape, FogVolumeShape::Box);
    assert_eq!(boxed.position, glam::Vec3::ONE);
    assert_eq!(boxed.half_extents, glam::Vec3::new(2.0, 1.0, 3.0));
    let sphere = FogVolume::sphere(glam::Vec3::ZERO, 2.5);
    assert_eq!(sphere.shape, FogVolumeShape::Ellipsoid);
    assert_eq!(sphere.half_extents, glam::Vec3::splat(2.5));
    let ellipsoid = FogVolume::ellipsoid(glam::Vec3::ZERO, glam::Vec3::new(1.0, 2.0, 3.0));
    assert_eq!(ellipsoid.shape, FogVolumeShape::Ellipsoid);
    assert_eq!(ellipsoid.half_extents, glam::Vec3::new(1.0, 2.0, 3.0));
    let _: fn(&mut Renderer, &[FogVolume]) = Renderer::set_fog_volumes;
    let _: fn(&Renderer) -> &[FogVolume] = Renderer::fog_volumes;
}

#[test]
fn path_tracing_paths_are_public() {
    use dream::render::{PathTracingMode, PathTracingSettings, RenderSettings};
    assert!(RenderSettings::default().path_tracing.is_none());
    let defaults = PathTracingSettings::default();
    assert_eq!(defaults, PathTracingSettings::medium());
    assert_eq!(defaults.mode, PathTracingMode::RealTime);
    let _ = PathTracingSettings::high();
    let _ = PathTracingSettings::ultra();
    let reference = PathTracingMode::Reference { max_samples: 256 };
    assert_eq!(reference, PathTracingMode::Reference { max_samples: 256 });
    let mut settings = RenderSettings::default();
    let mut pt = PathTracingSettings::default();
    pt.mode = reference;
    settings.path_tracing = Some(pt);
    assert!(settings.path_tracing.is_some());
}

#[test]
fn cloud_weather_paths_are_public() {
    use dream::render::{
        CloudLayer, CloudSettings, CloudType, CloudWeatherMap, CloudWeatherTransition,
        MAX_CLOUD_LAYERS, MAX_WEATHER_CELLS, WeatherCell,
    };
    assert_eq!(MAX_CLOUD_LAYERS, 4);
    assert_eq!(MAX_WEATHER_CELLS, 8);
    assert_eq!(CloudType::Cumulonimbus.value(), 1.0);
    assert_eq!(CloudType::Stratus.value(), 0.0);
    let mut settings = CloudSettings::fair_weather();
    assert_eq!(settings.layers.len(), MAX_CLOUD_LAYERS);
    settings.layers[0].coverage = 0.7;
    let storm_cell = WeatherCell::new([1000.0, -2000.0], 20_000.0);
    settings.weather_cells = vec![storm_cell];
    let map = CloudWeatherMap::new(2, 2, vec![128u8; 16]).expect("valid weather map");
    settings.weather_map = Some(std::sync::Arc::new(map));
    let blended = CloudSettings::lerp(&settings, &CloudSettings::storm(), 0.5);
    assert_eq!(blended.weather_cells.len(), 1);
    let mut transition =
        CloudWeatherTransition::new(settings.clone(), CloudSettings::overcast(), 10.0);
    let _ = transition.advance(1.0);
    assert!(!transition.is_done());
    let _ = CloudLayer::cumulus();
    let _ = CloudLayer::cirrus();
    let _ = settings.low_layer();
    let _: fn(&CloudSettings) -> &CloudLayer = CloudSettings::low_layer;
}

#[test]
fn backdrop_paths_are_public() {
    use dream::ui::draw::{CmdTexture, DrawList};

    let mut list = DrawList::new();
    list.begin((64.0, 64.0));
    list.backdrop_rounded(
        dream::ui::Rect::new(4.0, 4.0, 24.0, 24.0),
        dream::ui::Color::WHITE,
        6.0,
    );
    let frame = list.finish((64.0, 64.0));
    assert!(matches!(frame.cmds[0].texture, CmdTexture::Backdrop));
    let _: fn(&mut DrawList, dream::ui::Rect, dream::ui::Color, f32) = DrawList::backdrop_rounded;
}

#[test]
fn d3m_and_prepared_texture_paths_are_public() {
    use dream::model::d3m::{TextureEncoding, WriteOptions};
    use dream::texture::{PrepareOptions, PreparedFormat, PreparedTexture, bc7};
    let rgba = vec![200u8; 8 * 8 * 4];
    let prepared = PreparedTexture::from_rgba8(&rgba, 8, 8, PrepareOptions::default());
    assert_eq!(prepared.format(), PreparedFormat::Bc7);
    assert_eq!(prepared.level_count(), 4);
    assert_eq!(bc7::level_bytes(8, 8), 64);
    let texture = DecodedTexture::from_prepared(std::sync::Arc::new(prepared));
    assert_eq!(texture.rgba8().len(), rgba.len());
    let options = WriteOptions {
        textures: TextureEncoding::Png,
        ..WriteOptions::lossless()
    };
    let round_trip = Model::default()
        .to_d3m(&options)
        .map(|bytes| Model::load_d3m(&bytes));
    assert!(
        matches!(round_trip, Ok(Ok(_))),
        "an empty model round trips"
    );
    let _: fn(&std::path::Path) -> Result<std::sync::Arc<Model>, String> =
        |p| Model::load_d3m_file(p);
}
