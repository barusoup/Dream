//! Renders the 3D feature test scene per named configuration and writes PNGs
//! to `target/scene-check/`: the composed frame (`<name>.png`), a 4x
//! nearest-neighbour crop of the edge region (`<name>_crop.png`) and the surface
//! attachment (`surface_png`, see `SURFACE_FORMAT` for the encoding).
//!
//! Run `cargo run --release --bin scene_check [-- --only <name>]`. The process
//! exits non-zero when a check fails: a composed frame that is more than 98%
//! one colour (nothing drew), the shadow darkening range, the soft-shadow
//! regression (lit pixels must match `base`), the TAA static stability bound, or
//! the TAA motion ghosting bound.
#[path = "scene_check/clouds.rs"]
mod clouds;
#[path = "scene_check/env_map.rs"]
mod env_map;
#[path = "scene_check/frame_gen.rs"]
mod frame_gen;
#[path = "scene_check/frame_warp.rs"]
mod frame_warp;
#[path = "scene_check/quality.rs"]
mod quality;
#[path = "scene_check/ray_tracing.rs"]
mod ray_tracing;
#[path = "scene_check/reference.rs"]
mod reference;
#[path = "scene_check/sky_fog.rs"]
mod sky_fog;
#[path = "scene_check/view_clouds.rs"]
mod view_clouds;

use dream::camera::Camera;
use dream::gfx::{
    DEPTH_FORMAT, GpuContext, Renderer, RtInstance, RtMeshHandle, SCENE_COLOR_FORMATS, SceneFrame,
};
use dream::lighting::{Lighting, LightingEnv, LocalLight};
use dream::model::render::{ModelGpu, ModelRenderer};
use dream::model::shapes;
use dream::model::{AlphaMode, Material, Model, ModelInstance};
use dream::render::{
    AoSettings, GiSettings, GodRaySettings, IndirectQuality, PathTracingMode, PathTracingSettings,
    RayTracingSettings, ReflectionSettings, RenderSettings, RtShadowSettings, ShadowFilter,
    ShadowSettings, TaaSettings, Tonemap,
};
use dream::render::{AtmosphereSettings, CloudSettings, FogSettings, FogVolume};
use dream::settings::{AaMode, Settings, UpscalePreset};
use glam::{Mat4, Vec3};
use reference::{
    Category, Hit, MIRROR_FLOOR, Ray, Scene, SceneItem, Shape, View, ao_visibility, linear_depth,
    mirror_reflection, scene_items,
};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

const W: u32 = 1280;
const H: u32 = 720;
/// Frames rendered before each capture, so temporal state settles.
const FRAMES: usize = 8;
/// Frames averaged into [`Captured::mean_last`] (the last ones of a shot).
const MEAN_FRAMES: usize = 8;
/// Frames for the TAA cases, which need history to converge.
const TAA_FRAMES: usize = 24;
const OUT_DIR: &str = "target/scene-check";
/// A composed frame more than this fraction of one colour counts as "nothing drew".
const MAX_SINGLE_COLOUR: f64 = 0.98;
/// Largest allowed mean per-channel difference, in 8-bit steps, between two
/// consecutive static TAA frames.
const MAX_TAA_STATIC_DIFF: f64 = 1.5;
/// Largest allowed mean per-channel difference, in 8-bit steps, between the
/// TAA orbit frame and the no-AA render of the same pose.
const MAX_TAA_MOTION_DIFF: f64 = 12.0;
/// Largest allowed mean per-channel difference, in 8-bit steps, between the
/// lit pixels of `shadows_high` and `base`.
const MAX_SOFT_LIT_DIFF: f64 = 1.5;
/// Largest allowed consecutive-frame difference, in 8-bit steps, for the static
/// indirect-light cases (AO and GI).
const MAX_INDIRECT_STATIC_DIFF: f64 = 2.0;
/// Largest allowed difference between the moving GI case and its still reference.
const MAX_INDIRECT_MOTION_DIFF: f64 = 6.0;
/// A pixel counts as darkened by AO when it is this much darker than `taa`.
const AO_DARKER_BY: f32 = 0.03;
/// Accepted share of AO-darkened pixels against `taa`.
const AO_DARKER_RANGE: (f64, f64) = (0.01, 0.5);
/// Crop of the edge-quality region: 240x135 px, shown at 4x.
const CROP: (u32, u32, u32, u32) = (548, 293, 240, 135);
const CROP_SCALE: u32 = 4;
/// Sun for every case: azimuth, elevation, intensity. Azimuth 2.2 puts it at
/// -x and +z, so faces toward the camera (+z) are lit and shadows fall to the
/// right and away.
const SUN: (f32, f32, f32) = (2.2, 0.6, 3.0);
/// Least mean abs difference, in 8-bit steps, between the mirror floor patch
/// and `taa` for the forward shader to count as showing reflections.
const MIN_REFL_PATCH_DIFF: f64 = 5.0;
/// Least mean abs difference, in 8-bit steps, between a `god_rays_*` case and
/// the same shot with god rays off.
const MIN_GOD_RAY_DIFF: f64 = 0.5;
/// Reference AO grid: every this many debug-image texels.
const AO_GRID_STEP: u32 = 2;
/// Discontinuity guard: a grid point is skipped when a neighbour this many
/// debug texels away is a different surface or sky.
const EDGE_TEXELS: i64 = 2;
/// AO bounds: per-category mean signed error (GPU minus reference) and overall
/// mean absolute error, for categories with at least `AO_MIN_SAMPLES` samples.
/// Sphere lower halves are gated on the screen-visible reference (see
/// `check_ao`); the full-reference residual there is hidden geometry, reported.
const AO_MAX_SIGNED: f64 = 0.06;
const AO_MAX_MAE: f64 = 0.07;

/// Per-category signed-error bound.
fn ao_bound(category: Category) -> f64 {
    match category {
        Category::Vertical | Category::SphereUpper => 0.04,
        Category::SphereLower => 0.12,
        _ => AO_MAX_SIGNED,
    }
}
const AO_MIN_SAMPLES: u64 = 50;
/// Reflection reference grid: every this many texels of the reflection dump.
const REFL_GRID_STEP: u32 = 4;
/// A reflection texel counts as confident when its confidence exceeds this.
const REFL_HIT_CONF: f64 = 0.5;
/// Bounds: share of expected-hit texels with confidence above `REFL_HIT_CONF`,
/// mean abs RGB error (8-bit steps, display space) against the frame at the
/// reference hit, share of expected-miss texels below `REFL_MISS_CONF`.
const REFL_MIN_HIT_FRACTION: f64 = 0.8;
const REFL_MAX_COLOUR_ERROR: f64 = 20.0;
const REFL_MISS_CONF: f64 = 0.2;
const REFL_MIN_MISS_FRACTION: f64 = 0.9;
/// Depth-agreement bound: share of probe pixels whose reference hit and depth
/// buffer disagree.
const MAX_DEPTH_MISMATCH: f64 = 0.005;
/// Largest allowed consecutive-frame difference for the reflection cases.
const MAX_REFL_STATIC_DIFF: f64 = 2.5;
/// Largest allowed difference between the moving full-feature case and its still reference.
const MAX_ALL_MOTION_DIFF: f64 = 8.0;
/// Least R-G increase, on 0..255, that the one-bounce GI must add to the
/// white cube and ground in front of the red wall, against the AO case.
const MIN_GI_BLEED_DELTA: f64 = 2.0;
/// Screen box of the cube and ground in front of the red wall: centre and half extent.
const BLEED_REGION: ([f32; 3], [f32; 3]) = ([-4.4, 0.35, -1.9], [0.6, 0.35, 0.5]);
/// Reflection settings presets used by the cases.
const REFL_MEDIUM: Option<fn() -> ReflectionSettings> = Some(ReflectionSettings::medium);
const REFL_HIGH: Option<fn() -> ReflectionSettings> = Some(ReflectionSettings::high);
/// Camera for every case: eye, look-at target.
const EYE: [f32; 3] = [6.0, 3.5, 9.0];
const TARGET: [f32; 3] = [0.0, 0.7, 0.0];
/// The case every comparison is made against.
const BASE: &str = "base";
/// Orbit of the `taa_motion` case, degrees per frame about the vertical axis.
const ORBIT_DEG: f32 = 1.5;
/// Slow pan: about 2 display pixels per frame, inside 0.5-4 px/frame.
const SLOW_ORBIT_DEG: f32 = 0.12;
/// Moving-object disocclusion: gold sphere index and displacement per frame.
const DISOCC_OBJECT: usize = 2;
const DISOCC_VELOCITY: [f32; 3] = [0.035, 0.0, 0.06];
/// Moving sun: azimuth and elevation change per frame, radians.
const SUN_STEP: [f32; 2] = [0.018, 0.004];

/// Frames of the cloud cases: the panorama refreshes fully at least twice (2 * N * N + 8, N = 4).
const CLOUD_FRAMES: usize = 2 * 16 + 8;

/// Indirect-light options of a case: screen-space AO, one-bounce GI and the
/// quality both share.
#[derive(Clone, Copy)]
struct IndirectCase {
    ao: bool,
    gi: bool,
    quality: fn() -> IndirectQuality,
}

const NO_INDIRECT: IndirectCase = IndirectCase {
    ao: false,
    gi: false,
    quality: IndirectQuality::medium,
};
const AO_ONLY: IndirectCase = IndirectCase {
    ao: true,
    gi: false,
    quality: IndirectQuality::medium,
};
const AO_GI: IndirectCase = IndirectCase {
    ao: true,
    gi: true,
    quality: IndirectQuality::medium,
};
const AO_GI_HIGH: IndirectCase = IndirectCase {
    ao: true,
    gi: true,
    quality: IndirectQuality::high,
};

/// One named render configuration.
struct Case {
    name: &'static str,
    /// File name of this case's surface-attachment dump.
    surface_png: &'static str,
    /// Shadow settings for the case; `None` renders with shadows off.
    shadows: Option<fn() -> ShadowSettings>,
    aa: AaMode,
    taa: fn() -> TaaSettings,
    tonemap: Tonemap,
    frames: usize,
    /// Orbit about the target, degrees per frame (0 = static camera).
    orbit_deg: f32,
    /// Screen-space AO and GI settings.
    indirect: IndirectCase,
    /// Screen-space reflection settings; `None` renders with reflections off.
    reflections: Option<fn() -> ReflectionSettings>,
    /// Physically based sky settings; `None` renders with the sky off.
    atmosphere: Option<fn() -> AtmosphereSettings>,
    /// Volumetric fog settings; `None` renders with fog off.
    fog: Option<fn() -> FogSettings>,
    /// Cloud settings; `None` renders with clouds off.
    clouds: Option<fn() -> CloudSettings>,
    /// Scene time of the first frame, seconds.
    time_origin: f64,
    /// Camera pitch in degrees above the horizon; 0 keeps the look-at pose.
    look_up_deg: f32,
    /// Eye altitude added to the camera height, metres (0 keeps ground level).
    eye_altitude: f32,
    /// Sun azimuth and elevation in radians; `None` uses `SUN`.
    sun: Option<(f32, f32)>,
    /// Scene time added per frame, in seconds (0 holds the time still).
    time_step: f64,
}

/// The storm case clouds: the storm preset plus one tower cell ahead of the
/// case camera, so a cumulonimbus (with anvil) is guaranteed in frame instead
/// of depending on where the procedural weather patches fall.
fn storm_tower_clouds() -> CloudSettings {
    let mut clouds = CloudSettings::storm();
    // Thinner base cover so the tower silhouettes against sky gaps.
    clouds.layers[0].coverage = 0.45;
    let mut tower = dream::render::WeatherCell::new([-12000.0, -26000.0], 12000.0);
    tower.cloud_type = 1.0;
    tower.density = 1.4;
    tower.falloff = 0.45;
    clouds.weather_cells = vec![tower];
    clouds
}

fn hard_shadows() -> ShadowSettings {
    let mut settings = ShadowSettings::medium();
    settings.filter = ShadowFilter::Hard;
    settings
}

fn debug_shadows() -> ShadowSettings {
    let mut settings = ShadowSettings::medium();
    settings.debug_cascades = true;
    settings
}

fn taa_default() -> TaaSettings {
    TaaSettings::default()
}

fn taa_sharp0() -> TaaSettings {
    let mut settings = TaaSettings::default();
    settings.sharpness = 0.0;
    settings
}

const fn medium() -> Option<fn() -> ShadowSettings> {
    Some(ShadowSettings::medium)
}

fn earth_sky() -> AtmosphereSettings {
    AtmosphereSettings::earth()
}

fn hazy_sky() -> AtmosphereSettings {
    AtmosphereSettings::hazy()
}

fn medium_fog() -> FogSettings {
    FogSettings::medium()
}

fn dense_fog() -> FogSettings {
    FogSettings::dense()
}

fn mist_fog() -> FogSettings {
    FogSettings::ground_mist()
}

/// Fog with strong sun in-scattering, so the green wall's shadow shows as a shaft.
fn shaft_fog() -> FogSettings {
    let mut settings = FogSettings::medium();
    settings.sun_scatter = 3.0;
    settings
}

/// The one-call presets, by the name of the `preset_*` case that renders each.
fn preset_for(name: &str) -> Option<fn() -> RenderSettings> {
    match name {
        "preset_low" => Some(RenderSettings::low),
        "preset_medium" => Some(RenderSettings::medium),
        "preset_high" => Some(RenderSettings::high),
        "preset_ultra" => Some(RenderSettings::ultra),
        "pt_rt" => Some(pt_rt_preset),
        _ => None,
    }
}

const CASES: &[Case] = &[
    Case {
        name: BASE,
        surface_png: "surface.png",
        shadows: None,
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "shadows_medium",
        surface_png: "surface_shadows_medium.png",
        shadows: medium(),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "shadows_high",
        surface_png: "surface_shadows_high.png",
        shadows: Some(ShadowSettings::high),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "shadows_cascades",
        surface_png: "surface_shadows_cascades.png",
        shadows: Some(debug_shadows),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "shadows_hard",
        surface_png: "surface_shadows_hard.png",
        shadows: Some(hard_shadows),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "taa",
        surface_png: "surface_taa.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "taa_sharp0",
        surface_png: "surface_taa_sharp0.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_sharp0,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "taa_motion",
        surface_png: "surface_taa_motion.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: ORBIT_DEG,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fsr_native",
        surface_png: "surface_fsr_native.png",
        shadows: medium(),
        aa: AaMode::Fsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "tonemap_aces",
        surface_png: "surface_tonemap_aces.png",
        shadows: medium(),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "tonemap_agx",
        surface_png: "surface_tonemap_agx.png",
        shadows: medium(),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::AgX,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "tonemap_neutral",
        surface_png: "surface_tonemap_neutral.png",
        shadows: medium(),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::Neutral,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "ao",
        surface_png: "surface_ao.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: AO_ONLY,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "ao_only_noaa",
        surface_png: "surface_ao_only_noaa.png",
        shadows: None,
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: AO_ONLY,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "gi",
        surface_png: "surface_gi.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "gi_high",
        surface_png: "surface_gi_high.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: AO_GI_HIGH,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "gi_motion",
        surface_png: "surface_gi_motion.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: ORBIT_DEG,
        indirect: AO_GI,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "refl",
        surface_png: "surface_refl.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: REFL_MEDIUM,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "refl_high",
        surface_png: "surface_refl_high.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: REFL_HIGH,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "refl_noaa",
        surface_png: "surface_refl_noaa.png",
        shadows: medium(),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: REFL_MEDIUM,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "all",
        surface_png: "surface_all.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "all_motion",
        surface_png: "surface_all_motion.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: ORBIT_DEG,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "sky_noon",
        surface_png: "surface_sky_noon.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "sky_sunset",
        surface_png: "surface_sky_sunset.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: Some((SUN.0, 0.06)),
        time_step: 0.0,
    },
    Case {
        name: "sky_hazy",
        surface_png: "surface_sky_hazy.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(hazy_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fog",
        surface_png: "surface_fog.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: Some(medium_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fog_dense",
        surface_png: "surface_fog_dense.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: Some(dense_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fog_mist",
        surface_png: "surface_fog_mist.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: Some(mist_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fog_shafts",
        surface_png: "surface_fog_shafts.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: Some(shaft_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: Some((-1.0, 0.25)),
        time_step: 0.0,
    },
    Case {
        name: "god_rays_screen",
        surface_png: "surface_god_rays_screen.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: Some((-1.9, 0.28)),
        time_step: 0.0,
    },
    Case {
        name: "god_rays_rt_sun",
        surface_png: "surface_god_rays_rt_sun.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: Some((-1.9, 0.28)),
        time_step: 0.0,
    },
    Case {
        name: "god_rays_volumetric",
        surface_png: "surface_god_rays_volumetric.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: Some(shaft_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: Some((-1.9, 0.28)),
        time_step: 0.0,
    },
    Case {
        name: "fog_noaa",
        surface_png: "surface_fog_noaa.png",
        shadows: medium(),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: Some(medium_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "everything",
        surface_png: "surface_everything.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: Some(medium_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "everything_motion",
        surface_png: "surface_everything_motion.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: ORBIT_DEG,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: Some(medium_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 1.0 / 60.0,
    },
    Case {
        name: "clouds",
        surface_png: "surface_clouds.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::fair_weather),
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "clouds_overcast",
        surface_png: "surface_clouds_overcast.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::overcast),
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "clouds_wispy",
        surface_png: "surface_clouds_wispy.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::wispy),
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "clouds_sunset",
        surface_png: "surface_clouds_sunset.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::fair_weather),
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: Some((SUN.0, 0.08)),
        time_step: 0.0,
    },
    Case {
        name: "clouds_motion",
        surface_png: "surface_clouds_motion.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: ORBIT_DEG,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::fair_weather),
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "clouds_time",
        surface_png: "surface_clouds_time.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::fair_weather),
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "clouds_closeup",
        surface_png: "surface_clouds_closeup.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::fair_weather),
        time_origin: 0.0,
        look_up_deg: 35.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "everything_clouds",
        surface_png: "surface_everything_clouds.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: Some(medium_fog),
        clouds: Some(CloudSettings::fair_weather),
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "preset_low",
        surface_png: "preset_low_surface.png",
        shadows: None,
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "preset_medium",
        surface_png: "preset_medium_surface.png",
        shadows: None,
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "preset_high",
        surface_png: "preset_high_surface.png",
        shadows: None,
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "preset_ultra",
        surface_png: "preset_ultra_surface.png",
        shadows: None,
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "blend_sky",
        surface_png: "blend_sky_surface.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "blend_crossfade",
        surface_png: "blend_crossfade_surface.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "local_lights",
        surface_png: "surface_local_lights.png",
        shadows: None,
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: Some(medium_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "local_lights_off",
        surface_png: "surface_local_lights_off.png",
        shadows: None,
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: Some(medium_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "rt_shadows_sun_hard",
        surface_png: "surface_rt_shadows_sun_hard.png",
        shadows: Some(hard_shadows),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "rt_shadows_sun_soft",
        surface_png: "surface_rt_shadows_sun_soft.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "rt_shadows_local",
        surface_png: "surface_rt_shadows_local.png",
        shadows: None,
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: Some(medium_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "rt_shadows_off_ref",
        surface_png: "surface_rt_shadows_off_ref.png",
        shadows: Some(hard_shadows),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fog_volumes",
        surface_png: "surface_fog_volumes.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: Some(fog_volumes_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 1.0 / 60.0,
    },
    Case {
        name: "fog_volumes_night",
        surface_png: "surface_fog_volumes_night.png",
        shadows: None,
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: Some(medium_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "pt_rt",
        surface_png: "surface_pt_rt.png",
        shadows: medium(),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: 0.0,
        indirect: AO_GI_HIGH,
        reflections: REFL_HIGH,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "pt_realtime",
        surface_png: "surface_pt_realtime.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "pt_realtime_night",
        surface_png: "surface_pt_realtime_night.png",
        shadows: None,
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: None,
        fog: Some(medium_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "dsr_quality",
        surface_png: "surface_dsr_quality.png",
        shadows: medium(),
        aa: AaMode::Dsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "dsr_perf",
        surface_png: "surface_dsr_perf.png",
        shadows: medium(),
        aa: AaMode::Dsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "dsr_ultra",
        surface_png: "surface_dsr_ultra.png",
        shadows: medium(),
        aa: AaMode::Dsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "drr_ultra",
        surface_png: "surface_drr_ultra.png",
        shadows: medium(),
        aa: AaMode::Drr,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "pt_fsr_quality",
        surface_png: "surface_pt_fsr_quality.png",
        shadows: medium(),
        aa: AaMode::Fsr,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "dsr_pt_quality",
        surface_png: "surface_dsr_pt_quality.png",
        shadows: medium(),
        aa: AaMode::Dsr,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "drr_quality",
        surface_png: "surface_drr_quality.png",
        shadows: medium(),
        aa: AaMode::Drr,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "pt_fsr_perf",
        surface_png: "surface_pt_fsr_perf.png",
        shadows: medium(),
        aa: AaMode::Fsr,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "drr_perf",
        surface_png: "surface_drr_perf.png",
        shadows: medium(),
        aa: AaMode::Drr,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "drr_night_perf",
        surface_png: "surface_drr_night_perf.png",
        shadows: None,
        aa: AaMode::Drr,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: None,
        fog: Some(medium_fog),
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "pt_reference",
        surface_png: "surface_pt_reference.png",
        shadows: medium(),
        aa: AaMode::None,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 140,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    // Appended cloud-preset cases (layered weather overhaul). They stay at the
    // end so frame-indexed noise in earlier cases is unchanged.
    Case {
        name: "clouds_congestus",
        surface_png: "surface_clouds_congestus.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::cumulus_congestus),
        time_origin: 0.0,
        look_up_deg: 18.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "clouds_stratocumulus",
        surface_png: "surface_clouds_stratocumulus.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::stratocumulus),
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "clouds_altocumulus",
        surface_png: "surface_clouds_altocumulus.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::altocumulus),
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "clouds_cirrus",
        surface_png: "surface_clouds_cirrus.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::cirrus),
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "clouds_storm",
        surface_png: "surface_clouds_storm.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(storm_tower_clouds),
        time_origin: 0.0,
        look_up_deg: 12.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "clouds_sea",
        surface_png: "surface_clouds_sea.png",
        shadows: medium(),
        aa: AaMode::Taa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: CLOUD_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::sea_of_clouds), // above the deck, see eye_altitude
        time_origin: 0.0,
        look_up_deg: -12.0,
        eye_altitude: 3200.0,
        sun: Some((SUN.0, 0.16)),
        time_step: 0.0,
    },
    Case {
        name: "dsr_motion",
        surface_png: "surface_dsr_motion.png",
        shadows: medium(),
        aa: AaMode::Dsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: ORBIT_DEG,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "drr_motion",
        surface_png: "surface_drr_motion.png",
        shadows: medium(),
        aa: AaMode::Drr,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: ORBIT_DEG,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fsr_quality",
        surface_png: "surface_fsr_quality.png",
        shadows: medium(),
        aa: AaMode::Fsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fsr_perf",
        surface_png: "surface_fsr_perf.png",
        shadows: medium(),
        aa: AaMode::Fsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fsr_ultra",
        surface_png: "surface_fsr_ultra.png",
        shadows: medium(),
        aa: AaMode::Fsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: 0.0,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "pt_fsr_ultra",
        surface_png: "surface_pt_fsr_ultra.png",
        shadows: medium(),
        aa: AaMode::Fsr,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: 0.0,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fsr_motion",
        surface_png: "surface_fsr_motion.png",
        shadows: medium(),
        aa: AaMode::Fsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: ORBIT_DEG,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fsr_motion_perf",
        surface_png: "surface_fsr_motion_perf.png",
        shadows: medium(),
        aa: AaMode::Fsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: ORBIT_DEG,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "fsr_motion_ultra",
        surface_png: "surface_fsr_motion_ultra.png",
        shadows: medium(),
        aa: AaMode::Fsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: ORBIT_DEG,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "dsr_motion_perf",
        surface_png: "surface_dsr_motion_perf.png",
        shadows: medium(),
        aa: AaMode::Dsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: ORBIT_DEG,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "dsr_motion_ultra",
        surface_png: "surface_dsr_motion_ultra.png",
        shadows: medium(),
        aa: AaMode::Dsr,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg: ORBIT_DEG,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "drr_motion_perf",
        surface_png: "surface_drr_motion_perf.png",
        shadows: medium(),
        aa: AaMode::Drr,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: ORBIT_DEG,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    Case {
        name: "drr_motion_ultra",
        surface_png: "surface_drr_motion_ultra.png",
        shadows: medium(),
        aa: AaMode::Drr,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg: ORBIT_DEG,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    },
    // Slow pan (about 2 display pixels per frame): inside the 0.5-4 px/frame
    // range where history must keep accumulating without ghosting or freezing.
    raster_motion_case(
        "taa_slow",
        "surface_taa_slow.png",
        AaMode::Taa,
        SLOW_ORBIT_DEG,
    ),
    raster_motion_case(
        "fsr_slow",
        "surface_fsr_slow.png",
        AaMode::Fsr,
        SLOW_ORBIT_DEG,
    ),
    raster_motion_case(
        "fsr_slow_perf",
        "surface_fsr_slow_perf.png",
        AaMode::Fsr,
        SLOW_ORBIT_DEG,
    ),
    raster_motion_case(
        "fsr_slow_ultra",
        "surface_fsr_slow_ultra.png",
        AaMode::Fsr,
        SLOW_ORBIT_DEG,
    ),
    raster_motion_case(
        "dsr_slow",
        "surface_dsr_slow.png",
        AaMode::Dsr,
        SLOW_ORBIT_DEG,
    ),
    raster_motion_case(
        "dsr_slow_perf",
        "surface_dsr_slow_perf.png",
        AaMode::Dsr,
        SLOW_ORBIT_DEG,
    ),
    raster_motion_case(
        "dsr_slow_ultra",
        "surface_dsr_slow_ultra.png",
        AaMode::Dsr,
        SLOW_ORBIT_DEG,
    ),
    pt_motion_case(
        "drr_slow",
        "surface_drr_slow.png",
        AaMode::Drr,
        SLOW_ORBIT_DEG,
    ),
    pt_motion_case(
        "pt_fsr_slow",
        "surface_pt_fsr_slow.png",
        AaMode::Fsr,
        SLOW_ORBIT_DEG,
    ),
    // Moving object in front of the sphere row: reveals disoccluded background.
    raster_motion_case("taa_disocc", "surface_taa_disocc.png", AaMode::Taa, 0.0),
    raster_motion_case("fsr_disocc", "surface_fsr_disocc.png", AaMode::Fsr, 0.0),
    raster_motion_case(
        "fsr_disocc_perf",
        "surface_fsr_disocc_perf.png",
        AaMode::Fsr,
        0.0,
    ),
    raster_motion_case(
        "fsr_disocc_ultra",
        "surface_fsr_disocc_ultra.png",
        AaMode::Fsr,
        0.0,
    ),
    raster_motion_case("dsr_disocc", "surface_dsr_disocc.png", AaMode::Dsr, 0.0),
    raster_motion_case(
        "dsr_disocc_perf",
        "surface_dsr_disocc_perf.png",
        AaMode::Dsr,
        0.0,
    ),
    raster_motion_case(
        "dsr_disocc_ultra",
        "surface_dsr_disocc_ultra.png",
        AaMode::Dsr,
        0.0,
    ),
    pt_motion_case("drr_disocc", "surface_drr_disocc.png", AaMode::Drr, 0.0),
    pt_motion_case(
        "pt_fsr_disocc",
        "surface_pt_fsr_disocc.png",
        AaMode::Fsr,
        0.0,
    ),
    // Moving sun: shadows and lighting change every frame (no lighting freeze).
    raster_motion_case("taa_sun", "surface_taa_sun.png", AaMode::Taa, 0.0),
    raster_motion_case("fsr_sun", "surface_fsr_sun.png", AaMode::Fsr, 0.0),
    raster_motion_case("fsr_sun_perf", "surface_fsr_sun_perf.png", AaMode::Fsr, 0.0),
    raster_motion_case(
        "fsr_sun_ultra",
        "surface_fsr_sun_ultra.png",
        AaMode::Fsr,
        0.0,
    ),
    raster_motion_case("dsr_sun", "surface_dsr_sun.png", AaMode::Dsr, 0.0),
    raster_motion_case("dsr_sun_perf", "surface_dsr_sun_perf.png", AaMode::Dsr, 0.0),
    raster_motion_case(
        "dsr_sun_ultra",
        "surface_dsr_sun_ultra.png",
        AaMode::Dsr,
        0.0,
    ),
    pt_motion_case("drr_sun", "surface_drr_sun.png", AaMode::Drr, 0.0),
    pt_motion_case("pt_fsr_sun", "surface_pt_fsr_sun.png", AaMode::Fsr, 0.0),
];

const fn raster_motion_case(
    name: &'static str,
    surface_png: &'static str,
    aa: AaMode,
    orbit_deg: f32,
) -> Case {
    Case {
        name,
        surface_png,
        shadows: medium(),
        aa,
        taa: taa_default,
        tonemap: Tonemap::None,
        frames: TAA_FRAMES,
        orbit_deg,
        indirect: NO_INDIRECT,
        reflections: None,
        atmosphere: None,
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    }
}

const fn pt_motion_case(
    name: &'static str,
    surface_png: &'static str,
    aa: AaMode,
    orbit_deg: f32,
) -> Case {
    Case {
        name,
        surface_png,
        shadows: medium(),
        aa,
        taa: taa_default,
        tonemap: Tonemap::Aces,
        frames: 32,
        orbit_deg,
        indirect: AO_GI,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: None,
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        time_step: 0.0,
    }
}

/// Pixel boxes of the reflective floor patches (the small mirror, the glossy
/// patch and the large mirror floor) and the five gold spheres, which the
/// reflection metric leaves out.
fn excluded_boxes(eye: Vec3, scene: &Scene) -> Vec<(u32, u32, u32, u32)> {
    let mut boxes: Vec<(u32, u32, u32, u32)> = scene
        .items()
        .iter()
        .filter(|item| matches!(item.shape, Shape::Plane { .. }) && item.name != "ground")
        .map(|item| plane_box(eye, item))
        .collect();
    for i in 0..5 {
        let x = i as f32 - 2.0;
        boxes.push(screen_box(eye, Vec3::new(x, 0.5, 1.0), Vec3::splat(0.5)));
    }
    boxes
}

/// Pixel box of a horizontal patch, from its projected extent.
fn plane_box(eye: Vec3, item: &SceneItem) -> (u32, u32, u32, u32) {
    let Shape::Plane { half_x, half_z } = item.shape else {
        panic!("{} is not a plane", item.name);
    };
    screen_box(
        eye,
        Vec3::from(item.centre),
        Vec3::new(half_x, 0.02, half_z),
    )
}

/// Mean abs per-channel difference over the pixels `keep(x, y)` accepts.
fn mean_abs_diff_where(a: &[u8], b: &[u8], keep: impl Fn(u32, u32) -> bool) -> f64 {
    let mut sum = 0u64;
    let mut count = 0u64;
    for (i, (pa, pb)) in a
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0)
        .enumerate()
    {
        let (x, y) = (i as u32 % W, i as u32 / W);
        if !keep(x, y) {
            continue;
        }
        for c in 0..3 {
            sum += u64::from(pa[c].abs_diff(pb[c]));
            count += 1;
        }
    }
    sum as f64 / count.max(1) as f64
}

fn in_box(x: u32, y: u32, (x0, y0, x1, y1): (u32, u32, u32, u32)) -> bool {
    x >= x0 && x <= x1 && y >= y0 && y <= y1
}

/// Mean of one channel of a diagnostic image over the scene-pixel box `rect`,
/// which is mapped onto the image's own size.
fn mean_channel_in(dump: &Dump, channel: usize, (x0, y0, x1, y1): (u32, u32, u32, u32)) -> f64 {
    let (rgba, w, h) = dump;
    if *w == 0 || *h == 0 {
        return 0.0;
    }
    let (sx, sy) = (*w as f32 / W as f32, *h as f32 / H as f32);
    let mut sum = 0f64;
    let mut count = 0u64;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let wx = ((x as f32 * sx) as u32).min(w - 1);
            let wy = ((y as f32 * sy) as u32).min(h - 1);
            sum += f64::from(rgba[((wy * w + wx) * 4) as usize + channel]);
            count += 1;
        }
    }
    sum / count.max(1) as f64
}

/// The colour channels of a diagnostic image, opaque.
fn opaque(dump: &Dump) -> Dump {
    let (rgba, w, h) = dump;
    let out = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect();
    (out, *w, *h)
}

/// The alpha channel of a diagnostic image as greyscale, opaque.
fn alpha_grey(dump: &Dump) -> Dump {
    let (rgba, w, h) = dump;
    let out = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[3], p[3], p[3], 255])
        .collect();
    (out, *w, *h)
}

/// Write an RGBA8 image of any size and print its path.
fn save_dump(path: &Path, (rgba, w, h): &Dump) {
    if rgba.is_empty() {
        eprintln!("no data for {}", path.display());
        return;
    }
    match dream::png::write(path, *w, *h, rgba) {
        Ok(()) => println!("saved {} ({w}x{h})", path.display()),
        Err(error) => eprintln!("failed to write {}: {error}", path.display()),
    }
}

/// A scene object: its GPU mesh plus the instance that carries its transform.
struct Object {
    gpu: ModelGpu,
    instance: ModelInstance,
    /// Rest-pose transform, restored before each shot applies its own motion.
    base_transform: Mat4,
    /// Set on the alpha-blended probes, which only their own case draws.
    probe: Option<BlendProbe>,
    /// RT mesh handles registered for the ray-traced shadow cases.
    rt_handles: Option<Vec<Option<RtMeshHandle>>>,
}

/// Alpha-blended probes for the `blend_*` cases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlendProbe {
    /// A translucent slab standing across the sky and the ground.
    Quad,
    /// An opaque sphere drawn with explicit half opacity against the sky.
    Sphere,
}

const BLEND_QUAD_CENTRE: [f32; 3] = [-1.5, 3.0, 2.0];
const BLEND_QUAD_HALF: [f32; 3] = [3.0, 3.0, 0.04];
const BLEND_SPHERE_CENTRE: [f32; 3] = [-2.0, 6.0, -4.0];
const BLEND_SPHERE_RADIUS: f32 = 1.0;
const BLEND_OPACITY: f32 = 0.5;
/// Mean RGB change (0-255) the probe must make to the pixels it covers.
const BLEND_MIN_CHANGE: f64 = 12.0;
/// Fewest pixels a part (sky or ground) needs for its check to count.
const BLEND_MIN_PIXELS: usize = 200;

fn blend_probe_for(name: &str) -> Option<BlendProbe> {
    match name {
        "blend_sky" => Some(BlendProbe::Quad),
        "blend_crossfade" => Some(BlendProbe::Sphere),
        _ => None,
    }
}

fn probe_bounds(probe: BlendProbe) -> (Vec3, Vec3) {
    match probe {
        BlendProbe::Quad => (Vec3::from(BLEND_QUAD_CENTRE), Vec3::from(BLEND_QUAD_HALF)),
        BlendProbe::Sphere => (
            Vec3::from(BLEND_SPHERE_CENTRE),
            Vec3::splat(BLEND_SPHERE_RADIUS),
        ),
    }
}

fn blend_probe(ctx: &Arc<GpuContext>, probe: BlendProbe) -> Object {
    let mut object = match probe {
        BlendProbe::Quad => {
            let mat = Material {
                alpha_mode: AlphaMode::Blend,
                ..material("blend-quad", [0.9, 0.15, 0.1, 0.5], 0.0, 0.5)
            };
            object(ctx, shapes::cuboid(BLEND_QUAD_HALF, mat), BLEND_QUAD_CENTRE)
        }
        BlendProbe::Sphere => object(
            ctx,
            shapes::uv_sphere(
                BLEND_SPHERE_RADIUS,
                32,
                16,
                // This probe tests pass order and opacity, so use emission to
                // keep foreground/sky contrast independent of ambient tuning.
                Material {
                    emissive_factor: [1.0, 0.0, 0.0],
                    ..material("opacity-sphere", [0.0, 0.0, 0.0, 1.0], 0.0, 0.5)
                },
            ),
            BLEND_SPHERE_CENTRE,
        ),
    };
    object.probe = Some(probe);
    object
}

fn object(ctx: &Arc<GpuContext>, model: Model, position: [f32; 3]) -> Object {
    let model = Arc::new(model);
    let gpu = ModelGpu::upload(ctx, &model);
    let mut instance = ModelInstance::new(model);
    let base_transform = Mat4::from_translation(Vec3::from(position));
    instance.set_transform(base_transform);
    instance.update(0.0);
    Object {
        gpu,
        instance,
        base_transform,
        probe: None,
        rt_handles: None,
    }
}

fn material(name: &str, base_color: [f32; 4], metallic: f32, roughness: f32) -> Material {
    Material {
        name: name.to_string(),
        base_color,
        metallic_factor: metallic,
        roughness_factor: roughness,
        ..Material::default()
    }
}

/// Camera of the mirror-fallback case, above and in front of its floor.
const MIRROR_EYE: [f32; 3] = [0.0, 2.0, 8.0];

/// The mirror-fallback floor: a metal of white base colour and near-zero
/// roughness, centred at the origin.
fn mirror_probe(ctx: &Arc<GpuContext>) -> Object {
    let floor = shapes::plane_rect(
        env_map::MIRROR_HALF,
        env_map::MIRROR_HALF,
        material("mirror probe", [1.0, 1.0, 1.0, 1.0], 1.0, 0.03),
    );
    object(ctx, floor, [0.0, 0.0, 0.0])
}

/// The mirror-fallback shot: reflections and clouds on, the atmosphere on,
/// no shadows, identity tone curve so the frame is comparable with the map.
fn mirror_shot() -> Shot {
    Shot {
        preset: None,
        blend: None,
        eye: MIRROR_EYE,
        orbit_deg: 0.0,
        frames: 12,
        aa: AaMode::None,
        taa: taa_default(),
        shadows: None,
        tonemap: Tonemap::None,
        indirect: NO_INDIRECT,
        reflections: REFL_MEDIUM,
        atmosphere: Some(earth_sky),
        fog: None,
        clouds: Some(CloudSettings::fair_weather),
        time_origin: 0.0,
        look_up_deg: 0.0,
        eye_altitude: 0.0,
        sun: None,
        local_lights: None,
        fog_volumes: None,
        sun_intensity: None,
        time_step: 0.0,
        rt_shadows: None,
        path_tracing: None,
        god_rays: None,
        manual_rt: false,
        upscale: None,
        jitter: None,
        sun_step: None,
        object_motion: None,
        object_pin: None,
    }
}

/// The fixed feature scene, built from [`scene_items`]: the same list the
/// CPU reference traces.
fn build_scene(ctx: &Arc<GpuContext>) -> Vec<Object> {
    scene_items()
        .into_iter()
        .map(|item| {
            let mat = material(item.name, item.base_color, item.metallic, item.roughness);
            let model = match item.shape {
                Shape::Plane { half_x, half_z } => shapes::plane_rect(half_x, half_z, mat),
                Shape::Box { half } => shapes::cuboid(half, mat),
                Shape::Sphere { radius } => shapes::uv_sphere(radius, 32, 16, mat),
            };
            object(ctx, model, item.centre)
        })
        .collect()
}
/// One render: camera path, lighting and post settings.
#[derive(Clone)]
struct Shot {
    /// A one-call preset rendered instead of the per-feature fields below.
    preset: Option<fn() -> RenderSettings>,
    /// The blended probe this shot draws; `None` leaves the probes out.
    blend: Option<BlendProbe>,
    /// Camera position at frame 0; the orbit turns it about `TARGET`.
    eye: [f32; 3],
    /// Orbit per frame in degrees about the vertical axis through `TARGET`.
    orbit_deg: f32,
    frames: usize,
    aa: AaMode,
    taa: TaaSettings,
    shadows: Option<fn() -> ShadowSettings>,
    tonemap: Tonemap,
    indirect: IndirectCase,
    reflections: Option<fn() -> ReflectionSettings>,
    atmosphere: Option<fn() -> AtmosphereSettings>,
    fog: Option<fn() -> FogSettings>,
    /// Cloud settings; `None` renders with clouds off.
    clouds: Option<fn() -> CloudSettings>,
    /// Scene time of the first frame, seconds.
    time_origin: f64,
    /// Camera pitch in degrees above the horizon; 0 keeps the look-at pose.
    look_up_deg: f32,
    /// Eye altitude added to the camera height, metres.
    eye_altitude: f32,
    sun: Option<(f32, f32)>,
    /// Local lights the shot sets on the renderer; `None` sets none.
    local_lights: Option<fn() -> Vec<LocalLight>>,
    /// Local fog volumes the shot sets on the renderer; `None` sets none.
    fog_volumes: Option<fn() -> Vec<FogVolume>>,
    /// Sun intensity; `None` uses `SUN.2`.
    sun_intensity: Option<f32>,
    time_step: f64,
    /// Ray-traced shadow settings; `None` leaves them off.
    rt_shadows: Option<fn() -> RtShadowSettings>,
    /// Path-tracing settings; `None` leaves path tracing off.
    path_tracing: Option<fn() -> PathTracingSettings>,
    /// God-ray settings; `None` leaves god rays off.
    god_rays: Option<GodRaySettings>,
    /// Register the scene's meshes with the RT scene by hand (the analytic
    /// scene does not go through `World`); set for the ray-traced cases
    /// whose settings do not name RT shadows or path tracing.
    manual_rt: bool,
    /// Upscale preset for the temporal reconstruction cases; `None` is native.
    upscale: Option<UpscalePreset>,
    /// Fixed sub-pixel jitter override for supersampled test captures.
    jitter: Option<[f32; 2]>,
    /// Sun azimuth/elevation change per frame, radians (moving-light cases).
    sun_step: Option<[f32; 2]>,
    /// Object index and displacement per frame (disocclusion cases).
    object_motion: Option<(usize, [f32; 3])>,
    /// Object index and fixed displacement used by ground-truth references.
    object_pin: Option<(usize, [f32; 3])>,
}

/// An RGBA8 diagnostic image with its size, as `capture_*_rgba8` returns it.
type Dump = (Vec<u8>, u32, u32);

/// What a shot captured: the last two composed frames (for consecutive-frame
/// stability), the surface attachment of the last frame, its camera position,
/// and the indirect and reflection chain outputs of the last frame when those
/// chains ran.
#[derive(Clone)]
struct Captured {
    last: Vec<u8>,
    /// Mean of the last [`MEAN_FRAMES`] frames, one value per byte of `last`'s
    /// layout (display steps 0..=255). Checks that compare colour, not noise,
    /// read this instead of one frame.
    mean_last: Vec<f32>,
    previous: Vec<u8>,
    surface: Vec<u8>,
    eye: Vec3,
    indirect: Option<Dump>,
    reflection: Option<Dump>,
    /// The scene depth buffer of the last frame: raw little-endian f32, top
    /// row first, render resolution.
    depth: Dump,
    /// Sky-view LUT of the last frame: floats, four per texel, and its size.
    sky_view: Option<(Vec<f32>, u32, u32)>,
    /// Integrated fog volume of the last frame, and the per-froxel inject output.
    fog_volume: Option<(Vec<f32>, (u32, u32, u32))>,
    fog_injected: Option<(Vec<f32>, (u32, u32, u32))>,
    /// Post-pass GPU time of the last frame, in milliseconds.
    post_ms: f32,
    /// Cloud panorama of the last frame (RGBA float, width, height), when clouds are on.
    cloud_panorama: Option<(Vec<f32>, u32, u32)>,
    /// Sky environment map of the last frame (mip 0, RGBA float, width, height), when the atmosphere is on.
    sky_env: Option<(Vec<f32>, u32, u32)>,
}

/// Fixed displacement of an object for a shot frame: a pinned reference
/// offset, or a per-frame velocity applied to the moving object.
fn object_offset(shot: &Shot, index: usize, frame: usize) -> Vec3 {
    if let Some((idx, disp)) = shot.object_pin
        && idx == index
    {
        return Vec3::from(disp);
    }
    if let Some((idx, vel)) = shot.object_motion
        && idx == index
    {
        return Vec3::from(vel) * frame as f32;
    }
    Vec3::ZERO
}

/// Place every scene object for `frame` and update its latched previous pose.
fn place_objects(objects: &mut [Object], shot: &Shot, frame: usize) {
    for (index, object) in objects.iter_mut().enumerate() {
        let transform =
            Mat4::from_translation(object_offset(shot, index, frame)) * object.base_transform;
        object.instance.set_transform(transform);
        object.instance.update(0.0);
    }
}

/// Camera position for orbit step `frame` (0-based) about `TARGET`.
fn orbit_eye(eye: [f32; 3], orbit_deg: f32, frame: usize) -> Vec3 {
    let target = Vec3::from(TARGET);
    let rel = Vec3::from(eye) - target;
    let angle = (orbit_deg * frame as f32).to_radians();
    let (sin, cos) = angle.sin_cos();
    target + Vec3::new(rel.x * cos + rel.z * sin, rel.y, -rel.x * sin + rel.z * cos)
}

fn render_shot(
    renderer: &mut Renderer,
    models: &mut ModelRenderer,
    lighting: &Lighting,
    objects: &mut [Object],
    shot: &Shot,
) -> Captured {
    renderer.set_aa_mode(shot.aa);
    renderer.set_upscale_preset(shot.upscale.unwrap_or(UpscalePreset::Native));
    renderer.set_jitter_override(shot.jitter);
    // Scene time is set per frame from the case, so the noise is deterministic.
    renderer.set_scene_time_scale(0.0);
    let settings = match shot.preset {
        Some(make) => make(),
        None => {
            let mut settings = RenderSettings::default();
            settings.shadows = shot.shadows.map(|make| make());
            settings.taa = shot.taa.clone();
            settings.tonemap = shot.tonemap;
            settings.ao = shot.indirect.ao.then(AoSettings::default);
            settings.gi = shot.indirect.gi.then(GiSettings::default);
            settings.indirect_quality = (shot.indirect.quality)();
            settings.reflections = shot.reflections.map(|make| make());
            settings.atmosphere = shot.atmosphere.map(|make| make());
            settings.fog = shot.fog.map(|make| make());
            settings.clouds = shot.clouds.map(|make| make());
            settings.ray_tracing = shot.rt_shadows.map(|make| {
                let mut rt = RayTracingSettings::default();
                rt.reflections = false;
                rt.ambient = false;
                rt.shadows = Some(make());
                rt
            });
            settings.path_tracing = shot.path_tracing.map(|make| make());
            settings.god_rays = shot.god_rays;
            settings
        }
    };
    renderer.set_render_settings(settings);
    // Put every object at this shot's starting pose with zero initial motion.
    place_objects(objects, shot, 0);
    place_objects(objects, shot, 0);
    // The analytic scene draws through ModelRenderer, not World, so register
    // its meshes with the RT scene by hand for the ray-traced shadow cases
    // (the TLAS is rebuilt per frame from these instances).
    if (shot.rt_shadows.is_some() || shot.path_tracing.is_some() || shot.manual_rt)
        && renderer.context().ray_tracing_supported()
    {
        let mut instances = Vec::new();
        if let Some(rt_scene) = renderer.ray_tracing_scene_mut() {
            for object in objects.iter_mut() {
                if object.probe.is_some() {
                    continue;
                }
                // The path-tracing cases always re-register: an earlier
                // case may have turned ray tracing off and cleared the
                // scene, leaving handles that name the old scene (the
                // shadow cases keep the cached-handle behaviour).
                if object.rt_handles.is_none() || shot.path_tracing.is_some() || shot.manual_rt {
                    object.rt_handles = Some(object.gpu.register_rt_meshes(rt_scene));
                }
                let handles = object.rt_handles.as_ref().expect("registered above");
                let model = object.gpu.model();
                for (mesh_index, handle) in handles.iter().enumerate() {
                    if let Some(handle) = handle {
                        instances.push(RtInstance {
                            mesh: *handle,
                            transform: object.instance.motion_matrices().0
                                * model.mesh_node_transform(mesh_index),
                        });
                    }
                }
            }
            rt_scene.set_instances(&instances);
        }
    }
    renderer.reset_history();

    let (azimuth, elevation, intensity) = (
        shot.sun.map_or(SUN.0, |sun| sun.0),
        shot.sun.map_or(SUN.1, |sun| sun.1),
        shot.sun_intensity.unwrap_or(SUN.2),
    );
    let lights = shot.local_lights.map(|make| make());
    renderer.set_local_lights(lights.as_deref().unwrap_or(&[]));
    let volumes = shot.fog_volumes.map(|make| make());
    renderer.set_fog_volumes(volumes.as_deref().unwrap_or(&[]));
    let mut captured = Captured {
        last: Vec::new(),
        mean_last: Vec::new(),
        previous: Vec::new(),
        surface: Vec::new(),
        eye: Vec3::from(shot.eye),
        indirect: None,
        reflection: None,
        depth: (Vec::new(), 0, 0),
        sky_view: None,
        fog_volume: None,
        fog_injected: None,
        post_ms: 0.0,
        cloud_panorama: None,
        sky_env: None,
    };
    let mut mean_sum: Vec<f32> = Vec::new();
    let mut mean_count = 0u32;
    for frame_index in 0..shot.frames {
        let eye = orbit_eye(shot.eye, shot.orbit_deg, frame_index)
            + Vec3::new(0.0, shot.eye_altitude, 0.0);
        let mut camera = Camera::default();
        camera.set_aspect(W as f32 / H as f32);
        camera.position = eye;
        let forward = (Vec3::from(TARGET) - eye).normalize();
        let pitch = if shot.look_up_deg != 0.0 {
            shot.look_up_deg.to_radians()
        } else {
            forward.y.asin()
        };
        camera.set_look(forward.z.atan2(forward.x), pitch);
        let (frame_azimuth, frame_elevation) = match shot.sun_step {
            Some(step) => (
                azimuth + step[0] * frame_index as f32,
                elevation + step[1] * frame_index as f32,
            ),
            None => (azimuth, elevation),
        };
        let mut env = LightingEnv {
            cam_pos: eye.extend(0.0).to_array(),
            ..LightingEnv::with_sun(frame_azimuth, frame_elevation, intensity)
        };
        // A lowered sun intensity is a night shot: scale the gradient sky
        // with it, or the ambient (and the fog's ambient term) stays day-lit.
        if let Some(night) = shot.sun_intensity {
            let k = night / SUN.2;
            for sky in [
                &mut env.sky_zenith,
                &mut env.sky_horizon,
                &mut env.sky_ground,
            ] {
                sky[0] *= k;
                sky[1] *= k;
                sky[2] *= k;
            }
        }
        let frame = SceneFrame {
            camera: &camera,
            lighting,
            env,
            scene_rect: None,
            ui: None,
        };
        // Place each instance for this frame and latch its previous transform,
        // as the frame loop does, so motion vectors see the real velocity.
        place_objects(objects, shot, frame_index);
        if shot.object_motion.is_some()
            && (shot.rt_shadows.is_some() || shot.path_tracing.is_some() || shot.manual_rt)
            && renderer.context().ray_tracing_supported()
        {
            let mut instances = Vec::new();
            if let Some(rt_scene) = renderer.ray_tracing_scene_mut() {
                for object in objects.iter() {
                    if object.probe.is_some() {
                        continue;
                    }
                    let Some(handles) = object.rt_handles.as_ref() else {
                        continue;
                    };
                    let model = object.gpu.model();
                    for (mesh_index, handle) in handles.iter().enumerate() {
                        if let Some(handle) = handle {
                            instances.push(RtInstance {
                                mesh: *handle,
                                transform: object.instance.motion_matrices().0
                                    * model.mesh_node_transform(mesh_index),
                            });
                        }
                    }
                }
                rt_scene.set_instances(&instances);
            }
        }
        renderer.set_scene_time(shot.time_origin + frame_index as f64 * shot.time_step);
        // An acquire can time out while other GPU work runs; retry like
        // world_check and bedframe_check instead of failing the run.
        let mut timeouts = 0;
        loop {
            match renderer.render_scene(&frame, |draw| {
                for object in objects.iter_mut() {
                    match (object.probe, shot.blend) {
                        (None, _) => {
                            models.draw_pbr(draw, &mut object.gpu, &object.instance, lighting);
                        }
                        (Some(probe), Some(chosen)) if probe == chosen => match probe {
                            BlendProbe::Quad => {
                                models.draw_pbr(draw, &mut object.gpu, &object.instance, lighting);
                            }
                            BlendProbe::Sphere => models.draw_pbr_with_opacity(
                                draw,
                                &mut object.gpu,
                                &object.instance,
                                lighting,
                                BLEND_OPACITY,
                            ),
                        },
                        _ => {}
                    }
                }
                objects.len()
            }) {
                Ok(_) => break,
                Err(dream::gfx::SurfaceError::Timeout) if timeouts < 10 => timeouts += 1,
                Err(err) => panic!("render scene frame: {err:?}"),
            }
        }
        captured.eye = eye;
        // Read back only the last MEAN_FRAMES frames: the readback is the
        // expensive part. All of them are summed; the last two are kept.
        if frame_index + MEAN_FRAMES >= shot.frames {
            let rgba = renderer.capture_rgba8().0;
            if mean_sum.len() != rgba.len() {
                mean_sum = vec![0.0; rgba.len()];
            }
            for (sum, &v) in mean_sum.iter_mut().zip(&rgba) {
                *sum += f32::from(v);
            }
            mean_count += 1;
            if frame_index + 2 >= shot.frames {
                captured.previous = std::mem::take(&mut captured.last);
                captured.last = rgba;
            }
        }
    }
    captured.mean_last = mean_sum
        .iter()
        .map(|sum| sum / mean_count.max(1) as f32)
        .collect();
    captured.surface = renderer.capture_surface_rgba8().0;
    captured.depth = renderer.capture_depth_f32();
    if shot.atmosphere.is_some() {
        captured.sky_view = Some(renderer.capture_sky_view_rgba16f());
        captured.sky_env = Some(renderer.capture_sky_env_rgba16f());
    }
    if shot.fog.is_some() {
        captured.fog_volume = renderer.capture_fog_volume();
        captured.fog_injected = renderer.capture_fog_injected();
    }
    if shot.clouds.is_some() {
        captured.cloud_panorama = renderer.capture_cloud_panorama();
    }
    captured.post_ms = renderer.post_gpu_ms();
    if shot.indirect.ao || shot.indirect.gi || shot.path_tracing.is_some() {
        captured.indirect = Some(renderer.capture_indirect_rgba8());
    }
    if shot.reflections.is_some() {
        captured.reflection = Some(renderer.capture_reflection_rgba8());
    }
    captured
}

/// Fraction of pixels whose mean RGB is more than 10% below the same pixel of
/// `base`: a count of the shadow edges and interiors a case added.
fn darker_fraction(shadowed: &[u8], base: &[u8]) -> f64 {
    let mut darker = 0u64;
    let mut total = 0u64;
    for (a, b) in shadowed
        .as_chunks::<4>()
        .0
        .iter()
        .zip(base.as_chunks::<4>().0)
    {
        let lum_a = (u32::from(a[0]) + u32::from(a[1]) + u32::from(a[2])) as f32 / 3.0;
        let lum_b = (u32::from(b[0]) + u32::from(b[1]) + u32::from(b[2])) as f32 / 3.0;
        if lum_a < 0.9 * lum_b {
            darker += 1;
        }
        total += 1;
    }
    darker as f64 / total.max(1) as f64
}

/// Per-channel mean of `shadowed` and of `base` over the pixels that are not
/// darker than `base` by more than 10%, as the difference of the two means.
/// The mask comes from `shadowed`, so the same pixels are averaged in both.
fn non_darker_mean_diff(shadowed: &[u8], base: &[u8]) -> ([f64; 3], u64) {
    let mut sum_a = [0f64; 3];
    let mut sum_b = [0f64; 3];
    let mut count = 0u64;
    for (a, b) in shadowed
        .as_chunks::<4>()
        .0
        .iter()
        .zip(base.as_chunks::<4>().0)
    {
        let lum_a = (u32::from(a[0]) + u32::from(a[1]) + u32::from(a[2])) as f32 / 3.0;
        let lum_b = (u32::from(b[0]) + u32::from(b[1]) + u32::from(b[2])) as f32 / 3.0;
        if lum_a < 0.9 * lum_b {
            continue;
        }
        for c in 0..3 {
            sum_a[c] += f64::from(a[c]);
            sum_b[c] += f64::from(b[c]);
        }
        count += 1;
    }
    let n = count.max(1) as f64;
    (
        [
            sum_a[0] / n - sum_b[0] / n,
            sum_a[1] / n - sum_b[1] / n,
            sum_a[2] / n - sum_b[2] / n,
        ],
        count,
    )
}

/// Mean absolute per-channel difference between two RGBA8 images.
fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    let mut sum = 0u64;
    let mut count = 0u64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            sum += u64::from(pa[c].abs_diff(pb[c]));
            count += 1;
        }
    }
    sum as f64 / count.max(1) as f64
}

/// Mean of R, G, B and the share of pixels taken by the most common RGB value.
fn stats(rgba: &[u8]) -> ([f64; 3], f64) {
    let mut sum = [0u64; 3];
    let mut counts: HashMap<[u8; 3], u64> = HashMap::new();
    let mut total = 0u64;
    for px in rgba.as_chunks::<4>().0 {
        for (channel, value) in sum.iter_mut().zip(px) {
            *channel += u64::from(*value);
        }
        *counts.entry([px[0], px[1], px[2]]).or_default() += 1;
        total += 1;
    }
    let total = total.max(1) as f64;
    let mean = sum.map(|s| s as f64 / total);
    let top = counts.values().copied().max().unwrap_or(0) as f64 / total;
    (mean, top)
}

/// Mean absolute luma difference between horizontally adjacent pixels in the
/// crop: a blur and sharpness proxy (higher is crisper).
fn edge_energy(rgba: &[u8]) -> f64 {
    let (x0, y0, cw, ch) = CROP;
    let luma = |x: u32, y: u32| {
        let i = ((y * W + x) * 4) as usize;
        0.2126 * f64::from(rgba[i])
            + 0.7152 * f64::from(rgba[i + 1])
            + 0.0722 * f64::from(rgba[i + 2])
    };
    let mut sum = 0.0;
    let mut count = 0u64;
    for y in y0..y0 + ch {
        for x in x0..x0 + cw - 1 {
            sum += (luma(x + 1, y) - luma(x, y)).abs();
            count += 1;
        }
    }
    sum / count.max(1) as f64
}

/// The crop region, upscaled by `CROP_SCALE` with nearest-neighbour sampling.
fn crop_upscaled(rgba: &[u8]) -> Vec<u8> {
    let (x0, y0, cw, ch) = CROP;
    let (ow, oh) = (cw * CROP_SCALE, ch * CROP_SCALE);
    let mut out = vec![0u8; (ow * oh * 4) as usize];
    for oy in 0..oh {
        for ox in 0..ow {
            let sx = x0 + ox / CROP_SCALE;
            let sy = y0 + oy / CROP_SCALE;
            let src = ((sy * W + sx) * 4) as usize;
            let dst = ((oy * ow + ox) * 4) as usize;
            out[dst..dst + 4].copy_from_slice(&rgba[src..src + 4]);
        }
    }
    out
}

/// Write one PNG and print its path and mean colour. Returns the single-colour
/// share so the caller can judge the composed frame.
fn save(path: &Path, rgba: &[u8]) -> Option<f64> {
    if let Err(error) = dream::png::write(path, W, H, rgba) {
        eprintln!("failed to write {}: {error}", path.display());
        return None;
    }
    let (mean, top) = stats(rgba);
    println!(
        "saved {} mean=({:.1}, {:.1}, {:.1})",
        path.display(),
        mean[0],
        mean[1],
        mean[2]
    );
    Some(top)
}

fn save_crop(path: &Path, rgba: &[u8]) {
    let (_, _, cw, ch) = CROP;
    let (ow, oh) = (cw * CROP_SCALE, ch * CROP_SCALE);
    let scaled = crop_upscaled(rgba);
    if let Err(error) = dream::png::write(path, ow, oh, &scaled) {
        eprintln!("failed to write {}: {error}", path.display());
    }
}

/// Local lights of the night cases, by case name (as `preset_for`).
fn lights_for(name: &str) -> Option<fn() -> Vec<LocalLight>> {
    match name {
        "local_lights" | "rt_shadows_local" | "fog_volumes_night" | "pt_realtime_night"
        | "drr_night_perf" => Some(local_lights_case),
        _ => None,
    }
}

fn rt_sun_hard() -> RtShadowSettings {
    RtShadowSettings::low()
}

fn rt_sun_soft() -> RtShadowSettings {
    let mut settings = RtShadowSettings::low();
    settings.sun_angular_radius_deg = 1.5;
    settings.soft_samples = 4;
    settings.local_lights = false;
    settings
}

fn rt_local() -> RtShadowSettings {
    let mut settings = RtShadowSettings::medium();
    settings.sun = false;
    settings.local_lights = true;
    settings.max_local_shadow_rays = 4;
    settings.soft_samples = 2;
    settings
}

/// Ray-traced shadow settings of the `rt_shadows_*` cases, by case name.
fn rt_shadows_for(name: &str) -> Option<fn() -> RtShadowSettings> {
    match name {
        "rt_shadows_sun_hard" => Some(rt_sun_hard),
        "rt_shadows_sun_soft" => Some(rt_sun_soft),
        "rt_shadows_local" => Some(rt_local),
        "god_rays_rt_sun" => Some(rt_sun_hard),
        _ => None,
    }
}

/// Sun intensity of the night cases, by case name.
fn sun_intensity_for(name: &str) -> Option<f32> {
    match name {
        "local_lights" | "local_lights_off" | "rt_shadows_local" | "fog_volumes_night"
        | "pt_realtime_night" | "drr_night_perf" => Some(0.05),
        _ => None,
    }
}

/// Local fog volumes of the volume cases, by case name.
fn volumes_for(name: &str) -> Option<fn() -> Vec<FogVolume>> {
    match name {
        "fog_volumes" => Some(fog_volumes_case),
        "fog_volumes_night" => Some(fog_volumes_night_case),
        _ => None,
    }
}

/// The `fog_volumes` case volumes: a box of dense smoke over the mirror
/// floor, a sphere of glowing emissive haze, and an ellipsoid mist pool
/// with animated noise in the foreground.
fn fog_volumes_case() -> Vec<FogVolume> {
    let mut smoke = FogVolume::boxed(Vec3::new(4.0, 1.1, 1.2), Vec3::new(3.0, 1.1, 2.4));
    smoke.density = 0.35;
    smoke.edge_falloff = 0.25;
    smoke.noise_strength = 0.35;
    smoke.noise_scale = 2.5;
    smoke.noise_speed = [0.7, 0.0, 0.2];
    let mut glow = FogVolume::sphere(Vec3::new(-3.2, 1.6, -1.5), 1.7);
    glow.density = 0.16;
    glow.albedo = [0.9, 0.6, 0.4];
    glow.emission = [0.9, 0.3, 0.08];
    glow.edge_falloff = 0.45;
    let mut pool = FogVolume::ellipsoid(Vec3::new(0.5, 0.55, 2.2), Vec3::new(3.0, 0.55, 1.4));
    pool.density = 0.4;
    pool.edge_falloff = 0.4;
    pool.noise_strength = 0.75;
    pool.noise_scale = 1.6;
    pool.noise_speed = [3.0, 0.0, 1.0];
    pool.height_falloff = 0.8;
    vec![smoke, glow, pool]
}

/// Global fog of the `fog_volumes` case: thin, so the local volumes carry
/// the image, with strong sun scatter for shafts through them.
fn fog_volumes_fog() -> FogSettings {
    let mut settings = FogSettings::medium();
    settings.density = 0.007;
    settings.sun_scatter = 2.0;
    settings
}

/// The `fog_volumes_night` case volumes: the local-lights rig inside a
/// large smoky box, a cyan emissive sphere and a low noisy pool.
fn fog_volumes_night_case() -> Vec<FogVolume> {
    let mut room = FogVolume::boxed(Vec3::new(0.0, 1.4, 0.0), Vec3::new(4.5, 1.4, 3.0));
    room.density = 0.1;
    room.edge_falloff = 0.3;
    room.noise_strength = 0.4;
    room.noise_scale = 3.0;
    room.noise_speed = [0.5, 0.0, 0.3];
    let mut glow = FogVolume::sphere(Vec3::new(-4.0, 1.8, -2.0), 1.5);
    glow.density = 0.08;
    glow.albedo = [0.4, 0.7, 0.9];
    glow.emission = [0.05, 0.3, 0.45];
    glow.edge_falloff = 0.4;
    let mut pool = FogVolume::ellipsoid(Vec3::new(2.0, 0.6, 1.5), Vec3::new(2.5, 0.7, 1.6));
    pool.density = 0.25;
    pool.edge_falloff = 0.4;
    pool.noise_strength = 0.6;
    pool.noise_scale = 1.8;
    pool.noise_speed = [0.8, 0.0, 0.3];
    vec![room, glow, pool]
}

/// The `local_lights` case lights: 64 coloured points in a grid over the
/// scene plus four spots aimed at landmarks (white cube, red wall, the
/// sphere row, green wall) so cones read in the fog.
fn local_lights_case() -> Vec<LocalLight> {
    const COLOURS: [[f32; 3]; 4] = [
        [1.0, 0.22, 0.15],
        [0.25, 1.0, 0.4],
        [0.3, 0.45, 1.0],
        [1.0, 0.75, 0.25],
    ];
    let mut lights = Vec::with_capacity(68);
    for i in 0..64u32 {
        let x = -7.0 + (i % 8) as f32 * 2.0;
        let z = -3.5 + (i / 8) as f32 * 1.0;
        let mut light =
            LocalLight::point(Vec3::new(x, 1.4, z), COLOURS[(i % 4) as usize], 5.5, 7.0);
        light.source_radius = 0.25;
        lights.push(light);
    }
    let spot = |from: Vec3, to: Vec3, color: [f32; 3], intensity: f32, range: f32| {
        let mut light = LocalLight::spot(
            from,
            (to - from).normalize(),
            color,
            intensity,
            range,
            0.24,
            0.48,
        );
        light.source_radius = 0.4;
        light
    };
    lights.push(spot(
        Vec3::new(3.5, 4.2, 1.5),
        Vec3::new(3.5, 0.5, 0.0),
        [1.0, 0.9, 0.75],
        24.0,
        12.0,
    ));
    lights.push(spot(
        Vec3::new(-5.2, 3.8, 0.5),
        Vec3::new(-5.2, 1.2, -2.6),
        [1.0, 0.3, 0.2],
        20.0,
        12.0,
    ));
    lights.push(spot(
        Vec3::new(-1.0, 4.5, 2.5),
        Vec3::new(0.0, 0.5, -0.5),
        [0.5, 0.7, 1.0],
        22.0,
        14.0,
    ));
    lights.push(spot(
        Vec3::new(4.2, 3.6, 0.8),
        Vec3::new(4.2, 1.25, -2.4),
        [0.3, 1.0, 0.45],
        20.0,
        12.0,
    ));
    lights
}

fn upscale_for(name: &str) -> Option<UpscalePreset> {
    match name {
        "dsr_quality" | "dsr_pt_quality" | "pt_fsr_quality" | "drr_quality" | "dsr_slow"
        | "dsr_disocc" | "dsr_sun" | "fsr_slow" | "fsr_disocc" | "fsr_sun" | "fsr_quality"
        | "fsr_motion" => Some(UpscalePreset::Quality),
        "dsr_perf" | "pt_fsr_perf" | "drr_perf" | "dsr_slow_perf" | "dsr_disocc_perf"
        | "dsr_sun_perf" | "fsr_slow_perf" | "fsr_disocc_perf" | "fsr_sun_perf"
        | "drr_night_perf" | "fsr_perf" | "fsr_motion_perf" | "dsr_motion_perf"
        | "drr_motion_perf" | "drr_slow" | "drr_disocc" | "drr_sun" | "pt_fsr_slow"
        | "pt_fsr_disocc" | "pt_fsr_sun" => Some(UpscalePreset::Performance),
        "dsr_ultra" | "drr_ultra" | "fsr_ultra" | "pt_fsr_ultra" | "fsr_motion_ultra"
        | "dsr_motion_ultra" | "drr_motion_ultra" | "dsr_slow_ultra" | "dsr_disocc_ultra"
        | "dsr_sun_ultra" | "fsr_slow_ultra" | "fsr_disocc_ultra" | "fsr_sun_ultra" => {
            Some(UpscalePreset::UltraPerformance)
        }
        _ => None,
    }
}

fn is_disocclusion_case(name: &str) -> bool {
    matches!(
        name,
        "taa_disocc"
            | "fsr_disocc"
            | "fsr_disocc_perf"
            | "fsr_disocc_ultra"
            | "dsr_disocc"
            | "dsr_disocc_perf"
            | "dsr_disocc_ultra"
            | "drr_disocc"
            | "pt_fsr_disocc"
    )
}

fn is_moving_sun_case(name: &str) -> bool {
    matches!(
        name,
        "taa_sun"
            | "fsr_sun"
            | "fsr_sun_perf"
            | "fsr_sun_ultra"
            | "dsr_sun"
            | "dsr_sun_perf"
            | "dsr_sun_ultra"
            | "drr_sun"
            | "pt_fsr_sun"
    )
}

fn shot_of(case: &Case) -> Shot {
    Shot {
        preset: preset_for(case.name),
        blend: blend_probe_for(case.name),
        eye: EYE,
        orbit_deg: case.orbit_deg,
        frames: case.frames,
        aa: case.aa,
        taa: (case.taa)(),
        shadows: case.shadows,
        tonemap: case.tonemap,
        indirect: case.indirect,
        reflections: case.reflections,
        atmosphere: case.atmosphere,
        fog: case.fog,
        clouds: case.clouds,
        time_origin: case.time_origin,
        look_up_deg: case.look_up_deg,
        eye_altitude: case.eye_altitude,
        sun: case.sun,
        local_lights: lights_for(case.name),
        fog_volumes: volumes_for(case.name),
        sun_intensity: sun_intensity_for(case.name),
        time_step: case.time_step,
        rt_shadows: rt_shadows_for(case.name),
        path_tracing: path_tracing_for(case.name),
        god_rays: god_rays_for(case.name),
        manual_rt: case.name == "pt_rt",
        upscale: upscale_for(case.name),
        jitter: None,
        sun_step: is_moving_sun_case(case.name).then_some(SUN_STEP),
        object_motion: is_disocclusion_case(case.name).then_some((DISOCC_OBJECT, DISOCC_VELOCITY)),
        object_pin: None,
    }
}

/// God-ray settings of the `god_rays_*` cases, by case name.
fn god_rays_for(name: &str) -> Option<GodRaySettings> {
    match name {
        "god_rays_screen" => Some(GodRaySettings::screen_space()),
        "god_rays_volumetric" => Some(GodRaySettings::volumetric()),
        "god_rays_rt_sun" => Some(GodRaySettings::screen_space()),
        _ => None,
    }
}

fn pt_realtime() -> PathTracingSettings {
    PathTracingSettings::default()
}

fn pt_realtime_night() -> PathTracingSettings {
    PathTracingSettings::default()
}

fn pt_reference() -> PathTracingSettings {
    let mut settings = PathTracingSettings::high();
    settings.mode = PathTracingMode::Reference { max_samples: 256 };
    settings
}

fn pt_cost_b1_s05() -> PathTracingSettings {
    let mut s = PathTracingSettings::default();
    s.max_bounces = 1;
    s
}
fn pt_cost_b3_s05() -> PathTracingSettings {
    PathTracingSettings::default()
}
fn pt_cost_b5_s05() -> PathTracingSettings {
    let mut s = PathTracingSettings::default();
    s.max_bounces = 5;
    s
}
fn pt_cost_b1_s10() -> PathTracingSettings {
    let mut s = pt_cost_b1_s05();
    s.resolution_scale = 1.0;
    s
}
fn pt_cost_b3_s10() -> PathTracingSettings {
    let mut s = PathTracingSettings::default();
    s.resolution_scale = 1.0;
    s
}
fn pt_cost_b5_s10() -> PathTracingSettings {
    let mut s = pt_cost_b5_s05();
    s.resolution_scale = 1.0;
    s
}

/// Path-tracing settings of the `pt_*` cases, by case name (as `preset_for`).
fn path_tracing_for(name: &str) -> Option<fn() -> PathTracingSettings> {
    match name {
        "pt_realtime" | "pt_fsr_quality" | "dsr_pt_quality" | "drr_quality" | "pt_fsr_perf"
        | "drr_perf" | "drr_ultra" | "drr_motion" | "drr_motion_perf" | "drr_motion_ultra"
        | "pt_fsr_ultra" | "drr_slow" | "pt_fsr_slow" | "drr_disocc" | "pt_fsr_disocc"
        | "drr_sun" | "pt_fsr_sun" => Some(pt_realtime),
        "pt_realtime_night" | "drr_night_perf" => Some(pt_realtime_night),
        "pt_reference" => Some(pt_reference),
        _ => None,
    }
}

/// The `pt_rt` comparison preset: the same view with the ray-traced
/// one-bounce indirect passes path tracing supersedes.
fn pt_rt_preset() -> RenderSettings {
    let mut settings = RenderSettings::medium();
    // Match the path-traced cases: no clouds, fog or occlusion data, so
    // the comparison isolates the indirect-light estimator.
    settings.clouds = None;
    settings.fog = None;
    settings.occlusion = None;
    settings.ao = Some(AoSettings::default());
    settings.gi = Some(GiSettings::default());
    settings.indirect_quality = IndirectQuality::high();
    settings.reflections = Some(ReflectionSettings::high());
    settings.ray_tracing = Some(RayTracingSettings::default());
    settings.path_tracing = None;
    settings
}

/// Camera used by the still cases: the same look-at as `render_shot`.
fn camera_at(eye: Vec3) -> Camera {
    let mut camera = Camera::default();
    camera.set_aspect(W as f32 / H as f32);
    camera.position = eye;
    let forward = (Vec3::from(TARGET) - eye).normalize();
    camera.set_look(forward.z.atan2(forward.x), forward.y.asin());
    camera
}

/// Pixel box (x0, y0, x1, y1), top row first, of an axis-aligned box.
fn screen_box(eye: Vec3, centre: Vec3, half: Vec3) -> (u32, u32, u32, u32) {
    let vp = camera_at(eye).view_projection();
    let mut bounds = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for corner in 0..8u32 {
        let sign = |bit: u32| if corner & bit != 0 { 1.0 } else { -1.0 };
        let p = centre + half * Vec3::new(sign(1), sign(2), sign(4));
        let ndc = vp.project_point3(p);
        let x = (ndc.x * 0.5 + 0.5) * W as f32;
        let y = (1.0 - (ndc.y * 0.5 + 0.5)) * H as f32;
        bounds = [
            bounds[0].min(x),
            bounds[1].min(y),
            bounds[2].max(x),
            bounds[3].max(y),
        ];
    }
    let clamp = |v: f32, max: u32| v.clamp(0.0, max as f32 - 1.0) as u32;
    (
        clamp(bounds[0], W),
        clamp(bounds[1], H),
        clamp(bounds[2], W),
        clamp(bounds[3], H),
    )
}

/// Mean of R minus G over the pixels of `rgba` inside the box.
fn mean_red_minus_green(rgba: &[u8], (x0, y0, x1, y1): (u32, u32, u32, u32)) -> f64 {
    let mut sum = 0f64;
    let mut count = 0u64;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let i = ((y * W + x) * 4) as usize;
            sum += f64::from(rgba[i]) - f64::from(rgba[i + 1]);
            count += 1;
        }
    }
    sum / count.max(1) as f64
}

/// Fraction of pixels whose mean RGB is more than `by` below the same pixel of
/// `base`.
fn darker_fraction_by(shadowed: &[u8], base: &[u8], by: f32) -> f64 {
    let mut darker = 0u64;
    let mut total = 0u64;
    for (a, b) in shadowed
        .as_chunks::<4>()
        .0
        .iter()
        .zip(base.as_chunks::<4>().0)
    {
        let lum_a = (u32::from(a[0]) + u32::from(a[1]) + u32::from(a[2])) as f32 / 3.0;
        let lum_b = (u32::from(b[0]) + u32::from(b[1]) + u32::from(b[2])) as f32 / 3.0;
        if lum_a < (1.0 - by) * lum_b {
            darker += 1;
        }
        total += 1;
    }
    darker as f64 / total.max(1) as f64
}

/// The reference camera for `eye`, with the readback row order `top_first`.
fn make_view(eye: Vec3, size: (u32, u32), top_first: bool) -> View {
    let camera = camera_at(eye);
    View::new(
        camera.view_projection(),
        eye.as_dvec3(),
        size,
        camera.clip_planes(),
        top_first,
    )
}

/// Share of probe pixels (a grid of 16 texels) where the reference primary hit
/// and the depth buffer disagree: sky versus surface, a hit that does not
/// project back to its pixel, or linear depth off by more than 1% (plus 5 mm).
fn depth_mismatch(scene: &Scene, eye: Vec3, depth: &Dump, top_first: bool) -> f64 {
    let (bytes, w, h) = depth;
    let view = make_view(eye, (*w, *h), top_first);
    let (mut bad, mut total) = (0u64, 0u64);
    for y in (0..*h).step_by(16) {
        for x in (0..*w).step_by(16) {
            let (fx, fy) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
            let i = ((y * w + x) * 4) as usize;
            let d = f64::from(f32::from_le_bytes([
                bytes[i],
                bytes[i + 1],
                bytes[i + 2],
                bytes[i + 3],
            ]));
            let sky = d >= 0.99999;
            let wrong = match scene.trace(view.pixel_ray(fx, fy), f64::INFINITY) {
                None => !sky,
                Some(_) if sky => true,
                Some(hit) => {
                    let (px, py, l_ref) = view
                        .project(hit.position)
                        .expect("reference hit is in front of the eye");
                    let projects_back = (px - fx).abs() + (py - fy).abs() < 0.05;
                    let l_gpu = linear_depth(d, view.near, view.far);
                    !projects_back || (l_ref - l_gpu).abs() > 0.01 * l_ref + 0.005
                }
            };
            bad += u64::from(wrong);
            total += 1;
        }
    }
    bad as f64 / total.max(1) as f64
}

/// Sample count, GPU and reference sums and absolute error of one category.
#[derive(Default, Clone, Copy)]
struct Acc {
    n: u64,
    gpu: f64,
    reference: f64,
    signed: f64,
    abs: f64,
}

impl Acc {
    fn add(&mut self, gpu: f64, reference: f64) {
        self.n += 1;
        self.gpu += gpu;
        self.reference += reference;
        self.signed += gpu - reference;
        self.abs += (gpu - reference).abs();
    }
}

/// The reference primary hit at texel `(x, y)` of a readback of `size`.
fn primary_at(scene: &Scene, view: &View, size: (u32, u32), x: i64, y: i64) -> Option<Hit> {
    if x < 0 || y < 0 || x >= i64::from(size.0) || y >= i64::from(size.1) {
        return None;
    }
    let (fx, fy) = view.texel_to_pixel(x as u32, y as u32, size);
    scene.trace(view.pixel_ray(fx, fy), f64::INFINITY)
}

/// True when the reference surface at `(x, y)` continues to its neighbours
/// `EDGE_TEXELS` away: same object, and no sky beside it.
fn interior(scene: &Scene, view: &View, size: (u32, u32), centre: &Hit, x: i64, y: i64) -> bool {
    [(-1, 0), (1, 0), (0, -1), (0, 1)]
        .into_iter()
        .all(|(dx, dy)| {
            let (nx, ny) = (x + dx * EDGE_TEXELS, y + dy * EDGE_TEXELS);
            primary_at(scene, view, size, nx, ny)
                .is_some_and(|neighbour| neighbour.object_index == centre.object_index)
        })
}

/// CPU agreement check for the hard RT sun shadows: at each sampled interior
/// pixel the analytic scene casts the sun shadow ray from the reference hit
/// (offset along the normal like the GPU bias), and the GPU pixel is called
/// lit when it keeps at least 75% of the unshadowed (`base`) luminance. At
/// least 2000 samples and 98% agreement are required.
fn check_rt_sun_shadow(
    scene: &Scene,
    view: &View,
    composed: &[u8],
    lit_ref: &[u8],
    sun_dir: Vec3,
) -> bool {
    let sun = glam::DVec3::new(
        f64::from(sun_dir.x),
        f64::from(sun_dir.y),
        f64::from(sun_dir.z),
    )
    .normalize();
    let eye = view.eye;
    let lum = |rgba: &[u8], x: u32, y: u32| -> f64 {
        let i = ((y * W + x) * 4) as usize;
        (f64::from(rgba[i]) + f64::from(rgba[i + 1]) + f64::from(rgba[i + 2])) / 3.0
    };
    let (mut count, mut agree, mut lit_count) = (0u64, 0u64, 0u64);
    for y in (0..H).step_by(6) {
        for x in (0..W).step_by(6) {
            let Some(hit) = primary_at(scene, view, (W, H), i64::from(x), i64::from(y)) else {
                continue;
            };
            if !interior(scene, view, (W, H), &hit, i64::from(x), i64::from(y)) {
                continue;
            }
            if hit.normal.dot(sun) < 0.25 {
                continue;
            }
            let base_lum = lum(lit_ref, x, y);
            if base_lum < 8.0 {
                continue;
            }
            let bias = 0.02 + 0.001 * (hit.position - eye).length();
            let origin = hit.position + hit.normal * bias;
            let cpu_lit = scene
                .trace(reference::Ray { origin, dir: sun }, f64::INFINITY)
                .is_none();
            let gpu_lit = lum(composed, x, y) / base_lum >= 0.75;
            count += 1;
            lit_count += u64::from(cpu_lit);
            agree += u64::from(gpu_lit == cpu_lit);
        }
    }
    let pct = agree as f64 / count.max(1) as f64 * 100.0;
    println!(
        "rt_shadows_sun_hard: CPU agreement {pct:.2}% over {count} samples \
         ({lit_count} lit, {} shadowed)",
        count - lit_count
    );
    count >= 2000 && pct >= 98.0
}

/// Compares the GPU ambient visibility (alpha of the indirect dump) with the
/// reference on a grid of working texels, per surface category, and writes the
/// reference as `ao_reference.png`. Returns false when a bound is exceeded.
fn check_ao(scene: &Scene, view: &View, ao: &Dump, out: &Path) -> bool {
    let (rgba, w, h) = ao;
    let size = (*w, *h);
    let radius = f64::from(AoSettings::default().radius);
    let mut cats = [Acc::default(); 6];
    let mut seen_cats = [Acc::default(); 6];
    let mut seen_all = Acc::default();
    let mut all = Acc::default();
    let mut reference_img = vec![0u8; (*w * *h * 4) as usize];
    for px in reference_img.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    for y in (0..*h).step_by(AO_GRID_STEP as usize) {
        for x in (0..*w).step_by(AO_GRID_STEP as usize) {
            let (xi, yi) = (i64::from(x), i64::from(y));
            let Some(centre) = primary_at(scene, view, size, xi, yi) else {
                continue;
            };
            if !interior(scene, view, size, &centre, xi, yi) {
                continue;
            }
            let reference = ao_visibility(scene, centre.position, centre.normal, radius, None);
            let reference_seen = ao_visibility(
                scene,
                centre.position,
                centre.normal,
                radius,
                Some(view.eye),
            );
            let gpu = f64::from(rgba[((y * w + x) * 4) as usize + 3]) / 255.0;
            cats[scene.category(&centre) as usize].add(gpu, reference);
            seen_cats[scene.category(&centre) as usize].add(gpu, reference_seen);
            seen_all.add(gpu, reference_seen);
            all.add(gpu, reference);
            let grey = (reference * 255.0 + 0.5) as u8;
            for by in 0..AO_GRID_STEP.min(*h - y) {
                for bx in 0..AO_GRID_STEP.min(*w - x) {
                    let j = (((y + by) * w + x + bx) * 4) as usize;
                    reference_img[j..j + 3].fill(grey);
                }
            }
        }
    }
    save_dump(out, &(reference_img, *w, *h));
    println!(
        "ao reference ({} samples, every {AO_GRID_STEP} texels):",
        all.n
    );
    println!("  category         n    gpu    ref  signed    mae   seen-ref  signed    mae");
    let mut ok = true;
    for category in Category::ALL {
        let acc = cats[category as usize];
        if acc.n == 0 {
            continue;
        }
        let n = acc.n as f64;
        let seen = seen_cats[category as usize];
        println!(
            "  {:<14} {:>5}  {:.3}  {:.3}  {:+.3}  {:.3}   {:.3}  {:+.3}  {:.3}",
            category.label(),
            acc.n,
            acc.gpu / n,
            acc.reference / n,
            acc.signed / n,
            acc.abs / n,
            seen.reference / n,
            seen.signed / n,
            seen.abs / n
        );
        // Sphere lower halves: the full reference counts the ground under the
        // sphere, which no screen-space method sees. Gate on the visible reference.
        let (gated_signed, gated_n) = if category == Category::SphereLower {
            (seen.signed / n, seen.n)
        } else {
            (acc.signed / n, acc.n)
        };
        if gated_n >= AO_MIN_SAMPLES && gated_signed.abs() > ao_bound(category) {
            eprintln!(
                "ao: {} mean signed error {:+.3} exceeds {}",
                category.label(),
                gated_signed,
                ao_bound(category)
            );
            ok = false;
        }
    }
    let mae = all.abs / all.n.max(1) as f64;
    println!(
        "  all              {:>5}  mae {mae:.3}   seen-ref mae {:.3}",
        all.n,
        seen_all.abs / seen_all.n.max(1) as f64
    );
    if mae >= AO_MAX_MAE {
        eprintln!("ao: overall mean absolute error {mae:.3} is not below {AO_MAX_MAE}");
        ok = false;
    }
    ok
}

/// Display sRGB byte to linear light.
fn srgb_linear(byte: u8) -> f64 {
    let c = f64::from(byte) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Undoes the readback's Reinhard curve (`v / (1 + v)`) on one 8-bit channel.
fn reinhard_inverse(byte: u8) -> f64 {
    let c = (f64::from(byte) / 255.0).min(0.999);
    c / (1.0 - c)
}

/// Linear light to 8-bit sRGB steps.
fn srgb_steps(linear: f64) -> f64 {
    let v = linear.clamp(0.0, 1.0);
    let encoded = if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    encoded * 255.0
}

/// Checks the reflection output over the large mirror floor against the
/// reference mirror ray. Expected hits (visible on screen) must have confidence
/// above `REFL_HIT_CONF` and a colour near the frame at the hit; expected misses
/// (sky, off-screen or hidden hits) must have confidence below `REFL_MISS_CONF`.
/// Writes `refl_reference.png`. Returns false when a bound is exceeded.
fn check_reflections(scene: &Scene, view: &View, refl: &Dump, frame: &[u8], out: &Path) -> bool {
    let (rgba, w, h) = refl;
    let size = (*w, *h);
    let mirror = scene.index_of(MIRROR_FLOOR);
    let mut reference_img = vec![40u8; (*w * *h * 4) as usize];
    for px in reference_img.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    let (mut hits, mut hits_confident, mut colour_err) = (0u64, 0u64, 0f64);
    let (mut misses, mut misses_low) = (0u64, 0u64);
    // End-to-end composition: the patch pixel's frame colour against the frame
    // colour at the reflected hit, times the mirror's F0, in linear light.
    let f0 = f64::from(scene.item(mirror).base_color[0]);
    let mut composition_err = 0f64;
    let mut composition_n = 0u64;
    let mut composition_signed = 0f64;
    for y in (0..*h).step_by(REFL_GRID_STEP as usize) {
        for x in (0..*w).step_by(REFL_GRID_STEP as usize) {
            let Some(primary) = primary_at(scene, view, size, i64::from(x), i64::from(y)) else {
                continue;
            };
            if primary.object_index != mirror {
                continue;
            }
            let (fx, fy) = view.texel_to_pixel(x, y, size);
            let ray: Ray = view.pixel_ray(fx, fy);
            let i = ((y * w + x) * 4) as usize;
            let confidence = f64::from(rgba[i + 3]) / 255.0;
            let target: Option<Hit> = mirror_reflection(scene, ray, &primary).filter(|target| {
                view.project(target.position).is_some_and(|(px, py, _)| {
                    view.on_screen(px, py) && scene.visible_from(view.eye, target.position)
                })
            });
            let colour = match target {
                Some(target) => {
                    let (px, py, _) = view.project(target.position).expect("projected");
                    let fi = (py as usize * view.width as usize + px as usize) * 4;
                    hits += 1;
                    if confidence > REFL_HIT_CONF {
                        hits_confident += 1;
                    }
                    // Both sides in display space: the readback's Reinhard curve
                    // is undone and the radiance sRGB-encoded, as the frame is.
                    let err: f64 = (0..3)
                        .map(|c| {
                            let gpu = srgb_steps(reinhard_inverse(rgba[i + c]));
                            (gpu - f64::from(frame[fi + c])).abs()
                        })
                        .sum();
                    colour_err += err / 3.0;
                    let patch = ((fy as usize) * view.width as usize + fx as usize) * 4;
                    let diffs: Vec<f64> = (0..3)
                        .map(|c| {
                            let hit_lin = srgb_linear(frame[fi + c]) * f0;
                            srgb_steps(hit_lin) - f64::from(frame[patch + c])
                        })
                        .collect();
                    composition_err += diffs.iter().map(|d| d.abs()).sum::<f64>() / 3.0;
                    composition_signed += diffs.iter().sum::<f64>() / 3.0;
                    composition_n += 1;
                    [0u8, 255, 0]
                }
                None => {
                    misses += 1;
                    if confidence < REFL_MISS_CONF {
                        misses_low += 1;
                    }
                    [0u8, 0, 0]
                }
            };
            for by in 0..REFL_GRID_STEP.min(*h - y) {
                for bx in 0..REFL_GRID_STEP.min(*w - x) {
                    let j = (((y + by) * w + x + bx) * 4) as usize;
                    reference_img[j..j + 3].copy_from_slice(&colour);
                }
            }
        }
    }
    save_dump(out, &(reference_img, *w, *h));
    let hit_fraction = hits_confident as f64 / hits.max(1) as f64;
    let mean_colour = colour_err / hits.max(1) as f64;
    let miss_fraction = misses_low as f64 / misses.max(1) as f64;
    println!(
        "refl reference: expected hits {hits}: confidence > {REFL_HIT_CONF} in {:.1}%, mean abs RGB error {mean_colour:.2}/255 vs frame at hit",
        hit_fraction * 100.0
    );
    println!(
        "refl reference: expected misses {misses}: confidence < {REFL_MISS_CONF} in {:.1}%",
        miss_fraction * 100.0
    );
    let composition = composition_err / composition_n.max(1) as f64;
    println!(
        "refl composition: patch pixel vs hit pixel x F0 {f0:.2} over {composition_n} expected hits: mean abs error {composition:.2}/255, signed (patch minus predicted) {:+.2}",
        composition_signed / composition_n.max(1) as f64
    );
    let mut ok = true;
    if composition_n == 0 {
        eprintln!("refl: no expected hits to check the composition on");
        ok = false;
    }
    if hits == 0 || hit_fraction < REFL_MIN_HIT_FRACTION {
        eprintln!("refl: confident hit fraction {hit_fraction:.3} below {REFL_MIN_HIT_FRACTION}");
        ok = false;
    }
    if hits > 0 && mean_colour >= REFL_MAX_COLOUR_ERROR {
        eprintln!("refl: mean colour error {mean_colour:.2} not below {REFL_MAX_COLOUR_ERROR}");
        ok = false;
    }
    if misses == 0 || miss_fraction < REFL_MIN_MISS_FRACTION {
        eprintln!(
            "refl: low-confidence miss fraction {miss_fraction:.3} below {REFL_MIN_MISS_FRACTION}"
        );
        ok = false;
    }
    ok
}

/// Visibility of a blended probe: the change in mean RGB (0-255, averaged over
/// the channels) that the probe makes to the pixels of its projected box,
/// measured separately against the sky (baseline depth at the far plane) and
/// against everything else. Returns `false` when a checked part fails.
fn blend_visibility(
    name: &str,
    probe: BlendProbe,
    with: &Captured,
    without: &Captured,
    top_first: bool,
) -> bool {
    let (centre, half) = probe_bounds(probe);
    let (x0, y0, x1, y1) = screen_box(with.eye, centre, half);
    let width = W as usize;
    let mut sums = [[0f64; 3]; 2];
    let mut counts = [0usize; 2];
    for y in y0..=y1 {
        for x in x0..=x1 {
            let row = if top_first { y } else { H - 1 - y } as usize;
            let depth_at = (row * width + x as usize) * 4;
            let depth_bytes = &without.depth.0[depth_at..depth_at + 4];
            let depth = f32::from_le_bytes(depth_bytes.try_into().expect("four bytes"));
            let part = usize::from(depth < 1.0);
            let texel = (y as usize * width + x as usize) * 4;
            for (sum, (a, b)) in sums[part].iter_mut().zip(
                with.last[texel..texel + 3]
                    .iter()
                    .zip(&without.last[texel..texel + 3]),
            ) {
                *sum += f64::from(*a) - f64::from(*b);
            }
            counts[part] += 1;
        }
    }
    let mut ok = true;
    for (part, label) in [(0usize, "sky"), (1usize, "ground")] {
        let n = counts[part];
        let change = if n == 0 {
            0.0
        } else {
            sums[part].iter().map(|s| (s / n as f64).abs()).sum::<f64>() / 3.0
        };
        // The sphere is only required to show against the sky.
        let required = match probe {
            BlendProbe::Quad => true,
            BlendProbe::Sphere => part == 0,
        };
        let pass = change > BLEND_MIN_CHANGE && n >= BLEND_MIN_PIXELS;
        println!(
            "{name}: {label} pixels {n}, mean RGB change {change:.2}/255 (min {BLEND_MIN_CHANGE}){}",
            if required { "" } else { " (not required)" }
        );
        if required && !pass {
            eprintln!("{name}: {label} part: probe not visible (change {change:.2})");
            ok = false;
        }
    }
    ok
}

/// White-furnace check for the reference estimator: an albedo-1 diffuse
/// sphere under a uniform sky (no sun) must come out at the sky radiance.
/// Compares the sphere's centre disc against the sky in the corners of
/// the same frame (same tonemap/encode), reporting the relative error.
fn furnace_check(renderer: &mut Renderer, dir: &Path) -> bool {
    use dream::world::{LodModel, World};
    let mut world = World::new(renderer);
    let white = material("furnace", [1.0, 1.0, 1.0, 1.0], 0.0, 1.0);
    let sphere = shapes::uv_sphere(5.0, 48, 24, white);
    let model = world
        .add_model(LodModel::builder(Arc::new(sphere)).build())
        .expect("furnace model");
    world.spawn(model, Mat4::IDENTITY);
    let mut env = LightingEnv::with_sun(0.6, 0.7, 0.0);
    env.sun_color = [0.0; 4];
    env.sky_zenith = [0.5, 0.5, 0.5, 0.0];
    env.sky_horizon = [0.5, 0.5, 0.5, 0.0];
    env.sky_ground = [0.5, 0.5, 0.5, 0.0];
    env.params = [1.0, 0.0, 0.0, 0.0];
    world.set_environment(env);
    let mut settings = RenderSettings::off();
    let mut pt = PathTracingSettings::high();
    pt.samples_per_pixel = 4;
    pt.mode = PathTracingMode::Reference { max_samples: 512 };
    settings.path_tracing = Some(pt);
    renderer.set_render_settings(settings);
    let mut camera = Camera::default();
    camera.set_aspect(W as f32 / H as f32);
    camera.position = Vec3::new(0.0, 0.0, 9.0);
    camera.set_look(0.0, 0.0);
    renderer.reset_history();
    for _ in 0..140 {
        world
            .render(renderer, &camera, 1.0 / 60.0, None, None)
            .expect("furnace frame");
    }
    let (rgba, width, height) = renderer.capture_rgba8();
    if width == 0 || height == 0 || rgba.len() != (width * height * 4) as usize {
        eprintln!("pt_furnace: missing frame");
        return false;
    }
    save(&dir.join("pt_furnace.png"), &rgba);
    let mean = |pred: &dyn Fn(u32, u32) -> bool| -> [f64; 3] {
        let mut sum = [0.0; 3];
        let mut count = 0.0f64;
        for y in 0..height {
            for x in 0..width {
                if !pred(x, y) {
                    continue;
                }
                let i = ((y * width + x) * 4) as usize;
                for c in 0..3 {
                    sum[c] += f64::from(rgba[i + c]);
                }
                count += 1.0;
            }
        }
        sum.map(|value| value / count.max(1.0f64))
    };
    let (cx, cy) = (f64::from(width) * 0.5, f64::from(height) * 0.5);
    let sphere_mean = mean(&|x, y| {
        let (dx, dy) = (f64::from(x) - cx, f64::from(y) - cy);
        dx * dx + dy * dy < 110.0 * 110.0
    });
    let sky_mean = mean(&|x, y| (x < 80 || x + 80 >= width) && (y < 80 || y + 80 >= height));
    let mut error = 0.0;
    for c in 0..3 {
        error += (sphere_mean[c] - sky_mean[c]).abs() / sky_mean[c].max(1.0);
    }
    error /= 3.0;
    println!(
        "pt_furnace: sphere={sphere_mean:?} sky={sky_mean:?} relative error={:.2}%",
        error * 100.0
    );
    error < 0.10
}

fn run(event_loop: &ActiveEventLoop, only: Option<&str>) -> bool {
    std::fs::create_dir_all(OUT_DIR).expect("create scene-check output dir");
    env_map::print_ambient();
    let window = Arc::new(
        event_loop
            .create_window(
                Window::default_attributes()
                    .with_title("Dream Scene Check")
                    .with_visible(false)
                    .with_inner_size(PhysicalSize::new(W, H)),
            )
            .expect("create hidden window"),
    );
    let mut renderer = Renderer::new(
        Arc::clone(&window),
        dream::DEFAULT_SCENE_WGSL,
        Settings {
            aa: AaMode::None,
            upscale: UpscalePreset::Native,
            sharpness: 0.6,
        },
    );
    renderer.set_present_mode(dream::gfx::PresentMode::Immediate);
    renderer.set_frame_capture(true);
    if only == Some("rt") {
        return ray_tracing::run(&mut renderer, true);
    }
    let ctx = renderer.context().clone();
    let lighting = Lighting::new(&ctx);
    let mut models = ModelRenderer::new(&ctx, &SCENE_COLOR_FORMATS, DEPTH_FORMAT);
    if only == Some("view_clouds") {
        return view_clouds::run(&mut renderer, &mut models, &lighting, &ctx, &window);
    }
    if only == Some("clouds_timing") {
        return view_clouds::run_timing(&mut renderer, &mut models, &lighting, &ctx, &window);
    }
    if only == Some("cloud_gallery") {
        return view_clouds::run_gallery(&mut renderer, &mut models, &lighting);
    }
    if only == Some("frame_warp") {
        return frame_warp::run(&mut renderer, &mut models, &lighting, &ctx);
    }
    if only == Some("frame_gen") {
        return frame_gen::run(&mut renderer, &mut models, &lighting, &ctx);
    }
    let mut objects = build_scene(&ctx);
    objects.push(blend_probe(&ctx, BlendProbe::Quad));
    objects.push(blend_probe(&ctx, BlendProbe::Sphere));
    let scene = Scene::new();
    // Row order of the readbacks, decided by the depth-agreement probe below.
    let mut top_first = true;
    let mut passed = true;
    let dir = Path::new(OUT_DIR);
    let mut base_composed: Option<Vec<u8>> = None;
    let mut taa_composed: Option<Vec<u8>> = None;
    let mut quality_refs: HashMap<&'static str, Vec<u8>> = HashMap::new();
    let mut quality_results: HashMap<&'static str, quality::Metrics> = HashMap::new();
    let mut ao_composed: Option<Vec<u8>> = None;
    let mut kept: HashMap<&'static str, Captured> = HashMap::new();
    let mut pt_frames: HashMap<&'static str, Vec<u8>> = HashMap::new();
    for case in CASES.iter().filter(|case| {
        only.is_none_or(|name| {
            name == case.name || case.name == BASE || (name == "pt" && case.name.starts_with("pt_"))
        })
    }) {
        let shot = shot_of(case);
        let captured = render_shot(&mut renderer, &mut models, &lighting, &mut objects, &shot);
        if shot.god_rays.is_some() {
            // The god rays must be visible: compare with the same shot off.
            let without = render_shot(
                &mut renderer,
                &mut models,
                &lighting,
                &mut objects,
                &Shot {
                    god_rays: None,
                    ..shot_of(case)
                },
            );
            let diff = mean_abs_diff(&captured.last, &without.last);
            println!(
                "{}: mean abs diff vs god rays off = {diff:.2}/255",
                case.name
            );
            if diff < MIN_GOD_RAY_DIFF {
                eprintln!(
                    "case {}: god rays change the frame by only {diff:.2}/255 (limit {MIN_GOD_RAY_DIFF})",
                    case.name
                );
                passed = false;
            }
        }
        if let Some(probe) = shot.blend {
            let without = render_shot(
                &mut renderer,
                &mut models,
                &lighting,
                &mut objects,
                &Shot {
                    blend: None,
                    ..shot_of(case)
                },
            );
            passed &= blend_visibility(case.name, probe, &captured, &without, top_first);
        }
        let sun_angles = (
            shot.sun.map_or(SUN.0, |sun| sun.0),
            shot.sun.map_or(SUN.1, |sun| sun.1),
        );
        passed &= sky_fog::check_case(case.name, &captured, &kept, Path::new(OUT_DIR), sun_angles);
        let sun_dir = Vec3::from_slice(
            &LightingEnv::with_sun(sun_angles.0, sun_angles.1, SUN.2).sun_direction[..3],
        )
        .normalize_or_zero();
        passed &= clouds::check_case(case.name, &captured, &kept, sun_dir);
        if case.name == "sky_noon" {
            let sun_colour = Vec3::from_slice(
                &LightingEnv::with_sun(sun_angles.0, sun_angles.1, SUN.2).sun_color[..3],
            );
            passed &= env_map::check_sky_env(case.name, &captured, sun_dir, sun_colour);
        }
        println!("{}: post_gpu_ms={:.3}", case.name, captured.post_ms);
        if case.name.starts_with("pt_") {
            println!("{}: pass_gpu_ms={:?}", case.name, renderer.pass_gpu_ms());
            pt_frames.insert(case.name, captured.last.clone());
        }
        if case.name.starts_with("drr_") || case.name.starts_with("dsr_") {
            println!("{}: pass_gpu_ms={:?}", case.name, renderer.pass_gpu_ms());
        }
        if sky_fog::KEPT.contains(&case.name) || clouds::KEPT.contains(&case.name) {
            kept.insert(case.name, captured.clone());
        }
        let composed = &captured.last;
        if case.name == BASE {
            // Pin the conventions first: the reference's primary hits must agree
            // with the depth buffer under one of the two row orders.
            let rows = depth_mismatch(&scene, captured.eye, &captured.depth, true);
            let cols = depth_mismatch(&scene, captured.eye, &captured.depth, false);
            println!(
                "depth agreement: top-first rows {:.3}% mismatch, bottom-first {:.3}%",
                rows * 100.0,
                cols * 100.0
            );
            top_first = rows <= cols;
            let best = rows.min(cols);
            if best > MAX_DEPTH_MISMATCH {
                eprintln!(
                    "depth agreement: best mismatch {:.3}% above {:.1}%",
                    best * 100.0,
                    MAX_DEPTH_MISMATCH * 100.0
                );
                passed = false;
            }
        }
        match save(&dir.join(format!("{}.png", case.name)), composed) {
            Some(top) if top > MAX_SINGLE_COLOUR => {
                eprintln!(
                    "case {}: {:.2}% one colour, nothing drew",
                    case.name,
                    top * 100.0
                );
                passed = false;
            }
            Some(_) => {}
            None => passed = false,
        }
        save_crop(&dir.join(format!("{}_crop.png", case.name)), composed);
        if case.name == "fog_volumes" {
            // The frame before the saved one (1/60 s of noise drift earlier),
            // so the volume-noise animation can be judged frame to frame.
            save_dump(
                &dir.join("fog_volumes_prev.png"),
                &(captured.previous.clone(), W, H),
            );
        }
        println!("{}: edge_energy={:.3}", case.name, edge_energy(composed));
        println!(
            "{}: gpu shadow {:.3} ms, scene {:.3} ms, post {:.3} ms",
            case.name,
            renderer.shadow_gpu_ms(),
            renderer.scene_gpu_ms(),
            renderer.post_gpu_ms()
        );
        if let Some(dump) = captured.indirect.as_ref() {
            save_dump(&dir.join(format!("{}_gi.png", case.name)), &opaque(dump));
            save_dump(
                &dir.join(format!("{}_ao.png", case.name)),
                &alpha_grey(dump),
            );
        }
        if let Some(dump) = captured.reflection.as_ref() {
            save_dump(&dir.join(format!("{}_refl.png", case.name)), &opaque(dump));
            save_dump(
                &dir.join(format!("{}_reflconf.png", case.name)),
                &alpha_grey(dump),
            );
        }
        if captured.surface.len() == (W * H * 4) as usize
            && save(&dir.join(case.surface_png), &captured.surface).is_none()
        {
            passed = false;
        }

        if case.name == BASE {
            base_composed = Some(composed.clone());
        }
        match case.name {
            "taa" => taa_composed = Some(composed.clone()),
            "ao" => ao_composed = Some(composed.clone()),
            _ => {}
        }
        // Consecutive-frame stability: the static shadow case without AA, the
        // static TAA cases, and the static indirect-light cases.
        let mut static_diff: Option<f64> = None;
        if matches!(
            case.name,
            "shadows_medium"
                | "taa"
                | "taa_sharp0"
                | "fsr_native"
                | "ao"
                | "ao_only_noaa"
                | "gi"
                | "dsr_quality"
                | "dsr_perf"
                | "pt_fsr_quality"
                | "dsr_pt_quality"
                | "drr_quality"
                | "pt_fsr_perf"
                | "drr_perf"
                | "drr_night_perf"
                | "dsr_ultra"
                | "drr_ultra"
                | "dsr_motion"
                | "drr_motion"
                | "fsr_quality"
                | "fsr_perf"
                | "fsr_ultra"
                | "fsr_motion"
                | "fsr_motion_perf"
                | "fsr_motion_ultra"
                | "dsr_motion_perf"
                | "dsr_motion_ultra"
                | "drr_motion_perf"
                | "drr_motion_ultra"
                | "pt_fsr_ultra"
                | "taa_slow"
                | "fsr_slow"
                | "fsr_slow_perf"
                | "fsr_slow_ultra"
                | "dsr_slow"
                | "dsr_slow_perf"
                | "dsr_slow_ultra"
                | "drr_slow"
                | "pt_fsr_slow"
                | "taa_disocc"
                | "fsr_disocc"
                | "fsr_disocc_perf"
                | "fsr_disocc_ultra"
                | "dsr_disocc"
                | "dsr_disocc_perf"
                | "dsr_disocc_ultra"
                | "drr_disocc"
                | "pt_fsr_disocc"
                | "taa_sun"
                | "fsr_sun"
                | "fsr_sun_perf"
                | "fsr_sun_ultra"
                | "dsr_sun"
                | "dsr_sun_perf"
                | "dsr_sun_ultra"
                | "drr_sun"
                | "pt_fsr_sun"
        ) {
            let diff = mean_abs_diff(&captured.last, &captured.previous);
            static_diff = Some(diff);
            println!("{}: consecutive-frame diff={diff:.3}/255", case.name);
            if case.name == "taa" && diff > MAX_TAA_STATIC_DIFF {
                eprintln!("case taa: static-frame diff {diff:.3} above {MAX_TAA_STATIC_DIFF}");
                passed = false;
            }
            let indirect_static = matches!(case.name, "ao" | "ao_only_noaa" | "gi");
            if indirect_static && diff > MAX_INDIRECT_STATIC_DIFF {
                eprintln!(
                    "case {}: static-frame diff {diff:.3} above {MAX_INDIRECT_STATIC_DIFF}",
                    case.name
                );
                passed = false;
            }
        }
        if let Some((key, pt, motion)) = quality::group(case.name) {
            if !quality_refs.contains_key(key) {
                let eye = motion.then(|| captured.eye.to_array());
                let reference = if pt {
                    quality::render_pt(
                        &mut renderer,
                        &mut models,
                        &lighting,
                        &mut objects,
                        &shot,
                        eye,
                    )
                } else {
                    quality::render_supersampled(
                        &mut renderer,
                        &mut models,
                        &lighting,
                        &mut objects,
                        &shot,
                        eye,
                    )
                };
                save(&dir.join(format!("{key}.png")), &reference);
                quality_refs.insert(key, reference);
            }
            let (edge_mae, edge_psnr, full_mae, grain) =
                quality::measure(composed, &quality_refs[key]);
            let temporal = if motion { None } else { static_diff };
            let ghost = if motion {
                Some(quality::ghost_error(
                    &captured.previous,
                    composed,
                    &quality_refs[key],
                ))
            } else {
                None
            };
            println!(
                "{}: quality ref={key} edge_mae={edge_mae:.3} edge_psnr={edge_psnr:.2}dB full_mae={full_mae:.3} smooth_grain={grain:.3} temporal={} ghost={}",
                case.name,
                temporal.map_or_else(|| "n/a".to_string(), |d| format!("{d:.3}")),
                ghost.map_or_else(
                    || "n/a".to_string(),
                    |(err, prev, adapt, pixels)| {
                        format!("{err:.3} prev={prev:.3} adapt={adapt:.3} ({pixels}px)")
                    }
                ),
            );
            quality_results.insert(
                case.name,
                quality::Metrics {
                    edge_mae,
                    edge_psnr,
                    full_mae,
                    grain,
                    temporal,
                    motion_diff: if motion { static_diff } else { None },
                    ghost,
                },
            );
        }
        if case.name == "ao"
            && let Some(taa) = taa_composed.as_deref()
        {
            let fraction = darker_fraction_by(composed, taa, AO_DARKER_BY);
            let mean = |rgba: &[u8]| stats(rgba).0.iter().sum::<f64>() / 3.0;
            let ratio = mean(composed) / mean(taa).max(1e-6);
            println!(
                "ao: darker than taa by >{:.0}% in {:.2}% of pixels; mean brightness ratio to taa {ratio:.4}",
                AO_DARKER_BY * 100.0,
                fraction * 100.0
            );
            if !(AO_DARKER_RANGE.0..=AO_DARKER_RANGE.1).contains(&fraction) {
                eprintln!(
                    "case ao: darkened fraction {:.2}% outside {:.0}%..{:.0}%",
                    fraction * 100.0,
                    AO_DARKER_RANGE.0 * 100.0,
                    AO_DARKER_RANGE.1 * 100.0
                );
                passed = false;
            }
        }
        if case.name == "gi"
            && let Some(ao) = ao_composed.as_deref()
        {
            // The white cube and the ground in front of the red wall, from the
            // still camera.
            let (centre, half) = BLEED_REGION;
            let boxed = screen_box(Vec3::from(EYE), Vec3::from(centre), Vec3::from(half));
            let rg_ao = mean_red_minus_green(ao, boxed);
            let rg_gi = mean_red_minus_green(composed, boxed);
            let delta = rg_gi - rg_ao;
            println!(
                "gi: red-green on bleed region {boxed:?}: ao={rg_ao:.3} gi={rg_gi:.3} delta={delta:+.3}"
            );
            if let Some(dump) = captured.indirect.as_ref() {
                println!(
                    "gi: mean of the gi debug image in the region: ({:.2}, {:.2}, {:.2})",
                    mean_channel_in(dump, 0, boxed),
                    mean_channel_in(dump, 1, boxed),
                    mean_channel_in(dump, 2, boxed)
                );
            }
            if delta < MIN_GI_BLEED_DELTA {
                eprintln!(
                    "case gi: red bleeding raised R-G by {delta:+.3} in the bleed region, below {MIN_GI_BLEED_DELTA}"
                );
                passed = false;
            }
        }

        if case.name == "ao_only_noaa"
            && let Some(ao) = captured.indirect.as_ref()
        {
            let view = make_view(captured.eye, (W, H), top_first);
            if !check_ao(&scene, &view, ao, &dir.join("ao_reference.png")) {
                passed = false;
            }
        }
        if matches!(case.name, "refl_noaa" | "refl")
            && let Some(refl) = captured.reflection.as_ref()
        {
            let view = make_view(captured.eye, (W, H), top_first);
            if !check_reflections(
                &scene,
                &view,
                refl,
                composed,
                &dir.join("refl_reference.png"),
            ) {
                passed = false;
            }
        }
        if case.name == "refl" {
            let mirror = plane_box(Vec3::from(EYE), scene.item(scene.index_of(MIRROR_FLOOR)));
            if let Some(taa) = taa_composed.as_deref() {
                let inside = mean_abs_diff_where(composed, taa, |x, y| in_box(x, y, mirror));
                let excluded = excluded_boxes(Vec3::from(EYE), &scene);
                let outside = mean_abs_diff_where(composed, taa, |x, y| {
                    !excluded.iter().any(|b| in_box(x, y, *b))
                });
                println!(
                    "refl: mirror patch {mirror:?} mean abs diff vs taa {inside:.3}/255; \
                     outside patches and metal spheres {outside:.3}/255"
                );
                if inside <= MIN_REFL_PATCH_DIFF {
                    eprintln!(
                        "case refl: mirror patch differs from taa by {inside:.3}, not above {MIN_REFL_PATCH_DIFF}"
                    );
                    passed = false;
                }
            } else {
                println!(
                    "refl: no taa reference in this run; run without --only for the diff metrics"
                );
            }
            if let Some(dump) = captured.reflection.as_ref() {
                println!(
                    "refl: mean confidence inside the mirror patch {:.3}",
                    mean_channel_in(dump, 3, mirror) / 255.0
                );
            }
        }
        if matches!(case.name, "refl" | "all") {
            let diff = mean_abs_diff(&captured.last, &captured.previous);
            println!("{}: consecutive-frame diff={diff:.3}/255", case.name);
            if diff > MAX_REFL_STATIC_DIFF {
                eprintln!(
                    "case {}: consecutive-frame diff {diff:.3} above {MAX_REFL_STATIC_DIFF}",
                    case.name
                );
                passed = false;
            }
        }
        if matches!(case.name, "all_motion" | "everything_motion") {
            // Reference: the same final pose held still with the same settings.
            let reference = Shot {
                preset: None,
                blend: None,
                eye: captured.eye.to_array(),
                orbit_deg: 0.0,
                frames: TAA_FRAMES,
                aa: AaMode::Taa,
                taa: TaaSettings::default(),
                shadows: shot.shadows,
                tonemap: shot.tonemap,
                indirect: shot.indirect,
                reflections: shot.reflections,
                atmosphere: shot.atmosphere,
                fog: shot.fog,
                clouds: shot.clouds,
                time_origin: 0.0,
                look_up_deg: 0.0,
                eye_altitude: 0.0,
                sun: shot.sun,
                local_lights: shot.local_lights,
                fog_volumes: shot.fog_volumes,
                sun_intensity: shot.sun_intensity,
                time_step: shot.time_step,
                rt_shadows: shot.rt_shadows,
                path_tracing: shot.path_tracing,
                god_rays: None,
                manual_rt: shot.manual_rt,
                upscale: shot.upscale,
                jitter: None,
                sun_step: None,
                object_motion: None,
                object_pin: None,
            };
            let ref_captured = render_shot(
                &mut renderer,
                &mut models,
                &lighting,
                &mut objects,
                &reference,
            );
            save(
                &dir.join(format!("{}_ref.png", case.name)),
                &ref_captured.last,
            );
            let diff = mean_abs_diff(composed, &ref_captured.last);
            println!("{}: diff vs {}_ref={diff:.3}/255", case.name, case.name);
            if diff > MAX_ALL_MOTION_DIFF {
                eprintln!(
                    "case {}: diff {diff:.3} above {MAX_ALL_MOTION_DIFF} (reprojection)",
                    case.name
                );
                passed = false;
            }
        }
        if case.name == "clouds_motion" {
            // Reference: the same final pose held still with the same settings.
            let reference = Shot {
                preset: None,
                blend: None,
                eye: captured.eye.to_array(),
                orbit_deg: 0.0,
                frames: CLOUD_FRAMES,
                aa: AaMode::Taa,
                taa: shot.taa.clone(),
                shadows: shot.shadows,
                tonemap: shot.tonemap,
                indirect: shot.indirect,
                reflections: shot.reflections,
                atmosphere: shot.atmosphere,
                fog: shot.fog,
                clouds: shot.clouds,
                time_origin: 0.0,
                look_up_deg: 0.0,
                eye_altitude: 0.0,
                sun: shot.sun,
                local_lights: shot.local_lights,
                fog_volumes: shot.fog_volumes,
                sun_intensity: shot.sun_intensity,
                time_step: shot.time_step,
                rt_shadows: shot.rt_shadows,
                path_tracing: shot.path_tracing,
                god_rays: None,
                manual_rt: shot.manual_rt,
                upscale: shot.upscale,
                jitter: None,
                sun_step: None,
                object_motion: None,
                object_pin: None,
            };
            let ref_captured = render_shot(
                &mut renderer,
                &mut models,
                &lighting,
                &mut objects,
                &reference,
            );
            save(&dir.join("clouds_motion_ref.png"), &ref_captured.last);
            let diff = mean_abs_diff(composed, &ref_captured.last);
            println!("clouds_motion: diff vs clouds_motion_ref={diff:.3}/255");
            if diff > clouds::MAX_MOTION_DIFF {
                eprintln!(
                    "case clouds_motion: diff {diff:.3} above {} (reprojection)",
                    clouds::MAX_MOTION_DIFF
                );
                passed = false;
            }
        }
        if case.name == "clouds_time" {
            // The same still camera, 30 s of scene time later.
            let mut later = shot_of(case);
            later.time_origin = 30.0;
            let later_captured =
                render_shot(&mut renderer, &mut models, &lighting, &mut objects, &later);
            passed &= clouds::check_time(&captured, &later_captured);
        }
        if case.name == "gi_motion" {
            // Reference: the same final pose held still with the same settings.
            let reference = Shot {
                preset: None,
                blend: None,
                eye: captured.eye.to_array(),
                orbit_deg: 0.0,
                frames: TAA_FRAMES,
                aa: AaMode::Taa,
                taa: TaaSettings::default(),
                shadows: shot.shadows,
                tonemap: Tonemap::None,
                indirect: shot.indirect,
                reflections: shot.reflections,
                atmosphere: shot.atmosphere,
                fog: shot.fog,
                clouds: shot.clouds,
                time_origin: 0.0,
                look_up_deg: 0.0,
                eye_altitude: 0.0,
                sun: shot.sun,
                local_lights: shot.local_lights,
                fog_volumes: shot.fog_volumes,
                sun_intensity: shot.sun_intensity,
                time_step: shot.time_step,
                rt_shadows: shot.rt_shadows,
                path_tracing: shot.path_tracing,
                god_rays: None,
                manual_rt: shot.manual_rt,
                upscale: shot.upscale,
                jitter: None,
                sun_step: None,
                object_motion: None,
                object_pin: None,
            };
            let ref_captured = render_shot(
                &mut renderer,
                &mut models,
                &lighting,
                &mut objects,
                &reference,
            );
            save(&dir.join("gi_motion_ref.png"), &ref_captured.last);
            let diff = mean_abs_diff(composed, &ref_captured.last);
            println!("gi_motion: diff vs gi_motion_ref={diff:.3}/255");
            if diff > MAX_INDIRECT_MOTION_DIFF {
                eprintln!(
                    "case gi_motion: diff {diff:.3} above {MAX_INDIRECT_MOTION_DIFF} (reprojection)"
                );
                passed = false;
            }
        }
        if case.name == "taa_motion" {
            // Reference: the same final pose, rendered without anti-aliasing.
            let reference = Shot {
                preset: None,
                blend: None,
                eye: captured.eye.to_array(),
                orbit_deg: 0.0,
                frames: FRAMES,
                aa: AaMode::None,
                taa: TaaSettings::default(),
                shadows: shot.shadows,
                tonemap: Tonemap::None,
                indirect: NO_INDIRECT,
                reflections: None,
                atmosphere: None,
                fog: None,
                clouds: None,
                time_origin: 0.0,
                look_up_deg: 0.0,
                eye_altitude: 0.0,
                sun: None,
                local_lights: None,
                fog_volumes: None,
                sun_intensity: None,
                time_step: 0.0,
                rt_shadows: shot.rt_shadows,
                path_tracing: shot.path_tracing,
                god_rays: None,
                manual_rt: shot.manual_rt,
                upscale: shot.upscale,
                jitter: None,
                sun_step: None,
                object_motion: None,
                object_pin: None,
            };
            let ref_captured = render_shot(
                &mut renderer,
                &mut models,
                &lighting,
                &mut objects,
                &reference,
            );
            save(&dir.join("motion_ref.png"), &ref_captured.last);
            let diff = mean_abs_diff(composed, &ref_captured.last);
            println!("taa_motion: diff vs motion_ref={diff:.3}/255");
            if diff > MAX_TAA_MOTION_DIFF {
                eprintln!("case taa_motion: diff {diff:.3} above {MAX_TAA_MOTION_DIFF} (ghosting)");
                passed = false;
            }
        }
        if case.shadows.is_some()
            && case.name != BASE
            && let Some(base) = base_composed.as_deref()
        {
            let fraction = darker_fraction(composed, base);
            println!(
                "{}: darker than {BASE} by >10% in {:.2}% of pixels",
                case.name,
                fraction * 100.0
            );
            if case.name == "shadows_medium" && !(0.0025..=0.6).contains(&fraction) {
                eprintln!(
                    "case {}: darker fraction {:.2}% outside 0.25%..60%",
                    case.name,
                    fraction * 100.0
                );
                passed = false;
            }
            if case.name == "shadows_high" {
                let (diff, count) = non_darker_mean_diff(composed, base);
                println!(
                    "shadows_high: non-darker pixels ({count}) mean diff vs {BASE} = ({:+.2}, {:+.2}, {:+.2})",
                    diff[0], diff[1], diff[2]
                );
                if diff.iter().any(|d| d.abs() > MAX_SOFT_LIT_DIFF) {
                    eprintln!(
                        "case shadows_high: lit pixels differ from {BASE} by more than {MAX_SOFT_LIT_DIFF}/255"
                    );
                    passed = false;
                }
            }
        }
        if case.name == "rt_shadows_sun_hard" {
            if renderer.context().ray_tracing_supported() {
                if let Some(base) = base_composed.as_deref() {
                    let view = make_view(captured.eye, (W, H), top_first);
                    if !check_rt_sun_shadow(&scene, &view, composed, base, sun_dir) {
                        eprintln!(
                            "case rt_shadows_sun_hard: CPU agreement below 98% or too few samples"
                        );
                        passed = false;
                    }
                } else {
                    println!(
                        "rt_shadows_sun_hard: no {BASE} reference in this run; CPU agreement skipped"
                    );
                }
            } else {
                println!("rt_shadows_sun_hard: skipped (no ray tracing on this adapter)");
            }
        }
    }
    // Path-tracing comparison: RT indirect vs real-time PT vs the
    // progressive reference, same view. Real-time PT should land closer
    // to the reference than the one-bounce RT path does.
    if let (Some(rt), Some(realtime), Some(reference)) = (
        pt_frames.get("pt_rt"),
        pt_frames.get("pt_realtime"),
        pt_frames.get("pt_reference"),
    ) {
        let margin = 48u32;
        let inside =
            |x: u32, y: u32| x >= margin && x + margin < W && y >= margin && y + margin < H;
        let d_realtime = mean_abs_diff_where(realtime, reference, inside);
        let d_rt = mean_abs_diff_where(rt, reference, inside);
        println!(
            "pt_vs_rt: mean abs diff vs pt_reference inside frame: realtime={d_realtime:.3}/255 rt={d_rt:.3}/255"
        );
        if d_realtime >= d_rt {
            eprintln!(
                "pt_vs_rt: real-time path tracing ({d_realtime:.3}) is not closer to the reference than the RT path ({d_rt:.3})"
            );
            passed = false;
        }
        let mut combined = vec![0u8; (W * 3 * H * 4) as usize];
        for (i, img) in [rt, realtime, reference].iter().enumerate() {
            for y in 0..H {
                let src = (y * W * 4) as usize;
                let dst = (y * W * 3 * 4) as usize + (i as u32 * W * 4) as usize;
                combined[dst..dst + (W * 4) as usize]
                    .copy_from_slice(&img[src..src + (W * 4) as usize]);
            }
        }
        if let Err(error) = dream::png::write(&dir.join("pt_vs_rt.png"), W * 3, H, &combined) {
            eprintln!("failed to write pt_vs_rt.png: {error}");
            passed = false;
        } else {
            println!("saved {}", dir.join("pt_vs_rt.png").display());
        }
    }
    if only == Some("pt_costs") {
        // Cost probe: the `pt_realtime` shot at each (bounces, scale) grid
        // point, reporting the path-tracing pass's GPU time (last frame)
        // at the window size this run was built with (W x H).
        let case = CASES
            .iter()
            .find(|case| case.name == "pt_realtime")
            .expect("pt_realtime case");
        type CostGrid = [(&'static str, fn() -> PathTracingSettings); 6];
        let grid: CostGrid = [
            ("bounces=1 scale=0.5", pt_cost_b1_s05),
            ("bounces=3 scale=0.5", pt_cost_b3_s05),
            ("bounces=5 scale=0.5", pt_cost_b5_s05),
            ("bounces=1 scale=1.0", pt_cost_b1_s10),
            ("bounces=3 scale=1.0", pt_cost_b3_s10),
            ("bounces=5 scale=1.0", pt_cost_b5_s10),
        ];
        for (label, make) in grid {
            let mut shot = shot_of(case);
            shot.path_tracing = Some(make);
            shot.frames = 12;
            let captured = render_shot(&mut renderer, &mut models, &lighting, &mut objects, &shot);
            let timings = renderer.pass_gpu_ms();
            let pt_ms = timings
                .iter()
                .find(|(name, _)| *name == "path tracing")
                .map(|(_, ms)| *ms)
                .unwrap_or(0.0);
            println!(
                "pt_costs {W}x{H} {label}: path_tracing={pt_ms:.3}ms post={:.3}ms",
                captured.post_ms
            );
        }
        return passed;
    }
    if pt_frames.contains_key("pt_reference") && !furnace_check(&mut renderer, dir) {
        eprintln!("pt_furnace: white-furnace error above 10%");
        passed = false;
    }
    // Quality comparisons against the supersampled / PT references. Run when
    // both cases were rendered in this invocation. Every DSR case must beat
    // FSR 3.1's edge error and PSNR and stay within a preset margin of native
    // TAA's edge error against the same supersampled reference.
    const PAIRS: [(&str, &str, &str, &str, f64); 15] = [
        ("dsr_quality", "fsr_quality", "taa", "Quality", 1.40),
        ("dsr_perf", "fsr_perf", "taa", "Performance", 1.60),
        ("dsr_ultra", "fsr_ultra", "taa", "UltraPerformance", 2.00),
        (
            "dsr_motion",
            "fsr_motion",
            "taa_motion",
            "Motion Quality",
            1.40,
        ),
        (
            "dsr_motion_perf",
            "fsr_motion_perf",
            "taa_motion",
            "Motion Performance",
            1.60,
        ),
        (
            "dsr_motion_ultra",
            "fsr_motion_ultra",
            "taa_motion",
            "Motion UltraPerformance",
            2.00,
        ),
        ("dsr_slow", "fsr_slow", "taa_slow", "Slow pan Quality", 1.40),
        (
            "dsr_slow_perf",
            "fsr_slow_perf",
            "taa_slow",
            "Slow pan Performance",
            1.60,
        ),
        (
            "dsr_slow_ultra",
            "fsr_slow_ultra",
            "taa_slow",
            "Slow pan UltraPerformance",
            2.00,
        ),
        (
            "dsr_disocc",
            "fsr_disocc",
            "taa_disocc",
            "Disocclusion Quality",
            1.40,
        ),
        (
            "dsr_disocc_perf",
            "fsr_disocc_perf",
            "taa_disocc",
            "Disocclusion Performance",
            1.60,
        ),
        (
            "dsr_disocc_ultra",
            "fsr_disocc_ultra",
            "taa_disocc",
            "Disocclusion UltraPerformance",
            2.00,
        ),
        (
            "dsr_sun",
            "fsr_sun",
            "taa_sun",
            "Moving light Quality",
            1.40,
        ),
        (
            "dsr_sun_perf",
            "fsr_sun_perf",
            "taa_sun",
            "Moving light Performance",
            1.60,
        ),
        (
            "dsr_sun_ultra",
            "fsr_sun_ultra",
            "taa_sun",
            "Moving light UltraPerformance",
            2.00,
        ),
    ];
    for (dsr_name, fsr_name, taa_name, preset, margin) in PAIRS {
        if let (Some(dsr), Some(fsr), Some(taa)) = (
            quality_results.get(dsr_name),
            quality_results.get(fsr_name),
            quality_results.get(taa_name),
        ) {
            println!(
                "quality: {preset} DSR edge {:.3} vs FSR {:.3} vs TAA {:.3} (limit {:.3}) | unstable {:.3} vs {:.3}",
                dsr.edge_mae,
                fsr.edge_mae,
                taa.edge_mae,
                taa.edge_mae * margin,
                dsr.temporal.unwrap_or(0.0),
                fsr.temporal.unwrap_or(0.0)
            );
            if dsr.edge_mae >= fsr.edge_mae || dsr.edge_psnr <= fsr.edge_psnr {
                eprintln!(
                    "quality: {preset} DSR edge error is not lower than FSR 3.1 ({:.3} vs {:.3}, {:.2} vs {:.2} dB)",
                    dsr.edge_mae, fsr.edge_mae, dsr.edge_psnr, fsr.edge_psnr
                );
                passed = false;
            }
            if dsr.edge_mae > taa.edge_mae * margin {
                eprintln!(
                    "quality: {preset} DSR edge error {:.3} exceeds {margin}x native TAA reference error {:.3}",
                    dsr.edge_mae, taa.edge_mae
                );
                passed = false;
            }
            if let (Some(dt), Some(ft)) = (dsr.temporal, fsr.temporal)
                && dt >= ft
            {
                eprintln!(
                    "quality: {preset} DSR temporal instability {dt:.3} is not below FSR 3.1 {ft:.3}"
                );
                passed = false;
            }
            if let Some((err, prev, _adapt, pixels)) = dsr.ghost {
                if pixels < 500 {
                    eprintln!("quality: {preset} ghosting mask too small ({pixels}px)");
                    passed = false;
                }
                // Fast camera motion leaves a much larger changed-region
                // mask, so allow 2.1x native TAA there; pans, disocclusions
                // and lighting changes keep the tighter 1.85x bound.
                let ghost_limit = if preset.starts_with("Motion") {
                    2.10
                } else {
                    1.85
                };
                if let Some(taa_ghost) = taa.ghost
                    && err > taa_ghost.0 * ghost_limit
                {
                    eprintln!(
                        "quality: {preset} DSR ghosting error {err:.3} above {ghost_limit}x native TAA {:.3} (trails)",
                        taa_ghost.0
                    );
                    passed = false;
                }
                if err > prev * 1.02 {
                    eprintln!(
                        "quality: {preset} DSR ghosting error {err:.3} not closer to ground truth than previous frame {prev:.3}"
                    );
                    passed = false;
                }
            }
        }
    }
    // Slow-pan / disocclusion / moving-light freeze checks: the frame must
    // still respond to motion and lighting changes (a history-weight
    // regression freezes these differences toward zero).
    for (dsr_name, taa_name, label) in [
        ("dsr_slow", "taa_slow", "slow pan"),
        ("dsr_slow_perf", "taa_slow", "slow pan"),
        ("dsr_slow_ultra", "taa_slow", "slow pan"),
        ("dsr_disocc", "taa_disocc", "disocclusion"),
        ("dsr_disocc_perf", "taa_disocc", "disocclusion"),
        ("dsr_disocc_ultra", "taa_disocc", "disocclusion"),
        ("dsr_sun", "taa_sun", "moving light"),
        ("dsr_sun_perf", "taa_sun", "moving light"),
        ("dsr_sun_ultra", "taa_sun", "moving light"),
    ] {
        if let (Some(dsr), Some(taa)) =
            (quality_results.get(dsr_name), quality_results.get(taa_name))
            && let (Some(dd), Some(td)) = (dsr.motion_diff, taa.motion_diff)
            && dd <= td * 0.35
        {
            eprintln!(
                "quality: {label} {dsr_name} frame-to-frame change {dd:.3} below 0.35x native TAA {td:.3} (freeze/smear)"
            );
            passed = false;
        }
    }
    // DRR against the converged PT reference: static edge error and PSNR no
    // worse than the PT+FSR baseline at every preset, with the recorded
    // static-stability and fast-motion noise non-regression bounds.
    const DRR_STATIC_LIMIT: [(&str, f64); 3] = [
        ("drr_quality", 0.319),
        ("drr_perf", 0.324),
        ("drr_ultra", 0.339),
    ];
    const DRR_MOTION_GRAIN_LIMIT: [(&str, f64); 3] = [
        ("drr_motion", 0.195),
        ("drr_motion_perf", 0.202),
        ("drr_motion_ultra", 0.194),
    ];
    const DRR_MOTION_DIFF_LIMIT: [(&str, f64); 3] = [
        ("drr_motion", 3.24),
        ("drr_motion_perf", 3.09),
        ("drr_motion_ultra", 2.99),
    ];
    for (drr_name, pt_name, preset) in [
        ("drr_quality", "pt_fsr_quality", "Quality"),
        ("drr_perf", "pt_fsr_perf", "Performance"),
        ("drr_ultra", "pt_fsr_ultra", "UltraPerformance"),
    ] {
        if let (Some(drr), Some(pt)) = (quality_results.get(drr_name), quality_results.get(pt_name))
        {
            println!(
                "quality: {preset} DRR edge {:.3}/PSNR {:.2} vs PT+FSR {:.3}/{:.2} | temporal {}",
                drr.edge_mae,
                drr.edge_psnr,
                pt.edge_mae,
                pt.edge_psnr,
                drr.temporal
                    .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"))
            );
            if drr.edge_mae > pt.edge_mae || drr.edge_psnr < pt.edge_psnr {
                eprintln!(
                    "quality: {preset} DRR edge error/PSNR is worse than the PT+FSR baseline ({:.3}/{:.2} vs {:.3}/{:.2} dB)",
                    drr.edge_mae, drr.edge_psnr, pt.edge_mae, pt.edge_psnr
                );
                passed = false;
            }
        }
    }
    for name in [
        "drr_quality",
        "drr_perf",
        "drr_ultra",
        "drr_motion",
        "drr_motion_perf",
        "drr_motion_ultra",
    ] {
        if let Some(m) = quality_results.get(name) {
            println!(
                "quality: {name} edge_mae={:.3} edge_psnr={:.2}dB full_mae={:.3} grain={:.3}",
                m.edge_mae, m.edge_psnr, m.full_mae, m.grain
            );
            if let Some((_, limit)) = DRR_MOTION_GRAIN_LIMIT.iter().find(|(n, _)| *n == name)
                && m.grain > *limit
            {
                eprintln!("quality: {name} motion grain {:.3} above {limit}", m.grain);
                passed = false;
            }
            if let Some((_, limit)) = DRR_MOTION_DIFF_LIMIT.iter().find(|(n, _)| *n == name)
                && let Some(diff) = m.motion_diff
                && diff > *limit
            {
                eprintln!("quality: {name} motion frame-to-frame diff {diff:.3} above {limit}");
                passed = false;
            }
            if let Some((_, limit)) = DRR_STATIC_LIMIT.iter().find(|(n, _)| *n == name)
                && let Some(temporal) = m.temporal
                && temporal > *limit
            {
                eprintln!(
                    "quality: {name} static temporal instability {temporal:.3} above {limit}"
                );
                passed = false;
            }
        }
    }
    if let Some(m) = quality_results.get("drr_motion_ultra") {
        println!(
            "quality: Ultra motion full-frame MAE {:.3} (limit 2.611)",
            m.full_mae
        );
        if m.full_mae > 2.611 {
            eprintln!(
                "quality: drr_motion_ultra full-frame error {:.3} above 2.611",
                m.full_mae
            );
            passed = false;
        }
    }
    // DRR slow pan, disocclusion and moving-light cases: graded against the
    // converged PT reference and the matching PT+FSR ghosting response; a
    // frozen or trailing history blows these checks.
    for (drr_name, pt_name, taa_name, label) in [
        ("drr_slow", "pt_fsr_slow", "taa_slow", "slow pan"),
        ("drr_disocc", "pt_fsr_disocc", "taa_disocc", "disocclusion"),
        ("drr_sun", "pt_fsr_sun", "taa_sun", "moving light"),
    ] {
        if let (Some(drr), Some(pt)) = (quality_results.get(drr_name), quality_results.get(pt_name))
        {
            println!(
                "quality: {label} DRR edge {:.3}/PSNR {:.2}/MAE {:.3} vs PT+FSR {:.3}/{:.2}/{:.3}",
                drr.edge_mae, drr.edge_psnr, drr.full_mae, pt.edge_mae, pt.edge_psnr, pt.full_mae
            );
            if drr.edge_mae > pt.edge_mae * 1.05 || drr.edge_psnr < pt.edge_psnr - 0.25 {
                eprintln!(
                    "quality: {label} DRR edge error/PSNR {:.3}/{:.2} above tolerance of PT+FSR {:.3}/{:.2}",
                    drr.edge_mae, drr.edge_psnr, pt.edge_mae, pt.edge_psnr
                );
                passed = false;
            }
            if drr.full_mae > pt.full_mae * 1.10 {
                eprintln!(
                    "quality: {label} DRR full-frame error {:.3} above 1.10x PT+FSR {:.3}",
                    drr.full_mae, pt.full_mae
                );
                passed = false;
            }
            if let (Some((err, prev, adapt, pixels)), Some(pt_ghost)) = (drr.ghost, pt.ghost) {
                if pixels < 500 {
                    eprintln!("quality: {label} DRR ghosting mask too small ({pixels}px)");
                    passed = false;
                }
                if err > pt_ghost.0 * 1.5 {
                    eprintln!(
                        "quality: {label} DRR ghosting error {err:.3} above 1.5x PT+FSR {:.3} (trails)",
                        pt_ghost.0
                    );
                    passed = false;
                }
                if err >= prev {
                    eprintln!(
                        "quality: {label} DRR ghosting error {err:.3} not closer to ground truth than previous frame {prev:.3}"
                    );
                    passed = false;
                }
                if adapt < 0.04 {
                    eprintln!(
                        "quality: {label} DRR motion adaptation {adapt:.3} too low (history freeze)"
                    );
                    passed = false;
                }
            }
            // Clean DRR has much less frame-to-frame noise than PT+FSR, so its
            // whole-frame change on these cases is around 2x native TAA's and
            // well below the noisy PT+FSR baseline. Require the change to stay
            // above an absolute floor, above 10% of PT+FSR, and at least the
            // clean native TAA change: frozen history collapses toward zero
            // and fails this along with the adaptation and ghost checks.
            let td = quality_results
                .get(taa_name)
                .and_then(|t| t.motion_diff)
                .unwrap_or(0.0);
            if let (Some(dd), Some(pd)) = (drr.motion_diff, pt.motion_diff)
                && (dd < 0.08 || dd < pd * 0.10 || dd < td)
            {
                eprintln!(
                    "quality: {label} DRR frame-to-frame change {dd:.3} below freeze floor (TAA {td:.3}, PT+FSR {pd:.3})"
                );
                passed = false;
            }
        }
    }
    if only.is_some() {
        return passed;
    }
    // Mirror fallback: a white metal floor, the only object, so its reflections
    // see only the sky. Reflections and clouds are on; the frame's floor pixels
    // should match the sky environment map sampled along their mirror directions.
    let mut mirror = vec![mirror_probe(&ctx)];
    let captured = render_shot(
        &mut renderer,
        &mut models,
        &lighting,
        &mut mirror,
        &mirror_shot(),
    );
    save(&dir.join("mirror_fallback.png"), &captured.last);
    passed &= env_map::check_mirror(&captured, top_first);
    passed &= frame_warp::run(&mut renderer, &mut models, &lighting, &ctx);
    passed &= ray_tracing::run(&mut renderer, top_first);
    // Per-pixel view clouds: stability, fly-through, depth, shadows and timing.
    passed &= view_clouds::run(&mut renderer, &mut models, &lighting, &ctx, &window);
    passed &= frame_gen::run(&mut renderer, &mut models, &lighting, &ctx);
    passed
}

struct App {
    only: Option<String>,
    finished: bool,
    passed: bool,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.passed = run(event_loop, self.only.as_deref());
        event_loop.exit();
    }

    fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: winit::event::WindowEvent) {}
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let names: Vec<&str> = CASES
        .iter()
        .map(|case| case.name)
        .chain([
            "rt",
            "view_clouds",
            "clouds_timing",
            "cloud_gallery",
            "frame_warp",
            "pt",
            "pt_costs",
            "frame_gen",
        ])
        .collect();
    let only = match args.iter().position(|arg| arg == "--only") {
        Some(index) => match args.get(index + 1) {
            Some(name) if names.contains(&name.as_str()) => Some(name.clone()),
            Some(name) => {
                eprintln!("unknown case {name}; cases: {}", names.join(", "));
                std::process::exit(2);
            }
            None => {
                eprintln!("--only needs a case name; cases: {}", names.join(", "));
                std::process::exit(2);
            }
        },
        None => None,
    };
    let mut app = App {
        only,
        finished: false,
        passed: false,
    };
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut app)
        .expect("scene check");
    if !app.passed {
        std::process::exit(1);
    }
}
