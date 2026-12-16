//! Volumetric clouds: up to four independent layers (low, mid, high and a spare),
//! each driven by a 2D weather map in world XZ, ray-marched per pixel for the
//! view and amortised into a panorama for the sky environment map
//! (see `gfx::clouds`, `gfx::cloud_view`, `gfx::cloud_shadow`).
//!
//! Weather, not 3D noise, decides where clouds are: per layer a tileable 2D
//! weather map (coverage, cloud type, wetness, top variation), baked once on
//! the CPU and read with one texture fetch per march sample, drifts with the layer wind and evolves. Developers can replace it
//! with their own RGBA texture ([`CloudWeatherMap`]) or override regions with
//! [`WeatherCell`]s (a storm cell next to clear sky, a front rolling in by
//! moving a cell). The 3D noise volumes only carve detail inside the coverage
//! the weather gives. Each layer blends height profiles by its effective cloud
//! type (stratus to cumulonimbus): flat bases, billowy cumulus tops, thin
//! streaky cirrus, and a cumulonimbus anvil shelf. The density noise frame is
//! rotated off the world axes, and fine detail fades out with the ray step
//! size (using base-volume Worley channels as a free billow stand-in beyond
//! the fine band), so distant samples stay stable and cheaper.
//!
//! The view clouds are ray-marched per pixel at quarter resolution and
//! reprojected between frames. They composite the layers in ray order, so the
//! camera can sit below, between or above them. Sun shadowing and the light
//! march account for every layer (cloud-on-cloud shadows), and the cloud
//! shadow map multiplies all layers. Clouds disabled (`clouds: None`) render
//! exactly as before this system existed.
//!
//! The environment panorama is a fixed 1024 x 512 map of the cloud layers in
//! world directions, refreshed a fraction of its texels per frame. It feeds
//! only the sky environment map, which reflections and ambient light read.
//!
//! Panorama mapping: Lambert's cylindrical equal-area projection of the upper
//! hemisphere. `u = azimuth / 2pi + 1/2` (azimuth `atan2(z, x)`), and
//! `v = 1 - y`, so `v = 0` is the zenith and `v = 1` the horizon. Every texel is
//! an upper-hemisphere direction, and equal `(u, v)` areas are equal solid
//! angles. The GLSL-free maths lives in `gfx/cloud_common.wgsl`; the functions
//! here mirror it.

/// Lattice hash of the procedural weather map (same constants as the cloud
/// shaders' 2D hash).
fn weather_hash(x: u32, y: u32) -> u32 {
    let mut h = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(2_654_435_761);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

/// Tiling 2D value noise at period cells per tile, in [0, 1].
fn weather_value(p: [f32; 2], period: i32) -> f32 {
    let corner = |cx: i32, cy: i32| {
        let wx = cx.rem_euclid(period) as u32;
        let wy = cy.rem_euclid(period) as u32;
        weather_hash(wx, wy) as f32 / u32::MAX as f32
    };
    let (ix, iy) = (p[0].floor(), p[1].floor());
    let (fx, fy) = (p[0] - ix, p[1] - iy);
    let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let (ix, iy) = (ix as i32, iy as i32);
    let a = corner(ix, iy);
    let b = corner(ix + 1, iy);
    let c = corner(ix, iy + 1);
    let d = corner(ix + 1, iy + 1);
    let top = a + (b - a) * ux;
    let bottom = c + (d - c) * ux;
    top + (bottom - top) * uy
}

/// Three-octave weather fbm (coverage) for tile coordinates p.
fn weather_fbm3(p: [f32; 2]) -> f32 {
    let at = |s: f32| [p[0] * s, p[1] * s];
    weather_value(at(4.0), 4) * 0.55
        + weather_value(at(8.0), 8) * 0.3
        + weather_value(at(16.0), 16) * 0.15
}

/// Two-octave weather fbm (type, wetness, top variation).
fn weather_fbm2(p: [f32; 2]) -> f32 {
    let at = |s: f32| [p[0] * s, p[1] * s];
    weather_value(at(4.0), 4) * 0.65 + weather_value(at(8.0), 8) * 0.35
}
#[cfg(test)]
use glam::Vec3;
use std::sync::Arc;

/// Maximum independent cloud layers in [`CloudSettings::layers`].
pub const MAX_CLOUD_LAYERS: usize = 4;
/// Maximum [`WeatherCell`]s honoured per frame; extra cells are dropped when
/// the settings are sanitised for rendering.
pub const MAX_WEATHER_CELLS: usize = 8;

/// A named point on the stratus-to-cumulonimbus type axis. The weather map and
/// [`WeatherCell::cloud_type`] use the same `0..=1` scale: `0` stratus, `0.5`
/// cumulus, `1` cumulonimbus. Other kinds are starting points for thin decks.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum CloudType {
    /// Thin flat sheet (type `0.0`).
    Stratus,
    /// Broken flat-bottomed deck (type `0.25`).
    Stratocumulus,
    /// Small-cell mid deck (type `0.38`).
    Altocumulus,
    /// Fair-weather billowing cloud (type `0.5`).
    Cumulus,
    /// Towering cloud (type `0.68`).
    CumulusCongestus,
    /// Storm cloud with an anvil (type `1.0`).
    Cumulonimbus,
    /// Thin streaky high sheet (type `0.15`). Based at 4.5 km or higher, a
    /// sheet renders as ice cloud: soft bands of fibres along the wind.
    Cirrus,
}

impl CloudType {
    /// The `0..=1` type value blended by the height profiles.
    pub fn value(self) -> f32 {
        match self {
            CloudType::Stratus => 0.0,
            CloudType::Stratocumulus => 0.25,
            CloudType::Altocumulus => 0.38,
            CloudType::Cumulus => 0.5,
            CloudType::CumulusCongestus => 0.68,
            CloudType::Cumulonimbus => 1.0,
            CloudType::Cirrus => 0.15,
        }
    }
}

/// One independent cloud layer. Layers march in ray order, so a camera above
/// the low deck looks down on it with the mid and high layers above the camera
/// still composited behind it. A layer with `coverage` `0` is skipped entirely
/// (no march cost). Build from a constructor and assign the fields you change;
/// the struct is `#[non_exhaustive]`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CloudLayer {
    /// Fraction of the weather map this layer tries to fill when the weather
    /// coverage is full, `0..=1`. `0` turns the layer off.
    pub coverage: f32,
    /// Extinction scale of the cloud material, `0..=10`.
    pub density: f32,
    /// Metres above sea level of the layer bottom.
    pub base_altitude: f32,
    /// Metres between the layer bottom and top.
    pub thickness: f32,
    /// Metres per base-noise period.
    pub scale: f32,
    /// Erosion of the cloud edges by high-frequency noise, `0..=1`.
    pub detail: f32,
    /// Default cloud type on the stratus-to-cumulonimbus axis, `0..=1`; the
    /// weather map and cells blend away from it (see [`CloudType::value`]).
    pub cloud_type: f32,
    /// Drift of the layer in world x and z, metres per second.
    pub wind: [f32; 2],
    /// Change of the shapes in place (noise scroll and weather evolution), per second.
    pub evolution: f32,
    /// Noise stretch in x and z (`[0.2, 5]`): a value below 1 lengthens the
    /// features along that axis (cirrus streaks along the wind). Ice sheets
    /// (4.5 km and higher) lay their fibres along `wind` instead and only
    /// lengthen their bands by half the smaller stretch.
    pub stretch: [f32; 2],
    /// Albedo tint multiplier per channel, `0..=4` (grey-blue darkens a deck).
    pub tint: [f32; 3],
    /// Metres per weather-map tile in world XZ. Larger tiles are broader fronts.
    pub weather_scale: f32,
    /// How strongly the weather map drives coverage, type and top variation,
    /// `0..=1`. `0` is a uniform layer of `coverage` and `cloud_type` everywhere.
    pub weather_amount: f32,
    /// Curl-noise distortion of the 3D detail, `0..=1`: bends wispy edges and
    /// breaks up regular lobes.
    pub curl: f32,
    /// Base wetness multiplier on density, `0..=3`; the weather map modulates it.
    pub wetness: f32,
}

impl Default for CloudLayer {
    fn default() -> Self {
        Self::cumulus()
    }
}

impl CloudLayer {
    /// An off layer (coverage `0`): the starting point for spare slots.
    pub fn off() -> Self {
        Self {
            coverage: 0.0,
            density: 0.0,
            base_altitude: 1500.0,
            thickness: 2000.0,
            scale: 9000.0,
            detail: 0.5,
            cloud_type: CloudType::Cumulus.value(),
            wind: [12.0, 4.0],
            evolution: 0.0,
            stretch: [1.0, 1.0],
            tint: [1.0, 1.0, 1.0],
            weather_scale: 70_000.0,
            weather_amount: 0.8,
            curl: 0.3,
            wetness: 1.0,
        }
    }

    /// Scattered fair-weather cumulus: flat base, billowy top. Coverage is
    /// kept low and the weather map gets a fine enough scale to leave broad
    /// clearings and clustered towers instead of a uniform popcorn field.
    pub fn cumulus() -> Self {
        Self {
            coverage: 0.2,
            density: 1.35,
            base_altitude: 1500.0,
            thickness: 2500.0,
            scale: 9000.0,
            detail: 0.55,
            cloud_type: CloudType::Cumulus.value(),
            weather_scale: 50_000.0,
            weather_amount: 0.8,
            curl: 0.3,
            ..Self::off()
        }
    }

    /// A low flat deck with a flat top and little weather variation, thick
    /// enough (1.6 km) to be marched, so its underside mottles.
    pub fn stratus() -> Self {
        Self {
            coverage: 0.95,
            density: 0.85,
            base_altitude: 800.0,
            thickness: 1600.0,
            scale: 12_000.0,
            detail: 0.3,
            cloud_type: CloudType::Stratus.value(),
            weather_amount: 0.35,
            curl: 0.15,
            ..Self::off()
        }
    }

    /// A towering storm cloud: dense column, dark base, anvil shelf at the top.
    pub fn cumulonimbus() -> Self {
        Self {
            coverage: 0.68,
            density: 1.3,
            base_altitude: 650.0,
            thickness: 5500.0,
            detail: 0.6,
            cloud_type: CloudType::Cumulonimbus.value(),
            // Low weather amount pins the type near cumulonimbus (with the
            // default 0.8 the weather map would blend it halfway to cumulus
            // and the anvil would never form).
            weather_amount: 0.45,
            curl: 0.4,
            wetness: 1.3,
            ..Self::off()
        }
    }

    /// A thin sheet of small mid-level cells.
    pub fn altocumulus() -> Self {
        Self {
            coverage: 0.62,
            density: 0.55,
            base_altitude: 2800.0,
            thickness: 500.0,
            scale: 2600.0,
            detail: 0.35,
            cloud_type: 0.25,
            weather_scale: 30_000.0,
            weather_amount: 0.75,
            curl: 0.2,
            ..Self::off()
        }
    }

    /// A thin streaky high sheet stretched along wind x; at its 6.5 km base it
    /// renders as ice cloud, fibres drawn out along the wind.
    pub fn cirrus() -> Self {
        Self {
            coverage: 0.35,
            density: 0.4,
            base_altitude: 6500.0,
            thickness: 700.0,
            scale: 16_000.0,
            detail: 0.85,
            cloud_type: CloudType::Cirrus.value(),
            wind: [22.0, 6.0],
            evolution: 0.03,
            stretch: [0.3, 1.0],
            weather_scale: 90_000.0,
            weather_amount: 0.8,
            curl: 0.5,
            wetness: 0.8,
            ..Self::off()
        }
    }

    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let d = Self::cumulus();
        Self {
            coverage: finite(self.coverage, d.coverage).clamp(0.0, 1.0),
            density: finite(self.density, d.density).clamp(0.0, 10.0),
            base_altitude: finite(self.base_altitude, d.base_altitude).clamp(0.0, 20_000.0),
            thickness: finite(self.thickness, d.thickness).clamp(100.0, 20_000.0),
            scale: finite(self.scale, d.scale).clamp(500.0, 200_000.0),
            detail: finite(self.detail, d.detail).clamp(0.0, 1.0),
            cloud_type: finite(self.cloud_type, d.cloud_type).clamp(0.0, 1.0),
            wind: self.wind.map(|c| finite(c, 0.0).clamp(-200.0, 200.0)),
            evolution: finite(self.evolution, d.evolution).clamp(0.0, 1.0),
            stretch: self.stretch.map(|c| finite(c, 1.0).clamp(0.2, 5.0)),
            tint: self.tint.map(|c| finite(c, 1.0).clamp(0.0, 4.0)),
            weather_scale: finite(self.weather_scale, d.weather_scale).clamp(2_000.0, 1_000_000.0),
            weather_amount: finite(self.weather_amount, d.weather_amount).clamp(0.0, 1.0),
            curl: finite(self.curl, d.curl).clamp(0.0, 1.0),
            wetness: finite(self.wetness, d.wetness).clamp(0.0, 3.0),
        }
    }

    fn lerp(a: &Self, b: &Self, t: f32) -> Self {
        let m = |x: f32, y: f32| x + (y - x) * t;
        let m2 = |x: [f32; 2], y: [f32; 2]| [m(x[0], y[0]), m(x[1], y[1])];
        let m3 = |x: [f32; 3], y: [f32; 3]| [m(x[0], y[0]), m(x[1], y[1]), m(x[2], y[2])];
        Self {
            coverage: m(a.coverage, b.coverage),
            density: m(a.density, b.density),
            base_altitude: m(a.base_altitude, b.base_altitude),
            thickness: m(a.thickness, b.thickness),
            scale: m(a.scale, b.scale),
            detail: m(a.detail, b.detail),
            cloud_type: m(a.cloud_type, b.cloud_type),
            wind: m2(a.wind, b.wind),
            evolution: m(a.evolution, b.evolution),
            stretch: m2(a.stretch, b.stretch),
            tint: m3(a.tint, b.tint),
            weather_scale: m(a.weather_scale, b.weather_scale),
            weather_amount: m(a.weather_amount, b.weather_amount),
            curl: m(a.curl, b.curl),
            wetness: m(a.wetness, b.wetness),
        }
    }
}

/// A circular region of world XZ that overrides the weather map: where a storm
/// sits, how wide its transition is, and how cloudy and tall it is. Move
/// `position` each frame to roll a front in; blend coverage to grow or burn off
/// a cell. Cells apply to every layer (a storm cell towers the low layer and
/// decks the high one). At most [`MAX_WEATHER_CELLS`] are honoured.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct WeatherCell {
    /// Centre in world x and z, metres.
    pub position: [f32; 2],
    /// Radius in metres at which the override reaches zero.
    pub radius: f32,
    /// Softness of the edge as a fraction of `radius`, `0..=1` (`1` is a cone).
    pub falloff: f32,
    /// Coverage inside the cell, `0..=1` (blended by falloff).
    pub coverage: f32,
    /// Cloud type inside the cell on the `0..=1` axis.
    pub cloud_type: f32,
    /// Density multiplier inside the cell, `0..=3`.
    pub density: f32,
}

impl WeatherCell {
    /// A full-coverage cell of dense cumulus at `position` with the given radius.
    pub fn new(position: [f32; 2], radius: f32) -> Self {
        Self {
            position,
            radius,
            falloff: 0.5,
            coverage: 1.0,
            cloud_type: CloudType::CumulusCongestus.value(),
            density: 1.5,
        }
    }

    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        Self {
            position: [finite(self.position[0], 0.0), finite(self.position[1], 0.0)],
            radius: finite(self.radius, 10_000.0).clamp(100.0, 2_000_000.0),
            falloff: finite(self.falloff, 0.5).clamp(0.0, 1.0),
            coverage: finite(self.coverage, 1.0).clamp(0.0, 1.0),
            cloud_type: finite(self.cloud_type, 0.68).clamp(0.0, 1.0),
            density: finite(self.density, 1.5).clamp(0.0, 3.0),
        }
    }

    fn neutral_like(other: &Self) -> Self {
        Self {
            position: other.position,
            radius: other.radius,
            falloff: 0.5,
            coverage: 0.0,
            cloud_type: other.cloud_type,
            density: 1.0,
        }
    }
}

/// A developer-supplied weather map replacing the procedural one for every
/// layer: RGBA8, tiled over each layer's `weather_scale`. R is coverage, G is
/// cloud type (`0` stratus to `1` cumulonimbus), B is wetness/density and A is
/// top-height variation. Wrapped in an `Arc` so assigning weather states and
/// blending them each frame does not copy the pixels.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CloudWeatherMap {
    /// Texels across (the map repeats in both axes).
    pub width: u32,
    /// Texels down.
    pub height: u32,
    /// Row-major RGBA8 pixels, `width * height * 4` bytes.
    pub rgba: Vec<u8>,
}

impl CloudWeatherMap {
    /// A map from RGBA8 pixels, or `None` when the size does not match.
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Option<Self> {
        let map = Self {
            width,
            height,
            rgba,
        };
        map.is_valid().then_some(map)
    }

    /// The procedural weather every layer uses while no map is supplied:
    /// `size` x `size` texels of tiling value-noise fbm, coverage in R (three
    /// octaves) and type, wetness and top variation in G, B and A (two
    /// octaves each). A useful starting point for a painted map.
    pub fn procedural(size: u32) -> Self {
        let size = size.clamp(16, 1024);
        let mut rgba = Vec::with_capacity((size * size * 4) as usize);
        let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        for y in 0..size {
            for x in 0..size {
                let p = [
                    (x as f32 + 0.5) / size as f32,
                    (y as f32 + 0.5) / size as f32,
                ];
                let at = |dx: f32, dy: f32| [p[0] + dx, p[1] + dy];
                rgba.push(byte(weather_fbm3(p)));
                rgba.push(byte(weather_fbm2(at(0.37, 0.73))));
                rgba.push(byte(weather_fbm2(at(0.61, 0.19))));
                rgba.push(byte(weather_fbm2(at(0.13, 0.47))));
            }
        }
        Self {
            width: size,
            height: size,
            rgba,
        }
    }

    fn is_valid(&self) -> bool {
        self.width >= 1
            && self.height >= 1
            && self.width <= 8192
            && self.height <= 8192
            && self.rgba.len()
                == (self.width as usize)
                    .saturating_mul(self.height as usize)
                    .saturating_mul(4)
    }
}

/// Cloud layers, weather and look. Build from one of the presets and assign the
/// fields you change; the struct is `#[non_exhaustive]`. Everything can change
/// every frame (see [`CloudSettings::lerp`] and [`CloudWeatherTransition`])
/// with no shader or pipeline rebuild.
///
/// Clouds take their sun and sky colours from [`crate::render::AtmosphereSettings`].
/// When `RenderSettings::clouds` is on and `RenderSettings::atmosphere` is `None`,
/// the sky is drawn with `AtmosphereSettings::default()` but with
/// `drive_lighting` off, so the forward lighting is not changed.
///
/// Migration from the flat single-layer settings: `coverage`, `density`,
/// `base_altitude`, `thickness`, `scale`, `detail`, `wind` and `evolution`
/// moved into `layers[0]` (and the other layers); `silver_lining`, `ambient`,
/// `quality` and `shadow_strength` stayed at the top level. For example,
/// `settings.coverage = 0.7` becomes `settings.layers[0].coverage = 0.7`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CloudSettings {
    /// The independent layers, low to high plus a spare. A layer whose
    /// coverage is `0` is skipped and costs nothing.
    pub layers: [CloudLayer; MAX_CLOUD_LAYERS],
    /// March steps of the view clouds (see [`CloudQuality`]).
    pub quality: CloudQuality,
    /// How much the layers darken the sun on the ground, fog and the clouds'
    /// own shading, `0..=1`. `0` turns the cloud shadow map off, so the
    /// pass is not recorded.
    pub shadow_strength: f32,
    /// Forward-scatter highlight strength (the silver lining), `0..=5`.
    pub silver_lining: f32,
    /// Sky-light contribution scale, `0..=5`.
    pub ambient: f32,
    /// Global albedo multiplier per channel, `0..=4` (multiplied by each
    /// layer's `tint`).
    pub albedo: [f32; 3],
    /// Sun-light tint and multiplier per channel, `0..=4`.
    pub sun_tint: [f32; 3],
    /// Ambient-light tint per channel, `0..=4`.
    pub ambient_tint: [f32; 3],
    /// Beer-powder strength, `0..=1`: thin edges scatter light instead of
    /// only absorbing it (bright rims). `0.5` is the classic balance.
    pub powder: f32,
    /// Forward Henyey-Greenstein lobe anisotropy, `0..=0.95`.
    pub phase_forward: f32,
    /// Back lobe anisotropy, `-0.9..=0.9` (negative is the usual back-scatter).
    pub phase_back: f32,
    /// Weight of the second multiple-scattering octave, `0..=2`.
    pub scatter_octave2: f32,
    /// Weight of the third multiple-scattering octave, `0..=2`.
    pub scatter_octave3: f32,
    /// Optical-depth attenuation of the higher octaves, `0..=1` (each octave
    /// attenuates by this factor again).
    pub scatter_attenuation: f32,
    /// Precipitation hint, `0..=1`: darkens cloud bases (and, in presets,
    /// accompanies a lowered base).
    pub precipitation: f32,
    /// Extra storm darkening, `0..=1`: dims sun and ambient through the depth
    /// of each layer, strongest toward the bases.
    pub storm_darkening: f32,
    /// Weather override regions (see [`WeatherCell`]).
    pub weather_cells: Vec<WeatherCell>,
    /// Developer weather map replacing the procedural one, if any.
    pub weather_map: Option<Arc<CloudWeatherMap>>,
}

/// Step counts of the view clouds. The fine step inside cloud is the layer
/// thickness divided by about 1.1 times the view steps (clamped to 16 to 96 m,
/// then scaled up with distance along the ray), with coarser steps through
/// empty space. Thin layers (cirrus, altostratus) march with a few fixed
/// samples instead of the full budget. Light steps march a widening cone toward
/// the sun and every level adds one long-range sample past the cone. The
/// panorama used for reflections does not change with the level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CloudQuality {
    /// 32 view steps and 3 light cone steps per sample.
    Low,
    /// 48 view steps and 4 light cone steps per sample (the default).
    #[default]
    Medium,
    /// 64 view steps and 6 light cone steps per sample.
    High,
}

/// View steps per ray and light steps per sample of a quality level.
pub(crate) fn quality_params(quality: CloudQuality) -> (u32, u32) {
    match quality {
        CloudQuality::Low => (32, 3),
        CloudQuality::Medium => (48, 4),
        CloudQuality::High => (64, 6),
    }
}

/// Size of the sky environment panorama, texels.
pub(crate) const PANORAMA_SIZE: (u32, u32) = (1024, 512);
/// March steps per panorama ray (per thick layer; thin layers use fewer).
pub(crate) const PANORAMA_STEPS: u32 = 48;
/// Refresh stride of the panorama: each frame refreshes one texel in each `N x N` block.
pub(crate) const PANORAMA_STRIDE: u32 = 8;

/// Largest distance the view rays march, metres. Clouds fade out toward it.
pub(crate) const MAX_MARCH_DISTANCE: f32 = 60_000.0;

impl Default for CloudSettings {
    fn default() -> Self {
        Self::fair_weather()
    }
}

fn off_layers() -> [CloudLayer; MAX_CLOUD_LAYERS] {
    [
        CloudLayer::off(),
        CloudLayer::off(),
        CloudLayer::off(),
        CloudLayer::off(),
    ]
}

/// A cloud setting with every look knob at its classic value and all layers
/// off; presets assign layers on top of it.
fn base_settings() -> CloudSettings {
    CloudSettings {
        layers: off_layers(),
        quality: CloudQuality::Medium,
        shadow_strength: 0.8,
        silver_lining: 0.6,
        ambient: 1.0,
        albedo: [1.0, 1.0, 1.0],
        sun_tint: [1.0, 1.0, 1.0],
        ambient_tint: [1.0, 1.0, 1.0],
        powder: 0.5,
        phase_forward: 0.8,
        phase_back: -0.3,
        scatter_octave2: 0.5,
        scatter_octave3: 0.25,
        scatter_attenuation: 0.5,
        precipitation: 0.0,
        storm_darkening: 0.0,
        weather_cells: Vec::new(),
        weather_map: None,
    }
}

impl CloudSettings {
    /// The low layer of this setting (the old flat fields' home).
    pub fn low_layer(&self) -> &CloudLayer {
        &self.layers[0]
    }

    /// Scattered cumulus plus faint cirrus: the default.
    pub fn fair_weather() -> Self {
        let mut settings = base_settings();
        settings.layers[0] = CloudLayer::cumulus();
        settings.layers[2] = CloudLayer {
            coverage: 0.085,
            density: 0.16,
            ..CloudLayer::cirrus()
        };
        settings
    }

    /// Towering cumulus congestus with a cirrus veil above.
    pub fn cumulus_congestus() -> Self {
        let mut settings = base_settings();
        settings.layers[0] = CloudLayer {
            coverage: 0.33,
            density: 1.35,
            thickness: 4200.0,
            scale: 11_000.0,
            cloud_type: 0.6,
            detail: 0.5,
            weather_scale: 60_000.0,
            weather_amount: 0.85,
            curl: 0.3,
            ..CloudLayer::cumulus()
        };
        settings.layers[2] = CloudLayer {
            coverage: 0.35,
            ..CloudLayer::cirrus()
        };
        settings
    }

    /// A broken flat-bottomed stratocumulus deck: weather cells and patches.
    pub fn stratocumulus() -> Self {
        let mut settings = base_settings();
        settings.layers[0] = CloudLayer {
            coverage: 0.88,
            density: 1.2,
            base_altitude: 1100.0,
            thickness: 1600.0,
            scale: 7000.0,
            detail: 0.45,
            cloud_type: CloudType::Stratocumulus.value(),
            weather_amount: 0.9,
            curl: 0.2,
            ..CloudLayer::cumulus()
        };
        settings.layers[2] = CloudLayer {
            coverage: 0.15,
            ..CloudLayer::cirrus()
        };
        settings
    }

    /// A continuous grey-white stratus deck with an altostratus sheet above.
    pub fn overcast() -> Self {
        let mut settings = base_settings();
        settings.layers[0] = CloudLayer::stratus();
        settings.layers[1] = CloudLayer {
            coverage: 0.55,
            density: 0.6,
            base_altitude: 2600.0,
            thickness: 1000.0,
            scale: 14_000.0,
            detail: 0.5,
            cloud_type: 0.12,
            wind: [9.0, 5.0],
            stretch: [0.6, 1.0],
            weather_amount: 0.5,
            curl: 0.2,
            ..CloudLayer::stratus()
        };
        settings.silver_lining = 0.2;
        // Diffuse light under a full deck casts almost no hard shadow.
        settings.shadow_strength = 0.95;
        settings
    }

    /// A thin layer of small mid-level cells, nothing else.
    pub fn altocumulus() -> Self {
        let mut settings = base_settings();
        settings.layers[1] = CloudLayer::altocumulus();
        settings.layers[2] = CloudLayer {
            coverage: 0.1,
            ..CloudLayer::cirrus()
        };
        settings
    }

    /// Thin streaky cirrus only, stretched along the wind.
    pub fn cirrus() -> Self {
        let mut settings = base_settings();
        settings.layers[2] = CloudLayer::cirrus();
        settings
    }

    /// Thin, fibrous streaks with little cover (a sparse cirrus deck).
    pub fn wispy() -> Self {
        let mut settings = base_settings();
        settings.layers[2] = CloudLayer {
            coverage: 0.22,
            density: 0.5,
            base_altitude: 5200.0,
            thickness: 1200.0,
            detail: 0.8,
            ..CloudLayer::cirrus()
        };
        settings
    }

    /// Dense towering cover: a cumulonimbus layer with an anvil, a dark
    /// altostratus sheet and cirrus debris above.
    pub fn stormy() -> Self {
        let mut settings = base_settings();
        settings.layers[0] = CloudLayer::cumulonimbus();
        settings.layers[1] = CloudLayer {
            coverage: 0.5,
            density: 0.8,
            base_altitude: 3800.0,
            thickness: 1200.0,
            scale: 14_000.0,
            detail: 0.5,
            cloud_type: 0.1,
            wind: [14.0, 2.0],
            tint: [0.75, 0.78, 0.85],
            weather_amount: 0.6,
            curl: 0.2,
            ..CloudLayer::stratus()
        };
        settings.layers[2] = CloudLayer {
            coverage: 0.35,
            density: 0.5,
            base_altitude: 7500.0,
            thickness: 900.0,
            ..CloudLayer::cirrus()
        };
        settings.silver_lining = 0.3;
        settings.ambient = 1.0;
        settings.precipitation = 0.25;
        settings.storm_darkening = 0.1;
        settings
    }

    /// Alias of [`CloudSettings::stormy`].
    pub fn storm() -> Self {
        Self::stormy()
    }

    /// A dense low deck to fly above, with altostratus higher up (the
    /// sea-of-clouds view). Put the camera above `layers[0]` and look down.
    pub fn sea_of_clouds() -> Self {
        let mut settings = base_settings();
        settings.layers[0] = CloudLayer {
            coverage: 0.8,
            density: 1.2,
            base_altitude: 1200.0,
            thickness: 1800.0,
            scale: 6500.0,
            detail: 0.5,
            cloud_type: 0.5,
            weather_amount: 0.6,
            curl: 0.25,
            ..CloudLayer::cumulus()
        };
        settings.layers[1] = CloudLayer {
            coverage: 0.38,
            density: 0.35,
            base_altitude: 3600.0,
            thickness: 700.0,
            scale: 15_000.0,
            detail: 0.5,
            cloud_type: 0.12,
            wind: [8.0, 4.0],
            stretch: [0.5, 1.0],
            weather_amount: 0.8,
            curl: 0.2,
            tint: [0.9, 0.92, 1.0],
            ..CloudLayer::stratus()
        };
        settings
    }

    /// Blend between two weather states: every numeric field lerps, cells
    /// fade in and out by index, and a weather map switches at the midpoint
    /// (maps only modulate, so the switch stays soft). `t` is clamped to
    /// `0..=1`; non-finite `t` means `0`. The result is sanitised, so a
    /// transition can run every frame with no hitches.
    pub fn lerp(a: &Self, b: &Self, t: f32) -> Self {
        let t = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if t <= 0.0 {
            return a.sanitised();
        }
        if t >= 1.0 {
            return b.sanitised();
        }
        let a = a.sanitised();
        let b = b.sanitised();
        let m = |x: f32, y: f32| x + (y - x) * t;
        let m3 = |x: [f32; 3], y: [f32; 3]| [m(x[0], y[0]), m(x[1], y[1]), m(x[2], y[2])];
        let mut layers = off_layers();
        for i in 0..MAX_CLOUD_LAYERS {
            layers[i] = CloudLayer::lerp(&a.layers[i], &b.layers[i], t);
        }
        let cell_count = a.weather_cells.len().max(b.weather_cells.len());
        let mut cells = Vec::with_capacity(cell_count);
        for i in 0..cell_count {
            let ca = a
                .weather_cells
                .get(i)
                .cloned()
                .unwrap_or_else(|| WeatherCell::neutral_like(&b.weather_cells[i]));
            let cb = b
                .weather_cells
                .get(i)
                .cloned()
                .unwrap_or_else(|| WeatherCell::neutral_like(&a.weather_cells[i]));
            cells.push(WeatherCell {
                position: [
                    m(ca.position[0], cb.position[0]),
                    m(ca.position[1], cb.position[1]),
                ],
                radius: m(ca.radius, cb.radius),
                falloff: m(ca.falloff, cb.falloff),
                coverage: m(ca.coverage, cb.coverage),
                cloud_type: m(ca.cloud_type, cb.cloud_type),
                density: m(ca.density, cb.density),
            });
        }
        Self {
            layers,
            quality: if t < 0.5 { a.quality } else { b.quality },
            shadow_strength: m(a.shadow_strength, b.shadow_strength),
            silver_lining: m(a.silver_lining, b.silver_lining),
            ambient: m(a.ambient, b.ambient),
            albedo: m3(a.albedo, b.albedo),
            sun_tint: m3(a.sun_tint, b.sun_tint),
            ambient_tint: m3(a.ambient_tint, b.ambient_tint),
            powder: m(a.powder, b.powder),
            phase_forward: m(a.phase_forward, b.phase_forward),
            phase_back: m(a.phase_back, b.phase_back),
            scatter_octave2: m(a.scatter_octave2, b.scatter_octave2),
            scatter_octave3: m(a.scatter_octave3, b.scatter_octave3),
            scatter_attenuation: m(a.scatter_attenuation, b.scatter_attenuation),
            precipitation: m(a.precipitation, b.precipitation),
            storm_darkening: m(a.storm_darkening, b.storm_darkening),
            weather_cells: cells,
            weather_map: if t < 0.5 {
                a.weather_map
            } else {
                b.weather_map
            },
        }
        .sanitised()
    }

    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let d = Self::fair_weather();
        let mut layers = off_layers();
        for i in 0..MAX_CLOUD_LAYERS {
            layers[i] = self.layers[i].sanitised();
        }
        let tint = |c: [f32; 3]| c.map(|v| finite(v, 1.0).clamp(0.0, 4.0));
        Self {
            layers,
            quality: self.quality,
            shadow_strength: finite(self.shadow_strength, d.shadow_strength).clamp(0.0, 1.0),
            silver_lining: finite(self.silver_lining, d.silver_lining).clamp(0.0, 5.0),
            ambient: finite(self.ambient, d.ambient).clamp(0.0, 5.0),
            albedo: tint(self.albedo),
            sun_tint: tint(self.sun_tint),
            ambient_tint: tint(self.ambient_tint),
            powder: finite(self.powder, d.powder).clamp(0.0, 1.0),
            phase_forward: finite(self.phase_forward, d.phase_forward).clamp(0.0, 0.95),
            phase_back: finite(self.phase_back, d.phase_back).clamp(-0.9, 0.9),
            scatter_octave2: finite(self.scatter_octave2, d.scatter_octave2).clamp(0.0, 2.0),
            scatter_octave3: finite(self.scatter_octave3, d.scatter_octave3).clamp(0.0, 2.0),
            scatter_attenuation: finite(self.scatter_attenuation, d.scatter_attenuation)
                .clamp(0.0, 1.0),
            precipitation: finite(self.precipitation, d.precipitation).clamp(0.0, 1.0),
            storm_darkening: finite(self.storm_darkening, d.storm_darkening).clamp(0.0, 1.0),
            weather_cells: self
                .weather_cells
                .iter()
                .take(MAX_WEATHER_CELLS)
                .map(WeatherCell::sanitised)
                .collect(),
            weather_map: self.weather_map.clone().filter(|map| map.is_valid()),
        }
    }
}

/// A timed blend between two weather states. Call [`CloudWeatherTransition::advance`]
/// with the frame delta and assign the result to the render settings; the
/// renderer advances nothing itself.
///
/// ```no_run
/// # fn drive(renderer: &mut dream::gfx::Renderer, dt: f32, from: dream::render::CloudSettings, to: dream::render::CloudSettings) {
/// use dream::render::{CloudSettings, CloudWeatherTransition, RenderSettings};
/// let mut transition = CloudWeatherTransition::new(from, to, 20.0);
/// // each frame:
/// let clouds = transition.advance(dt);
/// let mut settings = RenderSettings::medium();
/// settings.clouds = Some(clouds);
/// renderer.set_render_settings(settings);
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct CloudWeatherTransition {
    from: CloudSettings,
    to: CloudSettings,
    duration: f32,
    elapsed: f32,
}

impl CloudWeatherTransition {
    /// Blend from `from` to `to` over `duration` seconds of advanced time. A
    /// non-finite or non-positive duration completes immediately.
    pub fn new(from: CloudSettings, to: CloudSettings, duration: f32) -> Self {
        let duration = if duration.is_finite() && duration > 0.0 {
            duration
        } else {
            0.0
        };
        Self {
            from,
            to,
            duration,
            elapsed: 0.0,
        }
    }

    /// The blended settings at the current progress.
    pub fn current(&self) -> CloudSettings {
        CloudSettings::lerp(&self.from, &self.to, self.progress())
    }

    /// Advance by `dt` seconds and return the new blended settings.
    pub fn advance(&mut self, dt: f32) -> CloudSettings {
        if dt.is_finite() && dt > 0.0 {
            self.elapsed += dt;
        }
        self.current()
    }

    /// Progress in `0..=1` (a zero duration is already done).
    pub fn progress(&self) -> f32 {
        if self.duration <= 0.0 {
            1.0
        } else {
            (self.elapsed / self.duration).clamp(0.0, 1.0)
        }
    }

    /// Whether the blend has reached `to`.
    pub fn is_done(&self) -> bool {
        self.progress() >= 1.0
    }
}

#[cfg(test)]
/// Unit direction to panorama uv in `[0, 1]^2`. Directions below the horizon
/// are not representable: they fold onto the horizon row.
pub(crate) fn panorama_uv(dir: Vec3) -> [f32; 2] {
    let d = dir.normalize_or_zero();
    let phi = d.z.atan2(d.x);
    let u = phi / std::f32::consts::TAU + 0.5;
    let v = 1.0 - d.y.clamp(0.0, 1.0);
    [u, v]
}

#[cfg(test)]
/// Panorama uv to unit direction (inverse of [`panorama_uv`]).
pub(crate) fn panorama_dir(uv: [f32; 2]) -> Vec3 {
    let phi = (uv[0] - 0.5) * std::f32::consts::TAU;
    let y = 1.0 - uv[1];
    let s = (1.0 - y * y).max(0.0).sqrt();
    Vec3::new(s * phi.cos(), y, s * phi.sin())
}

/// Texel offset `(x, y)` refreshed in frame `frame` with refresh stride `n`
/// (`n` a power of two). Over `n * n` consecutive frames the offsets form a
/// permutation of the `n x n` block (a Bayer-like ordering by bit interleave).
pub(crate) fn refresh_offset(frame: u64, n: u32) -> (u32, u32) {
    let n = n.max(1);
    let bits = n.trailing_zeros();
    let index = (frame % (u64::from(n) * u64::from(n))) as u32;
    let (mut x, mut y) = (0u32, 0u32);
    for b in 0..bits {
        x |= ((index >> (2 * b)) & 1) << b;
        y |= ((index >> (2 * b + 1)) & 1) << b;
    }
    (x, y)
}

#[cfg(test)]
/// CPU port of `cloud_smoothstep`.
pub(crate) fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
/// CPU port of `cloud_profile` in `cloud_common.wgsl`: the per-type height
/// profile at height fraction `h` for cloud type `ty` and column top `top`.
pub(crate) fn profile(h: f32, top: f32, ty: f32) -> f32 {
    let p_stratus = smoothstep(0.0, 0.1, h) * (1.0 - smoothstep(0.55, 1.0, h));
    let p_cumulus = smoothstep(0.0, 0.12, h) * (1.0 - smoothstep(top * 0.45, top, h));
    let body = smoothstep(0.0, 0.08, h) * (1.0 - smoothstep(0.8, 1.0, h));
    let anvil = smoothstep(0.78, 0.9, h) * (1.0 - smoothstep(0.94, 1.0, h));
    let p_cb = body.max(anvil);
    let w_cb = smoothstep(0.62, 0.88, ty);
    let w_stratus = 1.0 - smoothstep(0.12, 0.38, ty);
    let w_cumulus = (1.0 - w_cb - w_stratus).clamp(0.0, 1.0);
    let sum = w_stratus + w_cumulus + w_cb;
    ((p_stratus * w_stratus + p_cumulus * w_cumulus + p_cb * w_cb) / sum.max(1e-6)).clamp(0.0, 1.0)
}

#[cfg(test)]
/// CPU port of `cloud_coverage_remap` in `cloud_common.wgsl`: the part of the
/// base shape above `1 - coverage`, stretched back to `0..=1` and thinned at low
/// coverage.
pub(crate) fn coverage_shape(shape: f32, coverage: f32) -> f32 {
    if coverage <= 0.0 {
        return 0.0;
    }
    let t = ((shape - (1.0 - coverage)) / coverage.max(1e-6)).clamp(0.0, 1.0);
    t * (0.5 + 0.5 * coverage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clouds_procedural_weather_tiles_and_varies() {
        let map = CloudWeatherMap::procedural(64);
        assert_eq!((map.width, map.height), (64, 64));
        assert!(map.is_valid());
        assert_eq!(map, CloudWeatherMap::procedural(64), "deterministic");
        assert_eq!(CloudWeatherMap::procedural(1).width, 16);
        assert_eq!(CloudWeatherMap::procedural(1 << 20).width, 1024);
        let at = |x: u32, y: u32, c: usize| map.rgba[((y * 64 + x) * 4) as usize + c] as i32;
        for c in 0..4 {
            let (mut lo, mut hi) = (255, 0);
            let (mut seam, mut inner) = (0, 0);
            for y in 0..64 {
                for x in 0..64 {
                    lo = lo.min(at(x, y, c));
                    hi = hi.max(at(x, y, c));
                }
                // The wrap step (last texel to first) is no rougher than a
                // step inside the map: the map repeats without a seam.
                seam = seam.max((at(63, y, c) - at(0, y, c)).abs());
                seam = seam.max((at(y, 63, c) - at(y, 0, c)).abs());
                for x in 0..63 {
                    inner = inner.max((at(x + 1, y, c) - at(x, y, c)).abs());
                    inner = inner.max((at(y, x + 1, c) - at(y, x, c)).abs());
                }
            }
            assert!(hi - lo > 60, "channel {c} varies: {lo}..{hi}");
            assert!(
                seam <= inner + 2,
                "channel {c} seam {seam} vs inner {inner}"
            );
        }
    }

    #[test]
    fn clouds_settings_sanitise_and_presets() {
        assert_eq!(CloudSettings::default(), CloudSettings::fair_weather());
        assert_eq!(CloudQuality::default(), CloudQuality::Medium);
        let mut wild = CloudSettings::fair_weather();
        wild.layers[0].coverage = 3.0;
        wild.layers[0].density = f32::NAN;
        wild.layers[0].thickness = -5.0;
        wild.layers[0].wind = [1.0e6, f32::INFINITY];
        wild.layers[0].tint = [f32::NAN, 9.0, -1.0];
        wild.shadow_strength = 7.0;
        wild.precipitation = f32::NAN;
        wild.phase_forward = 2.0;
        let wild = wild.sanitised();
        assert_eq!(wild.layers[0].coverage, 1.0);
        assert_eq!(wild.layers[0].density, 1.35);
        assert_eq!(wild.layers[0].thickness, 100.0);
        assert_eq!(wild.layers[0].wind, [200.0, 0.0]);
        assert_eq!(wild.layers[0].tint, [1.0, 4.0, 0.0]);
        assert_eq!(wild.shadow_strength, 1.0);
        assert_eq!(wild.precipitation, 0.0);
        assert_eq!(wild.phase_forward, 0.95);
        let nan_shadow = CloudSettings {
            shadow_strength: f32::NAN,
            ..CloudSettings::fair_weather()
        }
        .sanitised();
        assert_eq!(nan_shadow.shadow_strength, 0.8);
        assert_eq!(CloudSettings::fair_weather().shadow_strength, 0.8);
        // Every preset has at least one live layer and sanitises to itself.
        for preset in [
            CloudSettings::fair_weather(),
            CloudSettings::overcast(),
            CloudSettings::wispy(),
            CloudSettings::stormy(),
            CloudSettings::storm(),
            CloudSettings::cumulus_congestus(),
            CloudSettings::stratocumulus(),
            CloudSettings::altocumulus(),
            CloudSettings::cirrus(),
            CloudSettings::sea_of_clouds(),
        ] {
            assert!(
                preset.layers.iter().any(|l| l.coverage > 0.0),
                "preset without a live layer"
            );
            assert_eq!(preset.sanitised(), preset);
        }
        assert_eq!(CloudSettings::storm(), CloudSettings::stormy());
        assert!(CloudSettings::overcast().layers[0].coverage > 0.9);
        assert!(CloudSettings::wispy().layers[2].coverage < 0.3);
        assert!(CloudSettings::stormy().layers[0].density > 1.0);
        assert!(CloudSettings::stormy().precipitation > 0.0);
        assert!(CloudSettings::fair_weather().layers[2].coverage > 0.0);
        let (low, med, high) = (
            quality_params(CloudQuality::Low),
            quality_params(CloudQuality::Medium),
            quality_params(CloudQuality::High),
        );
        assert!(low.0 < med.0 && med.0 < high.0);
        assert_eq!(med, (48, 4));
    }

    #[test]
    fn clouds_weather_cells_and_map_sanitise() {
        let mut cell = WeatherCell::new([100.0, -200.0], 20_000.0);
        cell.radius = f32::NAN;
        cell.coverage = 9.0;
        let cell = cell.sanitised();
        assert_eq!(cell.radius, 10_000.0);
        assert_eq!(cell.coverage, 1.0);
        let mut settings = CloudSettings::fair_weather();
        settings.weather_cells = (0..20)
            .map(|i| WeatherCell::new([i as f32, 0.0], 1000.0))
            .collect();
        settings.weather_map = Some(Arc::new(CloudWeatherMap {
            width: 2,
            height: 2,
            rgba: vec![0u8; 3],
        }));
        let settings = settings.sanitised();
        assert_eq!(settings.weather_cells.len(), MAX_WEATHER_CELLS);
        assert!(settings.weather_map.is_none());
        let map = CloudWeatherMap::new(2, 1, vec![255u8; 8]).expect("valid map");
        assert!(CloudWeatherMap::new(2, 1, vec![0u8; 7]).is_none());
        let mut settings = CloudSettings::fair_weather();
        settings.weather_map = Some(Arc::new(map));
        assert!(settings.sanitised().weather_map.is_some());
    }

    #[test]
    fn clouds_lerp_and_transition_reach_both_states() {
        let a = CloudSettings::fair_weather();
        let b = CloudSettings::stormy();
        assert_eq!(CloudSettings::lerp(&a, &b, 0.0), a.sanitised());
        assert_eq!(CloudSettings::lerp(&a, &b, 1.0), b.sanitised());
        assert_eq!(CloudSettings::lerp(&a, &b, f32::NAN), a.sanitised());
        let mid = CloudSettings::lerp(&a, &b, 0.5);
        let expect = (a.layers[0].coverage + b.layers[0].coverage) / 2.0;
        assert!((mid.layers[0].coverage - expect).abs() < 1e-6);
        assert!((mid.precipitation - b.precipitation / 2.0).abs() < 1e-6);
        // A cell present on one side only fades through zero coverage.
        let mut with_cell = CloudSettings::fair_weather();
        with_cell.weather_cells = vec![WeatherCell::new([0.0, 0.0], 30_000.0)];
        let faded = CloudSettings::lerp(&a, &with_cell, 0.5);
        assert_eq!(faded.weather_cells.len(), 1);
        assert!((faded.weather_cells[0].coverage - 0.5).abs() < 1e-6);
        let transition = CloudWeatherTransition::new(a.clone(), b.clone(), 0.0);
        assert!(transition.is_done());
        assert_eq!(transition.current(), b.sanitised());
        let mut transition = CloudWeatherTransition::new(a.clone(), b, 10.0);
        transition.advance(5.0);
        assert_eq!(transition.progress(), 0.5);
        assert!(!transition.is_done());
        transition.advance(f32::INFINITY);
        assert_eq!(transition.progress(), 0.5);
        transition.advance(100.0);
        assert!(transition.is_done());
    }

    #[test]
    fn clouds_panorama_round_trips_and_stays_in_unit_square() {
        let mut worst = 0.0f32;
        for i in 0..64 {
            for j in 0..33 {
                let phi = i as f32 / 64.0 * std::f32::consts::TAU - std::f32::consts::PI;
                let el = j as f32 / 32.0 * std::f32::consts::FRAC_PI_2;
                let dir = Vec3::new(el.cos() * phi.cos(), el.sin(), el.cos() * phi.sin());
                let uv = panorama_uv(dir);
                assert!(
                    (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]),
                    "uv {uv:?} for {dir:?}"
                );
                let back = panorama_dir(uv);
                worst = worst.max((back - dir).abs().max_element());
            }
        }
        assert!(worst < 1e-4, "round trip error {worst}");
        assert!(panorama_uv(Vec3::Y)[1].abs() < 1e-6);
        assert!(panorama_uv(Vec3::X)[1] - 1.0 < 1e-6);
    }

    #[test]
    fn clouds_refresh_sequence_visits_every_offset_once_per_cycle() {
        for n in [2u32, 4] {
            for cycle in 0..3u64 {
                let mut seen = std::collections::HashSet::new();
                for f in 0..u64::from(n * n) {
                    let (x, y) = refresh_offset(cycle * u64::from(n * n) + f, n);
                    assert!(x < n && y < n);
                    assert!(seen.insert((x, y)), "offset repeated in cycle");
                }
                assert_eq!(seen.len(), (n * n) as usize);
            }
        }
    }

    #[test]
    fn clouds_profiles_stay_in_range_and_match_their_kind() {
        for i in 0..=20 {
            let h = i as f32 / 20.0;
            for ty in [0.0f32, 0.25, 0.5, 0.68, 1.0] {
                let p = profile(h, 0.8, ty);
                assert!((0.0..=1.0).contains(&p), "profile {p} at h {h} type {ty}");
            }
        }
        // Flat sheet: already dense just above the base, gone at the top.
        assert!(profile(0.1, 0.8, 0.0) > 0.9);
        assert_eq!(profile(1.0, 0.8, 0.0), 0.0);
        // Cumulus: rounded dome that ends at the column top.
        assert_eq!(profile(0.9, 0.8, 0.5), 0.0);
        assert!(profile(0.5, 0.8, 0.5) > profile(0.05, 0.8, 0.5));
        // Cumulonimbus: dense body high up and an anvil shelf near the top.
        assert!(profile(0.85, 1.0, 1.0) > 0.7);
        assert!(profile(0.6, 1.0, 1.0) > profile(0.6, 1.0, 0.5));
        assert_eq!(coverage_shape(0.9, 0.0), 0.0);
    }

    #[test]
    fn clouds_coverage_grows_from_cores() {
        // Below the threshold is empty, the densest core is full.
        assert_eq!(coverage_shape(0.5, 0.3), 0.0);
        assert_eq!(coverage_shape(1.0, 1.0), 1.0);
        // More coverage never removes cloud: density rises with coverage at
        // every base value, so clouds grow outward instead of moving.
        for i in 0..=20 {
            let shape = i as f32 / 20.0;
            let mut last = 0.0;
            for c in 1..=20 {
                let d = coverage_shape(shape, c as f32 / 20.0);
                assert!((0.0..=1.0).contains(&d));
                assert!(d >= last - 1e-6, "shape {shape} coverage {c}");
                last = d;
            }
        }
        // The base volume is equalised to uniform, so the filled fraction
        // follows the coverage.
        for c in [0.2f32, 0.5, 0.8] {
            let n = 1000;
            let filled = (0..n)
                .filter(|&i| coverage_shape((i as f32 + 0.5) / n as f32, c) > 0.0)
                .count() as f32
                / n as f32;
            assert!((filled - c).abs() < 0.01, "coverage {c} fills {filled}");
        }
    }
}
