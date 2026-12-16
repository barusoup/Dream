//! Render settings the host chooses. Everything here is off by default:
//! [`RenderSettings::default`] allocates no GPU resources at all.

use super::atmosphere::AtmosphereSettings;
use super::clouds::{CloudQuality, CloudSettings};
use super::fog::{FogResolution, FogSettings};

/// Whether god rays are traced in screen space or volumetrically. See
/// [`GodRaySettings`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GodRayMode {
    /// Screen-space shafts: a sun-visibility mask of the scene, radially blurred
    /// toward the sun's screen position. Cheap (no shadow ray march per pixel)
    /// and needs no fog. Shadows show up as shafts through the gaps between
    /// objects, and the effect fades as the sun leaves the screen.
    #[default]
    ScreenSpace,
    /// Volumetric shafts: a ray march from the camera through the sun's shadow
    /// cascades, normally used together with [`RenderSettings::fog`]. Handles
    /// the sun off screen, depth-correct occlusion by geometry and true
    /// light shafts between objects; temporally reprojected.
    Volumetric,
}

/// Resolution of the god-ray working images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GodRayResolution {
    Full,
    Half,
    Quarter,
}

impl Default for GodRayResolution {
    fn default() -> Self {
        Self::Half
    }
}

impl GodRayResolution {
    /// Working size for a `full` render size. Every axis is at least one texel.
    pub(crate) fn size(self, full: (u32, u32)) -> (u32, u32) {
        let full = (full.0.max(1), full.1.max(1));
        match self {
            Self::Full => full,
            Self::Half => (full.0.div_ceil(2), full.1.div_ceil(2)),
            Self::Quarter => (full.0.div_ceil(4), full.1.div_ceil(4)),
        }
    }
}

/// God-ray shafts for direct sunlight, for artistic and gameplay control.
///
/// Two modes share these settings ([`Self::mode`]):
///
/// * [`GodRayMode::ScreenSpace`] builds a sun-visibility mask from the depth and
///   sun shadow map and blurs it radially toward the sun's screen position.
///   `density` scales shaft opacity, `decay` sets how fast each radial step
///   fades. `steps` is the radial sample count; the mask itself uses the sun
///   shadow cascades (if any) and clouds. Works without atmosphere or fog.
/// * [`GodRayMode::Volumetric`] marches each view ray from the camera up to
///   `max_distance` (or the scene surface) through the cascade shadow map, with
///   height falloff `base_height` / `height_falloff`, scattering `density`
///   (1/m), phase `anisotropy` and `steps` slices. The per-pixel jitter is
///   reprojected with the surface velocity using `history_weight`.
///
/// Common fields: `intensity` and `color` tint the added light (the sun colour
/// is multiplied in), `occlusion` blends the shadow visibility toward lit
/// (`0` ignores shadows), `sun_size` (degrees) widens the penumbra of the
/// shafts, and `resolution` picks the working size. Enable with
/// `settings.god_rays = Some(GodRaySettings::screen_space())` or
/// `GodRaySettings::volumetric()`. Off in every preset.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct GodRaySettings {
    /// Screen-space or volumetric shafts. Default [`GodRayMode::ScreenSpace`].
    pub mode: GodRayMode,
    /// Overall multiplier on the added light, `0..=8`. Default `1.0`.
    pub intensity: f32,
    /// RGB tint multiplied with the sun colour, `0..=16`. Default `[1, 1, 1]`.
    pub color: [f32; 3],
    /// Scattering strength. Screen space: shaft opacity multiplier, `0..=4`,
    /// default `1.0`. Volumetric: extinction per metre, `0..=4`, default `0.02`.
    pub density: f32,
    /// Screen space: falloff per radial step, `0.5..=1.0`. Default `0.96`.
    /// Volumetric: unused.
    pub decay: f32,
    /// Henyey-Greenstein phase anisotropy, `-0.95..=0.95`; positive values
    /// brighten shafts when looking toward the sun. Default `0.6`.
    pub anisotropy: f32,
    /// Volumetric march length in metres, `1..=2000`. Default `200.0`.
    pub max_distance: f32,
    /// Radial/slice samples, clamped to `4..=128`. Default `32` (screen space),
    /// `48` (volumetric).
    pub steps: u32,
    /// How much the shadow visibility occludes the shafts, `0..=1` (`0` ignores
    /// shadows, `1` full shadowing). Default `1.0`.
    pub occlusion: f32,
    /// Angular size of the sun for the shafts, `0..=10` degrees. Larger values
    /// soften the shaft edges. Default `0.5`.
    pub sun_size: f32,
    /// Working resolution of the god-ray images. Default half.
    pub resolution: GodRayResolution,
    /// Volumetric temporal history weight, `0..=0.98`. Default `0.9`.
    pub history_weight: f32,
    /// Volumetric height-falloff rate (1/m), `0..=2`. Default `0.03`.
    pub height_falloff: f32,
    /// World height (m) at which the height falloff starts. Default `0.0`.
    pub base_height: f32,
}

impl GodRaySettings {
    /// Screen-space shafts: 32 radial steps, half resolution, opacity 1.
    pub fn screen_space() -> Self {
        Self {
            mode: GodRayMode::ScreenSpace,
            intensity: 1.0,
            color: [1.0, 1.0, 1.0],
            density: 1.0,
            decay: 0.96,
            anisotropy: 0.6,
            max_distance: 200.0,
            steps: 32,
            occlusion: 1.0,
            sun_size: 0.5,
            resolution: GodRayResolution::Half,
            history_weight: 0.9,
            height_falloff: 0.03,
            base_height: 0.0,
        }
    }

    /// Volumetric shafts: 48 slices, half resolution, scattering 0.02/m.
    pub fn volumetric() -> Self {
        Self {
            mode: GodRayMode::Volumetric,
            density: 0.02,
            steps: 48,
            ..Self::screen_space()
        }
    }

    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |value: f32, fallback: f32| if value.is_finite() { value } else { fallback };
        let defaults = Self::default();
        Self {
            mode: self.mode,
            intensity: finite(self.intensity, defaults.intensity).clamp(0.0, 8.0),
            color: [
                finite(self.color[0], 1.0).clamp(0.0, 16.0),
                finite(self.color[1], 1.0).clamp(0.0, 16.0),
                finite(self.color[2], 1.0).clamp(0.0, 16.0),
            ],
            density: finite(self.density, defaults.density).clamp(0.0, 4.0),
            decay: finite(self.decay, defaults.decay).clamp(0.5, 1.0),
            anisotropy: finite(self.anisotropy, defaults.anisotropy).clamp(-0.95, 0.95),
            max_distance: finite(self.max_distance, defaults.max_distance).clamp(1.0, 2000.0),
            steps: self.steps.clamp(4, 128),
            occlusion: finite(self.occlusion, defaults.occlusion).clamp(0.0, 1.0),
            sun_size: finite(self.sun_size, defaults.sun_size).clamp(0.0, 10.0),
            resolution: self.resolution,
            history_weight: finite(self.history_weight, defaults.history_weight).clamp(0.0, 0.98),
            height_falloff: finite(self.height_falloff, defaults.height_falloff).clamp(0.0, 2.0),
            base_height: finite(self.base_height, defaults.base_height).clamp(-1000.0, 10000.0),
        }
    }
}

impl Default for GodRaySettings {
    fn default() -> Self {
        Self::screen_space()
    }
}

/// Scene-wide rendering options, applied with
/// [`crate::gfx::Renderer::set_render_settings`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RenderSettings {
    /// Dynamic sun shadows. `None` (the default) turns them off and frees the
    /// shadow map.
    pub shadows: Option<ShadowSettings>,
    /// Tuning of the native TAA resolve; used when the renderer runs with
    /// [`crate::settings::AaMode::Taa`].
    pub taa: TaaSettings,
    /// Tone curve applied by the final blit. [`Tonemap::None`] (the default)
    /// passes linear scene colour through unchanged.
    pub tonemap: Tonemap,
    /// Multiplier on scene colour before [`Self::tonemap`]. Applied only when
    /// a tone curve is on. Default `1.0`.
    pub exposure: f32,
    /// Add `±0.5` LSB noise before the final 8-bit quantisation, to break up
    /// banding in smooth gradients. Default `false`.
    pub dither: bool,
    /// Screen-space ambient occlusion on ambient light. `None` (the default)
    /// turns it off. Runs the indirect chain together with [`Self::gi`].
    pub ao: Option<AoSettings>,
    /// Screen-space one-bounce indirect diffuse light. `None` (the default)
    /// turns it off. Runs the indirect chain together with [`Self::ao`].
    pub gi: Option<GiSettings>,
    /// Shared sample budget of the AO and GI march; see [`IndirectQuality`].
    pub indirect_quality: IndirectQuality,
    /// Screen-space reflections. `None` (the default) turns them off and frees
    /// their images; see [`ReflectionSettings`].
    pub reflections: Option<ReflectionSettings>,
    /// Physically based sky and sun-driven lighting. `None` (the default) turns
    /// it off and frees its LUTs; see [`AtmosphereSettings`].
    pub atmosphere: Option<AtmosphereSettings>,
    /// Volumetric fog with shadowed light shafts. `None` (the default) turns it
    /// off and frees the fog volume; see [`FogSettings`].
    pub fog: Option<FogSettings>,
    /// God rays: screen-space shafts (`GodRayMode::ScreenSpace`) or shadow-cascade
    /// volumetric shafts (`GodRayMode::Volumetric`). `None` (the default, and in
    /// every preset) turns them off and allocates nothing; see [`GodRaySettings`].
    pub god_rays: Option<GodRaySettings>,
    /// Volumetric clouds, marched into a sky panorama and composited over the
    /// sky pass. `None` (the default) turns them off and frees their images.
    /// They need the atmosphere for their colours: when `atmosphere` is `None`
    /// the sky uses `AtmosphereSettings::default()` with `drive_lighting` off.
    /// See [`CloudSettings`].
    pub clouds: Option<CloudSettings>,
    /// Hi-Z occlusion data: the scene depth is reduced to a small grid and
    /// read back a few frames later for `crate::cull::OcclusionBuffer`.
    /// `None` (the default) allocates nothing and records no pass.
    pub occlusion: Option<OcclusionSettings>,
    /// Hardware ray tracing of the reflection and ambient traces. `None` (the
    /// default, and in every preset) keeps the screen-space traces. Only takes
    /// effect where the device supports ray tracing; see [`RayTracingSettings`].
    pub ray_tracing: Option<RayTracingSettings>,
    /// Multi-bounce path-traced indirect lighting. `None` (the default, and in
    /// every preset) allocates nothing and dispatches nothing. When `Some`,
    /// path tracing supersedes the ray-traced and screen-space AO, GI and
    /// reflection passes (they are skipped, not run alongside); ray-traced
    /// direct shadows, when configured, still shade direct light. Only takes
    /// effect on devices that support ray tracing and with a registered
    /// scene; see [`PathTracingSettings`].
    pub path_tracing: Option<PathTracingSettings>,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            shadows: None,
            taa: TaaSettings::default(),
            tonemap: Tonemap::None,
            exposure: 1.0,
            dither: false,
            ao: None,
            gi: None,
            indirect_quality: IndirectQuality::default(),
            reflections: None,
            ray_tracing: None,
            path_tracing: None,
            atmosphere: None,
            fog: None,
            god_rays: None,
            clouds: None,
            occlusion: None,
        }
    }
}

/// Hardware ray tracing for the reflection and ambient (AO and GI) traces.
///
/// Turns the traces into ray queries against the scene's acceleration
/// structures (see [`crate::gfx::RayTracingScene`]): geometry off screen and
/// hidden behind other objects is then seen too. The existing
/// [`ReflectionSettings`] and [`AoSettings`] / [`GiSettings`] still set the
/// strength, roughness cut-off, resolution and filtering; these fields only
/// choose the trace.
///
/// It takes effect only on devices that support ray tracing, and only while
/// the scene has instances (see [`crate::world::World`] or
/// [`crate::gfx::Renderer::ray_tracing_scene_mut`]).
/// Elsewhere the screen-space traces run unchanged. The presets leave it off.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct RayTracingSettings {
    /// Reflection rays query the scene. Default `true`.
    pub reflections: bool,
    /// AO and GI rays query the scene. Default `true`.
    pub ambient: bool,
    /// Radius in metres around the camera within which live instances are
    /// placed in the ray-traced scene. Active ray distances (reflections,
    /// ambient, sun shadows, path tracing) extend the effective radius when
    /// larger, so rays do not escape past registered geometry. Clamped to
    /// `10..=2000`. Default `150.0`.
    pub distance: f32,
    /// Longest reflection ray, in metres, clamped to `1..=2000`. Default `150.0`.
    pub reflection_distance: f32,
    /// Longest ambient (GI) ray, in metres, clamped to `0.5..=500`. Default `30.0`.
    pub ambient_distance: f32,
    /// Ray-traced direct-light shadows (sun and local lights), evaluated in
    /// the forward scene pass against the same acceleration structures.
    /// `None` (the default, and in every preset) keeps cascaded sun shadows
    /// and unshadowed local lights. See [`RtShadowSettings`].
    pub shadows: Option<RtShadowSettings>,
}

impl Default for RayTracingSettings {
    fn default() -> Self {
        Self {
            reflections: true,
            ambient: true,
            distance: 150.0,
            reflection_distance: 150.0,
            ambient_distance: 30.0,
            shadows: None,
        }
    }
}

impl RayTracingSettings {
    /// Copy with every distance finite and clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let default = Self::default();
        Self {
            reflections: self.reflections,
            ambient: self.ambient,
            distance: finite(self.distance, default.distance).clamp(10.0, 2000.0),
            reflection_distance: finite(self.reflection_distance, default.reflection_distance)
                .clamp(1.0, 2000.0),
            ambient_distance: finite(self.ambient_distance, default.ambient_distance)
                .clamp(0.5, 500.0),
            shadows: self.shadows.map(|s| s.sanitised()),
        }
    }
}

/// Ray-traced shadows for direct lighting: the sun and local point/spot
/// lights test visibility with ray queries against the scene's acceleration
/// structures, inline in the forward scene pass.
///
/// This is separate from a full path tracer: indirect light and reflections
/// stay as configured by [`RayTracingSettings::reflections`] and
/// [`RayTracingSettings::ambient`], and these shadows need no prepass because
/// Dream shades forward. They take effect only on devices that support ray
/// tracing and only while the scene has registered instances (see
/// [`crate::world::World`] or [`crate::gfx::Renderer::ray_tracing_scene_mut`]);
/// elsewhere the cascaded sun shadows and unshadowed local lights run
/// unchanged. Registered geometry is traced opaque, so alpha masks cast as
/// solid triangles. Occluders are registered out to at least
/// [`RayTracingSettings::distance`], extended to [`Self::sun_max_distance`]
/// for sun shadows and the largest shadow-casting local light range.
///
/// Build from a preset ([`Self::low`], [`Self::medium`], [`Self::high`]) or
/// [`Default::default`] (medium), and assign the fields you change. The
/// struct is `#[non_exhaustive]`. Values are clamped by
/// [`crate::gfx::Renderer::set_render_settings`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct RtShadowSettings {
    /// Trace shadow rays to the sun. Default `true`. Beyond
    /// [`Self::sun_max_distance`] the cascade shadow (when rendered) is used.
    pub sun: bool,
    /// Angular radius of the sun disc in degrees, `0..=5`: `0` is a hard ray
    /// along the sun direction; larger values widen penumbrae with the
    /// distance from the occluder (with [`Self::soft_samples`] > 1). The real
    /// sun is about `0.27` degrees. Default `0.27`.
    pub sun_angular_radius_deg: f32,
    /// Camera distance in metres beyond which sun shadow rays are replaced
    /// by the cascade shadow, `1..=2000`. Blended over the last tenth of the
    /// range. Default `500`.
    pub sun_max_distance: f32,
    /// Trace shadow rays to local lights whose record asks for shadows
    /// (`shadows == true`). Default `true`.
    pub local_lights: bool,
    /// Maximum shadow rays per pixel for local lights, `1..=16`: at each
    /// pixel only the lights with the largest unshadowed contribution (among
    /// those with `shadows == true`) are traced; the rest stay unshadowed.
    /// Default `4`.
    pub max_local_shadow_rays: u32,
    /// Skip a local light's shadow ray when its unshadowed luminance
    /// contribution at the pixel is below this, `0..=10`. Default `0.002`.
    pub local_min_contribution: f32,
    /// Shadow-ray origin offset along the surface normal, in metres,
    /// `0..=2`, plus [`Self::distance_bias`] times the camera distance.
    /// Prevents self-intersection acne. Default `0.02`.
    pub normal_bias: f32,
    /// Extra origin offset per metre of camera distance, `0..=0.1`, added to
    /// [`Self::normal_bias`]. Scales the self-intersection offset with
    /// distance so distant grazing surfaces do not acquire acne. Default
    /// `0.001`.
    pub distance_bias: f32,
    /// Rays per light per pixel for soft shadows, `1..=4`: the sun uses its
    /// angular radius, a local light uses its source radius. The per-pixel
    /// pattern is fixed, and temporal AA integrates it across frames; without
    /// temporal accumulation the samples are still averaged within the pixel.
    /// Default `1`.
    pub soft_samples: u32,
    /// When ray-traced sun shadows are on and nothing else needs the cascade
    /// map, skip rendering it. Volumetric fog samples the cascade map, so
    /// cascades are still rendered while fog is on. Default `true`.
    pub skip_cascades: bool,
}

impl RtShadowSettings {
    /// Cheapest preset: hard sun shadows only (one ray), no local-light
    /// shadows, cascades skipped when ray-traced sun shadows trace.
    pub fn low() -> Self {
        Self {
            sun: true,
            sun_angular_radius_deg: 0.0,
            sun_max_distance: 300.0,
            local_lights: false,
            max_local_shadow_rays: 1,
            local_min_contribution: 0.002,
            normal_bias: 0.02,
            distance_bias: 0.001,
            soft_samples: 1,
            skip_cascades: true,
        }
    }

    /// Balanced preset: the real sun's angular size with one ray (hard
    /// edges, no penumbra), up to 4 traced local lights per pixel, cascades
    /// skipped when ray-traced sun shadows trace. The default.
    pub fn medium() -> Self {
        Self {
            sun: true,
            sun_angular_radius_deg: 0.27,
            sun_max_distance: 500.0,
            local_lights: true,
            max_local_shadow_rays: 4,
            local_min_contribution: 0.002,
            normal_bias: 0.02,
            distance_bias: 0.001,
            soft_samples: 1,
            skip_cascades: true,
        }
    }

    /// Soft preset: 4-sample soft sun penumbrae, up to 8 traced local lights
    /// per pixel with 2 soft samples each.
    pub fn high() -> Self {
        Self {
            soft_samples: 4,
            max_local_shadow_rays: 8,
            ..Self::medium()
        }
    }

    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let default = Self::default();
        Self {
            sun: self.sun,
            sun_angular_radius_deg: finite(
                self.sun_angular_radius_deg,
                default.sun_angular_radius_deg,
            )
            .clamp(0.0, 5.0),
            sun_max_distance: finite(self.sun_max_distance, default.sun_max_distance)
                .clamp(1.0, 2000.0),
            local_lights: self.local_lights,
            max_local_shadow_rays: self.max_local_shadow_rays.clamp(1, 16),
            local_min_contribution: finite(
                self.local_min_contribution,
                default.local_min_contribution,
            )
            .clamp(0.0, 10.0),
            normal_bias: finite(self.normal_bias, default.normal_bias).clamp(0.0, 2.0),
            distance_bias: finite(self.distance_bias, default.distance_bias).clamp(0.0, 0.1),
            soft_samples: self.soft_samples.clamp(1, 4),
            skip_cascades: self.skip_cascades,
        }
    }

    /// Whether any direct-light shadow ray is traced.
    pub(crate) fn active(&self) -> bool {
        self.sun || self.local_lights
    }
}

impl Default for RtShadowSettings {
    fn default() -> Self {
        Self::medium()
    }
}

/// Which path-tracing estimator a frame runs; see [`PathTracingSettings`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PathTracingMode {
    /// Multi-bounce path-traced indirect light, denoised and fed into the
    /// forward shading through the same feedback bindings the AO, GI and
    /// reflection passes use. The default.
    RealTime,
    /// Progressive reference image: a full path tracer (primary visibility
    /// included) accumulated while the camera and scene are unchanged,
    /// tonemapped by the normal blit. Resets on camera or scene change, a
    /// history reset, or a settings change. For look-dev and ground truth.
    Reference {
        /// Samples per pixel accumulated before accumulation stops, `1..=4096`
        /// after sanitising. Each frame adds
        /// [`PathTracingSettings::samples_per_pixel`] samples.
        max_samples: u32,
    },
}

/// Multi-bounce path-traced indirect lighting for high-end GPUs.
///
/// This is a separate concept from [`RayTracingSettings`] (one-bounce
/// ray-query AO, GI and reflections). Path tracing traces fully recursive
/// paths with next-event estimation at every bounce, for both diffuse and
/// specular indirect light, and the result is denoised before the forward
/// shading consumes it. Ambient occlusion comes from the paths themselves;
/// no separate AO pass runs. When this is `Some`, it supersedes the AO, GI
/// and reflection passes (screen-space and ray-traced alike): those chains
/// are not allocated or dispatched. Ray-traced direct shadows from
/// [`RayTracingSettings::shadows`], when configured, still shade direct
/// light in the forward pass.
///
/// It takes effect only on devices that support ray tracing and only while
/// the scene has registered instances (see [`crate::world::World`] or
/// [`crate::gfx::Renderer::ray_tracing_scene_mut`]); the registration radius
/// is at least [`RayTracingSettings::distance`] when ray tracing is also
/// configured, or its default when it is not, and is extended to
/// [`Self::max_ray_distance`] so paths do not escape past registered geometry.
/// Secondary hits shade from the material
/// factors stored at registration (base colour, roughness, metallic,
/// emissive), with interpolated vertex normals where the mesh registered
/// them and flat triangle normals otherwise; textures and normal maps are
/// not sampled at secondary hits.
///
/// Real-time mode regularizes secondary roughness with path depth (bounding
/// secondary metal NEE fireflies), reuses the forward pass's lit colour for
/// first hits that agree with the screen depth, clips its specular history
/// to the local mean and variance, and a-trous filters with depth, normal and
/// roughness weights. [`PathTracingMode::Reference`] runs none of these
/// approximations, so it stays an unbiased ground truth.
///
/// Build from a preset ([`Self::medium`], [`Self::high`], [`Self::ultra`])
/// or [`Default::default`] (medium), and assign the fields you change. The
/// struct is `#[non_exhaustive]`. Values are clamped by
/// [`crate::gfx::Renderer::set_render_settings`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct PathTracingSettings {
    /// Surface interactions per path, `1..=8`. Default `3`.
    pub max_bounces: u32,
    /// Path samples traced per working pixel per frame, `1..=8`. Default `1`.
    pub samples_per_pixel: u32,
    /// First bounce index (0-based) at which Russian roulette may terminate
    /// a path, `0..=8`. At or after the last bounce it never triggers.
    /// Default `2`.
    pub russian_roulette_start: u32,
    /// Longest path ray, in metres, clamped to `1..=2000`. Default `200.0`.
    pub max_ray_distance: f32,
    /// Maximum luminance of one indirect path sample before it is clamped,
    /// `0..=64`; `0` disables the clamp. Default `8.0`.
    pub firefly_clamp: f32,
    /// Fraction of the render size at which real-time paths are traced,
    /// `0.25..=1.0`, upsampled by the feedback gather. Ignored by
    /// [`PathTracingMode::Reference`], which traces at render resolution.
    /// Default `0.5`.
    pub resolution_scale: f32,
    /// Estimate direct light at every bounce (sun, plus local lights with
    /// shadow rays) instead of only by BSDF-sampled continuation. Default
    /// `true`.
    pub next_event_estimation: bool,
    /// Local lights sampled per path vertex, `1..=8`, chosen uniformly from
    /// all set lights and reweighted. Default `1`.
    pub light_samples: u32,
    /// Emissive materials contribute when a path hits them. Default `true`.
    pub emissive_surfaces: bool,
    /// Temporal history weight of the denoiser, `0..=0.98`: higher keeps
    /// more history (smoother, slower to react). Default `0.9`.
    pub temporal_blend: f32,
    /// À-trous spatial filter iterations (3x3 kernel, doubling step),
    /// `0..=5`. Default `2`.
    pub spatial_passes: u32,
    /// Denoise the specular estimate with the same temporal and spatial
    /// filters as the diffuse. Default `true`.
    pub denoise_specular: bool,
    /// Which estimator runs. Default [`PathTracingMode::RealTime`].
    pub mode: PathTracingMode,
}

impl PathTracingSettings {
    /// Balanced preset: 3 bounces, 1 sample, half-resolution tracing,
    /// 2 spatial passes. The default.
    pub fn medium() -> Self {
        Self {
            max_bounces: 3,
            samples_per_pixel: 1,
            russian_roulette_start: 2,
            max_ray_distance: 200.0,
            firefly_clamp: 8.0,
            resolution_scale: 0.5,
            next_event_estimation: true,
            light_samples: 1,
            emissive_surfaces: true,
            temporal_blend: 0.9,
            spatial_passes: 2,
            denoise_specular: true,
            mode: PathTracingMode::RealTime,
        }
    }

    /// Sharper preset: 5 bounces, 2 samples, three-quarter-resolution
    /// tracing, 2 local lights per vertex, 3 spatial passes.
    pub fn high() -> Self {
        Self {
            max_bounces: 5,
            samples_per_pixel: 2,
            russian_roulette_start: 3,
            max_ray_distance: 300.0,
            resolution_scale: 0.75,
            light_samples: 2,
            temporal_blend: 0.92,
            spatial_passes: 3,
            ..Self::medium()
        }
    }

    /// Highest preset: 8 bounces, 4 samples, full-resolution tracing,
    /// 4 local lights per vertex, 4 spatial passes. For top-end GPUs, or
    /// with FSR upscaling below native display resolution.
    pub fn ultra() -> Self {
        Self {
            max_bounces: 8,
            samples_per_pixel: 4,
            russian_roulette_start: 4,
            max_ray_distance: 500.0,
            firefly_clamp: 16.0,
            resolution_scale: 1.0,
            light_samples: 4,
            temporal_blend: 0.95,
            spatial_passes: 4,
            ..Self::high()
        }
    }

    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let default = Self::default();
        Self {
            max_bounces: self.max_bounces.clamp(1, 8),
            samples_per_pixel: self.samples_per_pixel.clamp(1, 8),
            russian_roulette_start: self.russian_roulette_start.min(8),
            max_ray_distance: finite(self.max_ray_distance, default.max_ray_distance)
                .clamp(1.0, 2000.0),
            firefly_clamp: finite(self.firefly_clamp, default.firefly_clamp).clamp(0.0, 64.0),
            resolution_scale: finite(self.resolution_scale, default.resolution_scale)
                .clamp(0.25, 1.0),
            next_event_estimation: self.next_event_estimation,
            light_samples: self.light_samples.clamp(1, 8),
            emissive_surfaces: self.emissive_surfaces,
            temporal_blend: finite(self.temporal_blend, default.temporal_blend).clamp(0.0, 0.98),
            spatial_passes: self.spatial_passes.min(5),
            denoise_specular: self.denoise_specular,
            mode: match self.mode {
                PathTracingMode::RealTime => PathTracingMode::RealTime,
                PathTracingMode::Reference { max_samples } => PathTracingMode::Reference {
                    max_samples: max_samples.clamp(1, 4096),
                },
            },
        }
    }

    /// Whether the progressive reference estimator runs.
    pub(crate) fn is_reference(&self) -> bool {
        matches!(self.mode, PathTracingMode::Reference { .. })
    }
}

impl Default for PathTracingSettings {
    fn default() -> Self {
        Self::medium()
    }
}

/// Settings of the Hi-Z depth readback behind occlusion culling. Build with
/// `Default` and set fields; the struct is `#[non_exhaustive]`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct OcclusionSettings {
    /// Width of the readback grid in texels (clamped to `64..=512`). The
    /// height follows the render aspect ratio.
    pub width: u32,
    /// Screen-space inflation of every tested rectangle, in grid texels.
    pub margin_texels: f32,
    /// Relative slack on the depth comparison. Larger values cull less.
    pub depth_bias: f32,
}

impl Default for OcclusionSettings {
    fn default() -> Self {
        Self {
            width: 256,
            margin_texels: 1.5,
            depth_bias: 0.002,
        }
    }
}

impl OcclusionSettings {
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let default = Self::default();
        Self {
            width: self.width.clamp(64, 512),
            margin_texels: finite(self.margin_texels, default.margin_texels).clamp(0.0, 16.0),
            depth_bias: finite(self.depth_bias, default.depth_bias).clamp(0.0, 0.1),
        }
    }
}

/// Screen-space ambient occlusion, computed by a horizon march over the depth
/// and normals of the previous scene pass. It attenuates ambient light only;
/// direct sunlight is never touched. Build from [`Default::default`] and assign
/// the fields you change; the struct is `#[non_exhaustive]`.
///
/// Values outside their documented range are clamped by
/// [`crate::gfx::Renderer::set_render_settings`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct AoSettings {
    /// Search radius in metres, `0.05..=50`. Occluders further away do not
    /// darken a point. Default `1.5`.
    pub radius: f32,
    /// Strength, `0..=2`: the visibility is raised to this power, so `0` turns
    /// the effect off and `2` darkens creases more. Default `1.0`.
    pub intensity: f32,
    /// Assumed thickness of occluders in metres, `0..=10`. Limits how far
    /// behind a depth edge a surface can still count as occluding. Default `0.5`.
    pub thickness: f32,
    /// Brighten occlusion on bright albedo (Jimenez et al. 2016), so a white
    /// surface in a corner does not look as dark as a black one. Default `true`.
    pub multi_bounce: bool,
    /// Also attenuate ambient specular with the occlusion (Lagarde's
    /// approximation, scaled by roughness). Default `true`.
    pub specular_occlusion: bool,
}

impl Default for AoSettings {
    fn default() -> Self {
        Self {
            radius: 1.5,
            intensity: 1.0,
            thickness: 0.5,
            multi_bounce: true,
            specular_occlusion: true,
        }
    }
}

impl AoSettings {
    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        Self {
            radius: finite(self.radius, 1.5).clamp(0.05, 50.0),
            intensity: finite(self.intensity, 1.0).clamp(0.0, 2.0),
            thickness: finite(self.thickness, 0.5).clamp(0.0, 10.0),
            multi_bounce: self.multi_bounce,
            specular_occlusion: self.specular_occlusion,
        }
    }
}

/// One-bounce indirect diffuse light gathered from the previous lit frame.
/// Multiple bounces build up over frames, because each frame gathers the
/// result of the last. Build from [`Default::default`] and assign the fields
/// you change; the struct is `#[non_exhaustive]`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct GiSettings {
    /// Multiplier on the gathered light, `0..=4`. Default `1.0`.
    pub intensity: f32,
    /// Gather radius in metres, `0.1..=50`: points further than this do not
    /// contribute light. Default `6.0`.
    pub radius: f32,
}

impl Default for GiSettings {
    fn default() -> Self {
        Self {
            intensity: 1.0,
            radius: 6.0,
        }
    }
}

impl GiSettings {
    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        Self {
            intensity: finite(self.intensity, 1.0).clamp(0.0, 4.0),
            radius: finite(self.radius, 6.0).clamp(0.1, 50.0),
        }
    }
}

/// Sample budget of the screen-space AO and GI march, shared by both.
///
/// Build from a preset ([`Self::low`], [`Self::medium`], [`Self::high`],
/// [`Self::ultra`]) and adjust the fields you change. Values are clamped by
/// [`crate::gfx::Renderer::set_render_settings`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct IndirectQuality {
    /// Directions in the sampling budget, `1..=4`. While `denoise` (which runs
    /// temporal accumulation) is on, even budgets alternate two half sets
    /// across frames and the accumulation completes the set.
    pub slices: u32,
    /// Steps per direction and side, `2..=16`.
    pub steps: u32,
    /// March and filter at half resolution in each axis (`low` and `medium`).
    pub half_res: bool,
    /// Run the edge-aware spatial and temporal filters over the raw result.
    /// Off, the raw horizon output is used as is (noisier).
    pub denoise: bool,
}

impl IndirectQuality {
    /// 1 slice, 4 steps per side, half resolution.
    pub fn low() -> Self {
        Self {
            slices: 1,
            steps: 4,
            half_res: true,
            denoise: true,
        }
    }

    /// 2 slices, 6 steps per side, half resolution. The default.
    pub fn medium() -> Self {
        Self {
            slices: 2,
            steps: 6,
            half_res: true,
            denoise: true,
        }
    }

    /// 2 slices, 8 steps per side, full resolution.
    pub fn high() -> Self {
        Self {
            slices: 2,
            steps: 8,
            half_res: false,
            denoise: true,
        }
    }

    /// 4 slices, 12 steps per side, full resolution.
    pub fn ultra() -> Self {
        Self {
            slices: 4,
            steps: 12,
            half_res: false,
            denoise: true,
        }
    }

    /// Copy with `slices` and `steps` clamped to their documented ranges.
    pub(crate) fn sanitised(&self) -> Self {
        Self {
            slices: self.slices.clamp(1, 4),
            steps: self.steps.clamp(2, 16),
            ..*self
        }
    }
}

impl Default for IndirectQuality {
    fn default() -> Self {
        Self::medium()
    }
}

/// Screen-space reflections: rays are marched through the depth of the previous
/// scene pass and the lit colour found at each hit is gathered. Where a ray hits
/// a surface the result replaces the analytic sky reflection. Off by default.
///
/// Build from a preset ([`Self::low`], [`Self::medium`], [`Self::high`],
/// [`Self::ultra`]) or [`Default::default`] (medium), and adjust the fields you
/// change. The struct is `#[non_exhaustive]`. Values are clamped by
/// [`crate::gfx::Renderer::set_render_settings`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ReflectionSettings {
    /// Blend of the traced reflection over the sky fallback, `0..=1`. Default `1.0`.
    pub intensity: f32,
    /// Surfaces at or above this perceptual roughness get no traced reflection.
    /// The confidence fades in over the 0.12 below it. Default `0.6`.
    pub max_roughness: f32,
    /// Longest ray, in metres. Default `40.0`.
    pub max_distance: f32,
    /// Assumed depth in metres of the surfaces behind the depth buffer, which
    /// bounds how far a ray may pass behind a visible surface. Default `0.35`.
    pub thickness: f32,
    /// March steps per ray, clamped to `8..=96`.
    pub steps: u32,
    /// Binary refinement steps after the first hit, clamped to `0..=8`.
    pub refine_steps: u32,
    /// Trace and filter at half resolution in each axis.
    pub half_res: bool,
    /// Temporal and spatial filtering of the traced result. Off, the raw trace
    /// is used as is (noisier on rough surfaces).
    pub denoise: bool,
    /// Fraction of the screen over which hits fade out toward the borders,
    /// clamped to `0..=0.5`. Default `0.1`.
    pub edge_fade: f32,
    /// Visible-normal GGX rays traced per pixel for rough surfaces, clamped to
    /// `1..=4`. Their colours and confidences are averaged before filtering;
    /// mirror-like surfaces (GGX alpha below 0.005, roughness below 0.0707)
    /// always trace one ray. Default
    /// `2`.
    pub samples: u32,
}

impl ReflectionSettings {
    /// 16 steps, 2 refinement steps, 1 sample, half resolution.
    pub fn low() -> Self {
        Self {
            steps: 16,
            refine_steps: 2,
            half_res: true,
            samples: 1,
            ..Self::medium()
        }
    }

    /// 32 steps, 4 refinement steps, 2 samples, full resolution. The default.
    pub fn medium() -> Self {
        Self {
            intensity: 1.0,
            max_roughness: 0.6,
            max_distance: 40.0,
            thickness: 0.35,
            steps: 32,
            refine_steps: 4,
            half_res: false,
            denoise: true,
            edge_fade: 0.1,
            samples: 2,
        }
    }

    /// 48 steps, 5 refinement steps, 3 samples, full resolution.
    pub fn high() -> Self {
        Self {
            steps: 48,
            refine_steps: 5,
            samples: 3,
            ..Self::medium()
        }
    }

    /// 80 steps, 6 refinement steps, 4 samples, full resolution.
    pub fn ultra() -> Self {
        Self {
            steps: 80,
            refine_steps: 6,
            samples: 4,
            ..Self::medium()
        }
    }

    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |value: f32, fallback: f32| if value.is_finite() { value } else { fallback };
        Self {
            intensity: finite(self.intensity, 1.0).clamp(0.0, 1.0),
            max_roughness: finite(self.max_roughness, 0.6).clamp(0.05, 1.0),
            max_distance: finite(self.max_distance, 40.0).clamp(1.0, 500.0),
            thickness: finite(self.thickness, 0.35).clamp(0.01, 5.0),
            steps: self.steps.clamp(8, 96),
            refine_steps: self.refine_steps.min(8),
            edge_fade: finite(self.edge_fade, 0.1).clamp(0.0, 0.5),
            samples: self.samples.clamp(1, 4),
            ..*self
        }
    }
}

impl Default for ReflectionSettings {
    fn default() -> Self {
        Self::medium()
    }
}

/// Tuning of temporal anti-aliasing (`AaMode::Taa`). Build from
/// [`Default::default`] and assign the fields you change; the struct is
/// `#[non_exhaustive]`.
///
/// Values outside their range are clamped by
/// [`crate::gfx::Renderer::set_render_settings`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct TaaSettings {
    /// Weight of the reprojected history when the image is static, `0..=0.98`.
    /// Higher is smoother and slower to react to change. Default `0.93`.
    pub history_weight: f32,
    /// Size of the neighbourhood clip box in standard deviations, `0.25..=4`.
    /// Smaller clips history harder (less ghosting, more shimmer). Default `1.0`.
    pub variance_gamma: f32,
    /// Post-resolve adaptive sharpening strength, `0..=1`. `0` skips the
    /// sharpen pass and blits the resolved history. Default `0.35`.
    pub sharpness: f32,
    /// Lower the new-frame weight near the clip box boundary, so highlights
    /// that hover at the edge of the box stop flickering. Default `true`.
    pub anti_flicker: bool,
}

impl Default for TaaSettings {
    fn default() -> Self {
        Self {
            history_weight: 0.93,
            variance_gamma: 1.0,
            sharpness: 0.35,
            anti_flicker: true,
        }
    }
}

impl TaaSettings {
    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        Self {
            history_weight: self.history_weight.clamp(0.0, 0.98),
            variance_gamma: self.variance_gamma.clamp(0.25, 4.0),
            sharpness: self.sharpness.clamp(0.0, 1.0),
            anti_flicker: self.anti_flicker,
        }
    }
}

/// Tone curve for the final blit. Applied in linear light, before the sRGB
/// encode of the display path. Curves other than `None` also map scene
/// colour above 1.0 into the display range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Tonemap {
    /// Linear pass-through (the default; output is unchanged).
    #[default]
    None,
    /// Narkowicz's fitted ACES filmic curve (an approximation of the ACES RRT
    /// and ODT, not the full matrix transform).
    Aces,
    /// The minimal AgX approximation with its base look: inset, log2 encode,
    /// the sigmoid contrast fit, outset, then a 2.2 power to linear.
    AgX,
    /// Khronos PBR Neutral: keeps base colours, desaturates highlights only.
    Neutral,
}

/// How shadow edges are filtered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowFilter {
    /// One comparison per pixel: aliased edges, cheapest.
    Hard,
    /// Percentage-closer filtering: `taps` comparisons on a rotated disk of
    /// radius [`ShadowSettings::softness`] texels.
    Pcf,
    /// Contact-hardening: a blocker search estimates the penumbra per pixel,
    /// then PCF runs with that radius. Shadows widen with distance from their
    /// caster.
    Soft,
}

/// Parameters of the directional sun shadow map. Build one with a preset
/// ([`Self::low`] .. [`Self::ultra`]) and assign the fields you want to change;
/// the struct is `#[non_exhaustive]`, so it cannot be built field by field
/// from outside the crate.
///
/// Values outside their documented range are clamped by
/// [`crate::gfx::Renderer::set_render_settings`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ShadowSettings {
    /// Number of cascades, `1..=4`. Each cascade covers a slice of the view
    /// frustum with its own map layer; more cascades give sharper shadows near
    /// the camera at a cost of one extra depth pass per cascade.
    pub cascades: u32,
    /// Side length of each cascade's square depth map, in texels, `256..=8192`.
    pub resolution: u32,
    /// Distance from the camera, in metres, that shadows reach. Beyond it the
    /// scene is lit without shadows (see [`Self::fade`]).
    pub distance: f32,
    /// Split distribution between the cascades: `0.0` gives uniform slices,
    /// `1.0` gives logarithmic slices (more resolution near the camera).
    pub split_lambda: f32,
    /// Edge filter; see [`ShadowFilter`].
    pub filter: ShadowFilter,
    /// Filter samples per pixel, `1..=32`. Used by `Pcf` and `Soft`.
    pub taps: u32,
    /// For `Pcf`: kernel radius in texels. For `Soft`: the light's angular
    /// size, as penumbra width per metre between caster and receiver. The
    /// real sun is about `0.01`; `0.03..0.06` reads as a soft sunny day and
    /// larger values as an overcast one.
    pub softness: f32,
    /// Constant depth bias added to every shadow-map write, in the
    /// rasteriser's depth units. Raise it if shadows show acne.
    pub depth_bias: f32,
    /// Depth bias proportional to the triangle's slope, applied with
    /// [`Self::depth_bias`].
    pub slope_bias: f32,
    /// Offset of each lookup along the surface normal, in shadow texels. This
    /// removes acne at grazing angles without the peter-panning a large
    /// `depth_bias` causes.
    pub normal_bias: f32,
    /// Shadow darkness: `0.0` disables the shadow's effect on the sun term,
    /// `1.0` makes shadowed areas receive no sunlight.
    pub strength: f32,
    /// Fraction of [`Self::distance`], `0..=1`, over which shadows fade out
    /// toward the far end of their range.
    pub fade: f32,
    /// How far, in metres, toward the sun casters outside the camera's view can
    /// be and still cast into it. Anything further out is not captured.
    pub caster_distance: f32,
    /// Re-render cascade 2 every second frame and cascade 3 every fourth. Their
    /// far-away content changes slowly, so this trades a little shadow latency
    /// for GPU time. On in every preset.
    pub stagger_far_cascades: bool,
    /// Tint shaded surfaces by the cascade that covers them (debug aid).
    pub debug_cascades: bool,
}

impl ShadowSettings {
    /// Cheapest preset: 2 cascades of 1024 texels over 60 m, 4-tap PCF,
    /// far cascades staggered.
    pub fn low() -> Self {
        Self {
            cascades: 2,
            resolution: 1024,
            distance: 60.0,
            split_lambda: 0.75,
            filter: ShadowFilter::Pcf,
            taps: 4,
            softness: 1.5,
            depth_bias: 1.25,
            slope_bias: 1.75,
            normal_bias: 1.0,
            strength: 1.0,
            fade: 0.2,
            caster_distance: 60.0,
            stagger_far_cascades: true,
            debug_cascades: false,
        }
    }

    /// Balanced preset: 3 cascades of 2048 texels over 120 m, 8-tap PCF,
    /// far cascades staggered.
    pub fn medium() -> Self {
        Self {
            cascades: 3,
            resolution: 2048,
            distance: 120.0,
            taps: 8,
            caster_distance: 120.0,
            ..Self::low()
        }
    }

    /// Sharp preset: 4 cascades of 2048 texels over 200 m, contact-hardening
    /// soft shadows with 12 taps: crisp at the contact, widening at 4 cm per
    /// metre of caster distance.
    pub fn high() -> Self {
        Self {
            cascades: 4,
            distance: 200.0,
            filter: ShadowFilter::Soft,
            taps: 12,
            softness: 0.04,
            caster_distance: 200.0,
            ..Self::medium()
        }
    }

    /// Highest preset: 4 cascades of 4096 texels over 300 m, soft shadows with
    /// 16 taps.
    pub fn ultra() -> Self {
        Self {
            resolution: 4096,
            distance: 300.0,
            taps: 16,
            caster_distance: 300.0,
            ..Self::high()
        }
    }

    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let mut s = self.clone();
        s.cascades = s.cascades.clamp(1, 4);
        s.resolution = s.resolution.clamp(256, 8192);
        s.taps = s.taps.clamp(1, 32);
        s.distance = s.distance.max(1.0);
        s.split_lambda = s.split_lambda.clamp(0.0, 1.0);
        s.strength = s.strength.clamp(0.0, 1.0);
        s.fade = s.fade.clamp(0.0, 1.0);
        s.caster_distance = s.caster_distance.max(0.0);
        s.softness = s.softness.max(0.0);
        s.normal_bias = s.normal_bias.max(0.0);
        s
    }
}

impl Default for ShadowSettings {
    fn default() -> Self {
        Self::medium()
    }
}

impl RenderSettings {
    /// Radius in metres around the camera that the ray-tracing TLAS must
    /// cover for this frame: the configured distance, extended to every
    /// active ray reach (reflections, ambient, sun and local shadows, path
    /// tracing) and to the 2000 m maximum when ray-traced sun shadows run
    /// without published cascades.
    pub(crate) fn rt_registration_distance(
        &self,
        local_lights: &[crate::lighting::LocalLight],
    ) -> f32 {
        let rt = self.ray_tracing.unwrap_or_default();
        let mut max_distance = rt.distance.clamp(10.0, 2000.0);
        if rt.reflections && self.reflections.is_some() {
            max_distance = max_distance.max(rt.reflection_distance.clamp(1.0, 2000.0));
        }
        if rt.ambient && (self.ao.is_some() || self.gi.is_some()) {
            max_distance = max_distance.max(rt.ambient_distance.clamp(0.5, 500.0));
        }
        if let Some(shadows) = rt.shadows.filter(|s| s.active()) {
            if shadows.sun {
                max_distance = max_distance.max(shadows.sun_max_distance.clamp(1.0, 2000.0));
                let no_cascades = self.shadows.is_none()
                    || (shadows.skip_cascades && self.fog.is_none() && self.god_rays.is_none());
                if no_cascades {
                    max_distance = max_distance.max(2000.0);
                }
            }
            if shadows.local_lights {
                let max_range = local_lights
                    .iter()
                    .filter(|light| light.shadows)
                    .map(|light| light.range.clamp(0.05, 1000.0))
                    .fold(0.0f32, f32::max);
                max_distance = max_distance.max(max_range);
            }
        }
        if let Some(pt) = self.path_tracing {
            max_distance = max_distance.max(pt.max_ray_distance.clamp(1.0, 2000.0));
        }
        max_distance.clamp(10.0, 2000.0)
    }

    /// Copy with every nested value clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        Self {
            shadows: self.shadows.as_ref().map(ShadowSettings::sanitised),
            taa: self.taa.sanitised(),
            tonemap: self.tonemap,
            exposure: if self.exposure.is_finite() {
                self.exposure.max(0.0)
            } else {
                1.0
            },
            dither: self.dither,
            ao: self.ao.as_ref().map(AoSettings::sanitised),
            gi: self.gi.as_ref().map(GiSettings::sanitised),
            indirect_quality: self.indirect_quality.sanitised(),
            reflections: self.reflections.as_ref().map(ReflectionSettings::sanitised),
            atmosphere: self.atmosphere.as_ref().map(AtmosphereSettings::sanitised),
            fog: self.fog.as_ref().map(FogSettings::sanitised),
            god_rays: self.god_rays.as_ref().map(GodRaySettings::sanitised),
            clouds: self.clouds.as_ref().map(CloudSettings::sanitised),
            occlusion: self.occlusion.as_ref().map(OcclusionSettings::sanitised),
            ray_tracing: self.ray_tracing.as_ref().map(RayTracingSettings::sanitised),
            path_tracing: self
                .path_tracing
                .as_ref()
                .map(PathTracingSettings::sanitised),
        }
    }
}

impl RenderSettings {
    /// Every optional feature off. Same as [`Default::default`]: nothing is
    /// allocated, and the tone curve and exposure are the pass-through values.
    pub fn off() -> Self {
        Self::default()
    }

    /// Lowest preset: sun shadows (low), ambient occlusion at the low indirect
    /// budget, sky and sun lighting (earth atmosphere), light haze at the low
    /// fog grid, clouds at low quality, Hi-Z occlusion data, ACES tone curve.
    /// No global illumination or reflections.
    ///
    /// Starting point: edit field by field. Pair with `AaMode::Taa` on native
    /// rendering or `AaMode::Fsr` when upscaling.
    pub fn low() -> Self {
        let mut fog = FogSettings::light_haze();
        fog.resolution = FogResolution::Low;
        let mut clouds = CloudSettings::fair_weather();
        clouds.quality = CloudQuality::Low;
        Self {
            shadows: Some(ShadowSettings::low()),
            ao: Some(AoSettings::default()),
            indirect_quality: IndirectQuality::low(),
            atmosphere: Some(AtmosphereSettings::earth()),
            fog: Some(fog),
            clouds: Some(clouds),
            occlusion: Some(OcclusionSettings::default()),
            tonemap: Tonemap::Aces,
            ..Self::default()
        }
    }

    /// Middle preset: medium sun shadows, ambient occlusion and one-bounce
    /// global illumination at the medium indirect budget, low screen-space
    /// reflections, sky and sun lighting, medium fog at the medium grid,
    /// medium clouds, Hi-Z occlusion data, ACES tone curve.
    ///
    /// Starting point: edit field by field. Pair with `AaMode::Taa` on native
    /// rendering or `AaMode::Fsr` when upscaling.
    pub fn medium() -> Self {
        Self {
            shadows: Some(ShadowSettings::medium()),
            ao: Some(AoSettings::default()),
            gi: Some(GiSettings::default()),
            indirect_quality: IndirectQuality::medium(),
            reflections: Some(ReflectionSettings::low()),
            atmosphere: Some(AtmosphereSettings::earth()),
            fog: Some(FogSettings::medium()),
            clouds: Some(CloudSettings::fair_weather()),
            occlusion: Some(OcclusionSettings::default()),
            tonemap: Tonemap::Aces,
            ..Self::default()
        }
    }

    /// Upper-middle preset: high sun shadows, ambient occlusion and global
    /// illumination at the high indirect budget (full resolution), high
    /// reflections (full resolution), sky and sun lighting, medium fog at the
    /// medium grid, medium clouds, Hi-Z occlusion data, ACES tone curve.
    ///
    /// Starting point: edit field by field. Pair with `AaMode::Taa` on native
    /// rendering or `AaMode::Fsr` when upscaling.
    pub fn high() -> Self {
        Self {
            shadows: Some(ShadowSettings::high()),
            ao: Some(AoSettings::default()),
            gi: Some(GiSettings::default()),
            indirect_quality: IndirectQuality::high(),
            reflections: Some(ReflectionSettings::high()),
            atmosphere: Some(AtmosphereSettings::earth()),
            fog: Some(FogSettings::medium()),
            clouds: Some(CloudSettings::fair_weather()),
            occlusion: Some(OcclusionSettings::default()),
            tonemap: Tonemap::Aces,
            ..Self::default()
        }
    }

    /// Top preset: every feature at its highest preset: ultra sun shadows,
    /// ultra indirect budget for AO and GI, ultra reflections, sky and sun
    /// lighting, medium fog at the high fog grid, high-quality clouds,
    /// Hi-Z occlusion data, ACES tone curve. Costs the most GPU time.
    ///
    /// Starting point: edit field by field. Pair with `AaMode::Taa` on native
    /// rendering or `AaMode::Fsr` when upscaling.
    pub fn ultra() -> Self {
        let mut fog = FogSettings::medium();
        fog.resolution = FogResolution::High;
        let mut clouds = CloudSettings::fair_weather();
        clouds.quality = CloudQuality::High;
        Self {
            shadows: Some(ShadowSettings::ultra()),
            ao: Some(AoSettings::default()),
            gi: Some(GiSettings::default()),
            indirect_quality: IndirectQuality::ultra(),
            reflections: Some(ReflectionSettings::ultra()),
            atmosphere: Some(AtmosphereSettings::earth()),
            fog: Some(fog),
            clouds: Some(clouds),
            occlusion: Some(OcclusionSettings::default()),
            tonemap: Tonemap::Aces,
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadows_presets_are_ordered_and_default_is_off() {
        assert_eq!(RenderSettings::default().shadows, None);
        let presets = [
            ShadowSettings::low(),
            ShadowSettings::medium(),
            ShadowSettings::high(),
            ShadowSettings::ultra(),
        ];
        for pair in presets.windows(2) {
            assert!(pair[0].cascades <= pair[1].cascades);
            assert!(pair[0].resolution <= pair[1].resolution);
            assert!(pair[0].distance < pair[1].distance);
        }
        assert_eq!(ShadowSettings::default(), ShadowSettings::medium());
    }

    #[test]
    fn render_settings_defaults_leave_output_unchanged() {
        let settings = RenderSettings::default();
        assert_eq!(settings.tonemap, Tonemap::None);
        assert_eq!(settings.exposure, 1.0);
        assert!(!settings.dither);
        assert_eq!(settings.taa, TaaSettings::default());
        assert_eq!(TaaSettings::default().history_weight, 0.93);
        assert!(TaaSettings::default().anti_flicker);
    }

    #[test]
    fn ray_tracing_settings_default_off_and_sanitise_clamp() {
        assert!(RenderSettings::default().ray_tracing.is_none());
        assert!(RenderSettings::off().ray_tracing.is_none());
        assert!(RenderSettings::low().ray_tracing.is_none());
        assert!(RenderSettings::ultra().ray_tracing.is_none());
        let defaults = RayTracingSettings::default();
        assert!(defaults.reflections && defaults.ambient);
        assert_eq!(defaults.distance, 150.0);
        assert_eq!(defaults.reflection_distance, 150.0);
        assert_eq!(defaults.ambient_distance, 30.0);
        let mut wild = RayTracingSettings {
            distance: 1.0e9,
            reflection_distance: f32::NAN,
            ambient_distance: -4.0,
            ..RayTracingSettings::default()
        };
        let clean = wild.sanitised();
        assert_eq!(clean.distance, 2000.0);
        assert_eq!(clean.reflection_distance, 150.0);
        assert_eq!(clean.ambient_distance, 0.5);
        wild.distance = 0.0;
        assert_eq!(wild.sanitised().distance, 10.0);
    }

    #[test]
    fn rt_shadow_settings_default_off_and_sanitise_clamp() {
        assert!(RayTracingSettings::default().shadows.is_none());
        let defaults = RtShadowSettings::default();
        assert_eq!(defaults, RtShadowSettings::medium());
        assert!(defaults.sun && defaults.local_lights && defaults.active());
        assert_eq!(defaults.sun_angular_radius_deg, 0.27);
        assert_eq!(defaults.sun_max_distance, 500.0);
        assert_eq!(defaults.max_local_shadow_rays, 4);
        assert_eq!(defaults.local_min_contribution, 0.002);
        assert_eq!(defaults.soft_samples, 1);
        assert!(defaults.skip_cascades);
        assert!(
            !RtShadowSettings {
                sun: false,
                local_lights: false,
                ..RtShadowSettings::default()
            }
            .active()
        );
        let wild = RtShadowSettings {
            sun_angular_radius_deg: 90.0,
            sun_max_distance: f32::NAN,
            max_local_shadow_rays: 0,
            local_min_contribution: -1.0,
            normal_bias: 99.0,
            distance_bias: f32::INFINITY,
            soft_samples: 99,
            ..RtShadowSettings::default()
        }
        .sanitised();
        assert_eq!(wild.sun_angular_radius_deg, 5.0);
        assert_eq!(wild.sun_max_distance, 500.0);
        assert_eq!(wild.max_local_shadow_rays, 1);
        assert_eq!(wild.local_min_contribution, 0.0);
        assert_eq!(wild.normal_bias, 2.0);
        assert_eq!(wild.distance_bias, 0.001);
        assert_eq!(wild.soft_samples, 4);
        let low = RtShadowSettings::low();
        assert!(low.sun && !low.local_lights && low.sun_angular_radius_deg == 0.0);
        let high = RtShadowSettings::high();
        assert_eq!(high.soft_samples, 4);
        assert_eq!(high.max_local_shadow_rays, 8);
    }

    #[test]
    fn taa_and_exposure_sanitise_clamp_documented_ranges() {
        let mut settings = RenderSettings::default();
        settings.taa.history_weight = 2.0;
        settings.taa.variance_gamma = 0.0;
        settings.taa.sharpness = -1.0;
        settings.exposure = -3.0;
        let s = settings.sanitised();
        assert_eq!(s.taa.history_weight, 0.98);
        assert_eq!(s.taa.variance_gamma, 0.25);
        assert_eq!(s.taa.sharpness, 0.0);
        assert_eq!(s.exposure, 0.0);
        settings.exposure = f32::NAN;
        assert_eq!(settings.sanitised().exposure, 1.0);
    }

    #[test]
    fn shadows_sanitise_clamps_documented_ranges() {
        let mut s = ShadowSettings::medium();
        s.cascades = 9;
        s.resolution = 10;
        s.taps = 0;
        s.strength = 3.0;
        let s = s.sanitised();
        assert_eq!(s.cascades, 4);
        assert_eq!(s.resolution, 256);
        assert_eq!(s.taps, 1);
        assert_eq!(s.strength, 1.0);
    }

    #[test]
    fn indirect_quality_presets_are_ordered_and_default_is_medium() {
        let (low, medium, high, ultra) = (
            IndirectQuality::low(),
            IndirectQuality::medium(),
            IndirectQuality::high(),
            IndirectQuality::ultra(),
        );
        assert_eq!(IndirectQuality::default(), medium);
        assert!(low.slices <= medium.slices && medium.slices <= high.slices);
        assert!(high.slices <= ultra.slices);
        assert!(low.steps < medium.steps && medium.steps < high.steps);
        assert!(high.steps < ultra.steps);
        assert!(low.half_res && medium.half_res);
        assert!(!high.half_res && !ultra.half_res);
        assert_eq!((ultra.slices, ultra.steps), (4, 12));
    }

    #[test]
    fn indirect_quality_and_ao_gi_sanitise_clamp_documented_ranges() {
        let quality = IndirectQuality {
            slices: 0,
            steps: 99,
            ..IndirectQuality::medium()
        }
        .sanitised();
        assert_eq!((quality.slices, quality.steps), (1, 16));
        let quality = IndirectQuality {
            slices: 40,
            steps: 0,
            ..IndirectQuality::medium()
        }
        .sanitised();
        assert_eq!((quality.slices, quality.steps), (4, 2));

        let ao = AoSettings {
            radius: 1000.0,
            intensity: -1.0,
            thickness: f32::NAN,
            ..AoSettings::default()
        }
        .sanitised();
        assert_eq!(ao.radius, 50.0);
        assert_eq!(ao.intensity, 0.0);
        assert_eq!(ao.thickness, 0.5);

        let gi = GiSettings {
            intensity: 9.0,
            radius: -3.0,
        }
        .sanitised();
        assert_eq!(gi.intensity, 4.0);
        assert_eq!(gi.radius, 0.1);
    }

    #[test]
    fn indirect_defaults_leave_the_chain_off() {
        let settings = RenderSettings::default();
        assert!(settings.ao.is_none());
        assert!(settings.gi.is_none());
        assert_eq!(settings.indirect_quality, IndirectQuality::medium());
        assert_eq!(AoSettings::default().radius, 1.5);
        assert_eq!(GiSettings::default().radius, 6.0);
    }

    #[test]
    fn path_trace_settings_default_off_and_sanitise_clamp() {
        assert!(RenderSettings::default().path_tracing.is_none());
        assert!(RenderSettings::low().path_tracing.is_none());
        assert!(RenderSettings::ultra().path_tracing.is_none());
        let defaults = PathTracingSettings::default();
        assert_eq!(defaults, PathTracingSettings::medium());
        assert_eq!((defaults.max_bounces, defaults.samples_per_pixel), (3, 1));
        assert_eq!(defaults.russian_roulette_start, 2);
        assert_eq!(defaults.resolution_scale, 0.5);
        assert!(defaults.next_event_estimation && defaults.emissive_surfaces);
        assert_eq!(defaults.mode, PathTracingMode::RealTime);
        assert!(!defaults.is_reference());
        let wild = PathTracingSettings {
            max_bounces: 99,
            samples_per_pixel: 0,
            russian_roulette_start: 99,
            max_ray_distance: f32::NAN,
            firefly_clamp: -2.0,
            resolution_scale: 4.0,
            light_samples: 0,
            temporal_blend: 7.0,
            spatial_passes: 99,
            mode: PathTracingMode::Reference { max_samples: 0 },
            ..PathTracingSettings::default()
        }
        .sanitised();
        assert_eq!(wild.max_bounces, 8);
        assert_eq!(wild.samples_per_pixel, 1);
        assert_eq!(wild.russian_roulette_start, 8);
        assert_eq!(wild.max_ray_distance, 200.0);
        assert_eq!(wild.firefly_clamp, 0.0);
        assert_eq!(wild.resolution_scale, 1.0);
        assert_eq!(wild.light_samples, 1);
        assert_eq!(wild.temporal_blend, 0.98);
        assert_eq!(wild.spatial_passes, 5);
        assert_eq!(wild.mode, PathTracingMode::Reference { max_samples: 1 });
        assert!(wild.is_reference());
        // Presets step up in cost and survive the sanitiser unchanged.
        let (medium, high, ultra) = (
            PathTracingSettings::medium(),
            PathTracingSettings::high(),
            PathTracingSettings::ultra(),
        );
        assert!(medium.max_bounces < high.max_bounces && high.max_bounces < ultra.max_bounces);
        assert!(medium.samples_per_pixel < ultra.samples_per_pixel);
        assert!(medium.resolution_scale < ultra.resolution_scale);
        for preset in [medium, high, ultra] {
            assert_eq!(preset.sanitised(), preset);
        }
        let settings = RenderSettings {
            path_tracing: Some(PathTracingSettings {
                resolution_scale: 0.0,
                ..PathTracingSettings::default()
            }),
            ..RenderSettings::default()
        };
        assert_eq!(
            settings.sanitised().path_tracing.unwrap().resolution_scale,
            0.25
        );
    }

    #[test]
    fn reflection_default_is_off_and_medium_is_the_default_preset() {
        assert_eq!(RenderSettings::default().reflections, None);
        assert_eq!(ReflectionSettings::default(), ReflectionSettings::medium());
    }

    #[test]
    fn reflection_presets_are_ordered_by_cost() {
        let presets = [
            ReflectionSettings::low(),
            ReflectionSettings::medium(),
            ReflectionSettings::high(),
            ReflectionSettings::ultra(),
        ];
        for pair in presets.windows(2) {
            assert!(pair[0].steps < pair[1].steps);
            assert!(pair[0].refine_steps <= pair[1].refine_steps);
            assert!(pair[0].samples <= pair[1].samples);
            // Half resolution is only ever dropped, never added, going up.
            assert!(pair[0].half_res || !pair[1].half_res);
        }
        assert!(ReflectionSettings::low().half_res);
        assert!(!ReflectionSettings::medium().half_res);
        assert!(!ReflectionSettings::ultra().half_res);
        assert_eq!(ReflectionSettings::default().samples, 2);
    }

    #[test]
    fn reflection_settings_clamp_to_documented_ranges() {
        let wild = ReflectionSettings {
            intensity: 3.0,
            max_roughness: -1.0,
            max_distance: 1.0e9,
            thickness: f32::NAN,
            steps: 1000,
            refine_steps: 99,
            edge_fade: 0.9,
            samples: 99,
            ..ReflectionSettings::medium()
        };
        let clean = wild.sanitised();
        assert_eq!(clean.intensity, 1.0);
        assert_eq!(clean.max_roughness, 0.05);
        assert_eq!(clean.max_distance, 500.0);
        assert_eq!(clean.thickness, 0.35);
        assert_eq!(clean.steps, 96);
        assert_eq!(clean.refine_steps, 8);
        assert_eq!(clean.edge_fade, 0.5);
        assert_eq!(clean.samples, 4);
        let low = ReflectionSettings {
            steps: 0,
            intensity: -2.0,
            samples: 0,
            ..ReflectionSettings::medium()
        }
        .sanitised();
        assert_eq!(low.steps, 8);
        assert_eq!(low.intensity, 0.0);
        assert_eq!(low.samples, 1);
        // Sanitising a sanitised value changes nothing.
        assert_eq!(clean.sanitised(), clean);
    }

    #[test]
    fn god_ray_defaults_leave_them_off_and_sanitise_clamp() {
        assert_eq!(RenderSettings::default().god_rays, None);
        for preset in [
            RenderSettings::low(),
            RenderSettings::medium(),
            RenderSettings::high(),
            RenderSettings::ultra(),
        ] {
            assert!(preset.god_rays.is_none());
        }
        assert_eq!(GodRaySettings::default(), GodRaySettings::screen_space());
        assert_eq!(GodRaySettings::default().mode, GodRayMode::ScreenSpace);
        assert_eq!(GodRaySettings::volumetric().mode, GodRayMode::Volumetric);
        assert_eq!(GodRaySettings::default().resolution, GodRayResolution::Half);
        assert_eq!(GodRayResolution::Half.size((1280, 720)), (640, 360));
        assert_eq!(GodRayResolution::Quarter.size((1280, 720)), (320, 180));

        let wild = GodRaySettings {
            intensity: f32::NAN,
            color: [f32::INFINITY, -1.0, 99.0],
            density: 9.0,
            decay: 0.1,
            anisotropy: -5.0,
            max_distance: 1.0e9,
            steps: 1000,
            occlusion: -1.0,
            sun_size: 99.0,
            history_weight: 3.0,
            height_falloff: f32::NAN,
            base_height: f32::NAN,
            ..GodRaySettings::default()
        }
        .sanitised();
        assert_eq!(wild.intensity, 1.0);
        assert_eq!(wild.color, [1.0, 0.0, 16.0]);
        assert_eq!(wild.density, 4.0);
        assert_eq!(wild.decay, 0.5);
        assert_eq!(wild.anisotropy, -0.95);
        assert_eq!(wild.max_distance, 2000.0);
        assert_eq!(wild.steps, 128);
        assert_eq!(wild.occlusion, 0.0);
        assert_eq!(wild.sun_size, 10.0);
        assert_eq!(wild.history_weight, 0.98);
        assert_eq!(wild.height_falloff, 0.03);
        assert_eq!(wild.base_height, 0.0);
        let tiny = GodRaySettings {
            steps: 0,
            ..GodRaySettings::default()
        }
        .sanitised();
        assert_eq!(tiny.steps, 4);
        // A sanitised value is unchanged by sanitising again.
        assert_eq!(wild.sanitised(), wild);
        let settings = RenderSettings {
            god_rays: Some(GodRaySettings::volumetric()),
            ..RenderSettings::default()
        };
        assert_eq!(settings.sanitised().god_rays, settings.god_rays);
    }
}

#[cfg(test)]
mod preset_tests {
    use super::*;

    #[test]
    fn render_presets_survive_the_sanitiser_unchanged() {
        for (name, preset) in [
            ("off", RenderSettings::off()),
            ("low", RenderSettings::low()),
            ("medium", RenderSettings::medium()),
            ("high", RenderSettings::high()),
            ("ultra", RenderSettings::ultra()),
        ] {
            assert_eq!(preset.sanitised(), preset, "preset {name} changed");
        }
    }

    #[test]
    fn render_preset_off_is_default() {
        assert_eq!(RenderSettings::off(), RenderSettings::default());
    }

    #[test]
    fn render_presets_step_up_in_cost_fields() {
        let presets = [
            RenderSettings::low(),
            RenderSettings::medium(),
            RenderSettings::high(),
            RenderSettings::ultra(),
        ];
        for pair in presets.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            assert!(a.indirect_quality.steps <= b.indirect_quality.steps);
            let res = |s: &Option<ShadowSettings>| s.as_ref().map_or(0, |s| s.resolution);
            assert!(res(&a.shadows) <= res(&b.shadows));
        }
        assert!(RenderSettings::low().gi.is_none());
        assert!(RenderSettings::medium().gi.is_some());
        assert!(RenderSettings::low().reflections.is_none());
        assert!(RenderSettings::ultra().reflections.is_some());
    }
}
