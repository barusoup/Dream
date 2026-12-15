//! Volumetric fog settings and local fog volumes (see `gfx::fog` for the
//! froxel volume and its passes).

use glam::{Quat, Vec3};

/// Froxel grid size of the fog volume: screen columns and rows, and depth
/// slices. Higher resolutions cost more in the inject and integrate passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FogResolution {
    /// 96 x 54 x 48.
    Low,
    /// 160 x 90 x 64 (the default).
    #[default]
    Medium,
    /// 240 x 135 x 96.
    High,
}

impl FogResolution {
    /// Grid size as `(width, height, slices)`.
    pub fn size(self) -> (u32, u32, u32) {
        match self {
            Self::Low => (96, 54, 48),
            Self::Medium => (160, 90, 64),
            Self::High => (240, 135, 96),
        }
    }
}

/// Participating fog with shadowed light shafts. Build from one of the presets
/// and assign the fields you change; the struct is `#[non_exhaustive]`.
///
/// Depth slices run from the camera's near plane to [`Self::distance`] with
/// the exponential mapping `depth(i) = near * (distance / near)^(i / slices)`,
/// so slices are thin near the camera. Beyond `distance`, an analytic
/// height-fog term continues to the surface or, for sky pixels, to a short
/// path length.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct FogSettings {
    /// Extinction at `base_height`, per metre.
    pub density: f32,
    /// Exponential falloff above `base_height`, per metre (0 = uniform).
    pub height_falloff: f32,
    /// World y at which `density` applies.
    pub base_height: f32,
    /// Scattering albedo (rgb) in `[0, 1]`.
    pub albedo: [f32; 3],
    /// Henyey-Greenstein anisotropy `g` in `[-0.95, 0.95]`.
    pub anisotropy: f32,
    /// Multiplier on the sky ambient in-scattering.
    pub ambient: f32,
    /// Multiplier on sun in-scattering (the strength of light shafts).
    pub sun_scatter: f32,
    /// Metres covered by the volume.
    pub distance: f32,
    /// Density variation from animated noise, in `[0, 1]`.
    pub noise: f32,
    /// Metres per noise period.
    pub noise_scale: f32,
    /// Metres per second the noise drifts.
    pub wind: [f32; 3],
    /// Froxel grid size.
    pub resolution: FogResolution,
    /// Reproject and blend the previous volume (and jitter the slices).
    pub temporal: bool,
    /// Fraction of the reprojected fog history kept each frame when
    /// [`Self::temporal`] is on, `0..=0.98`. Higher is smoother and slower to
    /// react to change. Default `0.9`.
    pub history_weight: f32,
    /// How far past the fog volume's [`Self::distance`] the analytic height
    /// fog continues on sky pixels, as a multiple of `distance` (the path is
    /// `sky_path_factor * distance` metres). Default `2.0`.
    pub sky_path_factor: f32,
    /// Multiplier on local-light in-scattering in the fog (on top of each
    /// light's own `volumetric` multiplier), `0..=16`. Default `1.0`.
    pub local_light_scatter: f32,
    /// Slice-distribution exponent `p`: slice `s` sits at view depth
    /// `near * (distance / near)^((s / slices)^p)`. `1.0` (the default) is the
    /// exponential mapping; larger values put more slices near the camera,
    /// smaller values more at range. Clamped to `0.25..=4`.
    pub slice_exponent: f32,
}

impl Default for FogSettings {
    fn default() -> Self {
        Self::medium()
    }
}

impl FogSettings {
    /// A faint haze that thins the far distance.
    pub fn light_haze() -> Self {
        Self {
            density: 0.006,
            height_falloff: 0.08,
            albedo: [0.95, 0.95, 0.95],
            ..Self::medium()
        }
    }

    /// The default medium fog.
    pub fn medium() -> Self {
        Self {
            density: 0.02,
            height_falloff: 0.12,
            base_height: 0.0,
            albedo: [0.9, 0.9, 0.9],
            anisotropy: 0.6,
            ambient: 1.0,
            sun_scatter: 1.0,
            distance: 160.0,
            noise: 0.35,
            noise_scale: 18.0,
            wind: [1.5, 0.0, 0.6],
            resolution: FogResolution::Medium,
            temporal: true,
            history_weight: 0.9,
            sky_path_factor: 2.0,
            local_light_scatter: 1.0,
            slice_exponent: 1.0,
        }
    }

    /// Thick fog that hides the far scene.
    pub fn dense() -> Self {
        Self {
            density: 0.06,
            height_falloff: 0.05,
            ..Self::medium()
        }
    }

    /// Low mist that hugs the ground: strong height falloff and a low base.
    pub fn ground_mist() -> Self {
        Self {
            density: 0.05,
            height_falloff: 0.6,
            base_height: 0.0,
            ..Self::medium()
        }
    }

    /// Copy with every field clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let albedo = self.albedo.map(|c| finite(c, 0.9).clamp(0.0, 1.0));
        let wind = self.wind.map(|c| finite(c, 0.0).clamp(-50.0, 50.0));
        Self {
            density: finite(self.density, 0.02).clamp(0.0, 2.0),
            height_falloff: finite(self.height_falloff, 0.12).clamp(0.0, 5.0),
            base_height: finite(self.base_height, 0.0),
            albedo,
            anisotropy: finite(self.anisotropy, 0.6).clamp(-0.95, 0.95),
            ambient: finite(self.ambient, 1.0).clamp(0.0, 10.0),
            sun_scatter: finite(self.sun_scatter, 1.0).clamp(0.0, 50.0),
            distance: finite(self.distance, 160.0).clamp(10.0, 1000.0),
            noise: finite(self.noise, 0.35).clamp(0.0, 1.0),
            noise_scale: finite(self.noise_scale, 18.0).clamp(0.5, 1000.0),
            wind,
            resolution: self.resolution,
            temporal: self.temporal,
            history_weight: finite(self.history_weight, 0.9).clamp(0.0, 0.98),
            sky_path_factor: finite(self.sky_path_factor, 2.0).clamp(1.0, 16.0),
            local_light_scatter: finite(self.local_light_scatter, 1.0).clamp(0.0, 16.0),
            slice_exponent: finite(self.slice_exponent, 1.0).clamp(0.25, 4.0),
        }
    }
}

/// Maximum number of local fog volumes the renderer accepts per frame
/// (see [`crate::gfx::Renderer::set_fog_volumes`]).
pub const MAX_FOG_VOLUMES: usize = 256;

/// The shape of a [`FogVolume`]'s density support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FogVolumeShape {
    /// A box: density falls off where the largest local-axis coordinate
    /// approaches the box face.
    Box,
    /// An ellipsoid (a sphere when the radii are equal): density falls off
    /// with the normalised ellipsoid radius.
    Ellipsoid,
}

/// One local fog volume: a region of denser fog than the global height fog,
/// for example a smoky room, a mist pool in a valley, steam from a vent or a
/// glowing haze around a reactor. Build with [`FogVolume::boxed`],
/// [`FogVolume::sphere`] or [`FogVolume::ellipsoid`], adjust the fields, and
/// set the list for the coming frames with
/// [`crate::gfx::Renderer::set_fog_volumes`]. Volumes only render while the
/// volumetric fog itself is on ([`FogSettings`]); with none set, nothing is
/// allocated or dispatched for them.
///
/// Volumes ADD density: where volumes overlap, their extinctions (and each
/// volume's in-scattering) sum. There is no priority or blending order.
///
/// A volume is lit exactly like the global fog: the sun (shadowed, with the
/// fog's phase function), the sky ambient and the local lights all scatter
/// in it, scaled by its `albedo`. Its `emission` adds unlit radiance.
///
/// The renderer sanitises a copy on every
/// [`crate::gfx::Renderer::set_fog_volumes`] call, so out-of-range fields
/// clamp instead of reaching the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FogVolume {
    /// The density support shape.
    pub shape: FogVolumeShape,
    /// World-space centre, metres.
    pub position: Vec3,
    /// Rotation from the volume's local axes to world axes.
    pub rotation: Quat,
    /// Half extents in local axes, metres. For
    /// [`FogVolumeShape::Ellipsoid`] these are the ellipsoid radii (a sphere
    /// built by [`FogVolume::sphere`] stores the radius in all three).
    pub half_extents: Vec3,
    /// Peak extinction per metre at the centre, `0..=10`.
    pub density: f32,
    /// Scattering albedo (rgb) in `[0, 1]`, applied to the sun, ambient and
    /// local-light in-scattering like the global fog's albedo.
    pub albedo: [f32; 3],
    /// Emission radiance (rgb) added per metre of this volume's density, for
    /// glowing haze. Unlit: it is not scaled by the albedo.
    pub emission: [f32; 3],
    /// Fraction of the extent over which density fades to zero at the
    /// boundary, `0..=1`: `0` is a hard edge, `1` fades across the whole
    /// volume. Default `0.3`.
    pub edge_falloff: f32,
    /// Amount of animated 3D noise breaking up the density, `0..=1`. The
    /// noise has mean 1, so the average density is unchanged.
    pub noise_strength: f32,
    /// Metres per noise period. Default `4.0`.
    pub noise_scale: f32,
    /// Wind velocity of the noise, m/s (world axes). The noise drifts with
    /// scene time at this velocity.
    pub noise_speed: [f32; 3],
    /// Density falloff with world height inside the volume, per metre
    /// (`exp(-height_falloff * (y - bottom))`): `0` is uniform. Default `0`.
    pub height_falloff: f32,
}

impl FogVolume {
    fn base(shape: FogVolumeShape, position: Vec3, half_extents: Vec3) -> Self {
        Self {
            shape,
            position,
            rotation: Quat::IDENTITY,
            half_extents,
            density: 0.08,
            albedo: [0.9, 0.9, 0.9],
            emission: [0.0, 0.0, 0.0],
            edge_falloff: 0.3,
            noise_strength: 0.0,
            noise_scale: 4.0,
            noise_speed: [0.0, 0.0, 0.0],
            height_falloff: 0.0,
        }
    }

    /// A box volume centred at `center` with the given local half extents.
    /// Rotate it with the `rotation` field (defaults to identity).
    pub fn boxed(center: Vec3, half_extents: Vec3) -> Self {
        Self::base(FogVolumeShape::Box, center, half_extents)
    }

    /// A spherical volume centred at `center` with the given `radius`.
    pub fn sphere(center: Vec3, radius: f32) -> Self {
        Self::base(FogVolumeShape::Ellipsoid, center, Vec3::splat(radius))
    }

    /// An ellipsoid volume centred at `center` with the given local radii.
    /// Rotate it with the `rotation` field (defaults to identity).
    pub fn ellipsoid(center: Vec3, radii: Vec3) -> Self {
        Self::base(FogVolumeShape::Ellipsoid, center, radii)
    }

    /// Copy with every field finite and clamped to its documented range:
    /// non-finite components fall back to defaults (position 0, extents 1,
    /// density 0, albedo 0.9, emission and noise speed 0, edge falloff 0.3,
    /// noise scale 4), the rotation is normalised (an invalid quaternion
    /// falls back to identity), and extents clamp to `0.01..=10000` metres.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let position = Vec3::new(
            finite(self.position.x, 0.0),
            finite(self.position.y, 0.0),
            finite(self.position.z, 0.0),
        );
        let raw_rotation = Quat::from_xyzw(
            finite(self.rotation.x, 0.0),
            finite(self.rotation.y, 0.0),
            finite(self.rotation.z, 0.0),
            finite(self.rotation.w, 0.0),
        );
        let rotation = if raw_rotation.length_squared() > 1e-12 {
            raw_rotation.normalize()
        } else {
            Quat::IDENTITY
        };
        let half_extents = Vec3::new(
            finite(self.half_extents.x, 1.0).clamp(0.01, 10000.0),
            finite(self.half_extents.y, 1.0).clamp(0.01, 10000.0),
            finite(self.half_extents.z, 1.0).clamp(0.01, 10000.0),
        );
        Self {
            shape: self.shape,
            position,
            rotation,
            half_extents,
            density: finite(self.density, 0.0).clamp(0.0, 10.0),
            albedo: [
                finite(self.albedo[0], 0.9).clamp(0.0, 1.0),
                finite(self.albedo[1], 0.9).clamp(0.0, 1.0),
                finite(self.albedo[2], 0.9).clamp(0.0, 1.0),
            ],
            emission: [
                finite(self.emission[0], 0.0).clamp(0.0, 64.0),
                finite(self.emission[1], 0.0).clamp(0.0, 64.0),
                finite(self.emission[2], 0.0).clamp(0.0, 64.0),
            ],
            edge_falloff: finite(self.edge_falloff, 0.3).clamp(0.0, 1.0),
            noise_strength: finite(self.noise_strength, 0.0).clamp(0.0, 1.0),
            noise_scale: finite(self.noise_scale, 4.0).clamp(0.1, 1000.0),
            noise_speed: [
                finite(self.noise_speed[0], 0.0).clamp(-50.0, 50.0),
                finite(self.noise_speed[1], 0.0).clamp(-50.0, 50.0),
                finite(self.noise_speed[2], 0.0).clamp(-50.0, 50.0),
            ],
            height_falloff: finite(self.height_falloff, 0.0).clamp(0.0, 5.0),
        }
    }

    /// World-space axis-aligned bounding box `(min, max)` of the volume: the
    /// eight local corners rotated into world space. Used to cull volumes
    /// per workgroup on the GPU.
    pub(crate) fn aabb(&self) -> (Vec3, Vec3) {
        let volume = self.sanitised();
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for corner in 0..8u32 {
            let sign = |bit: u32| {
                if corner & bit != 0 { 1.0 } else { -1.0 }
            };
            let local = volume.half_extents * Vec3::new(sign(1), sign(2), sign(4));
            let world = volume.rotation * local + volume.position;
            min = min.min(world);
            max = max.max(world);
        }
        (min, max)
    }

    /// The GPU record of the sanitised volume (see [`FogVolumeRecord`]).
    pub(crate) fn record(&self) -> FogVolumeRecord {
        let volume = self.sanitised();
        let (min, max) = volume.aabb();
        FogVolumeRecord {
            position_shape: [
                volume.position.x,
                volume.position.y,
                volume.position.z,
                match volume.shape {
                    FogVolumeShape::Box => 0.0,
                    FogVolumeShape::Ellipsoid => 1.0,
                },
            ],
            rotation: [
                volume.rotation.x,
                volume.rotation.y,
                volume.rotation.z,
                volume.rotation.w,
            ],
            half_extents_density: [
                volume.half_extents.x,
                volume.half_extents.y,
                volume.half_extents.z,
                volume.density,
            ],
            albedo_edge: [
                volume.albedo[0],
                volume.albedo[1],
                volume.albedo[2],
                volume.edge_falloff,
            ],
            emission_noise: [
                volume.emission[0],
                volume.emission[1],
                volume.emission[2],
                volume.noise_strength,
            ],
            noise_speed_scale: [
                volume.noise_speed[0],
                volume.noise_speed[1],
                volume.noise_speed[2],
                volume.noise_scale,
            ],
            aabb_min_height: [min.x, min.y, min.z, volume.height_falloff],
            aabb_max: [max.x, max.y, max.z, 0.0],
        }
    }
}

/// GPU record of one fog volume (eight `vec4`s, 128 bytes), mirrored by
/// `FogVolumeRecord` in `fog_inject.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FogVolumeRecord {
    /// xyz position (world), w shape (0 box, 1 ellipsoid).
    pub position_shape: [f32; 4],
    /// xyzw rotation quaternion (local axes to world axes).
    pub rotation: [f32; 4],
    /// xyz half extents / radii, w density (extinction per metre).
    pub half_extents_density: [f32; 4],
    /// rgb albedo, w edge falloff (fraction of the extent).
    pub albedo_edge: [f32; 4],
    /// rgb emission, w noise strength.
    pub emission_noise: [f32; 4],
    /// xyz noise speed (m/s), w noise scale (m).
    pub noise_speed_scale: [f32; 4],
    /// xyz AABB minimum (world), w height falloff (per metre).
    pub aabb_min_height: [f32; 4],
    /// xyz AABB maximum (world), w unused.
    pub aabb_max: [f32; 4],
}

/// Do the world-space AABBs `(a_min, a_max)` and `(b_min, b_max)` overlap?
/// Touching faces count. Mirrors the cull test in `fog_inject.wgsl`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn fog_volume_aabbs_overlap(a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3) -> bool {
    a_min.x <= b_max.x
        && b_min.x <= a_max.x
        && a_min.y <= b_max.y
        && b_min.y <= a_max.y
        && a_min.z <= b_max.z
        && b_min.z <= a_max.z
}

/// Edge-falloff shape factor of a normalised radius `m` (`1` inside, `0`
/// outside): `1 - smoothstep(1 - edge, 1, m)`, or a hard step when `edge` is
/// `0`. Mirrors `fog_volume_shape_density` in `fog_inject.wgsl`.
fn fog_volume_shape_factor(m: f32, edge: f32) -> f32 {
    if edge <= 0.0 {
        return if m <= 1.0 { 1.0 } else { 0.0 };
    }
    let t = ((m - (1.0 - edge)) / edge).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// CPU mirror of `fog_hash` in `fog_common.wgsl`.
fn fog_volume_hash(p: Vec3) -> f32 {
    let mut q = (p * 0.1031).fract();
    q += q.dot(Vec3::new(q.y, q.z, q.x) + Vec3::splat(33.33));
    ((q.x + q.y) * q.z).fract()
}

fn fog_volume_mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// CPU mirror of `fog_value_noise` in `fog_common.wgsl` (trilinear value
/// noise in `[0, 1]`).
fn fog_volume_value_noise(x: Vec3) -> f32 {
    let i = x.floor();
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    let n = |dx: f32, dy: f32, dz: f32| fog_volume_hash(i + Vec3::new(dx, dy, dz));
    let x00 = fog_volume_mix(n(0.0, 0.0, 0.0), n(1.0, 0.0, 0.0), u.x);
    let x10 = fog_volume_mix(n(0.0, 1.0, 0.0), n(1.0, 1.0, 0.0), u.x);
    let x01 = fog_volume_mix(n(0.0, 0.0, 1.0), n(1.0, 0.0, 1.0), u.x);
    let x11 = fog_volume_mix(n(0.0, 1.0, 1.0), n(1.0, 1.0, 1.0), u.x);
    fog_volume_mix(
        fog_volume_mix(x00, x10, u.y),
        fog_volume_mix(x01, x11, u.y),
        u.z,
    )
}

/// CPU mirror of `fog_fbm` in `fog_common.wgsl` (two-octave fbm in `[0, 1]`).
fn fog_volume_fbm(x: Vec3) -> f32 {
    0.65 * fog_volume_value_noise(x)
        + 0.35 * fog_volume_value_noise(x * 2.03 + Vec3::new(17.1, 3.7, 9.2))
}

/// Extinction (per metre) of `volume` at a world position and scene time:
/// shape SDF with edge falloff, height falloff from the bottom of the
/// volume's AABB, and animated noise (mean 1). Mirrors
/// `fog_volume_shape_density` in `fog_inject.wgsl`; the volume is sanitised
/// first, so callers may pass a raw volume.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn fog_volume_density(volume: &FogVolume, world: Vec3, time: f32) -> f32 {
    let volume = volume.sanitised();
    let (min, _) = volume.aabb();
    let local = volume.rotation.inverse() * (world - volume.position);
    let q = local / volume.half_extents;
    let m = match volume.shape {
        FogVolumeShape::Box => q.abs().max_element(),
        FogVolumeShape::Ellipsoid => q.length(),
    };
    let factor = fog_volume_shape_factor(m, volume.edge_falloff);
    if factor <= 0.0 {
        return 0.0;
    }
    let height = (-volume.height_falloff * (world.y - min.y).max(0.0)).exp();
    let noise = if volume.noise_strength > 0.0 {
        let at = (world - Vec3::from(volume.noise_speed) * time) / volume.noise_scale;
        1.0 - volume.noise_strength + 2.0 * volume.noise_strength * fog_volume_fbm(at)
    } else {
        1.0
    };
    volume.density * factor * height * noise
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fog_settings_sanitise_and_presets() {
        assert_eq!(FogSettings::default(), FogSettings::medium());
        assert_eq!(FogResolution::default(), FogResolution::Medium);
        let wild = FogSettings {
            density: -1.0,
            anisotropy: 3.0,
            distance: 1.0e9,
            noise: f32::NAN,
            albedo: [2.0, 0.5, -3.0],
            ..FogSettings::medium()
        }
        .sanitised();
        assert_eq!(wild.density, 0.0);
        assert_eq!(wild.anisotropy, 0.95);
        assert_eq!(wild.distance, 1000.0);
        assert_eq!(wild.noise, 0.35);
        assert_eq!(wild.albedo, [1.0, 0.5, 0.0]);
        // New knobs default to the previous hard-coded behaviour.
        let medium = FogSettings::medium();
        assert_eq!(medium.history_weight, 0.9);
        assert_eq!(medium.sky_path_factor, 2.0);
        assert_eq!(medium.local_light_scatter, 1.0);
        assert_eq!(medium.slice_exponent, 1.0);
        let wild_knobs = FogSettings {
            history_weight: 3.0,
            sky_path_factor: 0.1,
            local_light_scatter: f32::NAN,
            slice_exponent: 100.0,
            ..FogSettings::medium()
        }
        .sanitised();
        assert_eq!(wild_knobs.history_weight, 0.98);
        assert_eq!(wild_knobs.sky_path_factor, 1.0);
        assert_eq!(wild_knobs.local_light_scatter, 1.0);
        assert_eq!(wild_knobs.slice_exponent, 4.0);
        assert!(FogSettings::ground_mist().height_falloff > FogSettings::medium().height_falloff);
        assert!(FogSettings::dense().density > FogSettings::light_haze().density);
        let sizes = [
            FogResolution::Low,
            FogResolution::Medium,
            FogResolution::High,
        ]
        .map(|r| r.size().0 * r.size().2);
        assert!(sizes[0] < sizes[1] && sizes[1] < sizes[2]);
    }

    #[test]
    fn fog_volume_sanitise_clamps() {
        let mut wild = FogVolume::boxed(
            Vec3::new(f32::NAN, 1.0, f32::INFINITY),
            Vec3::new(-5.0, 0.0, f32::NAN),
        );
        wild.rotation = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        wild.density = 99.0;
        wild.albedo = [2.0, f32::NAN, -1.0];
        wild.emission = [1000.0, -2.0, f32::NAN];
        wild.edge_falloff = 7.0;
        wild.noise_strength = -1.0;
        wild.noise_scale = 0.0;
        wild.noise_speed = [100.0, f32::NAN, -100.0];
        wild.height_falloff = f32::NAN;
        let clean = wild.sanitised();
        assert_eq!(clean.position, Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(clean.half_extents, Vec3::new(0.01, 0.01, 1.0));
        assert_eq!(clean.rotation, Quat::IDENTITY);
        assert_eq!(clean.density, 10.0);
        assert_eq!(clean.albedo, [1.0, 0.9, 0.0]);
        assert_eq!(clean.emission, [64.0, 0.0, 0.0]);
        assert_eq!(clean.edge_falloff, 1.0);
        assert_eq!(clean.noise_strength, 0.0);
        assert_eq!(clean.noise_scale, 0.1);
        assert_eq!(clean.noise_speed, [50.0, 0.0, -50.0]);
        assert_eq!(clean.height_falloff, 0.0);

        // Constructors carry the documented defaults; sphere stores its
        // radius as the ellipsoid radii.
        let sphere = FogVolume::sphere(Vec3::ONE, 2.5);
        assert_eq!(sphere.shape, FogVolumeShape::Ellipsoid);
        assert_eq!(sphere.half_extents, Vec3::splat(2.5));
        assert_eq!(sphere.rotation, Quat::IDENTITY);
        let boxed = FogVolume::boxed(Vec3::ZERO, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(boxed.shape, FogVolumeShape::Box);
        assert_eq!(boxed.half_extents, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(MAX_FOG_VOLUMES, 256);
        // A scaled quaternion sanitises to the same rotation.
        let mut scaled = FogVolume::boxed(Vec3::ZERO, Vec3::ONE);
        scaled.rotation = Quat::from_xyzw(0.0, 0.0, 3.0, 3.0);
        let scaled = scaled.sanitised().rotation;
        assert!(scaled.length_squared() > 0.999 && scaled.length_squared() < 1.001);
        assert!((scaled.z - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }

    #[test]
    fn fog_volume_record_layout_and_values() {
        assert_eq!(std::mem::size_of::<FogVolumeRecord>(), 128);
        assert_eq!(std::mem::offset_of!(FogVolumeRecord, position_shape), 0);
        assert_eq!(std::mem::offset_of!(FogVolumeRecord, rotation), 16);
        assert_eq!(
            std::mem::offset_of!(FogVolumeRecord, half_extents_density),
            32
        );
        assert_eq!(std::mem::offset_of!(FogVolumeRecord, albedo_edge), 48);
        assert_eq!(std::mem::offset_of!(FogVolumeRecord, emission_noise), 64);
        assert_eq!(std::mem::offset_of!(FogVolumeRecord, noise_speed_scale), 80);
        assert_eq!(std::mem::offset_of!(FogVolumeRecord, aabb_min_height), 96);
        assert_eq!(std::mem::offset_of!(FogVolumeRecord, aabb_max), 112);

        let mut volume = FogVolume::ellipsoid(Vec3::new(1.0, 2.0, 3.0), Vec3::new(2.0, 1.0, 4.0));
        volume.density = 0.25;
        volume.emission = [0.5, 0.25, 0.125];
        volume.height_falloff = 0.4;
        let rec = volume.record();
        assert_eq!(rec.position_shape, [1.0, 2.0, 3.0, 1.0]);
        assert_eq!(rec.rotation, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(rec.half_extents_density, [2.0, 1.0, 4.0, 0.25]);
        assert_eq!(rec.albedo_edge, [0.9, 0.9, 0.9, 0.3]);
        assert_eq!(rec.emission_noise, [0.5, 0.25, 0.125, 0.0]);
        assert_eq!(rec.aabb_min_height, [-1.0, 1.0, -1.0, 0.4]);
        assert_eq!(rec.aabb_max, [3.0, 3.0, 7.0, 0.0]);

        let boxed = FogVolume::boxed(Vec3::ZERO, Vec3::ONE).record();
        assert_eq!(boxed.position_shape[3], 0.0);
    }

    #[test]
    fn fog_volume_density_inside_outside_edge() {
        // Box with a hard edge: full density inside, zero outside.
        let mut hard = FogVolume::boxed(Vec3::ZERO, Vec3::new(2.0, 1.0, 3.0));
        hard.density = 0.5;
        hard.edge_falloff = 0.0;
        assert_eq!(fog_volume_density(&hard, Vec3::ZERO, 0.0), 0.5);
        assert_eq!(
            fog_volume_density(&hard, Vec3::new(2.0, 1.0, 3.0), 0.0),
            0.5
        );
        assert_eq!(
            fog_volume_density(&hard, Vec3::new(2.01, 0.0, 0.0), 0.0),
            0.0
        );
        assert_eq!(
            fog_volume_density(&hard, Vec3::new(0.0, 0.0, -3.01), 0.0),
            0.0
        );

        // Edge falloff 0.5: the band m in [0.5, 1] fades from full to zero.
        let mut soft = FogVolume::boxed(Vec3::ZERO, Vec3::splat(2.0));
        soft.density = 1.0;
        soft.edge_falloff = 0.5;
        assert_eq!(fog_volume_density(&soft, Vec3::ZERO, 0.0), 1.0);
        assert_eq!(
            fog_volume_density(&soft, Vec3::new(1.0, 0.0, 0.0), 0.0),
            1.0
        );
        let mid = fog_volume_density(&soft, Vec3::new(1.5, 0.0, 0.0), 0.0);
        assert!((mid - 0.5).abs() < 1e-6, "mid {mid}");
        assert_eq!(
            fog_volume_density(&soft, Vec3::new(2.0, 0.0, 0.0), 0.0),
            0.0
        );
        assert_eq!(
            fog_volume_density(&soft, Vec3::new(2.5, 0.0, 0.0), 0.0),
            0.0
        );
        // Box metric: a corner at m=1 is already faded out, unlike a sphere.
        assert_eq!(
            fog_volume_density(&soft, Vec3::new(2.0, 2.0, 2.0), 0.0),
            0.0
        );

        // Ellipsoid metric: diagonal points fade by length, not max-axis.
        let mut ball = FogVolume::sphere(Vec3::ZERO, 2.0);
        ball.density = 1.0;
        ball.edge_falloff = 0.5;
        let diag = fog_volume_density(&ball, Vec3::new(1.0, 1.0, 0.0), 0.0);
        // q = (0.5, 0.5, 0), m = 0.707: t = (0.707 - 0.5) / 0.5 = 0.414.
        let t = (std::f32::consts::SQRT_2 * 0.5 - 0.5) / 0.5;
        let expect = 1.0 - t * t * (3.0 - 2.0 * t);
        assert!((diag - expect).abs() < 1e-6, "diag {diag} expect {expect}");
        assert_eq!(
            fog_volume_density(&ball, Vec3::new(0.0, 0.0, 2.0), 0.0),
            0.0
        );

        // Rotation: a box turned 90 degrees about Y swaps its x/z extents.
        let mut turned = FogVolume::boxed(Vec3::ZERO, Vec3::new(3.0, 1.0, 1.0));
        turned.density = 1.0;
        turned.edge_falloff = 0.0;
        turned.rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        assert_eq!(
            fog_volume_density(&turned, Vec3::new(0.0, 0.0, 2.5), 0.0),
            1.0
        );
        assert_eq!(
            fog_volume_density(&turned, Vec3::new(2.5, 0.0, 0.0), 0.0),
            0.0
        );
    }

    #[test]
    fn fog_volume_density_height_falloff_and_noise() {
        // Height falloff references the bottom of the volume: full at the
        // bottom, exp(-k * height) above it.
        let mut mist = FogVolume::ellipsoid(Vec3::new(0.0, 1.0, 0.0), Vec3::new(2.0, 1.0, 2.0));
        mist.density = 1.0;
        mist.edge_falloff = 0.0;
        mist.height_falloff = 0.5;
        let bottom = fog_volume_density(&mist, Vec3::new(0.0, 0.1, 0.0), 0.0);
        assert!(
            (bottom - (-0.5f32 * 0.1).exp()).abs() < 1e-6,
            "bottom {bottom}"
        );
        let centre = fog_volume_density(&mist, Vec3::new(0.0, 1.0, 0.0), 0.0);
        assert!((centre - (-0.5f32).exp()).abs() < 1e-6, "centre {centre}");
        assert!(centre < bottom);

        // Noise keeps density in [(1 - s), (1 + s)] times the noiseless
        // value, animates with time, and is deterministic.
        let mut noisy = FogVolume::boxed(Vec3::ZERO, Vec3::splat(5.0));
        noisy.density = 1.0;
        noisy.edge_falloff = 0.0;
        noisy.noise_strength = 0.7;
        noisy.noise_scale = 2.0;
        noisy.noise_speed = [1.0, 0.0, 0.5];
        let at = Vec3::new(0.3, -0.7, 1.1);
        let a = fog_volume_density(&noisy, at, 0.0);
        assert!((0.3..=1.7).contains(&a), "noisy {a}");
        assert_eq!(a, fog_volume_density(&noisy, at, 0.0));
        let mut moved = 0usize;
        for step in 1..32u32 {
            let b = fog_volume_density(&noisy, at, step as f32 * 0.25);
            assert!((0.3..=1.7).contains(&b), "noisy {b}");
            if (b - a).abs() > 1e-4 {
                moved += 1;
            }
        }
        assert!(moved > 16, "noise did not animate: {moved} steps moved");
        // The noise pattern translates with the wind: sampling one wind-step
        // earlier at the displaced point reproduces the same density.
        let shifted = fog_volume_density(&noisy, at + Vec3::new(1.0, 0.0, 0.5), 1.0);
        assert!((shifted - a).abs() < 1e-6, "shifted {shifted} vs {a}");
    }

    #[test]
    fn fog_volume_aabb_culling() {
        let mut volume = FogVolume::boxed(Vec3::new(10.0, 0.0, 0.0), Vec3::new(2.0, 1.0, 3.0));
        let (min, max) = volume.aabb();
        assert_eq!(min, Vec3::new(8.0, -1.0, -3.0));
        assert_eq!(max, Vec3::new(12.0, 1.0, 3.0));
        // Rotation expands the AABB: a 45-degree turn about Y.
        volume.rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
        let (min, max) = volume.aabb();
        let reach = 5.0 * std::f32::consts::FRAC_1_SQRT_2;
        assert!((min.x - (10.0 - reach)).abs() < 1e-5, "min {min}");
        assert!((max.x - (10.0 + reach)).abs() < 1e-5, "max {max}");
        assert_eq!(min.y, -1.0);
        assert_eq!(max.y, 1.0);

        // Overlap: touching counts, a gap on any axis separates.
        let (a_min, a_max) = (Vec3::ZERO, Vec3::ONE);
        assert!(fog_volume_aabbs_overlap(
            a_min,
            a_max,
            Vec3::ONE,
            Vec3::splat(2.0)
        ));
        assert!(!fog_volume_aabbs_overlap(
            a_min,
            a_max,
            Vec3::new(0.5, 2.0, 0.0),
            Vec3::new(1.5, 3.0, 1.0)
        ));
        assert!(!fog_volume_aabbs_overlap(
            a_min,
            a_max,
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(3.0, 1.0, 1.0)
        ));
        assert!(fog_volume_aabbs_overlap(
            a_min,
            a_max,
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::ZERO
        ));
    }
}
