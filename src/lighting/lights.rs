//! Local point and spot lights for clustered forward shading.
//!
//! The renderer shades [`LocalLight`]s from a froxel-style cluster grid (see
//! the cluster constants below) and scatters them in the volumetric fog. A
//! game sets the lights it wants every frame with
//! [`crate::gfx::Renderer::set_local_lights`]; with none set, nothing is
//! allocated or dispatched. Local lights cast shadows only when ray-traced
//! shadows are on (see [`crate::render::RtShadowSettings`]): shading routes
//! every light through a visibility hook that traces then.

use glam::{Vec2, Vec3};

/// Maximum number of local lights the renderer accepts per frame.
pub const MAX_LOCAL_LIGHTS: usize = 4096;
/// Cluster grid width (screen columns) of the clustered culling pass.
pub(crate) const CLUSTER_X: u32 = 16;
/// Cluster grid height (screen rows).
pub(crate) const CLUSTER_Y: u32 = 9;
/// Cluster grid depth (exponential view-depth slices).
pub(crate) const CLUSTER_Z: u32 = 24;
/// Maximum lights recorded into one cluster; overflow lights are dropped for
/// that cluster (the nearest lights in record order win).
pub(crate) const MAX_LIGHTS_PER_CLUSTER: u32 = 128;
/// Total clusters in the grid: `CLUSTER_X * CLUSTER_Y * CLUSTER_Z` (3456).
pub(crate) const CLUSTER_COUNT: u32 = CLUSTER_X * CLUSTER_Y * CLUSTER_Z;
/// Farthest view depth the cluster grid covers, in metres.
pub(crate) const CLUSTER_FAR_MAX: f32 = 1000.0;

/// Largest spot half-angle kept by [`LocalLight::sanitised`]: `PI/2 - 0.01`.
const MAX_SPOT_ANGLE: f32 = std::f32::consts::FRAC_PI_2 - 0.01;

/// The shape of a [`LocalLight`]'s emission.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum LightShape {
    /// Emits in every direction.
    Point,
    /// A cone around `LocalLight::direction`. Angles are half-angles in radians:
    /// full intensity inside `inner`, fading to zero at `outer`.
    Spot {
        /// Half-angle of the full-intensity cone, radians.
        inner: f32,
        /// Half-angle where the cone fades to zero, radians.
        outer: f32,
    },
}

/// One local light: a point or spot emitter shaded by clustered forward
/// shading. Build with [`LocalLight::point`] or [`LocalLight::spot`]; the
/// renderer sanitises a copy on every [`crate::gfx::Renderer::set_local_lights`]
/// call, so out-of-range fields clamp instead of reaching the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LocalLight {
    /// World-space position, metres.
    pub position: Vec3,
    /// Unit direction the spot points along (ignored by point lights).
    pub direction: Vec3,
    /// Linear RGB colour.
    pub color: [f32; 3],
    /// Luminous intensity scale: radiance at 1 m is color * intensity (same units as the sun colour).
    pub intensity: f32,
    /// Distance in metres at which the light's contribution reaches zero (windowed falloff). Clamped to 0.05..=1000.
    pub range: f32,
    /// Radius of the emitting sphere in metres (soft shadows and specular size later; clamps near-field). 0..=range.
    pub source_radius: f32,
    /// Point or spot emission shape.
    pub shape: LightShape,
    /// Light casts shadows when a shadowing technique is active (ray-traced lighting). Default true.
    pub shadows: bool,
    /// Multiplier of the light's in-scattering in volumetric fog, 0..=16. Default 1.
    pub volumetric: f32,
}

impl LocalLight {
    /// A point light at `position` with the given colour, intensity and range
    /// (see the fields for units and clamps).
    pub fn point(position: Vec3, color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self {
            position,
            direction: Vec3::NEG_Y,
            color,
            intensity,
            range,
            source_radius: 0.0,
            shape: LightShape::Point,
            shadows: true,
            volumetric: 1.0,
        }
    }

    /// A spot light at `position` pointing along `direction` (normalised here;
    /// a zero or non-finite direction falls back to `-Y` when sanitised).
    /// `inner` and `outer` are cone half-angles in radians.
    pub fn spot(
        position: Vec3,
        direction: Vec3,
        color: [f32; 3],
        intensity: f32,
        range: f32,
        inner: f32,
        outer: f32,
    ) -> Self {
        Self {
            position,
            direction: direction.normalize_or_zero(),
            color,
            intensity,
            range,
            source_radius: 0.0,
            shape: LightShape::Spot { inner, outer },
            shadows: true,
            volumetric: 1.0,
        }
    }

    /// Copy with every field finite and clamped to its documented range:
    /// non-finite components fall back to defaults (position 0, colour and
    /// intensity 0, range 0.05, direction `-Y`, volumetric 1), the direction
    /// is normalised, spot angles clamp to `0..=PI/2 - 0.01` with
    /// `inner <= outer`, `source_radius` clamps to `0..=range`, colour and
    /// intensity clamp to `0..=1024` so their product stays finite.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let position = Vec3::new(
            finite(self.position.x, 0.0),
            finite(self.position.y, 0.0),
            finite(self.position.z, 0.0),
        );
        let raw_dir = Vec3::new(
            finite(self.direction.x, 0.0),
            finite(self.direction.y, 0.0),
            finite(self.direction.z, 0.0),
        );
        let direction = if raw_dir.length_squared() > 1e-12 {
            raw_dir.normalize()
        } else {
            Vec3::NEG_Y
        };
        let color = [
            finite(self.color[0], 0.0).clamp(0.0, 1024.0),
            finite(self.color[1], 0.0).clamp(0.0, 1024.0),
            finite(self.color[2], 0.0).clamp(0.0, 1024.0),
        ];
        let intensity = finite(self.intensity, 0.0).clamp(0.0, 1024.0);
        let range = finite(self.range, 0.05).clamp(0.05, 1000.0);
        let source_radius = finite(self.source_radius, 0.0).clamp(0.0, range);
        let volumetric = finite(self.volumetric, 1.0).clamp(0.0, 16.0);
        let shape = match self.shape {
            LightShape::Point => LightShape::Point,
            LightShape::Spot { inner, outer } => {
                let outer = finite(outer, MAX_SPOT_ANGLE).clamp(0.0, MAX_SPOT_ANGLE);
                let inner = finite(inner, 0.0).clamp(0.0, MAX_SPOT_ANGLE).min(outer);
                LightShape::Spot { inner, outer }
            }
        };
        Self {
            position,
            direction,
            color,
            intensity,
            range,
            source_radius,
            shape,
            shadows: self.shadows,
            volumetric,
        }
    }

    /// The GPU record of the sanitised light (see [`LightRecord`]).
    pub(crate) fn record(&self) -> LightRecord {
        let light = self.sanitised();
        let (cos_inner, cos_outer) = match light.shape {
            LightShape::Point => (1.0, -2.0),
            LightShape::Spot { inner, outer } => (inner.cos(), outer.cos()),
        };
        LightRecord {
            pos_range: [
                light.position.x,
                light.position.y,
                light.position.z,
                light.range,
            ],
            color: [
                light.color[0] * light.intensity,
                light.color[1] * light.intensity,
                light.color[2] * light.intensity,
                light.source_radius,
            ],
            dir_cos: [
                light.direction.x,
                light.direction.y,
                light.direction.z,
                cos_outer,
            ],
            params: [
                cos_inner,
                if light.shadows { 1.0 } else { 0.0 },
                light.volumetric,
                0.0,
            ],
        }
    }
}

/// GPU record of one local light (std430, 64 bytes), mirrored by
/// `LightRecord` in `lighting.wgsl` and `light_cluster.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct LightRecord {
    /// xyz position (world), w range.
    pub pos_range: [f32; 4],
    /// rgb color * intensity, w source radius.
    pub color: [f32; 4],
    /// xyz direction, w cos(outer) (`-2.0` for point lights).
    pub dir_cos: [f32; 4],
    /// x cos(inner), y shadows (0/1), z volumetric multiplier, w unused.
    pub params: [f32; 4],
}

/// Cluster index of the pixel at `frag_xy` (the `@builtin(position).xy`
/// convention `lighting_begin` receives) and view depth `view_depth`, in a
/// render target of `screen` pixels. Screen axes split linearly into
/// [`CLUSTER_X`] × [`CLUSTER_Y`] cells; depth slices are exponential between
/// `near` and `far` (`far` already clamped by the caller):
/// `slice(z) = floor(log(z/near) / log(far/near) * CLUSTER_Z)`, clamped to
/// the grid. Mirrored by `lighting_cluster_index` in `lighting.wgsl` and the
/// fog inject pass; keep the three in step.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn cluster_index(
    frag_xy: Vec2,
    view_depth: f32,
    screen: Vec2,
    near: f32,
    far: f32,
) -> u32 {
    let uv = frag_xy / screen.max(Vec2::splat(1.0));
    let x = (uv.x * CLUSTER_X as f32)
        .floor()
        .clamp(0.0, (CLUSTER_X - 1) as f32) as u32;
    let y = (uv.y * CLUSTER_Y as f32)
        .floor()
        .clamp(0.0, (CLUSTER_Y - 1) as f32) as u32;
    let z = cluster_slice(view_depth, near, far);
    x + y * CLUSTER_X + z * CLUSTER_X * CLUSTER_Y
}

/// Exponential depth slice of `view_depth` (see [`cluster_index`]).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn cluster_slice(view_depth: f32, near: f32, far: f32) -> u32 {
    use std::cmp::Ordering;
    match (view_depth.partial_cmp(&near), far.partial_cmp(&near)) {
        (Some(Ordering::Greater), Some(Ordering::Greater)) => {}
        _ => return 0,
    }
    let ratio = (view_depth / near).ln() / (far / near).ln() * CLUSTER_Z as f32;
    ratio.floor().clamp(0.0, (CLUSTER_Z - 1) as f32) as u32
}

/// View-depth bounds `(z0, z1)` of depth slice `slice`: slice `z` covers
/// `[near * (far/near)^(z/CLUSTER_Z), near * (far/near)^((z+1)/CLUSTER_Z))`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn cluster_slice_bounds(slice: u32, near: f32, far: f32) -> (f32, f32) {
    let log_ratio = (far / near).ln();
    let at = |z: u32| near * (log_ratio * z as f32 / CLUSTER_Z as f32).exp();
    (at(slice), at(slice + 1))
}

/// Sphere-vs-AABB test in view space: does the sphere at `centre` with
/// `radius` touch the box `[min, max]`? Mirrors the cluster compute shader's
/// culling test (the shader inlines it); kept for the CPU tests.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn sphere_intersects_aabb(centre: Vec3, radius: f32, min: Vec3, max: Vec3) -> bool {
    let closest = centre.clamp(min, max);
    closest.distance_squared(centre) <= radius * radius
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_light_sanitise_clamps() {
        let wild = LocalLight {
            position: Vec3::new(f32::NAN, 1.0, f32::INFINITY),
            direction: Vec3::new(2.0, 0.0, 0.0),
            color: [-1.0, f32::NAN, 5000.0],
            intensity: -3.0,
            range: 5000.0,
            source_radius: 999.0,
            shape: LightShape::Spot {
                inner: 3.0,
                outer: 0.2,
            },
            shadows: false,
            volumetric: 99.0,
        }
        .sanitised();
        assert_eq!(wild.position, Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(wild.direction, Vec3::X);
        assert_eq!(wild.color, [0.0, 0.0, 1024.0]);
        assert_eq!(wild.intensity, 0.0);
        assert_eq!(wild.range, 1000.0);
        assert_eq!(wild.source_radius, 999.0);
        assert_eq!(wild.volumetric, 16.0);
        assert!(!wild.shadows);
        match wild.shape {
            LightShape::Spot { inner, outer } => {
                assert_eq!(outer, 0.2);
                assert!(inner <= outer);
                assert!(inner >= 0.0);
            }
            LightShape::Point => panic!("spot shape lost"),
        }

        // Defaults and fallbacks.
        let mut light = LocalLight::point(Vec3::ONE, [1.0; 3], f32::NAN, 0.0);
        light.direction = Vec3::ZERO;
        light.volumetric = f32::NAN;
        let clean = light.sanitised();
        assert_eq!(clean.intensity, 0.0);
        assert_eq!(clean.range, 0.05);
        assert_eq!(clean.direction, Vec3::NEG_Y);
        assert_eq!(clean.volumetric, 1.0);
        assert_eq!(clean.source_radius, 0.0);
        assert!(clean.shadows);

        // Spot angles clamp to PI/2 - 0.01 and inner never exceeds outer.
        let spot = LocalLight::spot(Vec3::ZERO, Vec3::Z, [1.0; 3], 1.0, 10.0, 2.0, 3.0).sanitised();
        match spot.shape {
            LightShape::Spot { inner, outer } => {
                assert!(outer <= std::f32::consts::FRAC_PI_2 - 0.01 + 1e-6);
                assert!(inner <= outer);
            }
            LightShape::Point => panic!("spot shape lost"),
        }
        assert_eq!(spot.direction, Vec3::Z);
    }

    #[test]
    fn local_light_record_layout_and_values() {
        assert_eq!(std::mem::size_of::<LightRecord>(), 64);
        assert_eq!(std::mem::offset_of!(LightRecord, pos_range), 0);
        assert_eq!(std::mem::offset_of!(LightRecord, color), 16);
        assert_eq!(std::mem::offset_of!(LightRecord, dir_cos), 32);
        assert_eq!(std::mem::offset_of!(LightRecord, params), 48);

        let mut point = LocalLight::point(Vec3::new(1.0, 2.0, 3.0), [0.5, 0.25, 1.0], 8.0, 12.0);
        point.source_radius = 0.4;
        let rec = point.record();
        assert_eq!(rec.pos_range, [1.0, 2.0, 3.0, 12.0]);
        assert_eq!(rec.color, [4.0, 2.0, 8.0, 0.4]);
        assert_eq!(rec.dir_cos[3], -2.0);
        assert_eq!(rec.params, [1.0, 1.0, 1.0, 0.0]);

        let spot = LocalLight::spot(
            Vec3::ZERO,
            Vec3::new(0.0, -2.0, 0.0),
            [1.0, 1.0, 1.0],
            2.0,
            10.0,
            0.2,
            0.5,
        )
        .record();
        assert_eq!(spot.dir_cos[..3], [0.0, -1.0, 0.0]);
        assert!((spot.dir_cos[3] - 0.5f32.cos()).abs() < 1e-6);
        assert!((spot.params[0] - 0.2f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn local_light_cluster_index_corners_and_slices() {
        let screen = Vec2::new(1600.0, 900.0);
        let (near, far) = (0.1, 1000.0);
        // Screen corners at the near and far depths.
        assert_eq!(cluster_index(Vec2::ZERO, near, screen, near, far), 0);
        let last = CLUSTER_COUNT - 1;
        assert_eq!(
            cluster_index(Vec2::new(1599.0, 899.0), far, screen, near, far),
            last
        );
        // Pixels past the target clamp into the edge cells.
        assert_eq!(
            cluster_index(Vec2::new(99999.0, 99999.0), far * 2.0, screen, near, far),
            last
        );
        assert_eq!(
            cluster_index(Vec2::new(-50.0, -50.0), near * 0.5, screen, near, far),
            0
        );
        // Cell boundaries: x cell 1 starts at width/16, y cell 1 at height/9.
        let base = cluster_index(Vec2::new(99.0, 0.0), near, screen, near, far);
        let next_x = cluster_index(Vec2::new(100.0, 0.0), near, screen, near, far);
        assert_eq!(next_x - base, 1);
        let next_y = cluster_index(Vec2::new(0.0, 100.0), near, screen, near, far);
        assert_eq!(next_y, CLUSTER_X);

        // Exponential slices: the centre of slice k lands in slice k.
        for k in [0u32, 1, 5, 12, 23] {
            let (z0, z1) = cluster_slice_bounds(k, near, far);
            let mid = (z0 + z1) * 0.5;
            let index = cluster_index(Vec2::ZERO, mid, screen, near, far);
            assert_eq!(index / (CLUSTER_X * CLUSTER_Y), k, "slice {k} mid {mid}");
            assert_eq!(cluster_slice(z0 * 1.000_001, near, far), k);
        }
        assert_eq!(cluster_slice(near, near, far), 0);
        assert_eq!(cluster_slice(far, near, far), CLUSTER_Z - 1);
    }

    #[test]
    fn local_light_sphere_aabb_test() {
        let min = Vec3::ZERO;
        let max = Vec3::new(2.0, 2.0, 2.0);
        // Centre inside the box always intersects.
        assert!(sphere_intersects_aabb(Vec3::ONE, 0.0, min, max));
        // Touching a face counts; just past it does not.
        assert!(sphere_intersects_aabb(
            Vec3::new(3.0, 1.0, 1.0),
            1.0,
            min,
            max
        ));
        assert!(!sphere_intersects_aabb(
            Vec3::new(3.01, 1.0, 1.0),
            1.0,
            min,
            max
        ));
        // Corner distance (not per-axis) decides.
        assert!(sphere_intersects_aabb(
            Vec3::new(3.0, 3.0, 3.0),
            1.74,
            min,
            max
        ));
        assert!(!sphere_intersects_aabb(
            Vec3::new(3.0, 3.0, 3.0),
            1.73,
            min,
            max
        ));
    }
}
