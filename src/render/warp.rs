//! Frame Warp settings: late re-projection of each finished frame to the
//! newest camera before it is displayed.

/// Frame Warp: the finished frame is re-projected to the newest camera just
/// before it is displayed, so camera motion that arrived while the GPU was
/// rendering still reaches the screen in this frame.
///
/// The warp is depth-aware (camera translation moves near and far surfaces
/// by different amounts) and can extrapolate object motion from the velocity
/// buffer for generated frames. Disoccluded pixels and pixels the camera
/// turned toward that were never rendered are filled from the previous warped
/// output, then from the background or the clamped edge. Those fills are
/// visible at low frame rates and during fast turns; they are small above
/// about 60 rendered frames per second.
///
/// Build from [`Default::default`] and assign the fields you change; the
/// struct is `#[non_exhaustive]`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FrameWarpSettings {
    /// Fixed-point iterations of the per-pixel search, `1..=16`. More
    /// iterations converge on steeper depth edges. Default `6`.
    pub iterations: u32,
    /// Residual, in output pixels, below which a pixel counts as found,
    /// `0.1..=4`. Larger values hide fewer holes but smear depth edges.
    /// Default `0.75`.
    pub tolerance_px: f32,
    /// Radius, in depth texels, of the nearest-depth search that seeds the
    /// foreground candidate, `0..=8`. Default `2.0`.
    pub depth_search_texels: f32,
    /// How much the previous warped output replaces the background stretch in
    /// disocclusions, `0..=1`. Default `1.0`.
    pub history_fill: f32,
    /// Tint pixels the warp had to fill (disocclusions and off-screen
    /// regions) magenta. Default `false`.
    pub debug_holes: bool,
    /// Frames of object motion to extrapolate along the velocity buffer
    /// for the warped frame, `0..=2`. `0` (the default) warps the camera
    /// only, which is the late-latch behaviour; a fraction such as `0.5`
    /// also moves dynamic objects half a frame forward. Frame generation
    /// computes its own factor per generated frame and does not read
    /// this field; it exists so a single warped frame can be verified
    /// offline. Default `0`.
    pub object_extrapolation: f32,
}

impl Default for FrameWarpSettings {
    fn default() -> Self {
        Self {
            iterations: 6,
            tolerance_px: 0.75,
            depth_search_texels: 2.0,
            history_fill: 1.0,
            debug_holes: false,
            object_extrapolation: 0.0,
        }
    }
}

impl FrameWarpSettings {
    /// Copy with every field finite and clamped to its documented range.
    pub(crate) fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let d = Self::default();
        Self {
            iterations: self.iterations.clamp(1, 16),
            tolerance_px: finite(self.tolerance_px, d.tolerance_px).clamp(0.1, 4.0),
            depth_search_texels: finite(self.depth_search_texels, d.depth_search_texels)
                .clamp(0.0, 8.0),
            history_fill: finite(self.history_fill, d.history_fill).clamp(0.0, 1.0),
            debug_holes: self.debug_holes,
            object_extrapolation: finite(self.object_extrapolation, d.object_extrapolation)
                .clamp(0.0, 2.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_warp_settings_sanitise_clamps_and_replaces_nan() {
        let s = FrameWarpSettings {
            iterations: 99,
            tolerance_px: f32::NAN,
            history_fill: 3.0,
            ..Default::default()
        };
        let c = s.sanitised();
        assert_eq!(c.iterations, 16);
        assert_eq!(c.tolerance_px, FrameWarpSettings::default().tolerance_px);
        assert_eq!(c.history_fill, 1.0);
    }
}
