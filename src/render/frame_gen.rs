//! Extrapolation frame generation settings: extra presented frames made by
//! warping the newest finished real frame to the newest latched camera
//! between real frames. See the "Frame generation" section of
//! [`super`] for the model and its limits.

use super::FrameWarpSettings;

/// When generated frames are presented inside one real-frame interval.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FramePacing {
    /// Space generated frames evenly between real frames, from the measured
    /// real-frame interval. Smoothest motion; the default.
    #[default]
    Even,
    /// Present each generated frame as soon as it is warped. Lowest added
    /// latency, but uneven spacing can judder at a fixed refresh rate.
    AsSoonAsPossible,
}

/// Settings for extrapolation frame generation.
///
/// No frame is held back: real frames present as soon as they finish (with
/// frame warp applied when enabled), and a presenter thread fills the gaps
/// by re-projecting the newest finished real frame to the newest latched
/// camera. Generation is inactive without a view latch (see
/// [`crate::gfx::Renderer::set_view_latch`]).
///
/// Build from [`Default::default`] and assign the fields you change; the
/// struct is `#[non_exhaustive]`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FrameGenSettings {
    /// Presented frames per real frame, `2..=4`. Default `2` (one generated
    /// frame between each pair of real frames). When [`Self::target_fps`]
    /// is set this caps the generated count instead of fixing it.
    pub multiplier: u32,
    /// Optional presented-frame-rate target. The presenter generates as
    /// many frames between real frames as the measured real interval
    /// needs to reach it, capped by [`Self::multiplier`]. Default `None`.
    pub target_fps: Option<f32>,
    /// Extrapolate dynamic objects along their screen velocity (from the
    /// scene velocity target) to the generated frame's time. Camera motion
    /// is always warped exactly (rotation) or depth-correctly
    /// (translation); this knob covers only object motion. Default `true`.
    pub extrapolate_objects: bool,
    /// How far past the real frame (milliseconds) object extrapolation
    /// still applies. Beyond it, generated frames keep the camera warp
    /// but stop moving objects, because velocity extrapolation over a
    /// long gap smears accelerating motion. Default `25`.
    pub max_extrapolation_ms: f32,
    /// The warp solver knobs used for generated frames (and, when frame
    /// warp is also enabled, the same settings drive real frames only if
    /// set there too; this field never changes the real-frame path).
    pub warp: FrameWarpSettings,
    /// When generated frames land inside the real interval. Default
    /// [`FramePacing::Even`].
    pub pacing: FramePacing,
    /// Tint generated frames cyan so they are easy to tell from real
    /// frames when verifying pacing. Default `false`.
    pub debug_tint_generated: bool,
}

impl Default for FrameGenSettings {
    fn default() -> Self {
        Self {
            multiplier: 2,
            target_fps: None,
            extrapolate_objects: true,
            max_extrapolation_ms: 25.0,
            warp: FrameWarpSettings::default(),
            pacing: FramePacing::Even,
            debug_tint_generated: false,
        }
    }
}

impl FrameGenSettings {
    /// Copy with every field finite and clamped to its documented range.
    pub fn sanitised(&self) -> Self {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let d = Self::default();
        Self {
            multiplier: self.multiplier.clamp(2, 4),
            target_fps: self.target_fps.and_then(|v| {
                if v.is_finite() && v > 0.0 {
                    Some(v.clamp(1.0, 1000.0))
                } else {
                    None
                }
            }),
            extrapolate_objects: self.extrapolate_objects,
            max_extrapolation_ms: finite(self.max_extrapolation_ms, d.max_extrapolation_ms)
                .clamp(0.0, 100.0),
            warp: self.warp.sanitised(),
            pacing: self.pacing,
            debug_tint_generated: self.debug_tint_generated,
        }
    }

    /// Generated frames to present per real frame, from the measured real
    /// interval in seconds. With a [`Self::target_fps`] this is the count
    /// that reaches it (at least the real frame itself); otherwise it is
    /// `multiplier - 1`.
    pub fn generated_per_real(&self, real_interval_s: f32) -> u32 {
        let s = self.sanitised();
        let Some(target) = s.target_fps else {
            return s.multiplier - 1;
        };
        if !real_interval_s.is_finite() || real_interval_s <= 0.0 {
            return s.multiplier - 1;
        }
        let total = (target * real_interval_s).ceil() as u32;
        total.clamp(1, s.multiplier).saturating_sub(1)
    }

    /// Seconds after the snapshot's latch time at which each generated
    /// frame presents, for `generated` generated frames in one interval.
    pub fn schedule_offsets(&self, real_interval_s: f32, generated: u32) -> Vec<f32> {
        let s = self.sanitised();
        let interval = if real_interval_s.is_finite() && real_interval_s > 0.0 {
            real_interval_s
        } else {
            1.0 / 60.0
        };
        match s.pacing {
            FramePacing::Even => (1..=generated)
                .map(|i| interval * i as f32 / (generated + 1) as f32)
                .collect(),
            FramePacing::AsSoonAsPossible => vec![0.0; generated as usize],
        }
    }

    /// Object-motion extrapolation factor (in frames) for a generated
    /// frame presented `elapsed_s` after the snapshot was rendered, when
    /// real frames arrive every `real_interval_s`. Zero when object
    /// extrapolation is off or the gap exceeds
    /// [`Self::max_extrapolation_ms`]; never extrapolates objects past
    /// the predicted next real frame.
    pub fn extrapolation_factor(&self, elapsed_s: f32, real_interval_s: f32) -> f32 {
        let s = self.sanitised();
        if !s.extrapolate_objects {
            return 0.0;
        }
        if !elapsed_s.is_finite() || !real_interval_s.is_finite() || real_interval_s <= 0.0 {
            return 0.0;
        }
        if elapsed_s < 0.0 || elapsed_s * 1e3 > s.max_extrapolation_ms {
            return 0.0;
        }
        (elapsed_s / real_interval_s).clamp(0.0, 1.0)
    }
}

/// Counters and timings reported by [`crate::gfx::Renderer::frame_generation_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct FrameGenStats {
    /// Real frames presented since frame generation was enabled.
    pub real_presented: u64,
    /// Generated frames presented in the same span.
    pub generated_presented: u64,
    /// Generated frames skipped (no free swapchain image, no latch
    /// answer, or a newer real frame superseded the snapshot first).
    pub generated_skipped: u64,
    /// Mean interval between successive presents (real and generated
    /// together), milliseconds over the recent window.
    pub present_interval_mean_ms: f32,
    /// Standard deviation of those intervals, milliseconds. Near zero is
    /// even pacing; compare against [`FramePacing::Even`].
    pub present_interval_stddev_ms: f32,
    /// Mean CPU time to record and submit one generated frame,
    /// milliseconds.
    pub generated_cpu_mean_ms: f32,
    /// Mean time from sampling the latch to the generated frame's
    /// `queue_present` returning, milliseconds.
    pub generated_latch_to_present_mean_ms: f32,
    /// Mean GPU time of the warp dispatch of generated frames,
    /// milliseconds (zero when timestamps are unavailable).
    pub generated_gpu_mean_ms: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_gen_settings_sanitise_clamps_and_drops_bad_target() {
        let s = FrameGenSettings {
            multiplier: 9,
            target_fps: Some(f32::NAN),
            max_extrapolation_ms: -3.0,
            ..Default::default()
        };
        let c = s.sanitised();
        assert_eq!(c.multiplier, 4);
        assert_eq!(c.target_fps, None);
        assert_eq!(c.max_extrapolation_ms, 0.0);
        let s = FrameGenSettings {
            multiplier: 0,
            target_fps: Some(0.0),
            max_extrapolation_ms: f32::INFINITY,
            ..Default::default()
        };
        let c = s.sanitised();
        assert_eq!(c.multiplier, 2);
        assert_eq!(c.target_fps, None);
        assert_eq!(c.max_extrapolation_ms, 25.0);
        let s = FrameGenSettings {
            target_fps: Some(5000.0),
            ..Default::default()
        };
        assert_eq!(s.sanitised().target_fps, Some(1000.0));
    }

    #[test]
    fn frame_gen_generated_per_real_multiplier_and_target() {
        let d = FrameGenSettings::default();
        assert_eq!(d.generated_per_real(1.0 / 60.0), 1);
        let s = FrameGenSettings {
            multiplier: 4,
            ..Default::default()
        };
        assert_eq!(s.generated_per_real(1.0 / 60.0), 3);
        // Target 120 fps at 60 fps real needs one generated frame.
        let s = FrameGenSettings {
            multiplier: 4,
            target_fps: Some(120.0),
            ..Default::default()
        };
        assert_eq!(s.generated_per_real(1.0 / 60.0), 1);
        // Target 240 fps at 60 fps real needs three, capped by multiplier.
        let s = FrameGenSettings {
            multiplier: 4,
            target_fps: Some(240.0),
            ..Default::default()
        };
        assert_eq!(s.generated_per_real(1.0 / 60.0), 3);
        // Already at target: none generated.
        let s = FrameGenSettings {
            multiplier: 4,
            target_fps: Some(60.0),
            ..Default::default()
        };
        assert_eq!(s.generated_per_real(1.0 / 60.0), 0);
        // A bad interval falls back to multiplier - 1.
        let s = FrameGenSettings {
            multiplier: 3,
            target_fps: Some(120.0),
            ..Default::default()
        };
        assert_eq!(s.generated_per_real(0.0), 2);
        assert_eq!(s.generated_per_real(f32::NAN), 2);
    }

    #[test]
    fn frame_gen_schedule_even_and_asap() {
        let s = FrameGenSettings::default();
        let even = s.schedule_offsets(0.02, 1);
        assert_eq!(even.len(), 1);
        assert!((even[0] - 0.01).abs() < 1e-6);
        let even3 = s.schedule_offsets(0.02, 3);
        assert_eq!(even3, vec![0.005, 0.01, 0.015]);
        assert!(s.schedule_offsets(0.02, 0).is_empty());
        // A bad interval uses the 60 Hz fallback spacing, still even.
        let bad = s.schedule_offsets(0.0, 1);
        assert!((bad[0] - (1.0 / 60.0) * 0.5).abs() < 1e-6);
        let asap = FrameGenSettings {
            pacing: FramePacing::AsSoonAsPossible,
            ..Default::default()
        };
        assert_eq!(asap.schedule_offsets(0.02, 2), vec![0.0, 0.0]);
    }

    #[test]
    fn frame_gen_extrapolation_factor_clamps() {
        let s = FrameGenSettings::default();
        // Half an interval past the real frame: half a frame of object motion.
        assert!((s.extrapolation_factor(0.008, 0.016) - 0.5).abs() < 1e-6);
        // Exactly at the predicted next real frame: one frame, capped there.
        assert_eq!(s.extrapolation_factor(0.016, 0.016), 1.0);
        assert_eq!(s.extrapolation_factor(0.020, 0.016), 1.0);
        // Beyond max_extrapolation_ms (25 ms default): no object motion.
        assert_eq!(s.extrapolation_factor(0.026, 0.016), 0.0);
        // With object extrapolation off: always zero, camera warp unaffected.
        let off = FrameGenSettings {
            extrapolate_objects: false,
            ..Default::default()
        };
        assert_eq!(off.extrapolation_factor(0.008, 0.016), 0.0);
        // Bad inputs never extrapolate.
        assert_eq!(s.extrapolation_factor(-0.001, 0.016), 0.0);
        assert_eq!(s.extrapolation_factor(0.008, 0.0), 0.0);
        assert_eq!(s.extrapolation_factor(f32::NAN, 0.016), 0.0);
        // A zero cap disables object extrapolation entirely.
        let cap0 = FrameGenSettings {
            max_extrapolation_ms: 0.0,
            ..Default::default()
        };
        assert_eq!(cap0.extrapolation_factor(0.0001, 0.016), 0.0);
    }
}
