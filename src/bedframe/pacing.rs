use std::time::{Duration, Instant};

/// Frame pacing: what rate the loop should present at.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FramePacing {
    pub display_hz: Option<f32>,
    pub cap_hz: Option<f32>,
    due: Option<Instant>,
}

/// A wake this far past the grid is a stall — a window move, a resize, a
/// debugger pause, the machine going to sleep — not timer jitter. Re-anchor
/// instead of firing a burst of catch-up frames.
const PACE_RESYNC_AFTER: f32 = 0.25;

impl FramePacing {
    /// A grid with an explicit animation cap and no display rate yet.
    pub fn with_cap(cap_hz: Option<f32>) -> Self {
        Self {
            cap_hz,
            ..Self::default()
        }
    }

    /// The rate frames are paced to: the display, the cap, or the lower one.
    ///
    /// When no explicit `cap_hz` is set on a high-refresh display (> 60 Hz),
    /// pace 3 Hz below the display rate (e.g. 357 fps on 360 Hz) to minimise
    /// latency and avoid hitting the vsync/VRR ceiling.
    pub fn target_hz(&self) -> Option<f32> {
        let valid = |hz: Option<f32>, min: f32| hz.filter(|hz| hz.is_finite() && *hz > min);
        match (valid(self.display_hz, 1.0), valid(self.cap_hz, 0.0)) {
            (Some(display), Some(cap)) => Some(display.min(cap)),
            (Some(display), None) => {
                if display > 60.5 {
                    Some((display - 3.0).max(60.0))
                } else {
                    Some(display)
                }
            }
            (None, Some(cap)) => Some(cap),
            (None, None) => None,
        }
    }

    /// Time between paced frames. Clamped to a sane band so a bogus monitor
    /// report can never stall the loop or make it spin.
    pub fn period(&self) -> Option<Duration> {
        self.target_hz()
            .map(|hz| Duration::from_secs_f32(1.0 / hz.clamp(10.0, 1000.0)))
    }

    /// Report the display's refresh rate.
    ///
    /// A change re-anchors the grid, so moving the window to another monitor,
    /// changing that monitor's rate, or plugging one in takes effect on the
    /// next frame instead of after the old grid runs out.
    pub fn set_display_hz(&mut self, hz: Option<f32>) {
        let hz = hz.filter(|hz| hz.is_finite() && *hz > 1.0);
        if self.display_hz != hz {
            self.display_hz = hz;
            self.due = None;
        }
    }

    /// Anchor the grid to `now` — used when a frame answered immediately
    /// (input, a drag), so the schedule restarts from a frame the display
    /// actually received. The synced frame is spent: the next paced slot
    /// is one period out, not a second immediate frame.
    pub fn sync(&mut self, now: Instant) {
        self.due = Some(match self.period() {
            Some(period) => now + period,
            None => now,
        });
    }

    /// Whether a paced frame is due, advancing the grid past any slots
    /// missed since the last wake (each wake still answers at most once).
    ///
    /// The grid is what keeps the rate independent of the wake-up timer. If
    /// each frame instead measured `period` from the previous frame's
    /// *arrival*, every wake's lateness would be charged to that frame, and
    /// the intervals would quantise up to the timer's resolution: on a 360 Hz
    /// display a 1 ms timer turns a 2.78 ms period into 3 ms, a 7% shortfall,
    /// and a coarse 15.6 ms timer (Windows' default, before anything raises
    /// the resolution) turns it into a fraction of the rate.
    pub fn due_now(&mut self, now: Instant) -> bool {
        let Some(period) = self.period() else {
            // No display rate and no cap: answer every wake.
            return true;
        };
        let Some(due) = self.due else {
            self.due = Some(now + period);
            return true;
        };
        if now < due {
            return false;
        }
        if now.duration_since(due).as_secs_f32() > PACE_RESYNC_AFTER {
            self.due = Some(now + period);
            return true;
        }
        let missed = (now.duration_since(due).as_nanos() / period.as_nanos()) as u32 + 1;
        self.due = Some(due + period * missed);
        true
    }

    /// When the next paced frame is due, if there is one waiting.
    pub fn next_due(&self, now: Instant) -> Option<Instant> {
        match self.period() {
            None => Some(now),
            Some(_) => Some(self.due.unwrap_or(now).max(now)),
        }
    }

    /// One line for diagnostics and the selfcheck log.
    pub fn summary(&self) -> String {
        let (display, cap, target) = (self.display_hz, self.cap_hz, self.target_hz());
        format!(
            "display {} cap {} -> paced {} ({:.1} fps)",
            display.map_or("unknown".into(), |hz| format!("{hz:.2} Hz")),
            cap.map_or("none".into(), |hz| format!("{hz:.2} Hz")),
            target.map_or("every wake".into(), |hz| format!("{hz:.2} Hz")),
            target.unwrap_or(0.0),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn paced_frames_hold_the_display_rate_through_late_wakes() {
        let period = Duration::from_secs_f32(1.0 / 360.0);
        let mut pacing = FramePacing {
            display_hz: Some(360.0),
            ..FramePacing::default()
        };
        let start = Instant::now();
        let mut now = start;
        let mut frames = 0u32;
        let mut arrival = start;
        let mut arrival_frames = 0u32;
        while now < start + Duration::from_secs(1) {
            now += Duration::from_millis(1);
            if pacing.due_now(now) {
                frames += 1;
            }
            if now >= arrival + period {
                arrival = now;
                arrival_frames += 1;
            }
        }
        assert!(
            (frames as f32 - 357.0).abs() < 8.0,
            "paced {frames} frames in a second on a 360 Hz display (3 Hz headroom)"
        );
        assert!(
            arrival_frames < frames - 15,
            "the arrival-anchored rule should sag ({arrival_frames} frames against the grid's {frames})"
        );
    }

    #[test]
    fn a_long_stall_re_anchors_instead_of_catching_up() {
        let mut pacing = FramePacing {
            display_hz: Some(240.0),
            ..FramePacing::default()
        };
        let period = pacing.period().expect("a display rate");
        let start = Instant::now();
        assert!(
            pacing.due_now(start),
            "the first paced frame is due at once"
        );
        assert!(!pacing.due_now(start + period / 2), "not due yet");
        let resumed = start + Duration::from_millis(300);
        assert!(pacing.due_now(resumed), "the frame after a stall is due");
        assert!(!pacing.due_now(resumed + period / 2));
        assert!(pacing.due_now(resumed + period));
    }

    #[test]
    fn a_monitor_change_re_anchors_the_grid() {
        let mut pacing = FramePacing::default();
        let start = Instant::now();
        assert!(pacing.due_now(start));
        pacing.set_display_hz(Some(60.0));
        assert!(pacing.due_now(start + Duration::from_millis(2)));
        assert!(!pacing.due_now(start + Duration::from_millis(4)));
        assert!(pacing.due_now(start + Duration::from_millis(20)));
        pacing.set_display_hz(Some(0.0));
        pacing.set_display_hz(Some(f32::NAN));
        assert_eq!(pacing.display_hz, None);
        assert!(pacing.due_now(start + Duration::from_millis(21)));
    }

    #[test]
    fn pacing_sync_moves_the_deadline_one_slot_ahead() {
        let mut pacing = FramePacing {
            display_hz: Some(60.0),
            ..FramePacing::default()
        };
        let period = pacing.period().expect("a display rate");
        let now = Instant::now();
        pacing.sync(now);
        assert!(
            !pacing.due_now(now),
            "the frame just answered cannot be due again"
        );
        assert!(!pacing.due_now(now + period / 2));
        assert!(pacing.due_now(now + period));
    }

    #[test]
    fn pacing_missed_periods_answer_once_and_stay_on_grid() {
        let mut pacing = FramePacing {
            display_hz: Some(120.0),
            ..FramePacing::default()
        };
        let period = pacing.period().expect("a display rate");
        let start = Instant::now();
        assert!(pacing.due_now(start), "first paced frame is due at once");
        let late = start + period * 4 + period / 2;
        assert!(pacing.due_now(late), "the late frame answers once");
        assert!(
            !pacing.due_now(late + Duration::from_millis(1)),
            "missed periods are skipped, not burst-fired"
        );
        let expected = start + period * 5;
        assert_eq!(
            pacing.next_due(late),
            Some(expected),
            "the next deadline is grid-aligned and strictly future"
        );
    }

    #[test]
    fn pacing_nonfinite_public_rates_do_not_panic() {
        for hz in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0] {
            let mut pacing = FramePacing {
                display_hz: Some(hz),
                cap_hz: Some(hz),
                ..FramePacing::default()
            };
            assert_eq!(pacing.period(), None, "{hz} is not a rate");
            let now = Instant::now();
            assert!(pacing.due_now(now), "unpaced answers every wake");
        }
    }

    #[test]
    fn pacing_low_positive_cap_remains_capped() {
        for cap in [0.5, 1.0] {
            let pacing = FramePacing {
                display_hz: Some(360.0),
                cap_hz: Some(cap),
                ..FramePacing::default()
            };
            assert_eq!(pacing.target_hz(), Some(cap));
            assert!(
                (pacing.period().unwrap() - Duration::from_millis(100)) < Duration::from_millis(1),
                "the 10 Hz floor gives ~100ms: {:?}",
                pacing.period()
            );
        }
    }

    #[test]
    fn the_cap_and_the_display_bound_each_other() {
        let with = |display_hz, cap_hz| FramePacing {
            display_hz,
            cap_hz,
            ..FramePacing::default()
        };
        assert_eq!(with(Some(357.0), Some(60.0)).target_hz(), Some(60.0));
        assert_eq!(with(Some(60.0), Some(357.0)).target_hz(), Some(60.0));
        assert_eq!(with(Some(360.0), None).target_hz(), Some(357.0));
        assert_eq!(with(Some(144.0), None).target_hz(), Some(141.0));
        assert_eq!(with(Some(60.0), None).target_hz(), Some(60.0));
        assert_eq!(with(None, Some(30.0)).target_hz(), Some(30.0));
        assert_eq!(with(None, None).target_hz(), None);
        let fast = with(None, Some(1.0e6)).period().expect("a capped rate");
        assert!(fast >= Duration::from_millis(1), "{fast:?}");
        assert!(with(None, Some(1.0e6)).target_hz().is_some());
    }
}
