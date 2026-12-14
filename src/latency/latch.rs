//! Late-latch view sources: where the newest camera is when the finished
//! frame is re-projected by frame warp (see
//! [`Renderer::set_frame_warp`](crate::gfx::Renderer::set_frame_warp)).
//!
//! [`MouseLookLatch`] is the mouse-look implementation: the app reports the
//! pose it rendered with (through [`MouseLookHandle`]), and at latch time the
//! latch adds whatever raw mouse counts arrived during GPU rendering,
//! applying the engine `Camera` convention (forward =
//! `(cos yaw cos pitch, sin pitch, sin yaw cos pitch)`, view =
//! `Mat4::look_to_rh(position, forward, Y)`, `yaw += dx * s`,
//! `pitch -= dy * s`, pitch clamped to ±1.54).

use super::raw_mouse::{MouseTotals, RawMouse};
use glam::{Mat4, Vec3};
use std::sync::{Arc, Mutex};

/// Supplies the newest view matrix at the late-latch point (called on the
/// render thread).
///
/// The renderer may call this twice on a frame it might warp: once before
/// recording, to decide whether the two-submission warp path is needed at
/// all, and once at the latch point after the scene GPU work finished.
/// Implementations should therefore be a pure snapshot of their current
/// state with no consumption side effects.
pub trait ViewLatch: Send {
    /// The newest world-to-view matrix, or `None` to show the frame as
    /// rendered.
    fn latest_view(&mut self) -> Option<Mat4>;
}

/// The pose one frame was rendered with, plus the raw totals consumed to
/// compute it.
struct Pose {
    position: Vec3,
    yaw: f32,
    pitch: f32,
    consumed: MouseTotals,
}

/// Yaw and pitch after applying the counts that arrived between `consumed`
/// and `totals` at `sensitivity` radians per count.
fn latched_yaw_pitch(
    yaw: f32,
    pitch: f32,
    consumed: MouseTotals,
    totals: MouseTotals,
    sensitivity: f32,
) -> (f32, f32) {
    let s = if sensitivity.is_finite() {
        sensitivity
    } else {
        0.0
    };
    let delta = totals.since(consumed);
    (
        yaw + delta.dx as f32 * s,
        (pitch - delta.dy as f32 * s).clamp(-1.54, 1.54),
    )
}

/// The engine `Camera` view matrix for a yaw/pitch pose (see the module
/// docs).
fn look_view(position: Vec3, yaw: f32, pitch: f32) -> Mat4 {
    let forward = Vec3::new(
        yaw.cos() * pitch.cos(),
        pitch.sin(),
        yaw.sin() * pitch.cos(),
    )
    .normalize();
    Mat4::look_to_rh(position, forward, Vec3::Y)
}

/// Mouse-look [`ViewLatch`]: the rendered pose plus the raw counts that
/// arrived while the GPU was busy. See the [module docs](super) for usage.
pub struct MouseLookLatch {
    mouse: Arc<RawMouse>,
    sensitivity: f32,
    pose: Arc<Mutex<Option<Pose>>>,
}

/// The app-side half of a [`MouseLookLatch`]: reports the pose each frame
/// was rendered with. Cloneable and shareable; [`Self::rendered`] is the
/// only write.
#[derive(Clone)]
pub struct MouseLookHandle {
    pose: Arc<Mutex<Option<Pose>>>,
}

impl MouseLookLatch {
    /// Create the latch and its app-side handle over a shared [`RawMouse`].
    /// `sensitivity` is radians per raw count (the engine
    /// `Camera::mouse_motion` uses 0.0025).
    pub fn new(mouse: Arc<RawMouse>, sensitivity: f32) -> (Self, MouseLookHandle) {
        let pose = Arc::new(Mutex::new(None));
        (
            Self {
                mouse,
                sensitivity,
                pose: Arc::clone(&pose),
            },
            MouseLookHandle { pose },
        )
    }
}

impl MouseLookHandle {
    /// Record the pose this frame was rendered with: the camera `position`,
    /// `yaw` and `pitch`, and the [`MouseTotals`] the app had consumed when
    /// it computed that pose. Counts arriving after `consumed` are added by
    /// the latch at latch time.
    pub fn rendered(&self, position: Vec3, yaw: f32, pitch: f32, consumed: MouseTotals) {
        if let Ok(mut pose) = self.pose.lock() {
            *pose = Some(Pose {
                position,
                yaw,
                pitch,
                consumed,
            });
        }
    }
}

impl ViewLatch for MouseLookLatch {
    fn latest_view(&mut self) -> Option<Mat4> {
        let guard = self.pose.lock().ok()?;
        let pose = guard.as_ref()?;
        let (yaw, pitch) = latched_yaw_pitch(
            pose.yaw,
            pose.pitch,
            pose.consumed,
            self.mouse.totals(),
            self.sensitivity,
        );
        Some(look_view(pose.position, yaw, pitch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOTALS: MouseTotals = MouseTotals {
        dx: 100,
        dy: 40,
        packets: 7,
    };

    #[test]
    fn frame_warp_mouse_look_latch_maths() {
        // dx right turns yaw up, dy down pitches down, at the sensitivity.
        let (yaw, pitch) = latched_yaw_pitch(
            0.5,
            0.2,
            TOTALS,
            MouseTotals {
                dx: 160,
                dy: 10,
                packets: 9,
            },
            0.0025,
        );
        assert!((yaw - (0.5 + 60.0 * 0.0025)).abs() < 1e-6);
        assert!((pitch - (0.2 + 30.0 * 0.0025)).abs() < 1e-6);
        // Pitch clamps to the Camera limit in both directions.
        let (_, up) = latched_yaw_pitch(
            0.0,
            1.5,
            TOTALS,
            MouseTotals {
                dx: 100,
                dy: -1000,
                packets: 8,
            },
            0.0025,
        );
        assert_eq!(up, 1.54);
        let (_, down) = latched_yaw_pitch(
            0.0,
            -1.5,
            TOTALS,
            MouseTotals {
                dx: 100,
                dy: 1000,
                packets: 8,
            },
            0.0025,
        );
        assert_eq!(down, -1.54);
        // No counts since: the rendered pose stands.
        let (yaw, pitch) = latched_yaw_pitch(-0.3, 0.1, TOTALS, TOTALS, 0.0025);
        assert_eq!((yaw, pitch), (-0.3, 0.1));
        // A non-finite sensitivity adds nothing rather than NaN-ing the pose.
        let (yaw, pitch) = latched_yaw_pitch(
            0.1,
            0.1,
            TOTALS,
            MouseTotals {
                dx: 999,
                dy: 999,
                packets: 8,
            },
            f32::NAN,
        );
        assert_eq!((yaw, pitch), (0.1, 0.1));
    }

    #[test]
    fn frame_warp_mouse_look_latch_none_before_first_rendered() {
        let Some(raw) = RawMouse::start() else {
            return; // no raw input on this host; the maths test above covers it
        };
        let mouse = Arc::new(raw);
        let (mut latch, handle) = MouseLookLatch::new(Arc::clone(&mouse), 0.0025);
        assert!(latch.latest_view().is_none());
        let clone = handle.clone();
        clone.rendered(Vec3::ZERO, 0.0, 0.0, mouse.totals());
        assert!(latch.latest_view().is_some(), "rendered pose must latch");
    }
}
