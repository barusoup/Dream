//! Low-latency input sources.
//!
//! [`RawMouse`] is a Windows raw-input mouse reader on its own thread. The
//! renderer (or any camera code) can sample the very latest mouse movement
//! just before a frame is displayed -- a "late latch" for camera rotation --
//! without waiting for, or being throttled by, the winit event loop.
//!
//! # Winit interaction
//!
//! Windows delivers each raw-input device class to exactly one window per
//! process. Starting a [`RawMouse`] registers the mouse against the reader's
//! message-only window, which redirects mouse raw input away from winit's
//! window: winit's `DeviceEvent::MouseMotion` stops arriving while a
//! [`RawMouse`] is alive. Apps should read camera motion from
//! [`RawMouse::totals`] (diffing with [`MouseTotals::since`]) instead, and
//! keep winit for the rest of the input.
//!
//! # Late latch with frame warp
//!
//! With [`MouseLookLatch`], camera rotation is sampled again after the GPU
//! finished the scene but before the frame is presented, and the finished
//! image is re-projected to that newest view ("frame warp", see
//! [`Renderer::set_frame_warp`](crate::gfx::Renderer::set_frame_warp)).
//! The app keeps two views of the same stream: it drives its camera in the
//! frame update from [`MouseTotals::since`] deltas, and the latch adds the
//! counts that arrived during rendering on top of the pose the frame was
//! rendered with.
//!
//! ```no_run
//! use dream::camera::Camera;
//! use dream::latency::{MouseLookLatch, RawMouse};
//! use std::sync::Arc;
//!
//! let Some(raw) = RawMouse::start() else { return };
//! let mouse = Arc::new(raw);
//! // The latch owns one Arc, the app keeps one for totals().
//! let (latch, look) = MouseLookLatch::new(Arc::clone(&mouse), 0.0025);
//! let mut camera = Camera::default();
//! // Per frame, after the camera consumed the newest totals for this
//! // frame's pose and before rendering it:
//! look.rendered(camera.position, camera.yaw(), camera.pitch(), mouse.totals());
//! // Hand the latch to the renderer once (see its docs for enabling warp):
//! // renderer.set_view_latch(Some(Box::new(latch)));
//! drop(latch);
//! ```

mod latch;
mod raw_mouse;

pub use latch::{MouseLookHandle, MouseLookLatch, ViewLatch};
pub use raw_mouse::{MouseDelta, MouseTotals, RawMouse};
