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

mod raw_mouse;

pub use raw_mouse::{MouseDelta, MouseTotals, RawMouse};
