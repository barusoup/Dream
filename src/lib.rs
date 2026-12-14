pub mod audio;
pub mod bedframe;
pub mod camera;
pub mod cull;
pub mod fsr3;
pub mod gfx;
pub mod impostor;
pub mod latency;
pub mod lighting;
#[cfg(feature = "media")]
pub mod media;
pub mod memory;
pub mod model;
pub mod png;
pub mod render;
pub mod settings;
pub(crate) mod startup_trace;
pub mod temporal;
pub mod texture;
pub mod threads;
pub mod world;

pub use bedframe as ui;

/// The stock scene shader. [`gfx::Renderer`] requires a scene pipeline even
/// for an app that only draws UI; hosts that never shade a scene can pass
/// this instead of carrying a copy of the engine's WGSL.
pub const DEFAULT_SCENE_WGSL: &str = include_str!("scene.wgsl");

extern crate self as dream;
