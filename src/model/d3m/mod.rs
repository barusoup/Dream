//! `.d3m`, Dream 3D Model (Alpha): Dream's native model format.
//!
//! Alpha: the layout may still change incompatibly before it is declared
//! stable, and there is no reader for earlier layouts. Keep source assets
//! and re-export them when it changes.
//!
//! One self-contained file holds a whole [`Model`]: meshes, materials,
//! textures, the node tree, skins and animation clips. It is built to load
//! fast and stay small, in memory as well as on disk:
//!
//! - Textures are stored GPU-ready: a BC7 (or RGBA8) mip chain uploads with
//!   one buffer copy per level. Uploads need no image decode or GPU mip
//!   generation, and BC7 holds a texel in one byte instead of four. Equal
//!   textures in the same usage role are stored once.
//! - Vertex attributes are quantised within a stated error: positions as
//!   unorm16 inside the mesh bounds (default tolerance 0.2 mm), normals and
//!   tangents as 16-bit octahedral vectors (under 0.01 degrees), UVs as
//!   unorm16, skin weights as unorm16 that still sum to one. Anything the
//!   tolerance does not allow stays `f32`.
//! - Triangles are reordered for the post-transform vertex cache and
//!   vertices renumbered in first-use order.
//! - Each section is optionally delta-filtered and Zstandard-compressed, and
//!   checked with CRC-32. Textures and meshes decode in parallel; section
//!   packing also runs in parallel.
//!
//! Loading validates everything a renderer relies on (index ranges, finite
//! values, a node forest, references in range, joint indices inside the
//! skins), so a corrupt or hostile file returns an error instead of
//! panicking or drawing garbage.
//!
//! # Byte layout
//!
//! All integers are little-endian.
//!
//! ```text
//! header (32 bytes)
//!   magic            [u8; 4]  "D3MF"
//!   version          u16      1
//!   flags            u16      0
//!   section count    u32
//!   manifest offset  u32      = 32 + count * 32 (right after the table)
//!   manifest length  u32
//!   manifest crc     u32      CRC-32 of the manifest bytes
//!   file length      u64
//! section table (count * 32 bytes)
//!   codec            u8       0 stored, 2 Zstandard (write)
//!   lane             u8       delta filter lane: 0 (none), 1, 2 or 4 bytes
//!   stride           u16      element size the filter walks (0 if none)
//!   crc              u32      CRC-32 of the stored bytes
//!   offset           u64      absolute, 16-byte aligned, ascending
//!   stored length    u64
//!   raw length       u64      after inflating and unfiltering
//! manifest           UTF-8 JSON
//! payloads           in table order, each 16-byte aligned
//! ```
//!
//! The filter turns each `lane`-byte integer of every `stride`-byte element
//! into its wrapping difference from the previous element, then stores the
//! bytes as `stride` planes (byte `k` of every element together). Decoding
//! decompresses, un-planes and prefix-sums lazily into destination arrays.
//!
//! The manifest names payloads by section index. Vertex formats:
//! positions `f32x3` or `unorm16x3` (with `min`/`max`), normals `f32x3` or
//! `oct16`, tangents `f32x4` or `oct16s` (octahedral plus a sign word), UVs
//! `f32x2` or `unorm16x2`, joints `u8x4` or `u16x4`, weights `f32x4`,
//! `unorm16x4` or `unorm8x4`, indices `u16` or `u32`. Textures are `bc7` or
//! `rgba8` mip chains or single `png`/`jpeg` images. Animation channels store
//! `f32` times (sections shared between channels with equal times) and `f32`
//! values; cubic-spline keys store in-tangent, value, out-tangent. Unknown
//! manifest fields are rejected.
//!
//! # Use
//!
//! ```no_run
//! use dream::model::{Model, d3m::WriteOptions};
//!
//! let model = Model::load_gltf_file("assets/helmet.glb")?;
//! model.save_d3m_file("assets/helmet.d3m", &WriteOptions::default())?;
//! let loaded = Model::load_d3m_file("assets/helmet.d3m")?;
//! # Ok::<(), String>(())
//! ```
//!
//! # Format licence
//!
//! `.d3m` is proprietary to Dream. Other applications may adapt or
//! reimplement it only in open-source software that is not run for profit.
//!
//! The `d3m_convert` binary converts glTF/GLB files from the command line.

mod container;
mod manifest;
mod optimize;
mod quantize;
mod read;
mod write;

use super::Model;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const MAX_TEXTURES: usize = 65_536;
const MAX_MESHES: usize = 65_536;
const MAX_MATERIALS: usize = 65_536;
const MAX_NODES: usize = 1 << 20;
const MAX_SKINS: usize = 65_536;
const MAX_CLIPS: usize = 65_536;
const MAX_CHANNELS: usize = 1 << 20;
const MAX_VERTICES: usize = 1 << 26;
/// Upper bound on the decoded payload, transient decode buffers and manifest
/// structures a single file may ask for. This stops tiny compressed files
/// from demanding unbounded memory.
const MAX_DECODED_BYTES: u64 = 2 << 30;

/// How [`Model::to_d3m`] stores textures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum TextureEncoding {
    /// BC7 mip chains: a quarter of RGBA8's memory, sampled natively by the
    /// GPU and uploaded without decoding. The default.
    #[default]
    Bc7,
    /// RGBA8 mip chains: lossless and still decode-free, four times the
    /// memory of BC7.
    Rgba8,
    /// One PNG image per texture: the smallest lossless file, but decoded
    /// and mipmapped at load like glTF.
    Png,
}

/// Options for [`Model::to_d3m`].
#[derive(Clone, Debug, PartialEq)]
pub struct WriteOptions {
    /// Name stored in the manifest.
    pub name: String,
    pub textures: TextureEncoding,
    /// Quantise vertex attributes within the tolerances below.
    pub quantize: bool,
    /// Largest position error unorm16 storage may introduce, in model units
    /// (metres for most assets). Meshes whose bounds need more precision stay
    /// `f32`.
    pub position_tolerance: f32,
    /// Largest UV error unorm16 storage may introduce.
    pub uv_tolerance: f32,
    /// Reorder triangles and vertices for the GPU (drops unused vertices).
    pub optimize: bool,
    /// Compress sections (Zstandard, after an optional delta filter) where
    /// that saves at least 5%.
    pub compress: bool,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            name: String::new(),
            textures: TextureEncoding::Bc7,
            quantize: true,
            position_tolerance: 0.0002,
            uv_tolerance: 1.0 / 32768.0,
            optimize: true,
            compress: true,
        }
    }
}

impl WriteOptions {
    /// Exact storage: `f32` attributes, RGBA8 textures, original order.
    /// Everything round trips bit for bit, except that joint indices with
    /// zero weight read back as 0 and textures gain a mip chain.
    pub fn lossless() -> Self {
        Self {
            textures: TextureEncoding::Rgba8,
            quantize: false,
            optimize: false,
            ..Self::default()
        }
    }
}

impl Model {
    /// Load a `.d3m` model. See [`crate::model::d3m`] for the format.
    pub fn load_d3m(bytes: &[u8]) -> Result<Arc<Self>, String> {
        read::load(bytes).map(Arc::new)
    }

    /// Load a `.d3m` model from a file.
    pub fn load_d3m_file(path: impl AsRef<std::path::Path>) -> Result<Arc<Self>, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|error| format!("d3m: cannot read {}: {error}", path.display()))?;
        Self::load_d3m(&bytes)
    }

    /// Encode this model as a `.d3m` file.
    pub fn to_d3m(&self, options: &WriteOptions) -> Result<Vec<u8>, String> {
        write::write(self, options)
    }

    /// Encode this model and write it to `path`.
    pub fn save_d3m_file(
        &self,
        path: impl AsRef<std::path::Path>,
        options: &WriteOptions,
    ) -> Result<(), String> {
        let path = path.as_ref();
        let bytes = self.to_d3m(options)?;
        std::fs::write(path, bytes)
            .map_err(|error| format!("d3m: cannot write {}: {error}", path.display()))
    }
}

/// Map `f` over `items` on all cores, keeping order. The first error wins
/// and stops workers from starting new items.
pub(super) fn par_map<I: Sync, T: Send>(
    items: &[I],
    f: impl Fn(&I) -> Result<T, String> + Sync,
) -> Result<Vec<T>, String> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(items.len());
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let slots: Vec<Mutex<Option<Result<T, String>>>> =
        items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                while !failed.load(Ordering::Relaxed) {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(index) else { break };
                    let result = f(item);
                    if result.is_err() {
                        failed.store(true, Ordering::Relaxed);
                    }
                    *slots[index].lock().expect("slot") = Some(result);
                }
            });
        }
    });
    let mut out = Vec::with_capacity(items.len());
    let mut first_error = None;
    for slot in slots {
        match slot.into_inner().expect("slot") {
            Some(Ok(value)) => out.push(value),
            Some(Err(error)) => {
                first_error.get_or_insert(error);
            }
            None => {}
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(out),
    }
}

#[cfg(test)]
mod tests;
