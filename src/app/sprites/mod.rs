//! The Assets page's Sprite Studio: Tessera-small sprite generation, entirely
//! local.
//!
//! The page is deliberately narrow in scope for now — write a prompt, pick a
//! batch of up to four, generate, export native PNGs to a folder. There are no
//! sampler knobs: Tessera ships tuned, and every generation uses the model
//! author's recommended fixed settings. In-app asset management comes later.
//!
//! Inference lives in a sidecar Python process ([`worker`]) so the editor does
//! not link PyTorch; the model stays loaded between prompts.

mod actions;
mod folder;
mod page;
mod worker;

pub use folder::{default_export_folder, pick_folder};
pub use page::draw_assets_page;
pub use worker::{GRID, MAX_BATCH, SPRITE_BYTES, STEPS, WorkerEvent};

use crate::texture::GpuTexture;
use crate::ui::Rect;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// One generated sprite: native pixels, the GPU texture the page shows, and
/// the prompt/seed that made it.
pub struct SpriteAsset {
    pub rgba: Vec<u8>,
    pub texture: Arc<GpuTexture>,
    pub seed: u64,
    pub prompt: String,
    pub index: usize,
}

/// What the studio is doing right now. The page renders this as a status line
/// and a progress bar; the frame loop uses it to know whether it must keep
/// polling the worker.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum StudioStatus {
    /// No job running. The page is ready for a prompt.
    #[default]
    Idle,
    /// The worker is importing PyTorch, loading weights, or warming up.
    Preparing(String),
    /// A request is decoding.
    Generating { step: u32, total: u32 },
    /// The last job failed; the message is written for the user.
    Error(String),
    /// A successful export, kept until the next action.
    Exported { count: usize, folder: String },
}

impl StudioStatus {
    /// True while a request or startup is in flight.
    pub fn busy(&self) -> bool {
        matches!(self, Self::Preparing(_) | Self::Generating { .. })
    }

    /// Decoding progress in 0..1, when one is known.
    pub fn progress(&self) -> Option<f32> {
        match self {
            Self::Generating { step, total } if *total > 0 => {
                Some((*step as f32 / *total as f32).clamp(0.0, 1.0))
            }
            _ => None,
        }
    }
}

/// What the worker told us about the loaded model. Shown as a small footer on
/// the page, so a CPU fallback or a missing CUDA build is visible rather than
/// mysterious.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkerInfo {
    pub model: String,
    pub device: String,
    pub dtype: String,
    pub grid: u32,
    pub params: u64,
}

/// Published geometry for the page and the scripted drive phase.
#[derive(Clone, Copy, Debug, Default)]
pub struct StudioRects {
    pub prompt: Rect,
    pub batch: Rect,
    pub generate: Rect,
    pub folder: Rect,
    pub browse: Rect,
    pub export: Rect,
    pub cards: [Rect; MAX_BATCH],
}

/// Everything the Assets page owns. Created once with the app; persists while
/// the user moves between pages.
pub struct SpriteStudio {
    /// Prompt for the next generation.
    pub prompt: String,
    /// How many sprites the next generation asks for (1..=4).
    pub batch: usize,
    /// Destination folder for export. Editable, and set by the native picker.
    pub export_folder: String,
    /// The most recent batch, at most four sprites.
    pub sprites: Vec<SpriteAsset>,
    /// Replaced sprite textures cooling down before their GPU reads complete.
    /// The UI frames still in flight may read a texture the page no longer
    /// shows, so the old batch is retired for a few frames, never dropped on
    /// the frame that replaces it.
    retired_sprites: Vec<(Arc<GpuTexture>, u8)>,
    pub status: StudioStatus,
    pub info: Option<WorkerInfo>,
    /// Prompt and seed that made the current batch (used in export names).
    pub last_prompt: String,
    pub last_seed: u64,
    /// Set by the Browse button; the host opens the native picker after the
    /// frame, because the dialog is modal.
    pub pending_folder_pick: bool,
    pub rects: StudioRects,
    /// Id of the request currently in flight.
    request_id: Option<u64>,
    next_request_id: u64,
    worker: Option<worker::SpriteWorker>,
}

impl Default for SpriteStudio {
    fn default() -> Self {
        Self::new()
    }
}

impl SpriteStudio {
    pub fn new() -> Self {
        Self {
            prompt: String::new(),
            batch: 1,
            export_folder: default_export_folder().display().to_string(),
            sprites: Vec::new(),
            retired_sprites: Vec::new(),
            status: StudioStatus::Idle,
            info: None,
            last_prompt: String::new(),
            last_seed: 0,
            pending_folder_pick: false,
            rects: StudioRects::default(),
            request_id: None,
            next_request_id: 1,
            worker: None,
        }
    }

    /// True when the studio needs frames to poll the sidecar.
    pub fn wants_poll(&self) -> bool {
        self.status.busy()
    }

    /// Start a generation. The worker is spawned on first use and kept warm.
    pub fn begin_generation(&mut self) -> Result<u64, String> {
        if self.status.busy() {
            return Err("A batch is already generating.".to_string());
        }
        let prompt = self.prompt.trim().to_string();
        if prompt.is_empty() {
            return Err(
                "Write a short prompt first, like \"golden crown with blue gems\".".to_string(),
            );
        }
        self.reap_worker();
        if self.worker.as_mut().is_some_and(|worker| !worker.alive()) {
            self.worker = None;
        }
        if self.worker.is_none() {
            self.worker = Some(worker::SpriteWorker::spawn()?);
        }
        let id = self.next_request_id;
        self.next_request_id += 1;
        let seed = fresh_seed(id);
        self.worker
            .as_mut()
            .expect("spawned above")
            .generate(id, &prompt, self.batch, seed)?;
        self.request_id = Some(id);
        self.last_prompt = prompt;
        self.last_seed = seed;
        self.status = if self.info.is_some() {
            StudioStatus::Generating {
                step: 0,
                total: STEPS,
            }
        } else {
            StudioStatus::Preparing("Starting the Tessera runtime...".to_string())
        };
        Ok(id)
    }

    /// Drain the worker's event queue. The caller turns results into textures.
    pub fn poll(&mut self) -> Vec<WorkerEvent> {
        let Some(worker) = self.worker.as_mut() else {
            return Vec::new();
        };
        worker.poll()
    }

    /// The request currently in flight, if any.
    pub fn request_id(&self) -> Option<u64> {
        self.request_id
    }

    /// Replace the visible batch, retiring the previous textures for a few
    /// frames so frames already submitted can finish reading them.
    pub fn replace_sprites(&mut self, sprites: Vec<SpriteAsset>) {
        for old in std::mem::take(&mut self.sprites) {
            self.retired_sprites.push((old.texture, 6));
        }
        self.sprites = sprites;
    }

    /// Age retired textures and release the ones no in-flight frame can use.
    pub fn age_retired(&mut self) {
        for (_, frames) in &mut self.retired_sprites {
            *frames = frames.saturating_sub(1);
        }
        self.retired_sprites.retain(|(_, frames)| *frames > 0);
    }

    /// Clear the in-flight request after a result or error.
    pub fn finish_request(&mut self) {
        self.request_id = None;
    }

    /// Drop a worker whose reader thread already reported its exit. Deliberately
    /// keyed on the event rather than a raw `try_wait`: a process that has just
    /// exited can still have a final result line in flight on its reader
    /// thread, and reaping early would drop the receiver and lose that result.
    pub fn reap_worker(&mut self) {
        if self.worker.as_ref().is_some_and(|worker| worker.stopped()) {
            self.worker = None;
        }
    }

    /// Save every current sprite as a native 16x16 RGBA PNG in the export
    /// folder, creating the folder when needed.
    pub fn export(&mut self) -> Result<(usize, PathBuf), String> {
        if self.sprites.is_empty() {
            return Err("Generate at least one sprite before exporting.".to_string());
        }
        let folder = self.export_folder.trim();
        if folder.is_empty() {
            return Err("Choose a folder to export into.".to_string());
        }
        let folder = PathBuf::from(folder);
        std::fs::create_dir_all(&folder)
            .map_err(|err| format!("Could not create {}: {err}", folder.display()))?;
        let slug = slug(&self.last_prompt);
        for (index, sprite) in self.sprites.iter().enumerate() {
            let mut attempt = 1u32;
            let path = loop {
                let suffix = if attempt == 1 {
                    String::new()
                } else {
                    format!("-{attempt}")
                };
                let candidate = folder.join(format!(
                    "{slug}_{:08x}_{:02}{suffix}.png",
                    sprite.seed,
                    index + 1
                ));
                if !candidate.exists() {
                    break candidate;
                }
                attempt += 1;
            };
            crate::png::write(&path, GRID, GRID, &sprite.rgba)
                .map_err(|err| format!("Could not write {}: {err}", path.display()))?;
        }
        let count = self.sprites.len();
        self.status = StudioStatus::Exported {
            count,
            folder: folder.display().to_string(),
        };
        Ok((count, folder))
    }
}

/// A per-request seed: varied, but small enough to show in a filename. Not
/// exposed as a knob — Tessera's sampler is the tuned part.
fn fresh_seed(id: u64) -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos() as u64)
        .unwrap_or(0);
    ((nanos ^ (nanos >> 21) ^ id.wrapping_mul(0x9e37_79b9_7f4a_7c15)) & 0x7fff_ffff).max(1)
}

/// Short, filesystem-safe stem for export names.
pub fn slug(prompt: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for ch in prompt.chars() {
        if out.len() >= 36 {
            break;
        }
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "sprite".to_string()
    } else {
        trimmed.chars().take(36).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slugs_are_short_safe_and_have_a_fallback() {
        assert_eq!(
            slug("Golden Crown, with Blue Gems!"),
            "golden-crown-with-blue-gems"
        );
        assert_eq!(slug("  "), "sprite");
        assert_eq!(slug("***"), "sprite");
        assert!(slug(&"a".repeat(200)).len() <= 36);
        assert_eq!(slug("café au lait"), "caf-au-lait");
    }

    #[test]
    fn a_seed_is_positive_and_varies() {
        let a = fresh_seed(1);
        let b = fresh_seed(2);
        assert!(a > 0 && b > 0);
        assert_ne!(a, b, "different requests should not share a seed");
        assert!(a <= 0x7fff_ffff);
    }

    #[test]
    fn default_studio_starts_idle_with_batch_one() {
        let studio = SpriteStudio::new();
        assert_eq!(studio.batch, 1);
        assert_eq!(studio.status, StudioStatus::Idle);
        assert!(studio.sprites.is_empty());
        assert!(!studio.export_folder.is_empty());
    }

    #[test]
    fn an_empty_prompt_is_rejected_before_a_worker_starts() {
        let mut studio = SpriteStudio::new();
        studio.prompt = "   ".to_string();
        let err = studio
            .begin_generation()
            .expect_err("empty prompt must fail");
        assert!(err.contains("prompt"));
        assert!(studio.worker.is_none(), "no process should be spawned");
        assert_eq!(studio.status, StudioStatus::Idle);
    }

    #[test]
    fn status_progress_only_applies_while_generating() {
        assert_eq!(StudioStatus::Idle.progress(), None);
        assert_eq!(
            StudioStatus::Generating { step: 4, total: 16 }.progress(),
            Some(0.25)
        );
        assert_eq!(
            StudioStatus::Generating { step: 0, total: 0 }.progress(),
            None
        );
        assert!(StudioStatus::Preparing("loading".into()).busy());
    }
}
