//! App-side actions for the Assets page: run a batch, adopt its textures, and
//! export. The page owns presentation; this module owns the state transitions
//! and the GPU upload that a worker result needs.

use super::super::App;
use super::super::main_pane::MainPanePage;
use super::{
    GRID, MAX_BATCH, SPRITE_BYTES, STEPS, SpriteAsset, StudioStatus, WorkerEvent, WorkerInfo, page,
    pick_folder,
};
use crate::texture::{GpuTexture, SamplerDesc, TextureFormat, TextureOptions};
use std::path::PathBuf;
use std::sync::Arc;

impl App {
    /// Show the Assets page in the main pane.
    pub fn show_assets(&mut self) {
        self.show_page(MainPanePage::Assets);
    }

    /// Kick off one batch. Errors are written to the page's status line, not
    /// returned: the click already happened by the time we get here.
    pub fn generate_sprites(&mut self) {
        if let Err(message) = self.sprites.begin_generation() {
            self.sprites.status = StudioStatus::Error(message);
        }
        self.dirty = true;
    }

    /// Export the current batch, reporting success or failure on the page.
    pub fn export_sprites(&mut self) {
        if let Err(message) = self.sprites.export() {
            self.sprites.status = StudioStatus::Error(message);
        }
        self.dirty = true;
    }

    /// Drain worker events. Called once per rendered frame, before the UI is
    /// built, so a finished batch appears in the same frame that adopts it.
    pub fn poll_sprite_worker(&mut self) {
        self.sprites.age_retired();
        let events = self.sprites.poll();
        for event in events {
            match event {
                WorkerEvent::Loading { message, .. } => {
                    if self.sprites.status.busy() {
                        self.sprites.status = StudioStatus::Preparing(message);
                    }
                    self.dirty = true;
                }
                WorkerEvent::Ready {
                    model,
                    device,
                    dtype,
                    grid,
                    params,
                } => {
                    self.sprites.info = Some(WorkerInfo {
                        model,
                        device,
                        dtype,
                        grid,
                        params,
                    });
                    if matches!(self.sprites.status, StudioStatus::Preparing(_)) {
                        self.sprites.status = StudioStatus::Generating {
                            step: 0,
                            total: STEPS,
                        };
                    }
                    self.dirty = true;
                }
                WorkerEvent::Progress { id, step, total } => {
                    if self.sprites.request_id() == Some(id) {
                        self.sprites.status = StudioStatus::Generating { step, total };
                        self.dirty = true;
                    }
                }
                WorkerEvent::Result { id, seed, sprites } => {
                    if self.sprites.request_id() != Some(id) {
                        continue;
                    }
                    let prompt = self.sprites.last_prompt.clone();
                    let mut assets = Vec::new();
                    for (index, rgba) in sprites.into_iter().take(MAX_BATCH).enumerate() {
                        if rgba.len() != SPRITE_BYTES {
                            continue;
                        }
                        let texture = Arc::new(GpuTexture::from_rgba8(
                            self.renderer.context(),
                            &format!("tessera sprite {index}"),
                            &rgba,
                            GRID,
                            GRID,
                            TextureOptions {
                                format: TextureFormat::Srgb,
                                sampler: SamplerDesc::PIXEL,
                                mip_levels: Some(1),
                            },
                        ));
                        assets.push(SpriteAsset {
                            rgba,
                            texture,
                            seed,
                            prompt: prompt.clone(),
                            index,
                        });
                    }
                    if assets.is_empty() {
                        self.sprites.status = StudioStatus::Error(
                            "Tessera returned no usable sprites. Try again.".to_string(),
                        );
                    } else {
                        self.sprites.replace_sprites(assets);
                        self.sprites.last_seed = seed;
                        self.sprites.status = StudioStatus::Idle;
                    }
                    self.sprites.finish_request();
                    self.dirty = true;
                }
                WorkerEvent::Error { message, .. } => {
                    self.sprites.status = StudioStatus::Error(message);
                    self.sprites.finish_request();
                    self.dirty = true;
                }
                WorkerEvent::Exited => {
                    if self.sprites.status.busy() {
                        self.sprites.status = StudioStatus::Error(
                            "The Tessera worker stopped unexpectedly. Check the console for the Python error, then try again."
                                .to_string(),
                        );
                        self.sprites.finish_request();
                    }
                    self.dirty = true;
                }
            }
        }
        self.sprites.reap_worker();
    }

    /// Whether the Browse button asked for the native folder picker this frame.
    /// The host opens it after `tick`: the dialog is modal and must not run in
    /// the middle of a UI build.
    pub fn take_folder_pick_request(&mut self) -> bool {
        std::mem::take(&mut self.sprites.pending_folder_pick)
    }

    /// Adopt a folder chosen in the native picker.
    pub fn set_export_folder(&mut self, path: PathBuf) {
        self.sprites.export_folder = path.display().to_string();
        // Picking a folder must not cancel a running batch: only a resting or
        // failed status is cleared by this unrelated action.
        if !self.sprites.status.busy() {
            self.sprites.status = StudioStatus::Idle;
        }
        self.dirty = true;
    }

    /// Open the native folder picker, if the platform has one.
    pub fn pick_export_folder(&mut self) {
        if let Some(path) = pick_folder("Choose a folder for exported sprites") {
            self.set_export_folder(path);
        }
    }

    /// Put demo sprites on the page without running the model. Scripted
    /// selfcheck/drive phases use this to exercise the layout, textures and
    /// export path on machines without the optional Python runtime.
    pub fn install_scripted_sprites(&mut self, prompt: &str) {
        page::install_demo_sprites(self, prompt);
    }
}
