//! The Assets page: a focused, fixed-sampler sprite studio.
//!
//! One form on the left, the current batch on the right. The only creative
//! input is a short prompt; batch size is the only knob. Tessera's sampler
//! settings are baked into the worker, not surfaced here.

use super::super::{App, style};
use super::{GRID, MAX_BATCH, STEPS, StudioStatus};
use crate::ui::font::FontId;
use crate::ui::icons::Icon;
use crate::ui::theme::Theme;
use crate::ui::widgets::{LabelStyle, TextFieldStyle};
use crate::ui::{Color, Rect};

const PAD: f32 = 24.0;
const FORM_W: f32 = 392.0;
const FORM_H: f32 = 526.0;
const CARD_RADIUS: f32 = style::CARD_RADIUS;

/// Draw the Assets page into the main pane's content area.
pub fn draw_assets_page(app: &mut App, area: Rect) {
    let theme = app.theme;
    let font = app.font();

    // Fill behind the rounded panel so the page's corners never expose the
    // unrendered scene clear colour.
    app.ui.draw_list_mut().rect(area, theme.bg);
    style::panel(&mut app.ui, area, theme, CARD_RADIUS);

    let inner = Rect::new(
        area.x + PAD,
        area.y + PAD,
        (area.w - 2.0 * PAD).max(0.0),
        (area.h - PAD).max(0.0),
    );
    let wide = inner.w >= 860.0;
    let form_w = if wide {
        FORM_W.min(inner.w * 0.42).max(300.0)
    } else {
        inner.w
    };
    let gap = 20.0;
    let gallery_w = if wide {
        (inner.w - form_w - gap).max(280.0)
    } else {
        inner.w
    };
    let cell_w = ((gallery_w - 16.0) * 0.5).clamp(120.0, 236.0);
    let card_h = cell_w + 30.0;
    let gallery_h = 34.0 + card_h * 2.0 + 16.0;
    let content_h =
        58.0 + if wide {
            FORM_H.max(gallery_h) + 20.0
        } else {
            FORM_H + 20.0 + gallery_h
        } + 16.0;

    let content = app.ui.scroll_begin("assets_page", inner, content_h);
    let header_y = content.y;

    app.ui.label(
        Rect::new(content.x, header_y, content.w, 30.0),
        "Sprite Studio",
        LabelStyle::new(font)
            .size(20.0)
            .color(theme.fg)
            .vcenter(true),
    );
    app.ui.label(
        Rect::new(content.x, header_y + 30.0, content.w, 18.0),
        "16x16 pixel art generated locally with Tessera-small.",
        LabelStyle::new(font)
            .size(12.0)
            .color(theme.muted)
            .vcenter(true),
    );

    let body_y = header_y + 58.0;
    let form = Rect::new(content.x, body_y, form_w, FORM_H);
    let gallery = if wide {
        Rect::new(content.x + form_w + gap, body_y, gallery_w, gallery_h)
    } else {
        Rect::new(content.x, body_y + FORM_H + 20.0, gallery_w, gallery_h)
    };

    draw_form(app, form, &theme, font);
    draw_gallery(app, gallery, &theme, font);

    app.ui.scroll_end();
}

fn draw_form(app: &mut App, card: Rect, theme: &Theme, font: FontId) {
    style::tile(&mut app.ui, card, *theme);

    let x = card.x + 18.0;
    let w = (card.w - 36.0).max(0.0);

    let prompt_label = Rect::new(x, card.y + 16.0, w, 18.0);
    app.ui.label(
        prompt_label,
        "Prompt",
        LabelStyle::new(font)
            .size(12.0)
            .color(theme.muted)
            .vcenter(true),
    );

    let prompt_rect = Rect::new(x, card.y + 38.0, w, 36.0);
    app.sprites.rects.prompt = prompt_rect;
    let field_style: TextFieldStyle = theme.text_field(font);
    app.ui.text_field_with_placeholder(
        "tessera_prompt",
        prompt_rect,
        &mut app.sprites.prompt,
        "golden crown with blue gems",
        field_style,
    );
    app.ui.label(
        Rect::new(x, card.y + 78.0, w, 18.0),
        "Short phrases work best — the model sees 24 CLIP tokens.",
        LabelStyle::new(font)
            .size(11.0)
            .color(theme.faint)
            .vcenter(true),
    );

    app.ui.label(
        Rect::new(x, card.y + 106.0, w, 18.0),
        "Batch",
        LabelStyle::new(font)
            .size(12.0)
            .color(theme.muted)
            .vcenter(true),
    );
    let batch_rect = Rect::new(x, card.y + 128.0, w.min(232.0), 30.0);
    app.sprites.rects.batch = batch_rect;
    let labels = ["1", "2", "3", "4"];
    let mut chosen = app.sprites.batch.saturating_sub(1).min(MAX_BATCH - 1);
    let busy = app.sprites.status.busy();
    let mut segmented = theme.segmented(font);
    segmented.button.disabled = busy;
    if app
        .ui
        .segmented_styled(
            "tessera_batch",
            batch_rect,
            &labels,
            &mut chosen,
            &segmented,
        )
        .is_some()
    {
        app.sprites.batch = chosen + 1;
        app.dirty = true;
    }

    app.ui.label_wrapped(
        Rect::new(x, card.y + 168.0, w, 36.0),
        "Sampler is tuned and locked: 16 confidence-ordered steps, CFG 3.0, spatial NMS.",
        LabelStyle::new(font).size(11.0).color(theme.faint),
    );

    let can_generate = !busy && !app.sprites.prompt.trim().is_empty();
    let generate_rect = Rect::new(x, card.y + 212.0, w, 40.0);
    app.sprites.rects.generate = generate_rect;
    let mut generate_style = theme.primary_button(font);
    generate_style.disabled = !can_generate;
    let generate_label = if busy { "Generating..." } else { "Generate" };
    let clicked = app
        .ui
        .button(generate_label, generate_rect, generate_style)
        .clicked;
    if clicked {
        if let Err(message) = app.sprites.begin_generation() {
            app.sprites.status = StudioStatus::Error(message);
        }
        app.dirty = true;
    }

    draw_status(app, Rect::new(x, card.y + 264.0, w, 50.0), theme, font);

    app.ui
        .draw_list_mut()
        .rect(Rect::new(x, card.y + 320.0, w, 1.0), theme.border);

    app.ui.label(
        Rect::new(x, card.y + 332.0, w, 18.0),
        "Export",
        LabelStyle::new(font)
            .size(12.0)
            .color(theme.muted)
            .vcenter(true),
    );
    let browse_w = 74.0;
    let folder_rect = Rect::new(x, card.y + 354.0, (w - browse_w - 8.0).max(120.0), 34.0);
    app.sprites.rects.folder = folder_rect;
    app.ui.text_field(
        "tessera_export_folder",
        folder_rect,
        &mut app.sprites.export_folder,
        theme.text_field(font),
    );
    let browse_rect = Rect::new(folder_rect.max().0 + 8.0, folder_rect.y, browse_w, 34.0);
    app.sprites.rects.browse = browse_rect;
    if app
        .ui
        .button("Browse", browse_rect, theme.button(font))
        .clicked
    {
        // The native dialog is modal; the host opens it after this frame.
        app.sprites.pending_folder_pick = true;
        app.dirty = true;
    }

    let can_export = !app.sprites.sprites.is_empty() && !busy;
    let export_rect = Rect::new(x, card.y + 396.0, w, 36.0);
    app.sprites.rects.export = export_rect;
    let mut export_style = theme.button(font);
    export_style.disabled = !can_export;
    let export_label = if app.sprites.sprites.is_empty() {
        "Export sprites".to_string()
    } else {
        format!(
            "Export {} PNG{}",
            app.sprites.sprites.len(),
            plural(app.sprites.sprites.len())
        )
    };
    if app
        .ui
        .button(&export_label, export_rect, export_style)
        .clicked
    {
        match app.sprites.export() {
            Ok(_) => {}
            Err(message) => app.sprites.status = StudioStatus::Error(message),
        }
        app.dirty = true;
    }

    app.ui.label(
        Rect::new(x, card.y + 442.0, w, 16.0),
        "Native 16x16 RGBA PNGs, one file per sprite.",
        LabelStyle::new(font)
            .size(11.0)
            .color(theme.faint)
            .vcenter(true),
    );
    app.ui.label_wrapped(
        Rect::new(x, card.y + 470.0, w, 40.0),
        "Tessera-small is CC BY-NC 4.0: non-commercial use only. Model by Jagrat Patel.",
        LabelStyle::new(font).size(10.0).color(theme.faint),
    );
}

/// One status surface under Generate: idle hint, download/load stage,
/// decoding progress, or an actionable error.
fn draw_status(app: &mut App, rect: Rect, theme: &Theme, font: FontId) {
    let status = app.sprites.status.clone();
    let fill = match &status {
        StudioStatus::Error(_) => theme.danger.with_alpha(28),
        _ => theme.g1,
    };
    app.ui.draw_list_mut().round_rect(rect, 8.0, fill);

    let text_rect = Rect::new(rect.x + 10.0, rect.y + 7.0, rect.w - 20.0, rect.h - 10.0);
    let (text, color) = match &status {
        StudioStatus::Idle => {
            if let Some(info) = &app.sprites.info {
                (
                    format!(
                        "Ready · {} · {} · {:.1}M parameters",
                        info.device.to_uppercase(),
                        info.dtype,
                        info.params as f32 / 1_000_000.0
                    ),
                    theme.muted,
                )
            } else {
                (
                    format!("Ready · Tessera-small · {STEPS} steps, batch up to {MAX_BATCH}"),
                    theme.muted,
                )
            }
        }
        StudioStatus::Preparing(message) => (message.clone(), theme.fg),
        StudioStatus::Generating { step, total } => (
            if *step == 0 {
                format!("Starting generation · {total} steps")
            } else {
                format!(
                    "Generating {} sprite{} · step {step}/{total}",
                    app.sprites.batch,
                    plural(app.sprites.batch)
                )
            },
            theme.fg,
        ),
        StudioStatus::Error(message) => (message.clone(), theme.danger),
        StudioStatus::Exported { count, folder } => (
            format!("Exported {count} PNG{} to {folder}", plural(*count)),
            theme.accent,
        ),
    };
    let progress = status.progress();
    let text_h = if progress.is_some() {
        text_rect.h - 10.0
    } else {
        text_rect.h
    };
    app.ui.label_wrapped(
        Rect::new(text_rect.x, text_rect.y, text_rect.w, text_h),
        &text,
        LabelStyle::new(font).size(10.5).color(color),
    );
    if let Some(value) = progress {
        app.ui.progress(
            Rect::new(rect.x + 10.0, rect.max().1 - 12.0, rect.w - 20.0, 4.0),
            value,
            theme.accent,
        );
    }
}

fn draw_gallery(app: &mut App, area: Rect, theme: &Theme, font: FontId) {
    app.ui.label(
        Rect::new(area.x, area.y, area.w, 22.0),
        "This batch",
        LabelStyle::new(font)
            .size(13.0)
            .color(theme.fg)
            .vcenter(true),
    );
    let subtitle = if app.sprites.sprites.is_empty() {
        "Generated sprites appear here, up to four per batch."
    } else {
        "Generate again to replace it. Export writes every sprite shown."
    };
    app.ui.label(
        Rect::new(area.x, area.y + 20.0, area.w, 16.0),
        subtitle,
        LabelStyle::new(font)
            .size(11.0)
            .color(theme.faint)
            .vcenter(true),
    );

    let grid_top = area.y + 42.0;
    let gap = 16.0;
    let cell_w = ((area.w - gap) * 0.5).clamp(120.0, 236.0);
    let card_h = cell_w + 30.0;
    for index in 0..MAX_BATCH {
        let column = index % 2;
        let row = index / 2;
        let card = Rect::new(
            area.x + column as f32 * (cell_w + gap),
            grid_top + row as f32 * (card_h + gap),
            cell_w,
            card_h,
        );
        app.sprites.rects.cards[index] = card;
        draw_sprite_card(app, card, index, theme, font);
    }
}

fn draw_sprite_card(app: &mut App, card: Rect, index: usize, theme: &Theme, font: FontId) {
    style::tile(&mut app.ui, card, *theme);
    let preview = Rect::new(card.x + 8.0, card.y + 8.0, card.w - 16.0, card.w - 16.0);
    let radius = 8.0;

    // Checkerboard shows the sprite's transparent pixels without tinting the
    // artwork. Sixteen cells per axis line up with the native 16x16 texels, so
    // a transparent pixel reads as one transparency cell.
    app.ui.draw_list_mut().push_clip_rounded(preview, radius);
    app.ui.draw_list_mut().round_rect(preview, radius, theme.g1);
    let cells = GRID as usize;
    let cw = preview.w / cells as f32;
    let ch = preview.h / cells as f32;
    for row in 0..cells {
        for column in 0..cells {
            if (row + column) % 2 == 0 {
                app.ui.draw_list_mut().rect(
                    Rect::new(
                        preview.x + column as f32 * cw,
                        preview.y + row as f32 * ch,
                        cw,
                        ch,
                    ),
                    theme.g2,
                );
            }
        }
    }
    if let Some(sprite) = app.sprites.sprites.get(index) {
        app.ui
            .draw_list_mut()
            .image_rounded(preview, &sprite.texture, Color::WHITE, radius);
    } else {
        let centre = preview.center();
        app.ui.icon(
            Rect::new(centre.0 - 11.0, centre.1 - 11.0, 22.0, 22.0),
            Icon::Plus,
            22,
            theme.faint,
        );
    }
    app.ui.draw_list_mut().pop_clip();

    let label = if app.sprites.sprites.get(index).is_some() {
        format!("Sprite {:02} · #{:08x}", index + 1, app.sprites.last_seed)
    } else if index == 0 && app.sprites.sprites.is_empty() {
        "Your first sprite lands here".to_string()
    } else {
        "Empty slot".to_string()
    };
    app.ui.label(
        Rect::new(card.x + 10.0, card.max().1 - 24.0, card.w - 20.0, 18.0),
        &label,
        LabelStyle::new(font)
            .size(10.5)
            .color(if app.sprites.sprites.get(index).is_some() {
                theme.muted
            } else {
                theme.faint
            })
            .vcenter(true),
    );
}

fn plural(count: usize) -> &'static str {
    if count == 1 { "" } else { "s" }
}

/// Add demo sprites to the page without running the model. Used by the
/// scripted drive/selfcheck phases so the layout, textures and export path are
/// exercised on machines without the optional Python runtime.
pub(crate) fn install_demo_sprites(app: &mut App, prompt: &str) {
    use std::sync::Arc;

    app.sprites.prompt = prompt.to_string();
    app.sprites.batch = 4;
    app.sprites.last_prompt = prompt.to_string();
    app.sprites.last_seed = 0x5eed_1234;
    let mut sprites = Vec::new();
    for index in 0..MAX_BATCH {
        let mut rgba = vec![0u8; (GRID * GRID * 4) as usize];
        // A symmetric diamond with a one-pixel outline: enough real pixels to
        // prove nearest-neighbour sampling and alpha in the card preview.
        for y in 2..14u32 {
            for x in 2..14u32 {
                let dx = (x as i32 - 7).abs();
                let dy = (y as i32 - 7).abs();
                if dx + dy <= 5 {
                    let edge = dx + dy >= 4;
                    let color = if edge {
                        [24, 20, 36, 255]
                    } else if (x + y + index as u32).is_multiple_of(5) {
                        [255, 255, 255, 255]
                    } else {
                        [226, 91, 88, 255]
                    };
                    let at = ((y * GRID + x) * 4) as usize;
                    rgba[at..at + 4].copy_from_slice(&color);
                }
            }
        }
        let texture = Arc::new(crate::texture::GpuTexture::from_rgba8(
            app.renderer.context(),
            &format!("tessera demo sprite {index}"),
            &rgba,
            GRID,
            GRID,
            crate::texture::TextureOptions {
                format: crate::texture::TextureFormat::Srgb,
                sampler: crate::texture::SamplerDesc::PIXEL,
                mip_levels: Some(1),
            },
        ));
        sprites.push(super::SpriteAsset {
            rgba,
            texture,
            seed: app.sprites.last_seed,
            prompt: prompt.to_string(),
            index,
        });
    }
    app.sprites.replace_sprites(sprites);
    app.sprites.status = StudioStatus::Idle;
    app.sprites.info = None;
    app.dirty = true;
}
