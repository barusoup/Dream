//! The right-hand inspector: the editor's own render and AA settings.
//!
//! One column of rounded control tiles inside a floating card. Groups are
//! separated by space, not hairlines, and every label is centred with the
//! font's real metrics rather than a hand-tuned offset.

use super::{App, style};
use crate::ui::Rect;
use crate::ui::font::Align;
use crate::ui::widgets::LabelStyle;

/// Total scrollable inspector height.
const CONTENT_H: f32 = 180.0;
/// Height of the render section: header plus body.
const RENDER_H: f32 = 172.0;
/// Height of a labelled row.
const ROW_H: f32 = 28.0;

/// Centre a single-line label in `rect`.
fn row_label(app: &mut App, rect: Rect, text: &str, color: crate::ui::Color, size: f32) {
    app.ui.label(
        rect,
        text,
        LabelStyle::new(app.font())
            .size(size)
            .color(color)
            .vcenter(true),
    );
}

pub fn inspector(app: &mut App) {
    let panel = app.layout.inspector;
    let theme = app.theme;
    let m = theme.metrics;
    style::panel(&mut app.ui, panel, theme, style::CARD_RADIUS);

    let x = panel.x + m.pad;
    let width = panel.w - 2.0 * m.pad;
    let inner = Rect::new(x, panel.y + m.pad, width, panel.h - 2.0 * m.pad);
    let content = app.ui.scroll_begin("inspector", inner, CONTENT_H);
    let top = content.y;

    let mut open = app.inspector.render_open;
    render_section(app, x, width, top, &mut open);
    app.inspector.render_open = open;

    app.ui.scroll_end();
}

/// A section header with a chevron. Returns the body rect and whether the body
/// is currently drawn behind a clip (which the caller pops with
/// [`crate::ui::widgets::Ui::collapsible_end`]).
fn section(app: &mut App, top: f32, height: f32, open: &mut bool, title: &str) -> (Rect, bool) {
    let panel = app.layout.inspector;
    let m = app.theme.metrics;
    let x = panel.x + m.pad;
    let width = panel.w - 2.0 * m.pad;
    let rect = Rect::new(x, top, width, height);
    app.ui.collapsible(title, rect, open, app.font())
}

fn render_section(app: &mut App, x: f32, width: f32, top: f32, open: &mut bool) {
    let (body, clipped) = section(app, top, RENDER_H, open, "Render");
    if !clipped {
        return;
    }
    // While the section animates shut it is still drawn, but it stops taking
    // input: a control you cannot see must not be clickable.
    let live = *open;
    let theme = app.theme;
    let font = app.font();
    let mut y = body.y + 2.0;

    // Anti-aliasing (FSR 3.1) toggle, on its own tile.
    let aa_tile = Rect::new(x, y, width, 44.0);
    style::tile(&mut app.ui, aa_tile, theme);
    row_label(
        app,
        Rect::new(x + 12.0, y + 8.0, 104.0, ROW_H),
        "FSR 3.1",
        theme.fg,
        13.0,
    );
    let mut aa = app.settings.antialias;
    let toggled = app
        .ui
        .switch(
            "aa",
            Rect::new(aa_tile.max().0 - 68.0, y + 11.0, 56.0, 22.0),
            &mut aa,
            theme.button(font),
        )
        .clicked;
    if toggled && live {
        app.toggle_antialias();
    }
    y += 54.0;

    // Sharpness: a taller tile with a caption, a value and the slider.
    let sharp_tile = Rect::new(x, y, width, 70.0);
    style::tile(&mut app.ui, sharp_tile, theme);
    row_label(
        app,
        Rect::new(x + 12.0, y + 8.0, 112.0, 16.0),
        "Sharpness",
        theme.muted,
        12.0,
    );
    app.ui.label(
        Rect::new(sharp_tile.max().0 - 60.0, y + 8.0, 48.0, 16.0),
        &format!("{:.0}%", app.settings.sharpness * 100.0),
        LabelStyle::new(font)
            .size(12.0)
            .color(theme.fg)
            .align(Align::Right)
            .vcenter(true),
    );
    let slider = Rect::new(x + 12.0, y + 34.0, width - 24.0, 20.0);
    // Published so shortcuts and tests key off the real geometry.
    app.sharpness_rect = slider;
    let mut sharpness = app.settings.sharpness;
    let held = app
        .ui
        .slider(
            "sharpness",
            slider,
            &mut sharpness,
            0.0..=1.0,
            theme.slider(font),
        )
        .held;
    if held && live {
        app.settings.sharpness = sharpness;
        app.dirty = true;
    }
    app.ui.collapsible_end();
}
