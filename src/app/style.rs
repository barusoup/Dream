//! Dream Studio's shared visual language.
//!
//! The shell is a set of floating surfaces on a deep canvas rather than a
//! stack of tiled bars: every panel is a rounded card with a soft shadow, and
//! the gaps between them are part of the design. Spacing, radii and the accent
//! live here so the chrome, the dock, the inspector and the pages all agree.

use crate::ui::font::FontId;
use crate::ui::theme::{Metrics, Theme};
use crate::ui::widgets::{ButtonStyle, Ui};
use crate::ui::{Color, Rect};

/// Clear space between the shell and the window edges.
pub(crate) const SHELL_MARGIN: f32 = 12.0;
/// Breathing room between neighbouring shell panels.
pub(crate) const PANEL_GAP: f32 = 10.0;
/// Height of the workspace's tab strip.
pub(crate) const TAB_BAR_H: f32 = 40.0;
/// Inset of the 3D viewport inside the workspace card.
pub(crate) const VIEWPORT_PAD: f32 = 10.0;

/// Corner radius of cards, dialogs and large surfaces.
pub(crate) const CARD_RADIUS: f32 = 14.0;
/// Corner radius of grouped control tiles.
pub(crate) const TILE_RADIUS: f32 = 10.0;

/// The app's palette: the stock BedFrame ramps with larger radii, a roomier
/// spacing scale and a blue accent. Applied everywhere the theme is rebuilt,
/// so switching System/Light/Dark keeps the same visual language.
pub(crate) fn studio_theme(dark: bool) -> Theme {
    let base = if dark {
        Theme::dark_theme()
    } else {
        Theme::light()
    };
    let metrics = Metrics {
        radius: TILE_RADIUS,
        radius_lg: CARD_RADIUS,
        gap: PANEL_GAP,
        pad: 16.0,
        titlebar_h: 44.0,
        toolbar_h: 52.0,
        rail_w: 64.0,
        inspector_w: 272.0,
        ..base.metrics
    };
    let (accent, on_accent) = if dark {
        (Color::hex(0x7aa2ff), Color::hex(0x0b1220))
    } else {
        (Color::hex(0x2f6fed), Color::WHITE)
    };
    base.with_metrics(metrics).with_accent(accent, on_accent)
}

/// Fill everything outside the 3D viewport with the shell colour.
///
/// The compositor puts the scene pass *under* the UI frame, so a single
/// full-screen fill would hide it. Four rects around the viewport leave the
/// scene visible while giving the floating panels a consistent backdrop.
pub(crate) fn shell_background(ui: &mut Ui, screen: (f32, f32), viewport: Rect, theme: Theme) {
    let draw = ui.draw_list_mut();
    let bg = theme.bg;
    draw.rect(Rect::new(0.0, 0.0, screen.0, viewport.y), bg);
    draw.rect(
        Rect::new(
            0.0,
            viewport.max().1,
            screen.0,
            (screen.1 - viewport.max().1).max(0.0),
        ),
        bg,
    );
    draw.rect(Rect::new(0.0, viewport.y, viewport.x, viewport.h), bg);
    draw.rect(
        Rect::new(
            viewport.max().0,
            viewport.y,
            (screen.0 - viewport.max().0).max(0.0),
            viewport.h,
        ),
        bg,
    );
}

/// A floating panel: rounded fill.
pub(crate) fn panel(ui: &mut Ui, rect: Rect, theme: Theme, radius: f32) {
    ui.draw_list_mut().round_rect(rect, radius, theme.g1);
}

/// A grouped control tile inside a panel.
pub(crate) fn tile(ui: &mut Ui, rect: Rect, theme: Theme) {
    ui.draw_list_mut().round_rect(rect, TILE_RADIUS, theme.g2);
}

/// A small status pill (dot + tinted surface), used for chips and badges.
pub(crate) fn pill(ui: &mut Ui, rect: Rect, fill: Color) {
    ui.draw_list_mut().round_rect(rect, rect.h * 0.5, fill);
}

/// Style for a navigation dock button. The active button is an accent pill,
/// the others are transparent until hovered.
pub(crate) fn nav_button(theme: Theme, font: FontId, active: bool, disabled: bool) -> ButtonStyle {
    let mut style = theme.icon_button(font);
    style.normal = if active {
        theme.accent
    } else {
        Color::TRANSPARENT
    };
    style.hover = if active { theme.accent } else { theme.g2 };
    style.pressed = if active { theme.accent } else { theme.g3 };
    // `icon_button` paints a latched ("on") button with `style.text` as its
    // fill and `style.on_icon` as its glyph, so those two carry the accent.
    style.text = if active { theme.accent } else { theme.muted };
    style.on_icon = theme.accent_text;
    style.text_hover = if active { theme.accent } else { theme.fg };
    style.text_disabled = theme.faint;
    style.corner_radius = TILE_RADIUS;
    style.disabled = disabled;
    style
}
