//! The Settings page: the app's own preferences, on a page in the main pane.
//!
//! One left-aligned column of rounded cards on a scrollable page. Cards are
//! immediate-mode surfaces, so their geometry is published before the widgets
//! are built and the scripted self-check can read the real Theme cells.

use super::{App, style};
use crate::ui::Rect;
use crate::ui::widgets::{LabelStyle, headless};

/// Left inset of the content column, matching the scene manager's rows.
const PAD: f32 = 24.0;
/// Widest the column grows: the page is a column of settings, not a table.
const COL_W: f32 = 440.0;
/// Width of the Theme row's three-way selector.
const SEG_W: f32 = 240.0;
/// Total scrollable height of the page.
const CONTENT_H: f32 = 340.0;

/// Which palette the app should use: the Settings page's Theme row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThemeChoice {
    /// Follow the OS appearance reported by the window.
    #[default]
    System,
    Light,
    Dark,
}

impl ThemeChoice {
    /// Every choice, in selector order.
    pub const ALL: [ThemeChoice; 3] = [ThemeChoice::System, ThemeChoice::Light, ThemeChoice::Dark];

    /// Position in [`Self::ALL`], and in the selector's row of segments.
    pub const fn index(self) -> usize {
        match self {
            ThemeChoice::System => 0,
            ThemeChoice::Light => 1,
            ThemeChoice::Dark => 2,
        }
    }

    /// Selector label. Also the widget id, so it must stay unique.
    pub fn label(self) -> &'static str {
        match self {
            ThemeChoice::System => "System",
            ThemeChoice::Light => "Light",
            ThemeChoice::Dark => "Dark",
        }
    }

    /// The palette this choice resolves to. `system_dark` is the OS
    /// preference the window reported.
    pub fn theme(self, system_dark: bool) -> crate::ui::theme::Theme {
        let dark = match self {
            ThemeChoice::Dark => true,
            ThemeChoice::Light => false,
            ThemeChoice::System => system_dark,
        };
        super::style::studio_theme(dark)
    }
}

/// Draw the Settings page into the main pane's content area.
pub fn draw_settings_page(app: &mut App, area: Rect) {
    let theme = app.theme;
    let font = app.font();
    let mut chosen = app.theme_choice.index();

    // Fill behind the rounded card so the 4 corners don't expose the
    // unrendered scene clear colour.
    app.ui.draw_list_mut().rect(area, theme.bg);
    style::panel(&mut app.ui, area, theme, style::CARD_RADIUS);

    let inner = Rect::new(
        area.x + PAD,
        area.y + PAD,
        (area.w - 2.0 * PAD).max(0.0),
        (area.h - PAD).max(0.0),
    );
    let content = app.ui.scroll_begin("settings_page", inner, CONTENT_H);
    let x = content.x;
    let width = content.w.min(COL_W);
    let mut y = content.y;

    // Page header.
    app.ui.label(
        Rect::new(x, y, width, 32.0),
        "Settings",
        LabelStyle::new(font)
            .size(18.0)
            .color(theme.fg)
            .vcenter(true),
    );
    y += 48.0;

    // --- Appearance card ---------------------------------------------------
    let card = Rect::new(x, y, width, 124.0);
    style::tile(&mut app.ui, card, theme);
    app.ui.label(
        Rect::new(card.x + 18.0, card.y + 12.0, card.w - 36.0, 22.0),
        "Appearance",
        LabelStyle::new(font)
            .size(15.0)
            .color(theme.fg)
            .vcenter(true),
    );
    app.ui.label(
        Rect::new(card.x + 18.0, card.y + 46.0, 120.0, 24.0),
        "Theme",
        LabelStyle::new(font)
            .size(13.0)
            .color(theme.muted)
            .vcenter(true),
    );

    let track = Rect::new(card.max().0 - 18.0 - SEG_W, card.y + 46.0, SEG_W, 24.0);
    let labels: [&str; 3] = [
        ThemeChoice::System.label(),
        ThemeChoice::Light.label(),
        ThemeChoice::Dark.label(),
    ];
    let segmented_style = theme.segmented(font);
    if app
        .ui
        .segmented_styled(
            "settings_theme",
            track,
            &labels,
            &mut chosen,
            &segmented_style,
        )
        .is_some()
    {
        // The widget already updates `chosen`; the response is only a signal.
    }
    app.ui.label(
        Rect::new(card.x + 18.0, card.y + 82.0, card.w - 36.0, 18.0),
        "System follows the OS appearance setting.",
        LabelStyle::new(font)
            .size(11.0)
            .color(theme.faint)
            .vcenter(true),
    );
    y = card.max().1 + 16.0;

    // --- About card --------------------------------------------------------
    let about = Rect::new(x, y, width, 86.0);
    style::tile(&mut app.ui, about, theme);
    app.ui.label(
        Rect::new(about.x + 18.0, about.y + 14.0, about.w - 36.0, 22.0),
        "Dream Studio",
        LabelStyle::new(font)
            .size(13.0)
            .color(theme.fg)
            .vcenter(true),
    );
    app.ui.label(
        Rect::new(about.x + 18.0, about.y + 42.0, about.w - 36.0, 18.0),
        "A Rust engine and app framework, built with BedFrame.",
        LabelStyle::new(font)
            .size(11.0)
            .color(theme.muted)
            .vcenter(true),
    );

    app.ui.scroll_end();

    // Publish the real segment rects for the scripted drive phase.
    headless::segmented_cells(
        track,
        ThemeChoice::ALL.len(),
        app.ui.scale(),
        segmented_style.inset,
        &mut app.theme_cells,
    );
    if chosen != app.theme_choice.index() {
        app.set_theme_choice(ThemeChoice::ALL[chosen]);
    }
}
