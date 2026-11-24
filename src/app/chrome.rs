//! The app shell: floating window bar, toolbar, navigation dock and menu.
//!
//! Chrome is built from rounded surfaces with soft shadows and generous
//! spacing. Every interactive rect stays where the input and scripted
//! self-check expect it; only the paint around it changed.

use super::{App, ResizeEdge, WindowCommand, WindowCursor, main_pane, style};
use crate::ui::Rect;
use crate::ui::icons::Icon;
use crate::ui::widgets::{ButtonStyle, MenuItem, MenuStyle};

/// Icon size inside a toolbar button, in pixels (a pre-baked size).
const ICON: u32 = 20;
/// Caption glyph raster size (ink-fit normalises the three glyphs).
const CAPTION_ICON: u32 = 16;
/// Width of a caption slot in the custom window bar. Kept stable: the
/// scripted glyph check samples these slots.
pub const CAPTION_W: f32 = 46.0;
/// Side of a rounded caption button inside its slot.
const CAPTION_BUTTON: f32 = 34.0;

/// The rail settings button's rect (the scripted selfcheck keys off it).
pub fn settings_button_rect(app: &App) -> Rect {
    rail_button_rect(app, 2)
}

/// The rail Assets button's rect.
pub fn assets_button_rect(app: &App) -> Rect {
    rail_button_rect(app, 1)
}

/// One navigation slot in the left dock, top to bottom.
fn rail_button_rect(app: &App, index: usize) -> Rect {
    let rect = app.layout.rail;
    let side = app.theme.metrics.button;
    let x = rect.x + (rect.w - side) * 0.5;
    let y = rect.y + 14.0 + index as f32 * (side + 10.0);
    Rect::new(x, y, side, side)
}

/// The debug-scene boot button rect on the scene management page.
pub fn debug_button_rect(app: &App) -> Rect {
    main_pane::debug_button_rect(app)
}

/// A caption button's rounded rect, centred in its (stable) slot.
fn caption_button_rect(bar: Rect, slot_x: f32) -> Rect {
    Rect::new(
        slot_x + (CAPTION_W - CAPTION_BUTTON) * 0.5,
        bar.center().1 - CAPTION_BUTTON * 0.5,
        CAPTION_BUTTON,
        CAPTION_BUTTON,
    )
}

/// The top bar: a floating drag-safe surface that hosts the window controls.
pub fn toolbar(app: &mut App) {
    let rect = app.layout.toolbar;
    let theme = app.theme;
    style::panel(&mut app.ui, rect, theme, style::CARD_RADIUS);
}

/// The left dock: navigation buttons in a floating rail.
pub fn rail(app: &mut App) {
    let rect = app.layout.rail;
    let theme = app.theme;
    let font = app.font();
    style::panel(&mut app.ui, rect, theme, style::CARD_RADIUS);

    let side = theme.metrics.button;
    let x = rect.x + (rect.w - side) * 0.5;
    let mut y = rect.y + 14.0;

    let scenes = app.main_pane_page == main_pane::MainPanePage::SceneManager;
    if app
        .ui
        .icon_button(
            "nav-scenes",
            Rect::new(x, y, side, side),
            Icon::Grid,
            style::nav_button(theme, font, scenes, false),
            scenes,
            None,
            ICON,
        )
        .clicked
    {
        app.show_scene_manager();
    }
    y += side + 10.0;

    let assets = app.main_pane_page == main_pane::MainPanePage::Assets;
    if app
        .ui
        .icon_button(
            "nav-assets",
            Rect::new(x, y, side, side),
            Icon::Image,
            style::nav_button(theme, font, assets, false),
            assets,
            None,
            ICON,
        )
        .clicked
    {
        app.show_assets();
    }
    y += side + 10.0;

    let settings = app.main_pane_page == main_pane::MainPanePage::Settings;
    if app
        .ui
        .icon_button(
            "nav-settings",
            Rect::new(x, y, side, side),
            Icon::Settings,
            style::nav_button(theme, font, settings, false),
            settings,
            None,
            ICON,
        )
        .clicked
    {
        if settings {
            app.close_settings();
        } else {
            app.show_page(main_pane::MainPanePage::Settings);
        }
    }
}

// --- Viewport context menu -------------------------------------------------

/// Rows of the viewport context menu, top to bottom. The menu only opens on
/// the viewport page, so every row is an action on the view itself; scene
/// management and page navigation live on the scene manager page.
fn menu_items() -> &'static [MenuItem] {
    static ITEMS: std::sync::LazyLock<[MenuItem; 2]> = std::sync::LazyLock::new(|| {
        [
            MenuItem::new("Reset camera"),
            MenuItem::new("Capture frame"),
        ]
    });
    ITEMS.as_slice()
}

/// The menu surface: a rounded, shadowed card with no outline.
fn menu_style(app: &App) -> MenuStyle {
    MenuStyle {
        border: crate::ui::Color::TRANSPARENT,
        ..app.theme.menu(app.font())
    }
}

/// The popup's rect for this frame, or `None` while it is closed. The app
/// confines pointer input to this rect before drawing anything else, so
/// nothing behind the menu can be clicked through it.
pub fn context_menu_rect(app: &App) -> Option<Rect> {
    if !app.menu_open || app.main_pane_page != main_pane::MainPanePage::Viewport {
        return None;
    }
    let items = menu_items();
    let style = menu_style(app);
    // A little slack for the popup's slide-in offset.
    Some(
        app.ui
            .context_menu_rect(app.menu_at, items, &style)
            .expand(12.0),
    )
}

/// Draw the viewport context menu and run the chosen row.
///
/// Called every frame: while the menu is animating shut it is still drawn (the
/// widget owns that motion), and it is a no-op once fully closed.
pub fn context_menu(app: &mut App) {
    // The menu belongs to the viewport page; if the page changed while it was
    // open (key shortcuts still reach the app with the menu up), the latch is
    // stale and dropped rather than drawn over the wrong page.
    if app.main_pane_page != main_pane::MainPanePage::Viewport {
        app.menu_open = false;
        return;
    }
    let items = menu_items();
    let style = menu_style(app);
    let at = app.menu_at;
    let mut open = app.menu_open;
    let mut focus = app.menu_focus;
    let chosen = app
        .ui
        .context_menu("viewport-menu", &mut open, at, items, &mut focus, style);
    app.menu_focus = focus;
    // The widget clears the latch when the pointer clicks away or Escape is
    // pressed; it then keeps drawing the exit for a few frames.
    app.menu_open = open;
    if let Some(index) = chosen {
        match index {
            0 => app.reset_camera(),
            1 => app.capture_png(),
            _ => {}
        }
    }
}

// --- Window bar ------------------------------------------------------------

/// The custom window bar: drawn after the panels so it floats above them.
/// Dragging it moves the window (borderless: there is no OS chrome), and the
/// right cluster holds three rounded caption buttons.
pub fn window_bar(app: &mut App) {
    let rect = app.layout.titlebar;
    let theme = app.theme;
    let font = app.font();

    // Caption slots, top to bottom: minimize, maximize/restore, close.
    let close_slot = rect.max().0 - CAPTION_W;
    let max_slot = close_slot - CAPTION_W;
    let min_slot = max_slot - CAPTION_W;
    let min_rect = caption_button_rect(rect, min_slot);
    let max_rect = caption_button_rect(rect, max_slot);
    let close_rect = caption_button_rect(rect, close_slot);

    // A single soft pill anchors the cluster without spanning the window.
    let cluster = Rect::new(
        min_rect.x - 6.0,
        rect.y + 4.0,
        CAPTION_W * 3.0 - (CAPTION_W - CAPTION_BUTTON) + 12.0,
        rect.h - 8.0,
    );
    app.ui.draw_list_mut().round_rect(cluster, 12.0, theme.g1);

    let mut caption = style::nav_button(theme, font, false, false);
    caption.hover = theme.g3;
    caption.pressed = theme.pressed;
    caption.text = theme.muted;
    caption.text_hover = theme.fg;
    caption.corner_radius = 10.0;
    let close_style = ButtonStyle {
        hover: theme.danger,
        pressed: theme.danger,
        text_hover: crate::ui::Color::WHITE,
        ..caption
    };

    if app
        .ui
        .icon_button(
            "win-min",
            min_rect,
            Icon::Minus,
            caption,
            false,
            None,
            CAPTION_ICON,
        )
        .clicked
    {
        app.window_commands.push(WindowCommand::Minimize);
    }
    let max_icon = if app.window_maximized {
        Icon::Restore
    } else {
        Icon::Maximize
    };
    if app
        .ui
        .icon_button(
            "win-max",
            max_rect,
            max_icon,
            caption,
            false,
            None,
            CAPTION_ICON,
        )
        .clicked
    {
        app.window_commands.push(WindowCommand::ToggleMaximize);
    }
    if app
        .ui
        .icon_button(
            "win-close",
            close_rect,
            Icon::Close,
            close_style,
            false,
            None,
            CAPTION_ICON,
        )
        .clicked
    {
        app.window_commands.push(WindowCommand::Close);
    }

    // Drag the window by the bar's empty area.
    let on_caption = [min_rect, max_rect, close_rect]
        .iter()
        .any(|r| r.contains(app.mouse));
    let input = app.ui.input();
    let pressed = input.mouse_pressed;
    let held = input.mouse_down;
    if !on_caption && rect.contains(app.mouse) && pressed {
        app.titlebar_drag = true;
        app.window_commands.push(WindowCommand::Move);
    }
    if !held {
        app.titlebar_drag = false;
    }
    app.window_commands
        .push(WindowCommand::SetCursor(cursor_for(app)));
}

/// Cursor affordance for the resize frame / title bar.
fn cursor_for(app: &App) -> WindowCursor {
    if app.layout.titlebar.contains(app.mouse) {
        return WindowCursor::Default;
    }
    let (w, h) = app.screen;
    let frame = 6.0;
    let (x, y) = app.mouse;
    let left = x < frame;
    let right = x > w - frame;
    let top = y < frame;
    let bottom = y > h - frame;
    match (left || right, top || bottom) {
        (true, true) => {
            if (left && top) || (right && bottom) {
                WindowCursor::ResizeDiagonal
            } else {
                WindowCursor::ResizeDiagonalAnti
            }
        }
        (true, false) => WindowCursor::ResizeHorizontal,
        (false, true) => WindowCursor::ResizeVertical,
        (false, false) => WindowCursor::Default,
    }
}

/// The resize edge under the pointer, if any (also hit-tests corners).
pub fn resize_edge_under(app: &App) -> Option<ResizeEdge> {
    let (w, h) = app.screen;
    let frame = 6.0;
    let corner = 14.0;
    let (x, y) = app.mouse;
    let left = x < frame;
    let right = x > w - frame;
    let top = y < frame;
    let bottom = y > h - frame;
    let near_corner = (x < corner || x > w - corner) && (y < corner || y > h - corner);
    if near_corner {
        let leftish = x < w * 0.5;
        let topish = y < h * 0.5;
        return Some(match (leftish, topish) {
            (true, true) => ResizeEdge::TopLeft,
            (false, true) => ResizeEdge::TopRight,
            (true, false) => ResizeEdge::BottomLeft,
            (false, false) => ResizeEdge::BottomRight,
        });
    }
    if left {
        Some(ResizeEdge::Left)
    } else if right {
        Some(ResizeEdge::Right)
    } else if top {
        Some(ResizeEdge::Top)
    } else if bottom {
        Some(ResizeEdge::Bottom)
    } else {
        None
    }
}
