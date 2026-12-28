//! The window.

mod app;
pub mod gpu;
mod panels;
pub mod view;

use std::path::PathBuf;

use eframe::egui;

/// Opens the window, with a project or a model.
pub fn run(file: Option<PathBuf>) -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("echo studio")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 600.0])
            .with_drag_and_drop(true),
        ..eframe::NativeOptions::default()
    };
    eframe::run_native(
        "echo studio",
        options,
        Box::new(move |cc| Ok(Box::new(app::App::new(cc, file)?))),
    )
    .map_err(|e| format!("画面を開けません: {e}"))
}

/// Colours and spacing.
fn style(ctx: &egui::Context) {
    use egui::{Color32, CornerRadius, Stroke};
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|s| {
        let v = &mut s.visuals;
        let grey = Color32::from_gray;
        v.panel_fill = Color32::from_rgb(30, 31, 34);
        v.window_fill = Color32::from_rgb(36, 37, 41);
        v.extreme_bg_color = Color32::from_rgb(20, 21, 23);
        v.faint_bg_color = Color32::from_rgb(35, 36, 40);
        v.selection.bg_fill = Color32::from_rgb(176, 96, 24);
        v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
        v.hyperlink_color = ACCENT;
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, Color32::from_rgb(48, 50, 55));
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, grey(200));
        v.widgets.inactive.weak_bg_fill = Color32::from_rgb(52, 54, 60);
        v.widgets.inactive.bg_fill = Color32::from_rgb(52, 54, 60);
        v.widgets.inactive.fg_stroke = Stroke::new(1.0, grey(215));
        v.widgets.hovered.weak_bg_fill = Color32::from_rgb(66, 69, 77);
        v.widgets.hovered.bg_fill = Color32::from_rgb(66, 69, 77);
        for w in [
            &mut v.widgets.inactive,
            &mut v.widgets.hovered,
            &mut v.widgets.active,
            &mut v.widgets.open,
            &mut v.widgets.noninteractive,
        ] {
            w.corner_radius = CornerRadius::same(4);
        }
        if let Some(f) = s.text_styles.get_mut(&egui::TextStyle::Small) {
            f.size = 11.0;
        }
        s.spacing.item_spacing = egui::vec2(6.0, 5.0);
        s.spacing.button_padding = egui::vec2(8.0, 3.0);
        s.spacing.interact_size.y = 22.0;
    });
}

/// Orange of the selection.
const ACCENT: egui::Color32 = egui::Color32::from_rgb(255, 158, 51);
