//! The window.

mod app;
mod canvas;
mod layout;
mod stage_view;
mod style;

use std::path::PathBuf;

use eframe::egui;

/// What to do with the window beyond showing it.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Project to open.
    pub file: Option<PathBuf>,
    /// Picture of the window to write; the window closes afterwards.
    pub picture: Option<PathBuf>,
    /// Seconds before the picture.
    pub seconds: f64,
    /// Runs the program at once.
    pub play: bool,
}

/// Opens the window.
///
/// # Errors
/// Fails when there is no screen or no graphics.
pub fn run(o: Options) -> Result<(), String> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("echo-ide")
        .with_inner_size([1480.0, 920.0])
        .with_min_inner_size([1040.0, 620.0])
        .with_drag_and_drop(true);
    if o.picture.is_some() {
        // A window that others cover is not drawn on some systems, so there would be no picture.
        viewport = viewport.with_always_on_top().with_active(false);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..eframe::NativeOptions::default()
    };
    let probe = o.picture.map(|path| app::Probe {
        path,
        seconds: o.seconds,
        play: o.play,
    });
    eframe::run_native(
        "echo-ide",
        options,
        Box::new(move |cc| Ok(Box::new(app::App::new(cc, o.file.as_deref(), probe)))),
    )
    .map_err(|e| format!("画面を開けません: {e}"))
}
