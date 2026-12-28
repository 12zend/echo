//! The stage in the window.

use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use echo_studio::doc::{Camera, Develop};
use echo_studio::gui::gpu::Raster;
use echo_studio::gui::view::{self, Lens};
use echo_studio::render::develop;
use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Key, PointerButton, Rect, Sense, TextureHandle,
    TextureOptions, Ui, vec2,
};

use super::app::App;
use super::canvas::quiet;
use super::style::{ACCENT, BAD, LIVE};
use crate::player::{self, Look, View};

/// State of the stage in the window.
pub(super) struct StageView {
    pub raster: Option<Raster>,
    /// Picture with its version and development.
    texture: Option<(TextureHandle, u64, Develop)>,
    developing: Option<Receiver<(ColorImage, u64, Develop)>>,
    pub view: View,
    /// Width of the picture, px.
    pub width: usize,
    pub samples: u32,
    /// Newest version of the picture, and since when.
    news: (u64, Instant),
    /// The user looks around on their own.
    pub free: Option<Camera>,
    answer: String,
}

impl StageView {
    pub fn new(raster: Option<Raster>) -> Self {
        Self {
            raster,
            texture: None,
            developing: None,
            view: View::Echo,
            width: 480,
            samples: 4,
            news: (0, Instant::now()),
            free: None,
            answer: String::new(),
        }
    }

    /// Whether the newest picture is on the screen.
    pub fn shown(&self, version: u64) -> bool {
        self.texture.as_ref().is_some_and(|t| t.1 == version)
    }
}

/// Name of a key in the blocks.
fn key_name(k: Key) -> Option<String> {
    Some(match k {
        Key::Space => "space".into(),
        Key::ArrowUp => "up".into(),
        Key::ArrowDown => "down".into(),
        Key::ArrowLeft => "left".into(),
        Key::ArrowRight => "right".into(),
        Key::Enter => "enter".into(),
        k => {
            let n = k.symbol_or_name();
            let c = n
                .chars()
                .next()
                .filter(|c| n.len() == 1 && c.is_ascii_alphanumeric())?;
            c.to_ascii_lowercase().to_string()
        }
    })
}

impl App {
    /// Buttons, picture and what belongs to it.
    pub(super) fn stage(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        let running = self.status.running;
        ui.horizontal(|ui| {
            let go =
                egui::Button::new(egui::RichText::new("▶ 実行").strong().color(Color32::BLACK))
                    .fill(LIVE);
            if ui.add(go).on_hover_text("始めから実行する（⌘R）").clicked() {
                self.run(None);
            }
            let stop = egui::Button::new("■ 止める");
            if ui.add_enabled(running, stop).clicked() {
                self.player.stop();
            }
            let paused = self.status.paused;
            let halt = if paused { "続ける" } else { "一時停止" };
            if ui.add_enabled(running, egui::Button::new(halt)).clicked() {
                self.player.pause(!paused);
            }
            if ui
                .add_enabled(running && paused, egui::Button::new("一コマ"))
                .on_hover_text("一コマだけ進める")
                .clicked()
            {
                self.player.step();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.monospace(format!("{:.2} 秒", self.status.time));
            });
        });
        ui.horizontal(|ui| {
            let v = &mut self.stage.view;
            ui.selectable_value(v, View::Echo, "echo で描く")
                .on_hover_text(
                    "echo の光の計算で描く。動いている間は、一コマ描けるまで舞台の時間が待つ。止まると、大きな絵で細かく描き続ける",
                );
            ui.selectable_value(v, View::Draft, "下書き")
                .on_hover_text("形だけを実時間で描く。炎や雲は箱で示す");
            if self.stage.view == View::Echo {
                let size = [
                    (320, "小さく速く"),
                    (480, "ふつう"),
                    (640, "大きく"),
                    (960, "もっと大きく"),
                    (1280, "細かく"),
                ];
                let name = |w| size.iter().find(|s| s.0 == w).map_or("", |s| s.1);
                egui::ComboBox::from_id_salt("size")
                    .width(90.0)
                    .selected_text(name(self.stage.width))
                    .show_ui(ui, |ui| {
                        for (w, n) in size {
                            ui.selectable_value(&mut self.stage.width, w, format!("{n}（幅 {w}）"));
                        }
                    })
                    .response
                    .on_hover_text("動いている間の絵の大きさ。小さいほど速い");
                egui::ComboBox::from_id_salt("samples")
                    .width(80.0)
                    .selected_text(format!("{} 回", self.stage.samples))
                    .show_ui(ui, |ui| {
                        for n in [1, 2, 4, 16, 64] {
                            ui.selectable_value(
                                &mut self.stage.samples,
                                n,
                                format!("一コマ {n} 回重ね"),
                            );
                        }
                    })
                    .response
                    .on_hover_text(
                        "動いている間、一コマに重ねる回数。多いほどざらつきが減り、遅くなる",
                    );
            }
            if self.stage.free.is_some() && ui.button("カメラを戻す").clicked() {
                self.stage.free = None;
            }
        });
        let doc = self.status.doc.clone();
        let aspect = doc.render.width as f32 / doc.render.height as f32;
        let room = vec2(
            ui.available_width(),
            0.62 * ui.ctx().content_rect().height(),
        );
        let size = if room.x / aspect <= room.y {
            vec2(room.x, room.x / aspect)
        } else {
            vec2(room.y * aspect, room.y)
        };
        let (outer, response) =
            ui.allocate_exact_size(vec2(room.x, size.y), Sense::click_and_drag());
        let rect = Rect::from_center_size(outer.center(), size);
        ui.painter()
            .rect_filled(outer, 4.0, Color32::from_rgb(12, 13, 16));
        let camera = self.stage.free.unwrap_or(doc.camera);
        let height = (self.stage.width as f32 / aspect).round().max(1.0) as usize;
        self.player.look(Look {
            view: self.stage.view,
            size: [self.stage.width, height],
            fine: {
                let w =
                    (size.x * ui.ctx().pixels_per_point()).clamp(self.stage.width as f32, 1280.0);
                [w as usize, (w / aspect).round().max(1.0) as usize]
            },
            samples: self.stage.samples,
            camera: self.stage.free,
        });
        let full = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        match self.stage.view {
            View::Draft => {
                if let (Some(raster), Some(rs)) =
                    (&mut self.stage.raster, frame.wgpu_render_state())
                {
                    let px = ui.ctx().pixels_per_point();
                    let px = [(size.x * px) as u32, (size.y * px) as u32];
                    let id = raster.draw(rs, &doc, &camera, px, None);
                    ui.painter().image(id, rect, full, Color32::WHITE);
                }
            }
            View::Echo => {
                self.develop(ui.ctx());
                if let Some((t, ..)) = &self.stage.texture {
                    ui.painter().image(t.id(), rect, full, Color32::WHITE);
                } else {
                    let text = "最初の絵を計算しています…";
                    ui.painter().text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        text,
                        FontId::proportional(14.0),
                        Color32::GRAY,
                    );
                }
            }
        }
        self.over_picture(ui, rect);
        self.act_on_stage(ui, &response, rect, &camera);
        self.below(ui);
    }

    /// Turns the light of the newest picture into colours, beside the window.
    fn develop(&mut self, ctx: &egui::Context) {
        let s = &mut self.stage;
        if let Some((image, version, d)) = s.developing.as_ref().and_then(|r| r.try_recv().ok()) {
            s.developing = None;
            match &mut s.texture {
                Some(t) => {
                    t.0.set(image, TextureOptions::LINEAR);
                    (t.1, t.2) = (version, d);
                }
                None => {
                    let t = ctx.load_texture("stage", image, TextureOptions::LINEAR);
                    s.texture = Some((t, version, d));
                }
            }
        }
        let (p, d) = (&self.status.picture, self.status.doc.develop);
        let version = self.status.picture_version;
        if s.news.0 != version || !self.status.running {
            s.news = (version, Instant::now());
        }
        if self.status.running {
            ctx.request_repaint_after(Duration::from_millis(500));
        }
        let fresh = s
            .texture
            .as_ref()
            .is_some_and(|t| t.1 == version && t.2 == d);
        if fresh || s.developing.is_some() || p.xyz.is_empty() {
            return;
        }
        let (tx, rx) = channel();
        let (p, ctx) = (p.clone(), ctx.clone());
        std::thread::spawn(move || {
            let rgba = develop::rgba8(&develop::exposed(&p, &d), &d);
            let image = ColorImage::from_rgba_unmultiplied([p.width, p.height], &rgba);
            let _ = tx.send((image, version, d));
            ctx.request_repaint();
        });
        s.developing = Some(rx);
    }

    fn over_picture(&self, ui: &Ui, rect: Rect) {
        let p = ui.painter();
        let line = |at: egui::Pos2, align: Align2, text: String, color: Color32| {
            let g = p.layout(text, FontId::proportional(12.5), color, rect.width() - 24.0);
            let r = align.anchor_size(at, g.size());
            p.rect_filled(r.expand(4.0), 4.0, Color32::from_black_alpha(170));
            p.galley(r.min, g, color);
        };
        let corner = rect.left_top() + vec2(10.0, 10.0);
        if let Some((name, done, all)) = &self.status.taking {
            line(
                corner,
                Align2::LEFT_TOP,
                format!("「{name}」を撮っています… {done} / {all}"),
                ACCENT,
            );
        } else if let Some(e) = &self.status.error {
            line(corner, Align2::LEFT_TOP, format!("描けません: {e}"), BAD);
        } else if self.stage.view == View::Echo {
            let p = &self.status.picture;
            if self.status.running
                && !self.status.paused
                && self.stage.news.1.elapsed() > Duration::from_millis(1500)
            {
                line(
                    corner,
                    Align2::LEFT_TOP,
                    "echo が計算しています…".into(),
                    ACCENT,
                );
            }
            if p.samples > 0 {
                let at = rect.right_bottom() - vec2(8.0, 8.0);
                line(
                    at,
                    Align2::RIGHT_BOTTOM,
                    format!("{} 回", p.samples),
                    Color32::from_gray(190),
                );
            }
        }
    }

    fn act_on_stage(&mut self, ui: &Ui, response: &egui::Response, rect: Rect, camera: &Camera) {
        let ctx = ui.ctx();
        let doc = &self.status.doc;
        let lens = Lens::new(camera, rect);
        if response.contains_pointer() {
            let scroll = ctx.input(|i| i.smooth_scroll_delta().y);
            if scroll != 0.0 {
                let c = self.stage.free.get_or_insert(*camera);
                view::dolly(c, f64::from((-scroll * 0.004).exp()));
            }
        }
        let shift = ctx.input(|i| i.modifiers.shift);
        if response.dragged_by(PointerButton::Middle)
            || response.dragged_by(PointerButton::Secondary) && shift
        {
            let c = self.stage.free.get_or_insert(*camera);
            view::pan(c, response.drag_delta(), rect.width());
        } else if response.dragged_by(PointerButton::Secondary) {
            let c = self.stage.free.get_or_insert(*camera);
            view::orbit(c, response.drag_delta());
        }
        if response.clicked() || response.drag_started() {
            quiet(ctx);
        }
        if response.clicked_by(PointerButton::Primary)
            && let Some(p) = response.interact_pointer_pos()
            && let Some((id, _)) = view::pick(doc, &lens, p)
            && let Some(name) = self.status.names.get(&id).cloned()
        {
            self.player.input(|i| i.clicked.push(name));
        }
        let typing = ctx.text_edit_focused();
        let at = response.hover_pos().map(|p| {
            let q = (p - rect.min) / rect.size();
            [
                f64::from(q.x.clamp(0.0, 1.0)),
                f64::from(q.y.clamp(0.0, 1.0)),
            ]
        });
        let down = response.is_pointer_button_down_on() && ctx.input(|i| i.pointer.primary_down());
        let (held, pressed) = ctx.input(|i| {
            let held = i.keys_down.iter().filter_map(|k| key_name(*k)).collect();
            let new = |e: &egui::Event| match e {
                egui::Event::Key {
                    key,
                    pressed: true,
                    repeat: false,
                    modifiers,
                    ..
                } if !modifiers.command && !modifiers.ctrl => key_name(*key),
                _ => None,
            };
            (held, i.events.iter().filter_map(new).collect::<Vec<_>>())
        });
        let doc = doc.clone();
        self.player.input(|i| {
            if let Some(at) = at {
                i.pointer = player::pointer(&doc, camera, at, down);
            } else {
                i.pointer.down = down;
            }
            if typing {
                i.held.clear();
            } else {
                i.held = held;
                i.pressed.extend(pressed);
            }
        });
    }

    fn below(&mut self, ui: &mut Ui) {
        if !self.status.caption.is_empty() {
            ui.vertical_centered(|ui| {
                ui.label(
                    egui::RichText::new(&self.status.caption)
                        .size(16.0)
                        .strong(),
                );
            });
        }
        if let Some(q) = self.status.question.clone() {
            ui.label(egui::RichText::new(q).strong().color(ACCENT));
            ui.horizontal(|ui| {
                let field = ui.text_edit_singleline(&mut self.stage.answer);
                let enter = field.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                if ui.button("答える").clicked() || enter {
                    self.player.answer(std::mem::take(&mut self.stage.answer));
                }
            });
        }
    }
}
