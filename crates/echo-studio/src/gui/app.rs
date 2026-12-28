//! Application state and the central view.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};

use eframe::egui::{
    self, Align2, Color32, ColorImage, Context, FontId, Key, KeyboardShortcut, Modifiers,
    PointerButton, Pos2, Rect, Sense, Stroke, TextureHandle, TextureOptions, Ui, pos2, vec2,
};
use glam::DVec3;

use super::ACCENT;
use super::gpu::Raster;
use super::view::{self, Action, Lens, Tool};
use crate::doc::{
    Camera, Develop, Document, EmissionColor, History, Lamp, LampShape, Note, ObjectKind, Transform,
};
use crate::import::{self, Imported};
use crate::render::engine::{Engine, Job, Picture};
use crate::{project, render};

/// What the central area shows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    /// Working view.
    Place,
    /// Path-traced view, refined while nothing changes.
    Live,
    /// Final picture.
    Final,
}

/// Page of the right panel.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Page {
    Object,
    Material,
    Sky,
    Camera,
    Output,
}

enum Loaded {
    Model(Result<Box<Imported>, String>, PathBuf, DVec3),
    Project(Result<Box<Document>, String>, PathBuf),
}

/// Work postponed until the question about unsaved changes is answered.
#[derive(Clone)]
pub(super) enum After {
    New,
    Open(PathBuf),
    Quit,
}

/// Report shown after an import.
pub(super) struct Report {
    pub object: u64,
    pub file: String,
    pub notes: Vec<Note>,
}

pub(super) struct App {
    pub doc: Document,
    pub history: History,
    /// State before the edit in progress.
    before: Option<Document>,
    pub path: Option<PathBuf>,
    saved: Document,
    pub selected: Option<u64>,
    /// Selected part of the selected object.
    pub part: usize,
    pub page: Page,
    pub mode: Mode,
    /// The view moves on its own instead of the document's camera.
    pub free: Option<Camera>,
    pub tool: Tool,
    action: Option<Action>,
    pub report: Option<Report>,
    pub message: Option<(String, bool)>,
    pub ask: Option<After>,
    quit: bool,
    raster: Option<Raster>,
    engine: Engine,
    pub picture: Picture,
    /// Texture of the picture, with the version and settings it was developed for.
    texture: Option<(TextureHandle, u64, Develop)>,
    /// Development under way beside the window: the removal of grain takes longer than a frame.
    developing: Option<Receiver<(ColorImage, u64, Develop)>>,
    /// What the live view is rendering.
    live: Option<(Document, Camera, (usize, usize))>,
    tx: Sender<Loaded>,
    rx: Receiver<Loaded>,
    pub loading: usize,
    ctx: Context,
}

impl App {
    pub fn new(cc: &eframe::CreationContext, file: Option<PathBuf>) -> Result<Self, String> {
        super::style(&cc.egui_ctx);
        let ctx = cc.egui_ctx.clone();
        let (tx, rx) = channel();
        let doc = Document::default();
        crate::phenomena::on_change({
            let ctx = ctx.clone();
            move || ctx.request_repaint()
        });
        let mut app = Self {
            saved: doc.clone(),
            doc,
            history: History::default(),
            before: None,
            path: None,
            selected: None,
            part: 0,
            page: Page::Object,
            mode: Mode::Place,
            free: None,
            tool: Tool::Move,
            action: None,
            report: None,
            message: None,
            ask: None,
            quit: false,
            raster: cc.wgpu_render_state.as_ref().map(Raster::new),
            engine: Engine::new({
                let ctx = ctx.clone();
                move || ctx.request_repaint()
            }),
            picture: Picture::default(),
            texture: None,
            developing: None,
            live: None,
            tx,
            rx,
            loading: 0,
            ctx,
        };
        if let Some(f) = file {
            app.open_any(&f, DVec3::ZERO);
        }
        Ok(app)
    }

    pub fn error(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), true));
    }

    pub fn say(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), false));
    }

    pub fn dirty(&self) -> bool {
        self.doc != self.saved
    }

    // Files.

    fn open_any(&mut self, path: &Path, at: DVec3) {
        let (tx, ctx, path) = (self.tx.clone(), self.ctx.clone(), path.to_owned());
        self.loading += 1;
        std::thread::spawn(move || {
            // A broken file must end in a message, not in a load that never finishes.
            let guard = |f: &dyn Fn() -> Loaded| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| {
                    Loaded::Model(
                        Err("読み込み中に内部エラーが起きました".into()),
                        path.clone(),
                        at,
                    )
                })
            };
            let r = guard(&|| {
                if path.extension().is_some_and(|e| e == "echostudio") {
                    Loaded::Project(project::load(&path).map(Box::new), path.clone())
                } else {
                    Loaded::Model(import::load(&path).map(Box::new), path.clone(), at)
                }
            });
            let _ = tx.send(r);
            ctx.request_repaint();
        });
    }

    fn receive(&mut self) {
        while let Ok(l) = self.rx.try_recv() {
            self.loading -= 1;
            match l {
                Loaded::Model(Ok(m), path, at) => self.place(*m, &path, at),
                Loaded::Project(Ok(d), path) => {
                    self.reset(*d);
                    self.path = Some(path);
                }
                Loaded::Model(Err(e), path, _) | Loaded::Project(Err(e), path) => {
                    let name = path.file_name().unwrap_or_default().to_string_lossy();
                    self.error(format!("{name}: {e}"));
                }
            }
        }
    }

    fn place(&mut self, m: Imported, path: &Path, at: DVec3) {
        let first = self.doc.objects.is_empty();
        let framed = m.camera.is_some();
        let notes = m.notes.clone();
        let t = Transform {
            position: at,
            ..Transform::default()
        };
        self.history.push(self.doc.clone());
        let id = import::insert(&mut self.doc, m, t)[0];
        if first && !framed {
            view::frame(&mut self.doc, id);
        }
        self.selected = Some(id);
        self.part = 0;
        self.page = Page::Object;
        self.report = Some(Report {
            object: id,
            file: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            notes,
        });
    }

    fn reset(&mut self, doc: Document) {
        self.engine.stop();
        self.saved = doc.clone();
        self.doc = doc;
        self.history = History::default();
        self.before = None;
        self.path = None;
        self.selected = None;
        self.free = None;
        self.live = None;
        self.report = None;
        self.mode = Mode::Place;
    }

    /// Runs `what`, after asking when there are unsaved changes.
    pub fn leave(&mut self, what: After) {
        if self.dirty() {
            self.ask = Some(what);
        } else {
            self.go(what);
        }
    }

    pub fn go(&mut self, what: After) {
        match what {
            After::New => self.reset(Document::default()),
            After::Open(p) => self.open_any(&p, DVec3::ZERO),
            After::Quit => {
                self.quit = true;
                self.ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    pub fn choose_project(&mut self) {
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("echo studio", &["echostudio"])
            .pick_file()
        {
            self.leave(After::Open(p));
        }
    }

    pub fn choose_models(&mut self) {
        for p in rfd::FileDialog::new()
            .add_filter(
                "モデル (glb, gltf, obj, usda)",
                &["glb", "gltf", "obj", "usda", "usd"],
            )
            .pick_files()
            .unwrap_or_default()
        {
            self.open_any(&p, DVec3::ZERO);
        }
    }

    /// Saves; returns whether the document is on disk.
    pub fn save(&mut self, ask: bool) -> bool {
        let path = match (&self.path, ask) {
            (Some(p), false) => p.clone(),
            _ => {
                let Some(p) = rfd::FileDialog::new()
                    .add_filter("echo studio", &["echostudio"])
                    .set_file_name("無題.echostudio")
                    .save_file()
                else {
                    return false;
                };
                p
            }
        };
        let mut packed = self.doc.clone();
        packed.compact();
        match project::save(&packed, &path) {
            Ok(()) => {
                self.saved = self.doc.clone();
                self.say(format!("保存しました: {}", path.display()));
                self.path = Some(path);
                true
            }
            Err(e) => {
                self.error(e);
                false
            }
        }
    }

    pub fn save_picture(&mut self) {
        if self.picture.xyz.is_empty() {
            return self.error("まだ画像がありません");
        }
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("PNG (16 bit)", &["png"])
            .add_filter("OpenEXR (線形)", &["exr"])
            .set_file_name("echo.png")
            .save_file()
        {
            match render::save_image(&self.picture, &self.doc.develop, &p) {
                Ok(()) => self.say(format!("画像を保存しました: {}", p.display())),
                Err(e) => self.error(e),
            }
        }
    }

    // Edits.

    pub fn undo(&mut self) {
        self.history.undo(&mut self.doc);
        self.after_history();
    }

    pub fn redo(&mut self) {
        self.history.redo(&mut self.doc);
        self.after_history();
    }

    fn after_history(&mut self) {
        self.action = None;
        self.before = None;
        if self
            .selected
            .is_some_and(|id| self.doc.object(id).is_none())
        {
            self.selected = None;
        }
    }

    pub fn delete(&mut self) {
        if let Some(id) = self.selected.take() {
            self.doc.objects.retain(|o| o.id != id);
        }
    }

    pub fn duplicate(&mut self) {
        let Some(o) = self.selected.and_then(|id| self.doc.object(id)).cloned() else {
            return;
        };
        let mut t = o.transform;
        let width = self
            .doc
            .world_bounds(&o)
            .map_or(0.5, |b| (b[1].x - b[0].x).max(0.05));
        t.position.x += width * 1.1;
        self.selected = Some(self.doc.add(format!("{} の複製", o.name), t, o.kind));
    }

    pub fn add_lamp(&mut self, shape: LampShape) {
        let (name, lumens) = match shape {
            LampShape::Panel(_) => ("面の照明", 4000.0),
            LampShape::Ball(_) => ("球の照明", 800.0),
        };
        let t = Transform {
            position: self.view().target + DVec3::Y * 1.5,
            ..Transform::default()
        };
        let lamp = Lamp {
            shape,
            lumens,
            color: EmissionColor::Blackbody(4000.0),
        };
        self.selected = Some(self.doc.add(name, t, ObjectKind::Lamp(lamp)));
        self.page = Page::Object;
    }

    /// Adds a phenomenon. The first object of a document also sets camera and light.
    pub fn add_phenomenon(&mut self, p: &echo_phenomena::Phenomenon) {
        let first = self.doc.objects.is_empty();
        let v = self.view().target;
        let t = Transform {
            position: if first {
                DVec3::ZERO
            } else {
                DVec3::new(v.x, 0.0, v.z)
            },
            ..Transform::default()
        };
        let kind = ObjectKind::Phenomenon(crate::phenomena::Use {
            id: p.id.into(),
            inputs: std::collections::BTreeMap::new(),
            time: 0.5 * p.duration.unwrap_or(0.0),
        });
        let id = self.doc.add(p.label, t, kind);
        if first {
            self.doc.show(id);
        }
        self.selected = Some(id);
        self.page = Page::Object;
    }

    /// Camera of the view.
    pub fn view(&self) -> Camera {
        self.free.unwrap_or(self.doc.camera)
    }

    fn view_mut(&mut self) -> &mut Camera {
        self.free.as_mut().unwrap_or(&mut self.doc.camera)
    }

    pub fn frame_selection(&mut self) {
        let bounds = |o| self.doc.world_bounds(o);
        let b = match self.selected.and_then(|id| self.doc.object(id)) {
            Some(o) => bounds(o),
            None => self
                .doc
                .objects
                .iter()
                .filter_map(bounds)
                .reduce(|a, b| [a[0].min(b[0]), a[1].max(b[1])]),
        };
        let aspect = f64::from(self.doc.render.width) / f64::from(self.doc.render.height);
        if let Some(b) = b {
            view::frame_box(self.view_mut(), b, aspect);
        }
    }

    pub fn start_final(&mut self) {
        self.mode = Mode::Final;
        self.live = None;
        self.picture = Picture::default();
        self.texture = None;
        self.engine.start(Job {
            doc: Arc::new(self.doc.clone()),
            camera: self.doc.camera,
            size: (
                self.doc.render.width as usize,
                self.doc.render.height as usize,
            ),
            spp: self.doc.render.spp,
            interactive: false,
            coarse: false,
        });
    }

    pub fn stop(&mut self) {
        self.engine.stop();
    }

    pub fn set_mode(&mut self, mode: Mode) {
        if mode != self.mode {
            self.engine.stop();
            self.live = None;
            self.mode = mode;
        }
    }

    fn shortcuts(&mut self, ctx: &Context) {
        let hit = |m, k| ctx.input_mut(|i| i.consume_shortcut(&KeyboardShortcut::new(m, k)));
        let cmd = Modifiers::COMMAND;
        let shift = cmd | Modifiers::SHIFT;
        if hit(shift, Key::S) {
            self.save(true);
        } else if hit(cmd, Key::S) {
            self.save(false);
        } else if hit(cmd, Key::O) {
            self.choose_project();
        } else if hit(cmd, Key::I) {
            self.choose_models();
        } else if hit(cmd, Key::N) {
            self.leave(After::New);
        }
        if ctx.text_edit_focused() {
            return;
        }
        if hit(shift, Key::Z) {
            self.redo();
        } else if hit(cmd, Key::Z) {
            self.undo();
        } else if hit(cmd, Key::D) {
            self.duplicate();
        }
        let none = Modifiers::NONE;
        if self.action.is_some() {
            return;
        }
        if hit(none, Key::Delete) || hit(none, Key::Backspace) || hit(none, Key::X) {
            self.delete();
        } else if hit(none, Key::F) {
            self.frame_selection();
        } else if hit(none, Key::Num1) {
            self.set_mode(Mode::Place);
        } else if hit(none, Key::Num2) {
            self.set_mode(Mode::Live);
        }
    }

    // Central view.

    fn central(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        let outer = ui.available_rect_before_wrap();
        let response = ui.allocate_rect(outer, Sense::click_and_drag());
        let painter = ui.painter_at(outer);
        painter.rect_filled(outer, 0.0, Color32::from_rgb(20, 21, 23));
        let aspect = self.doc.render.width as f32 / self.doc.render.height as f32;
        let rect = if self.free.is_none() || self.mode == Mode::Final {
            view::letterbox(outer, aspect)
        } else {
            outer
        };
        let ppp = ui.ctx().pixels_per_point();
        let whole = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        if self.mode == Mode::Final {
            self.show_picture(&painter, rect);
            return;
        }
        self.navigate(ui, &response, rect);
        let lens = Lens::new(&self.view(), rect);
        self.tools(ui, &response, &lens);
        let view = self.view();

        if self.mode == Mode::Place {
            let size = [rect.width() * ppp, rect.height() * ppp].map(|x| x.round().max(1.0) as u32);
            if let (Some(r), Some(rs)) = (&mut self.raster, frame.wgpu_render_state()) {
                let id = r.draw(rs, &self.doc, &view, size, self.selected);
                painter.image(id, rect, whole, Color32::WHITE);
            }
        } else {
            self.refresh_live(&view, rect);
            self.show_picture(&painter, rect);
        }
        if self.free.is_none() {
            painter.rect_stroke(
                rect,
                0.0,
                Stroke::new(1.0, Color32::from_gray(80)),
                egui::StrokeKind::Outside,
            );
        } else if self.mode == Mode::Place {
            self.draw_camera(&painter, &lens);
        }
        self.draw_handles(ui, &painter, &lens);
        if self.doc.objects.is_empty() && self.loading == 0 {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "GLB か OBJ をここにドロップ",
                FontId::proportional(20.0),
                Color32::from_gray(190),
            );
        }
    }

    /// Restarts the live view when something it shows has changed.
    fn refresh_live(&mut self, view: &Camera, rect: Rect) {
        // Half the resolution of the window in points is a good first picture; it is scaled up.
        let size = (
            (rect.width() * 0.5).round().max(16.0) as usize,
            (rect.height() * 0.5).round().max(16.0) as usize,
        );
        // Development and output settings do not need new light.
        let blank = Document::default();
        let mut scene = self.doc.clone();
        scene.develop = blank.develop;
        scene.camera = blank.camera;
        scene.render = blank.render;
        for o in &mut scene.objects {
            o.name.clear();
        }
        let next = (scene, *view, size);
        if self.live.as_ref() == Some(&next) {
            return;
        }
        self.engine.start(Job {
            doc: Arc::new(self.doc.clone()),
            camera: *view,
            size,
            spp: 4096,
            interactive: true,
            coarse: true,
        });
        self.live = Some(next);
    }

    fn show_picture(&mut self, painter: &egui::Painter, rect: Rect) {
        let p = &self.picture;
        if let Some(e) = &p.error {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                e,
                FontId::proportional(15.0),
                ACCENT,
            );
            return;
        }
        if p.xyz.is_empty() {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "光を計算しています（空を変えた直後は数秒、最終画像では 30 秒ほどかかります）",
                FontId::proportional(15.0),
                Color32::from_gray(180),
            );
            return;
        }
        let develop = self.doc.develop;
        if let Some((image, version, how)) =
            self.developing.as_ref().and_then(|d| d.try_recv().ok())
        {
            self.developing = None;
            match &mut self.texture {
                Some(t) => {
                    t.0.set(image, TextureOptions::LINEAR);
                    (t.1, t.2) = (version, how);
                }
                None => {
                    let t = self
                        .ctx
                        .load_texture("picture", image, TextureOptions::LINEAR);
                    self.texture = Some((t, version, how));
                }
            }
        }
        let fresh = self
            .texture
            .as_ref()
            .is_some_and(|t| t.1 == p.version && t.2 == develop);
        if !fresh && self.developing.is_none() {
            let (tx, rx) = channel();
            let (p, ctx) = (p.clone(), self.ctx.clone());
            std::thread::spawn(move || {
                let xyz = render::develop::exposed(&p, &develop);
                let rgba = render::develop::rgba8(&xyz, &develop);
                let image = ColorImage::from_rgba_unmultiplied([p.width, p.height], &rgba);
                // The window may be gone.
                let _ = tx.send((image, p.version, develop));
                ctx.request_repaint();
            });
            self.developing = Some(rx);
        }
        if let Some((t, ..)) = &self.texture {
            let whole = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            painter.image(t.id(), rect, whole, Color32::WHITE);
        }
    }

    fn navigate(&mut self, ui: &Ui, response: &egui::Response, rect: Rect) {
        let (scroll, zoom, mods) =
            ui.input(|i| (i.smooth_scroll_delta(), i.zoom_delta(), i.modifiers));
        let width = rect.width();
        let delta = response.drag_delta();
        let right = response.dragged_by(PointerButton::Secondary)
            || response.dragged_by(PointerButton::Middle);
        let empty_drag = response.dragged_by(PointerButton::Primary) && self.action.is_none();
        let hovered = response.hovered();
        let c = self.view_mut();
        if right || empty_drag {
            if mods.shift {
                view::pan(c, delta, width);
            } else {
                view::orbit(c, delta);
            }
        }
        if hovered {
            if zoom != 1.0 {
                view::dolly(c, f64::from(1.0 / zoom));
            } else if scroll != egui::Vec2::ZERO {
                if mods.shift {
                    view::pan(c, scroll, width);
                } else {
                    view::dolly(c, f64::from(-scroll.y * 0.003).exp());
                }
            }
        }
    }

    fn tools(&mut self, ui: &Ui, response: &egui::Response, lens: &Lens) {
        let Some(pointer) = ui.input(|i| i.pointer.latest_pos()) else {
            return;
        };
        let selected = self
            .selected
            .and_then(|id| self.doc.object(id))
            .map(|o| (o.id, o.transform));

        if let Some(mut a) = self.action {
            let (escape, enter, down, axes, snap) = ui.input(|i| {
                (
                    i.key_pressed(Key::Escape) || i.pointer.secondary_clicked(),
                    i.key_pressed(Key::Enter) || i.pointer.primary_clicked(),
                    i.pointer.primary_down(),
                    [Key::X, Key::Y, Key::Z].map(|k| i.key_pressed(k)),
                    i.modifiers.command,
                )
            });
            for (i, pressed) in axes.into_iter().enumerate() {
                if pressed && !a.drag {
                    a.axis = if a.axis == Some(i) { None } else { Some(i) };
                }
            }
            let t = if escape {
                a.start
            } else {
                a.apply(lens, pointer, snap)
            };
            if let Some(o) = self.doc.object_mut(a.id) {
                o.transform = t;
            }
            let ends = escape || if a.drag { !down } else { enter };
            self.action = (!ends).then_some(a);
            return;
        }

        // A handle under the pointer starts a drag.
        if let Some((id, start)) = selected
            && response.drag_started_by(PointerButton::Primary)
            && let Some(from) = ui.input(|i| i.pointer.press_origin())
            && let Some(axis) = self.handle_at(lens, from, &start)
        {
            self.action = Some(Action {
                tool: self.tool,
                axis,
                id,
                start,
                from,
                drag: true,
            });
            return;
        }
        if response.clicked() {
            let hit = view::pick(&self.doc, lens, pointer);
            self.selected = hit.map(|h| h.0);
            self.part = 0;
            ui.ctx().memory_mut(|m| {
                if let Some(f) = m.focused() {
                    m.surrender_focus(f);
                }
            });
        }
        if ui.ctx().text_edit_focused() || !response.hovered() {
            return;
        }
        for (key, tool) in [
            (Key::G, Tool::Move),
            (Key::R, Tool::Rotate),
            (Key::S, Tool::Scale),
        ] {
            if ui.input(|i| i.key_pressed(key) && !i.modifiers.any()) {
                self.tool = tool;
                if let Some((id, start)) = selected {
                    self.action = Some(Action {
                        tool,
                        axis: None,
                        id,
                        start,
                        from: pointer,
                        drag: false,
                    });
                }
            }
        }
    }

    /// Screen polyline of the handle of an axis.
    fn handle(&self, lens: &Lens, t: &Transform, i: usize) -> Vec<Pos2> {
        let r = lens.unit(t.position) * 80.0;
        match self.tool {
            Tool::Rotate => {
                let (a, b) = (view::axis((i + 1) % 3), view::axis((i + 2) % 3));
                (0..=48)
                    .filter_map(|k| {
                        let (s, c) = (f64::from(k) / 48.0 * std::f64::consts::TAU).sin_cos();
                        lens.project(t.position + (a * c + b * s) * r)
                    })
                    .collect()
            }
            tool => {
                let mut d = view::axis(i);
                if tool == Tool::Scale {
                    d = t.rotation() * d;
                }
                [t.position, t.position + d * r]
                    .iter()
                    .filter_map(|&p| lens.project(p))
                    .collect()
            }
        }
    }

    /// Handle at a position: `Some(None)` is the free handle in the middle.
    #[allow(clippy::option_option)]
    fn handle_at(&self, lens: &Lens, p: Pos2, t: &Transform) -> Option<Option<usize>> {
        let c = lens.project(t.position)?;
        if self.tool != Tool::Rotate && (p - c).length() < 11.0 {
            return Some(None);
        }
        (0..3)
            .filter_map(|i| {
                let d = self
                    .handle(lens, t, i)
                    .windows(2)
                    .map(|w| distance(p, w[0], w[1]))
                    .fold(f32::INFINITY, f32::min);
                (d < 9.0).then_some((d, i))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|x| Some(x.1))
    }

    fn draw_handles(&self, ui: &Ui, painter: &egui::Painter, lens: &Lens) {
        let Some(o) = self.selected.and_then(|id| self.doc.object(id)) else {
            return;
        };
        let t = &o.transform;
        let Some(c) = lens.project(t.position) else {
            return;
        };
        let hover = ui
            .input(|i| i.pointer.hover_pos())
            .and_then(|p| self.handle_at(lens, p, t));
        let colors = [
            Color32::from_rgb(238, 88, 88),
            Color32::from_rgb(120, 200, 80),
            Color32::from_rgb(88, 140, 245),
        ];
        for (i, color) in colors.into_iter().enumerate() {
            if self.action.is_some_and(|a| a.axis != Some(i)) {
                continue;
            }
            let hot = self.action.is_some() || hover == Some(Some(i));
            let stroke = Stroke::new(if hot { 4.0 } else { 2.5 }, color);
            let line = self.handle(lens, t, i);
            let tip = line.last().copied();
            painter.add(egui::Shape::line(line, stroke));
            if let (Some(tip), Tool::Move | Tool::Scale) = (tip, self.tool) {
                if self.tool == Tool::Move {
                    painter.circle_filled(tip, 6.0, color);
                } else {
                    painter.rect_filled(Rect::from_center_size(tip, vec2(11.0, 11.0)), 1.0, color);
                }
            }
        }
        if self.tool != Tool::Rotate {
            let hot = hover == Some(None) || self.action.is_some_and(|a| a.axis.is_none());
            painter.circle(
                c,
                if hot { 7.0 } else { 5.5 },
                if hot { ACCENT } else { Color32::from_gray(230) },
                Stroke::new(1.0, Color32::from_gray(40)),
            );
        }
        if let Some(a) = &self.action {
            let v = t;
            let text = match a.tool {
                Tool::Move => {
                    let d = v.position - a.start.position;
                    format!("移動  {:.3}, {:.3}, {:.3} m", d.x, d.y, d.z)
                }
                Tool::Rotate => format!(
                    "回転  {:.1}°",
                    v.rotation().angle_between(a.start.rotation()).to_degrees()
                ),
                Tool::Scale => {
                    let k = v.scale / a.start.scale;
                    format!("拡大  {:.3}, {:.3}, {:.3}", k.x, k.y, k.z)
                }
            };
            let hint = if a.drag {
                "⌘ で刻む"
            } else {
                "X / Y / Z で軸を固定、⌘ で刻む、クリックで決定、Esc で取り消し"
            };
            painter.text(
                lens.rect.left_top() + vec2(12.0, 12.0),
                Align2::LEFT_TOP,
                format!("{text}\n{hint}"),
                FontId::proportional(13.0),
                Color32::WHITE,
            );
        }
    }

    /// Outline of the document's camera in the free view.
    fn draw_camera(&self, painter: &egui::Painter, lens: &Lens) {
        let c = &self.doc.camera;
        let a = c.axes();
        let r = (c.eye.distance(c.target) * 0.2).max(0.05);
        let w = r * c.sensor_mm / c.focal_mm * 0.5;
        let h = w * f64::from(self.doc.render.height) / f64::from(self.doc.render.width);
        let stroke = Stroke::new(1.5, Color32::from_gray(210));
        let corner = |x: f64, y: f64| {
            lens.project(c.eye + a.z_axis * r + a.x_axis * (w * x) + a.y_axis * (h * y))
        };
        let q = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(x, y)| corner(x, y));
        let eye = lens.project(c.eye);
        for i in 0..4 {
            for (x, y) in [(q[i], q[(i + 1) % 4]), (eye, q[i])] {
                if let (Some(x), Some(y)) = (x, y) {
                    painter.line_segment([x, y], stroke);
                }
            }
        }
        if let (Some(l), Some(m), Some(t)) = (corner(-0.4, 1.1), corner(0.4, 1.1), corner(0.0, 1.6))
        {
            painter.add(egui::Shape::closed_line(vec![l, m, t], stroke));
        }
    }

    fn drops(&mut self, ctx: &Context) {
        let files: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_owned())
                .collect()
        });
        for f in files {
            if f.extension().is_some_and(|e| e == "echostudio") {
                self.leave(After::Open(f));
            } else if matches!(
                f.extension().map(|e| e.to_string_lossy().to_lowercase()),
                Some(e) if ["hdr", "exr"].contains(&e.as_str())
            ) {
                self.load_panorama(&f);
            } else {
                self.open_any(&f, DVec3::ZERO);
            }
        }
        if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            let r = ctx.content_rect();
            let p = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::unique("drop"),
            ));
            p.rect_filled(r, 0.0, Color32::from_black_alpha(140));
            p.text(
                r.center(),
                Align2::CENTER_CENTER,
                "離すと読み込みます",
                FontId::proportional(24.0),
                Color32::WHITE,
            );
        }
    }
}

fn distance(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_sq().max(1e-6)).clamp(0.0, 1.0);
    (p - (a + d * t)).length()
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.receive();
        self.picture = self.engine.picture();
        let before = self.doc.clone();
        let was = self.history_len();

        if ctx.input(|i| i.viewport().close_requested()) && !self.quit && self.dirty() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.ask = Some(After::Quit);
        }
        self.drops(&ctx);
        self.shortcuts(&ctx);
        self.panels(ui);
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| self.central(ui, frame));
        self.windows(&ctx);

        // One undo step per gesture: from the first change until the pointer and the keyboard rest.
        // Camera moves through the lens count as edits too; undo, redo and loading push themselves.
        if self.history_len() == was && self.doc != before && self.before.is_none() {
            self.before = Some(before);
        }
        let busy =
            ctx.input(|i| i.pointer.any_down()) || ctx.text_edit_focused() || self.action.is_some();
        if !busy && let Some(b) = self.before.take() {
            // A cancelled gesture leaves nothing to undo.
            if b != self.doc {
                self.history.push(b);
            }
        }
        let name = self
            .path
            .as_ref()
            .and_then(|p| p.file_stem())
            .map_or("無題".into(), |s| s.to_string_lossy().into_owned());
        let mark = if self.dirty() { " •" } else { "" };
        let title = format!("{name}{mark} — echo studio");
        if ctx.input(|i| i.viewport().title.as_deref() != Some(&title)) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
        }
    }
}

impl App {
    /// Changes whenever the history is used in this frame.
    fn history_len(&self) -> (usize, usize) {
        self.history.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pages of every phenomenon, of a finish and of the shared air can be drawn, and drawing them
    /// neither waits for a computation nor changes the document.
    #[test]
    fn pages_of_all_phenomena_can_be_drawn() {
        let ctx = Context::default();
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = App::new(&cc, None).unwrap();
        let draw = |app: &mut App| {
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| app.panels(ui));
            // There is no window to hand the pictures to.
            out.textures_delta.clear();
        };
        app.doc.world.air = Some(crate::doc::Air::default());
        for p in echo_phenomena::entries() {
            app.add_phenomenon(p);
            // Hidden objects are listed but not computed for the view.
            let id = app.selected.unwrap();
            let before = app.doc.clone();
            draw(&mut app);
            assert_eq!(app.doc, before, "{}", p.id);
            app.doc.objects.retain(|o| o.id != id);
        }
        for f in echo_phenomena::surfaces::FINISHES {
            app.page = Page::Sky;
            let g = app.doc.world.ground.unwrap_or(0);
            app.doc.world.ground = Some(g);
            app.doc.materials[g].finish = Some(crate::phenomena::Finish {
                id: f.id.into(),
                inputs: std::collections::BTreeMap::new(),
            });
            let before = app.doc.clone();
            draw(&mut app);
            assert_eq!(app.doc, before, "{}", f.id);
        }
    }
}
