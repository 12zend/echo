//! State of the window: the program with its history, files, the palette and the lists beside the stage.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Instant;

use echo_studio::gui::gpu::Raster;
use eframe::egui::{
    self, Color32, Key, KeyboardShortcut, Modifiers, Pos2, RichText, Sense, Ui, vec2,
};

use super::canvas::{self, Canvas, Drag, quiet};
use super::stage_view::StageView;
use super::style::{self, ACCENT, BAD, Marks, Zoom};
use crate::blocks::{self, CALL, Category, DEFINE, PARAM, Take};
use crate::compile::{Problem, compile};
use crate::examples;
use crate::player::{self, Player, Status};
use crate::program::{Asset, AssetKind, Block, Function, Param, Project, Settings, Sheet};

/// Steps that can be undone.
const HISTORY: usize = 200;
/// Largest file that is taken into a project, bytes.
const LARGEST: usize = 200 << 20;

/// Work that waits for the answer about unsaved changes.
#[derive(Clone)]
pub(super) enum After {
    New,
    Open(PathBuf),
    Example(usize),
    Quit,
}

/// Question in a window of its own.
pub(super) enum Dialog {
    /// Name of a new variable or list, and the slot that it is for.
    Name {
        take: Take,
        name: String,
        slot: Option<(u64, String)>,
        /// Name that changes; `None` for a new one.
        old: Option<String>,
    },
    /// New or changed function.
    Function {
        new: bool,
        f: Function,
        next: usize,
    },
    Sheet(String),
    Settings(Settings),
    Unsaved(After),
}

impl Dialog {
    pub fn name(take: Take, slot: Option<(u64, String)>) -> Self {
        Self::Name {
            take,
            name: String::new(),
            slot,
            old: None,
        }
    }

    pub fn function(f: Option<&Function>) -> Self {
        let f = f.cloned();
        let new = f.is_none();
        let f = f.unwrap_or_else(|| Function {
            id: String::new(),
            name: "新しい関数".into(),
            params: Vec::new(),
            returns: false,
        });
        let number = |p: &Param| p.key.trim_start_matches('p').parse::<usize>().unwrap_or(0) + 1;
        let next = f.params.iter().map(number).max().unwrap_or(0);
        Self::Function { new, f, next }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Things,
    Values,
    Log,
    Problems,
    Saved,
}

type Import = Result<Asset, String>;

/// Picture of the window for the documentation and for checks.
pub(super) struct Probe {
    pub path: PathBuf,
    pub seconds: f64,
    pub play: bool,
}

pub(super) struct App {
    pub project: Project,
    saved: Project,
    /// Program before the change in progress.
    before: Option<Project>,
    undo: Vec<Project>,
    redo: Vec<Project>,
    path: Option<PathBuf>,
    pub message: Option<(String, bool)>,
    pub dialog: Option<Dialog>,
    quit: bool,
    pub player: Player,
    pub status: Status,
    pub stage: StageView,
    pub canvas: Canvas,
    pub sheet: usize,
    category: Category,
    search: String,
    page: Page,
    /// Problems of the program as it stands.
    found: Vec<Problem>,
    imports: (Sender<Import>, Receiver<Import>),
    importing: usize,
    /// Programs opened so far; none of them can be undone into the one before.
    opened: usize,
    /// An example whose stacks have no places yet.
    arriving: bool,
    probe: Option<Probe>,
    start: Instant,
}

impl App {
    pub fn new(cc: &eframe::CreationContext, file: Option<&Path>, probe: Option<Probe>) -> Self {
        style::apply(&cc.egui_ctx);
        let ctx = cc.egui_ctx.clone();
        let project = Project::default();
        let mut app = Self {
            player: Player::new(&project, move || ctx.request_repaint()),
            saved: project.clone(),
            project,
            before: None,
            undo: Vec::new(),
            redo: Vec::new(),
            path: None,
            message: None,
            dialog: None,
            quit: false,
            status: Status::default(),
            stage: StageView::new(cc.wgpu_render_state.as_ref().map(Raster::new)),
            canvas: Canvas::default(),
            sheet: 0,
            category: Category::Start,
            search: String::new(),
            page: Page::Things,
            found: Vec::new(),
            imports: channel(),
            importing: 0,
            opened: 0,
            arriving: false,
            probe,
            start: Instant::now(),
        };
        if let Some(f) = file {
            app.go(After::Open(f.into()), &cc.egui_ctx);
        }
        if app.probe.as_ref().is_some_and(|p| p.play) {
            app.run(None);
        }
        app
    }

    pub fn error(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), true));
    }

    fn say(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), false));
    }

    /// The program stands as it was opened, with its stacks beside each other.
    pub fn arrived(&mut self) {
        if std::mem::take(&mut self.arriving) {
            self.saved = self.project.clone();
            self.opened += 1;
        }
    }

    fn dirty(&self) -> bool {
        self.project != self.saved
    }

    /// Problems of the running program, or of the program as it stands.
    pub fn problems(&self) -> &[Problem] {
        if self.status.running {
            &self.status.problems
        } else {
            &self.found
        }
    }

    pub fn run(&mut self, only: Option<u64>) {
        self.stage.free = None;
        let folder = player::folder(self.path.as_deref());
        self.player.run(&self.project, only, folder);
    }

    // Files.

    fn reset(&mut self, project: Project, path: Option<PathBuf>) {
        self.player.stop();
        self.opened += 1;
        self.arriving = false;
        self.saved = project.clone();
        self.project = project;
        self.path = path;
        (self.undo, self.redo, self.before) = (Vec::new(), Vec::new(), None);
        self.canvas = Canvas::default();
        self.sheet = 0;
        self.found = compile(&self.project, None).problems;
    }

    fn leave(&mut self, what: After, ctx: &egui::Context) {
        if self.dirty() {
            self.dialog = Some(Dialog::Unsaved(what));
        } else {
            self.go(what, ctx);
        }
    }

    fn go(&mut self, what: After, ctx: &egui::Context) {
        match what {
            After::New => self.reset(Project::default(), None),
            After::Open(path) => match Project::load(&path) {
                Ok(p) => self.reset(p, Some(path)),
                Err(e) => {
                    let name = path.file_name().unwrap_or_default().to_string_lossy();
                    self.error(format!("{name}: {e}"));
                }
            },
            After::Example(i) => {
                self.reset((examples::ALL[i].build)(), None);
                (self.canvas.tidy, self.arriving) = (true, true);
                self.say(examples::ALL[i].about);
            }
            After::Quit => {
                self.quit = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    fn save(&mut self, ask: bool) -> bool {
        let path = match (&self.path, ask) {
            (Some(p), false) => p.clone(),
            _ => {
                let picked = rfd::FileDialog::new()
                    .add_filter("echo-ide", &["echo"])
                    .set_file_name("無題.echo")
                    .save_file();
                let Some(p) = picked else { return false };
                if p.extension().is_some_and(|e| e == "echo") {
                    p
                } else {
                    p.with_extension("echo")
                }
            }
        };
        match self.project.save(&path) {
            Ok(()) => {
                self.saved = self.project.clone();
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

    fn import(&mut self, path: PathBuf, ctx: &egui::Context) {
        let (tx, ctx) = (self.imports.0.clone(), ctx.clone());
        self.importing += 1;
        std::thread::spawn(move || {
            let work = std::panic::AssertUnwindSafe(|| read_asset(&path));
            let r = std::panic::catch_unwind(work)
                .unwrap_or_else(|_| Err("読み込み中に内部エラーが起きました".into()));
            let _ = tx.send(r);
            ctx.request_repaint();
        });
    }

    fn receive(&mut self) {
        while let Ok(r) = self.imports.1.try_recv() {
            self.importing -= 1;
            match r {
                Ok(mut a) => {
                    let base = a.name.clone();
                    let mut n = 2;
                    while self.project.assets.iter().any(|b| b.name == a.name) {
                        a.name = format!("{base} {n}");
                        n += 1;
                    }
                    let what = match a.kind {
                        AssetKind::Model => "「モデル…を置く」で使えます",
                        AssetKind::Image => "「画像…を貼る」や「周りの景色にする」で使えます",
                    };
                    self.say(format!("「{}」を取り込みました。{what}", a.name));
                    self.project.assets.push(a);
                }
                Err(e) => self.error(e),
            }
        }
    }

    // History.

    fn step_back(&mut self, back: bool) {
        self.canvas.edit = None;
        let (from, to) = if back {
            (&mut self.undo, &mut self.redo)
        } else {
            (&mut self.redo, &mut self.undo)
        };
        if let Some(p) = from.pop() {
            to.push(std::mem::replace(&mut self.project, p));
            self.before = None;
            self.found = compile(&self.project, None).problems;
        }
    }

    /// Changes whenever the program changes other than by editing.
    fn steps(&self) -> [usize; 3] {
        [self.undo.len(), self.redo.len(), self.opened]
    }

    /// One step per gesture: from the first change until pointer and keyboard rest.
    fn remember(&mut self, ctx: &egui::Context, before: Project, steps: [usize; 3]) {
        if steps != self.steps() {
            return;
        }
        if self.project != before {
            self.found = compile(&self.project, None).problems;
            if self.before.is_none() {
                self.before = Some(before);
            }
        }
        let busy = ctx.input(|i| i.pointer.any_down()) || self.canvas.drag.is_some();
        if !busy
            && let Some(b) = self.before.take()
            && b != self.project
        {
            self.undo.push(b);
            if self.undo.len() > HISTORY {
                self.undo.remove(0);
            }
            self.redo.clear();
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        let command = |k| KeyboardShortcut::new(Modifiers::COMMAND, k);
        let shift = |k| KeyboardShortcut::new(Modifiers::COMMAND | Modifiers::SHIFT, k);
        let hit = |s: KeyboardShortcut| ctx.input_mut(|i| i.consume_shortcut(&s));
        if hit(shift(Key::S)) {
            self.save(true);
        } else if hit(command(Key::S)) {
            self.save(false);
        }
        if hit(command(Key::O)) {
            self.choose(ctx);
        }
        if hit(command(Key::N)) {
            self.leave(After::New, ctx);
        }
        if hit(command(Key::R)) {
            self.close_edit(ctx, true);
            self.run(None);
        }
        if hit(command(Key::Period)) {
            self.player.stop();
        }
        if ctx.text_edit_focused() || self.dialog.is_some() {
            return;
        }
        if hit(shift(Key::Z)) {
            self.step_back(false);
        } else if hit(command(Key::Z)) {
            self.step_back(true);
        }
        if hit(command(Key::D)) {
            self.duplicate(ctx, false);
        }
        let events = ctx.input(|i| i.events.clone());
        for e in events {
            match e {
                egui::Event::Copy => self.copy(ctx),
                egui::Event::Cut => {
                    self.copy(ctx);
                    self.remove_chosen();
                }
                egui::Event::Paste(t) => self.paste(&t),
                egui::Event::Key {
                    key: Key::Delete | Key::Backspace,
                    pressed: true,
                    ..
                } if !self.status.running => self.remove_chosen(),
                _ => {}
            }
        }
    }

    fn remove_chosen(&mut self) {
        if let Some(id) = self.canvas.chosen.take() {
            self.project.take(id, false);
        }
    }

    fn choose(&mut self, ctx: &egui::Context) {
        let picked = rfd::FileDialog::new()
            .add_filter("echo-ide", &["echo"])
            .pick_file();
        if let Some(p) = picked {
            self.leave(After::Open(p), ctx);
        }
    }

    // Window.

    fn top(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        ui.horizontal(|ui| {
            ui.menu_button("ファイル", |ui| {
                if ui.button("新規　⌘N").clicked() {
                    self.leave(After::New, &ctx);
                }
                if ui.button("開く…　⌘O").clicked() {
                    self.choose(&ctx);
                }
                ui.menu_button("見本", |ui| {
                    for (i, e) in examples::ALL.iter().enumerate() {
                        if ui.button(e.name).on_hover_text(e.about).clicked() {
                            self.leave(After::Example(i), &ctx);
                        }
                    }
                });
                ui.separator();
                if ui.button("保存　⌘S").clicked() {
                    self.save(false);
                }
                if ui.button("名前を付けて保存…　⇧⌘S").clicked() {
                    self.save(true);
                }
                ui.separator();
                if ui.button("モデルや画像を取り込む…").clicked() {
                    let files = rfd::FileDialog::new()
                        .add_filter(
                            "モデルと画像",
                            &[
                                "glb", "gltf", "obj", "usda", "usd", "png", "jpg", "jpeg", "webp",
                                "hdr", "exr",
                            ],
                        )
                        .pick_files();
                    for p in files.unwrap_or_default() {
                        self.import(p, &ctx);
                    }
                }
            });
            ui.menu_button("編集", |ui| {
                if ui
                    .add_enabled(!self.undo.is_empty(), egui::Button::new("元に戻す　⌘Z"))
                    .clicked()
                {
                    self.step_back(true);
                }
                if ui
                    .add_enabled(!self.redo.is_empty(), egui::Button::new("やり直す　⇧⌘Z"))
                    .clicked()
                {
                    self.step_back(false);
                }
                ui.separator();
                if ui.button("ブロックを整列").clicked() {
                    self.canvas.tidy = true;
                }
                if ui.button("倍率を 100% に戻す").clicked() {
                    self.canvas.zoom = 1.0;
                }
            });
            if ui.button("設定…").clicked() {
                self.dialog = Some(Dialog::Settings(self.project.settings.clone()));
            }
            ui.separator();
            if self.importing > 0 {
                ui.spinner();
                ui.label("取り込んでいます");
            }
            if let Some((text, bad)) = &self.message {
                let color = if *bad { BAD } else { Color32::from_gray(180) };
                let text = egui::Label::new(RichText::new(text).color(color)).truncate();
                if ui
                    .add(text.sense(Sense::click()))
                    .on_hover_text("クリックで消す")
                    .clicked()
                {
                    self.message = None;
                }
            }
        });
    }

    /// Blocks to take.
    fn palette(&mut self, ui: &mut Ui) {
        ui.add_space(6.0);
        ui.add(
            egui::TextEdit::singleline(&mut self.search)
                .hint_text("ブロックを探す")
                .desired_width(f32::INFINITY),
        );
        ui.add_space(2.0);
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(92.0);
                ui.spacing_mut().item_spacing.y = 3.0;
                for c in Category::ALL {
                    self.section(ui, c);
                }
            });
            ui.separator();
            ui.vertical(|ui| {
                egui::ScrollArea::vertical()
                    .id_salt(("blocks", self.category.label(), self.search.is_empty()))
                    .auto_shrink(false)
                    .show(ui, |ui| self.shelf(ui));
            });
        });
    }

    fn section(&mut self, ui: &mut Ui, c: Category) {
        let here = self.search.is_empty() && self.category == c;
        let (rect, r) = ui.allocate_exact_size(vec2(92.0, 26.0), Sense::click());
        let hue = style::color(Some(c));
        let p = ui.painter();
        let fill = if here || r.hovered() {
            hue.gamma_multiply(if here { 0.55 } else { 0.25 })
        } else {
            Color32::TRANSPARENT
        };
        p.rect_filled(rect, 4.0, fill);
        let bar = egui::Rect::from_min_size(rect.min, vec2(4.0, rect.height()));
        p.rect_filled(bar, 2.0, hue);
        p.text(
            rect.left_center() + vec2(11.0, 0.0),
            egui::Align2::LEFT_CENTER,
            c.label(),
            egui::FontId::proportional(12.5),
            Color32::from_gray(230),
        );
        if r.clicked() {
            self.category = c;
            self.search.clear();
        }
    }

    fn shelf(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 8.0;
        let all = !self.search.is_empty();
        let mut list: Vec<Block> = Vec::new();
        if !all {
            match self.category {
                Category::Data => {
                    ui.horizontal(|ui| {
                        if ui.button("＋ 変数").clicked() {
                            self.dialog = Some(Dialog::name(Take::Var, None));
                        }
                        if ui.button("＋ リスト").clicked() {
                            self.dialog = Some(Dialog::name(Take::List, None));
                        }
                    });
                }
                Category::Function if ui.button("＋ 関数を作る").clicked() => {
                    self.dialog = Some(Dialog::function(None));
                }
                Category::Thing | Category::Material if self.project.assets.is_empty() => {
                    ui.label(
                        RichText::new("モデルや画像は、窓に落とすと取り込めます")
                            .small()
                            .weak(),
                    );
                }
                _ => {}
            }
        }
        for s in blocks::all() {
            let fits = if all {
                canvas::found(&s.words(), s.about, &self.search)
            } else {
                s.category == self.category
            };
            if !fits {
                continue;
            }
            if s.id == "var" {
                // One for each variable.
                for v in self.project.variables.clone() {
                    let mut b = s.block(1);
                    if let Some(slot) = b.slots.get_mut("var") {
                        slot.lit = crate::program::Lit::Text(v);
                    }
                    list.push(b);
                }
                continue;
            }
            list.extend(self.project.fresh(s.id));
        }
        if all || self.category == Category::Function {
            for f in &self.project.functions {
                if all && !canvas::found(&f.name, "関数", &self.search) {
                    continue;
                }
                let params = f
                    .params
                    .iter()
                    .map(|p| format!("{PARAM}{}:{}", f.id, p.key));
                let head = self
                    .project
                    .head(&f.id)
                    .is_none()
                    .then(|| format!("{DEFINE}{}", f.id));
                let ops = std::iter::once(format!("{CALL}{}", f.id))
                    .chain(params)
                    .chain(head);
                list.extend(ops.filter_map(|op| self.project.fresh(&op)));
            }
        }
        if list.is_empty() {
            ui.label(RichText::new("見つかりません").weak());
        }
        for b in list {
            self.offer(ui, b);
        }
        ui.add_space(20.0);
    }

    /// Block of the palette.
    fn offer(&mut self, ui: &mut Ui, b: Block) {
        let scale = 0.92;
        let wrap = (ui.available_width() / scale - 50.0).max(120.0);
        let ctx = ui.ctx().clone();
        let laid = self.lay(&ctx, std::slice::from_ref(&b), Pos2::ZERO, wrap);
        let size = laid.rect.map_or(vec2(100.0, 24.0), |r| r.size()) * scale;
        let (rect, r) = ui.allocate_exact_size(size, Sense::click_and_drag());
        if ui.is_rect_visible(rect) {
            let z = Zoom {
                origin: rect.min,
                scale,
            };
            style::paint(ui.painter(), &z, &laid, &Marks::default());
        }
        if r.drag_started_by(egui::PointerButton::Primary) {
            let press = ctx.input(|i| i.pointer.press_origin()).unwrap_or(rect.min);
            self.canvas.edit = None;
            quiet(&ctx);
            self.canvas.drag = Some(Drag {
                blocks: self.project.renumbered(std::slice::from_ref(&b)),
                grab: (press - rect.min) / scale,
                before: self.project.clone(),
                held: false,
            });
        } else if r.double_clicked() {
            self.add(std::slice::from_ref(&b));
        }
        if self.canvas.drag.is_none()
            && let Some(f) = blocks::form(&self.project, &b.op)
        {
            r.on_hover_ui(|ui| {
                ui.set_max_width(320.0);
                ui.label(f.about);
            });
        }
    }

    fn sheets(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let names: Vec<String> = self.project.sheets.iter().map(|s| s.name.clone()).collect();
            for (i, n) in names.iter().enumerate() {
                let r = ui.selectable_label(i == self.sheet, n);
                if r.clicked() {
                    self.sheet = i;
                    self.canvas.edit = None;
                }
                if r.double_clicked() {
                    self.dialog = Some(Dialog::Sheet(n.clone()));
                }
                r.context_menu(|ui| {
                    if ui.button("名前を変える…").clicked() {
                        self.sheet = i;
                        self.dialog = Some(Dialog::Sheet(n.clone()));
                    }
                    if ui
                        .add_enabled(names.len() > 1, egui::Button::new("シートを消す"))
                        .clicked()
                    {
                        self.project.sheets.remove(i);
                        self.sheet = 0;
                    }
                });
            }
            if ui.button("＋").on_hover_text("シートを増やす").clicked() {
                self.project.sheets.push(Sheet {
                    name: format!("シート {}", names.len() + 1),
                    stacks: Vec::new(),
                });
                self.sheet = names.len();
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("{:.0}%", self.canvas.zoom * 100.0)).weak());
            });
        });
    }

    fn lists(&mut self, ui: &mut Ui) {
        ui.separator();
        let problems = self.problems().len();
        ui.horizontal(|ui| {
            let bad = if problems > 0 {
                format!("問題 {problems}")
            } else {
                "問題".into()
            };
            for (p, n) in [
                (Page::Things, "物".to_string()),
                (Page::Values, "変数".into()),
                (Page::Log, "記録".into()),
                (Page::Problems, bad),
                (Page::Saved, "写真".into()),
            ] {
                let mut t = RichText::new(n);
                if p == Page::Problems && problems > 0 {
                    t = t.color(BAD);
                }
                ui.selectable_value(&mut self.page, p, t);
            }
        });
        let hint = |ui: &mut Ui, t: &str| {
            ui.label(RichText::new(t).weak());
        };
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .stick_to_bottom(self.page == Page::Log)
            .show(ui, |ui| match self.page {
                Page::Things => {
                    if self.status.things.is_empty() {
                        hint(ui, "舞台にはまだ何もありません");
                    }
                    egui::Grid::new("things").striped(true).show(ui, |ui| {
                        for (name, kind, at) in &self.status.things {
                            ui.label(name);
                            ui.label(RichText::new(*kind).weak());
                            ui.monospace(format!("{:.2}, {:.2}, {:.2}", at.x, at.y, at.z));
                            ui.end_row();
                        }
                    });
                }
                Page::Values => self.values(ui),
                Page::Log => {
                    if self.status.log.is_empty() {
                        hint(ui, "「…と記録に書く」の文字がここに出ます");
                    }
                    for (t, text) in &self.status.log {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("{t:.2}")).monospace().weak());
                            ui.label(text);
                        });
                    }
                }
                Page::Problems => {
                    if problems == 0 {
                        hint(ui, "問題はありません");
                    }
                    for p in self.problems().to_vec() {
                        let r = ui.link(RichText::new(&p.text).color(BAD));
                        if r.on_hover_text("ブロックを見せる").clicked()
                            && let Some(s) = self.project.sheet_of(p.block)
                        {
                            self.sheet = s;
                            self.canvas.go = Some(p.block);
                            self.canvas.chosen = Some(p.block);
                        }
                    }
                }
                Page::Saved => {
                    if self.status.saved.is_empty() {
                        hint(ui, "「写真」のブロックで保存した画像がここに並びます");
                    }
                    for r in &self.status.saved {
                        match r {
                            Ok(p) => ui.label(p.display().to_string()),
                            Err(e) => ui.label(RichText::new(e).color(BAD)),
                        };
                    }
                }
            });
    }

    fn values(&mut self, ui: &mut Ui) {
        let names = [
            (Take::Var, &self.project.variables),
            (Take::List, &self.project.lists),
        ];
        let names: Vec<(Take, String)> = names
            .iter()
            .flat_map(|(t, l)| l.iter().map(|n| (*t, n.clone())))
            .collect();
        if names.is_empty() {
            ui.label(RichText::new("「データ」で変数とリストを作れます").weak());
        }
        egui::Grid::new("values").striped(true).show(ui, |ui| {
            for (take, n) in names {
                let r = ui.add(egui::Label::new(&n).sense(Sense::click()));
                r.on_hover_text("右クリックで名前を変える・消す")
                    .context_menu(|ui| {
                        if ui.button("名前を変える…").clicked() {
                            self.dialog = Some(Dialog::Name {
                                take,
                                name: n.clone(),
                                slot: None,
                                old: Some(n.clone()),
                            });
                        }
                        if ui.button("消す").clicked() {
                            self.project
                                .variables
                                .retain(|v| take != Take::Var || *v != n);
                            self.project.lists.retain(|v| take != Take::List || *v != n);
                        }
                    });
                let v = self.status.values.iter().find(|v| v.0 == n);
                ui.monospace(v.map_or("—", |v| v.1.as_str()));
                ui.end_row();
            }
        });
        if !self.project.assets.is_empty() {
            ui.separator();
            ui.label(RichText::new("取り込んだファイル").weak());
            let mut gone = None;
            for (i, a) in self.project.assets.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(&a.name);
                    let kind = if a.kind == AssetKind::Model {
                        "モデル"
                    } else {
                        "画像"
                    };
                    ui.label(RichText::new(format!("{kind}、{} kB", a.data.len() / 1000)).weak());
                    if ui.small_button("消す").clicked() {
                        gone = Some(i);
                    }
                });
            }
            if let Some(i) = gone {
                self.project.assets.remove(i);
            }
        }
    }

    // Dialogs.

    fn dialogs(&mut self, ctx: &egui::Context) {
        let Some(mut d) = self.dialog.take() else {
            return;
        };
        let (mut ok, mut cancel) = (false, false);
        let mut discard = false;
        let modal = egui::Modal::new(egui::Id::unique("dialog")).show(ctx, |ui| {
            ui.set_width(360.0);
            let title = match &d {
                Dialog::Name { take, old, .. } => match (take, old) {
                    (_, Some(_)) => "名前を変える",
                    (Take::Var, _) => "新しい変数",
                    _ => "新しいリスト",
                },
                Dialog::Function { new: true, .. } => "関数を作る",
                Dialog::Function { .. } => "関数を変える",
                Dialog::Sheet(_) => "シートの名前",
                Dialog::Settings(_) => "プロジェクトの設定",
                Dialog::Unsaved(_) => "保存していない変更があります",
            };
            ui.heading(title);
            ui.add_space(6.0);
            let line = |ui: &mut Ui, text: &mut String| {
                let r = ui.add(egui::TextEdit::singleline(text).desired_width(f32::INFINITY));
                if ui.memory(|m| m.focused().is_none()) {
                    r.request_focus();
                }
                r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter))
            };
            match &mut d {
                Dialog::Name { name, .. } | Dialog::Sheet(name) => ok |= line(ui, name),
                Dialog::Function { f, next, .. } => {
                    ui.label("名前");
                    line(ui, &mut f.name);
                    ui.add_space(4.0);
                    ui.label("受け取る値");
                    let mut gone = None;
                    for (i, p) in f.params.iter_mut().enumerate() {
                        ui.horizontal(|ui| {
                            ui.add(egui::TextEdit::singleline(&mut p.name).desired_width(220.0));
                            if ui.button("除く").clicked() {
                                gone = Some(i);
                            }
                        });
                    }
                    if let Some(i) = gone {
                        f.params.remove(i);
                    }
                    if ui.button("＋ 受け取る値").clicked() {
                        f.params.push(Param {
                            key: format!("p{next}"),
                            name: format!("値 {}", f.params.len() + 1),
                        });
                        *next += 1;
                    }
                    ui.checkbox(&mut f.returns, "値を返す（式の中で使う）");
                }
                Dialog::Settings(s) => {
                    egui::Grid::new("settings").show(ui, |ui| {
                        ui.label("写真の大きさ");
                        ui.horizontal(|ui| {
                            ui.add(egui::DragValue::new(&mut s.size[0]).range(16..=8192));
                            ui.label("×");
                            ui.add(egui::DragValue::new(&mut s.size[1]).range(16..=8192));
                        });
                        ui.end_row();
                        ui.label("1 秒のコマ数");
                        ui.add(egui::DragValue::new(&mut s.fps).range(1..=240));
                        ui.end_row();
                        ui.label("乱数の種");
                        ui.add(egui::DragValue::new(&mut s.seed));
                        ui.end_row();
                    });
                }
                Dialog::Unsaved(_) => {
                    ui.label("保存しないと、変更は無くなります。");
                }
            }
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                let yes = if matches!(d, Dialog::Unsaved(_)) {
                    "保存する"
                } else {
                    "決める"
                };
                ok |= ui.button(RichText::new(yes).color(ACCENT)).clicked();
                if matches!(d, Dialog::Unsaved(_)) {
                    discard = ui.button("保存しない").clicked();
                }
                cancel = ui.button("やめる").clicked();
            });
        });
        if discard {
            if let Dialog::Unsaved(what) = d {
                self.go(what, ctx);
            }
        } else if ok {
            self.dialog = self.decide(d, ctx);
        } else if !(cancel || modal.should_close()) {
            self.dialog = Some(d);
        }
    }

    /// Does what a dialog says. Gives it back when something is wrong with it.
    fn decide(&mut self, d: Dialog, ctx: &egui::Context) -> Option<Dialog> {
        match d {
            Dialog::Name {
                take,
                name,
                slot,
                old,
            } => {
                let new = name.trim().to_string();
                let same = old.as_ref() == Some(&new);
                let used =
                    self.project.variables.contains(&new) || self.project.lists.contains(&new);
                if new.is_empty() || used && !same {
                    self.error(if new.is_empty() {
                        "名前を入れてください"
                    } else {
                        "その名前はもう使われています"
                    });
                    return Some(Dialog::Name {
                        take,
                        name,
                        slot,
                        old,
                    });
                }
                if let Some(old) = old {
                    self.project.rename(take, &old, &new);
                    return None;
                }
                let list = if take == Take::Var {
                    &mut self.project.variables
                } else {
                    &mut self.project.lists
                };
                list.push(new.clone());
                if let Some((b, key)) = slot {
                    self.set_slot(b, &key, crate::program::Lit::Text(new));
                }
            }
            Dialog::Function { new, mut f, next } => {
                f.name = f.name.trim().into();
                if f.name.is_empty() || f.params.iter().any(|p| p.name.trim().is_empty()) {
                    self.error("関数と受け取る値に、名前を付けてください");
                    return Some(Dialog::Function { new, f, next });
                }
                if new {
                    let free = |i: &usize| self.project.function(&format!("f{i}")).is_none();
                    f.id = format!("f{}", (1..).find(free).unwrap_or(1));
                    let op = format!("{DEFINE}{}", f.id);
                    self.project.functions.push(f);
                    self.category = Category::Function;
                    if let Some(b) = self.project.fresh(&op) {
                        self.add(&[b]);
                    }
                } else {
                    self.change_function(f);
                }
            }
            Dialog::Sheet(name) => {
                if !name.trim().is_empty() {
                    self.project.sheets[self.sheet].name = name.trim().into();
                }
            }
            Dialog::Settings(s) => self.project.settings = s,
            Dialog::Unsaved(what) => {
                if self.save(false) {
                    self.go(what, ctx);
                }
            }
        }
        None
    }

    /// Puts a changed function in place; its calls get slots for the new values.
    fn change_function(&mut self, f: Function) {
        let call = format!("{CALL}{}", f.id);
        let keys: Vec<String> = f.params.iter().map(|p| p.key.clone()).collect();
        self.project.visit_mut(&mut |b| {
            if b.op == call {
                for k in &keys {
                    b.slots
                        .entry(k.clone())
                        .or_insert_with(|| crate::program::Lit::Num(0.0).into());
                }
                b.slots.retain(|k, _| keys.contains(k));
            }
        });
        if let Some(old) = self.project.functions.iter_mut().find(|o| o.id == f.id) {
            *old = f;
        }
    }

    fn drops(&mut self, ctx: &egui::Context) {
        let files: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        for p in files {
            if p.extension().is_some_and(|e| e == "echo") {
                self.leave(After::Open(p), ctx);
            } else {
                self.import(p, ctx);
            }
        }
    }

    pub(super) fn panels(&mut self, ui: &mut Ui, frame: &eframe::Frame) {
        egui::Panel::top("top").show(ui, |ui| self.top(ui));
        egui::Panel::left("palette")
            .default_size(392.0)
            .min_size(300.0)
            .show(ui, |ui| self.palette(ui));
        egui::Panel::right("stage")
            .default_size(560.0)
            .min_size(380.0)
            .show(ui, |ui| {
                ui.add_space(4.0);
                self.stage(ui, frame);
                self.lists(ui);
            });
        egui::Panel::bottom("sheets").show(ui, |ui| self.sheets(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| self.canvas(ui));
    }

    fn look_at_probe(&mut self, ctx: &egui::Context) {
        let Some(p) = &self.probe else { return };
        ctx.request_repaint_after(std::time::Duration::from_millis(50));
        let late = self.start.elapsed().as_secs_f64();
        // The picture on the stage should be there, within reason.
        let drawn =
            self.stage.shown(self.status.picture_version) && self.status.picture_version > 0;
        if late < p.seconds || !drawn && late < p.seconds + 60.0 {
            return;
        }
        let (path, c) = (p.path.clone(), ctx.clone());
        self.probe = None;
        self.quit = true;
        ctx.request_screenshot(move |image| {
            let [w, h] = image.resolution().map(|x| x as u32);
            let bytes: Vec<u8> = image.pixels().iter().flat_map(|p| p.to_array()).collect();
            let r = image::RgbaImage::from_raw(w, h, bytes).map(|i| i.save(&path));
            if !matches!(r, Some(Ok(()))) {
                eprintln!("画面を保存できません: {}", path.display());
            }
            c.send_viewport_cmd(egui::ViewportCommand::Close);
            c.request_repaint();
        });
    }
}

/// Reads a model or an image for a project.
fn read_asset(path: &Path) -> Result<Asset, String> {
    let name = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let fail = |e: std::io::Error| format!("「{name}」を開けません: {e}");
    let (kind, data) = if echo_studio::import::is_model(path) {
        let mut doc = echo_studio::doc::Document::default();
        let file = echo_studio::import::load(path).map_err(|e| format!("「{name}」: {e}"))?;
        echo_studio::import::insert(&mut doc, file, echo_studio::doc::Transform::default());
        doc.compact();
        let part =
            std::env::temp_dir().join(format!("echo-ide-import-{}.echostudio", std::process::id()));
        echo_studio::project::save(&doc, &part)?;
        let data = std::fs::read(&part).map_err(fail);
        let _ = std::fs::remove_file(&part);
        (AssetKind::Model, data?)
    } else {
        let data = std::fs::read(path).map_err(fail)?;
        echo_studio::render::texture::size(&data)
            .map_err(|_| format!("「{name}」は、使えるモデルや画像ではありません"))?;
        (AssetKind::Image, data)
    };
    if data.len() > LARGEST {
        return Err(format!(
            "「{name}」は大きすぎます（{} MB まで）",
            LARGEST >> 20
        ));
    }
    Ok(Asset {
        name,
        kind,
        data: std::sync::Arc::new(data),
    })
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.receive();
        self.status = self.player.status();
        let before = self.project.clone();
        let steps = self.steps();
        if ctx.input(|i| i.viewport().close_requested()) && !self.quit && self.dirty() {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.dialog = Some(Dialog::Unsaved(After::Quit));
        }
        self.drops(&ctx);
        self.shortcuts(&ctx);
        self.panels(ui, frame);
        self.dialogs(&ctx);
        self.remember(&ctx, before, steps);
        self.look_at_probe(&ctx);
        let name = self
            .path
            .as_ref()
            .and_then(|p| p.file_stem())
            .map_or("無題".into(), |s| s.to_string_lossy().into_owned());
        let mark = if self.dirty() { " •" } else { "" };
        let title = format!("{name}{mark} — echo-ide");
        if ctx.input(|i| i.viewport().title.as_deref() != Some(&title)) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::Kind;
    use crate::gui::layout::Laid;
    use crate::program::Lit;
    use eframe::App as _;
    use eframe::egui::{Event, PointerButton, RawInput, Rect, pos2};

    /// The window without a screen.
    struct Desk {
        ctx: egui::Context,
        app: App,
        time: f64,
        modifiers: Modifiers,
    }

    impl Desk {
        fn new() -> Self {
            let ctx = egui::Context::default();
            let cc = eframe::CreationContext::_new_kittest(ctx.clone());
            let app = App::new(&cc, None, None);
            let mut d = Self {
                ctx,
                app,
                time: 0.0,
                modifiers: Modifiers::NONE,
            };
            d.frame(Vec::new());
            d
        }

        fn frame(&mut self, mut events: Vec<Event>) {
            self.time += 0.05;
            events.insert(0, Event::ModifiersChanged(self.modifiers));
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1480.0, 920.0))),
                time: Some(self.time),
                events,
                ..RawInput::default()
            };
            let mut frame = eframe::Frame::_new_kittest();
            let app = &mut self.app;
            let mut out = self.ctx.clone().run_ui(input, |ui| app.ui(ui, &mut frame));
            out.textures_delta.clear();
        }

        fn button(&mut self, at: Pos2, pressed: bool) {
            self.frame(vec![
                Event::PointerMoved(at),
                Event::PointerButton {
                    pos: at,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: self.modifiers,
                },
            ]);
        }

        fn click(&mut self, at: Pos2) {
            self.frame(vec![Event::PointerMoved(at)]);
            self.button(at, true);
            self.button(at, false);
            self.frame(Vec::new());
        }

        fn drag(&mut self, from: Pos2, to: Pos2) {
            self.frame(vec![Event::PointerMoved(from)]);
            self.button(from, true);
            self.frame(vec![Event::PointerMoved(from + (to - from) * 0.5)]);
            self.frame(vec![Event::PointerMoved(to)]);
            self.button(to, false);
            self.frame(Vec::new());
        }

        fn key(&mut self, key: Key, modifiers: Modifiers) {
            self.frame(vec![Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers,
            }]);
            self.frame(Vec::new());
        }

        fn laid(&mut self, stack: usize) -> Laid {
            let s = self.app.project.sheets[self.app.sheet].stacks[stack].clone();
            self.app
                .lay(&self.ctx.clone(), &s.blocks, s.at.into(), canvas::WRAP)
        }

        /// Screen place of the rail of a block.
        #[track_caller]
        fn rail(&mut self, id: u64) -> Pos2 {
            let n = self.app.project.sheets[self.app.sheet].stacks.len();
            let card = (0..n)
                .find_map(|i| self.laid(i).card(id).map(|c| c.rect))
                .unwrap();
            self.app.zoom().point(card.min + vec2(3.0, 8.0))
        }
    }

    fn block(app: &App, op: &str) -> Block {
        app.project.fresh(op).unwrap()
    }

    /// Every page of the palette and every example can be shown, and showing them changes nothing.
    #[test]
    fn everything_can_be_shown() {
        let mut d = Desk::new();
        for c in Category::ALL {
            d.app.category = c;
            d.frame(Vec::new());
            assert!(!d.app.dirty(), "{}", c.label());
        }
        d.app.search = "炎".into();
        d.frame(Vec::new());
        for i in 0..examples::ALL.len() {
            let ctx = d.ctx.clone();
            d.app.go(After::Example(i), &ctx);
            d.frame(Vec::new());
            d.frame(Vec::new());
            assert!(d.app.found.is_empty(), "{:?}", d.app.found);
            assert!(d.app.undo.is_empty());
            // The stacks stand beside each other.
            let n = d.app.project.sheets[0].stacks.len();
            let r: Vec<Rect> = (0..n).map(|i| d.laid(i).rect.unwrap()).collect();
            for (a, b) in r
                .iter()
                .enumerate()
                .flat_map(|(i, a)| r[..i].iter().map(move |b| (a, b)))
            {
                assert!(!a.intersects(*b), "{a:?} {b:?}");
            }
        }
    }

    /// Blocks are joined, taken apart and thrown away by hand, and all of it can be undone.
    #[test]
    fn hands_build_a_program() {
        let mut d = Desk::new();
        let head = block(&d.app, "on_run");
        d.app.add(&[head]);
        d.frame(Vec::new());
        let head = d.app.project.sheets[0].stacks[0].blocks[0].id;
        let step = block(&d.app, "wait");
        d.app.add(&[step]);
        d.frame(Vec::new());
        let step = d.app.project.sheets[0].stacks[1].blocks[0].id;

        // Under the head.
        let (from, to) = (d.rail(step), d.rail(head));
        let below = d.laid(0).rect.unwrap().height();
        d.drag(from, to + vec2(2.0, below + 4.0));
        let ids = |d: &Desk| -> Vec<Vec<u64>> {
            let s = &d.app.project.sheets[0].stacks;
            s.iter()
                .map(|s| s.blocks.iter().map(|b| b.id).collect())
                .collect()
        };
        assert_eq!(ids(&d), [vec![head, step]]);
        // The gesture is one step.
        assert_eq!(d.app.undo.len(), 1);

        // A new value for its slot.
        let hole = d.laid(0).holes[0].clone();
        let at = d.app.zoom().point(hole.rect.center());
        d.click(at);
        assert!(d.app.canvas.edit.is_some());
        d.frame(vec![Event::Text("２．５".into())]);
        d.key(Key::Enter, Modifiers::NONE);
        assert!(d.app.canvas.edit.is_none());
        let value = |d: &Desk| {
            d.app.project.block(step).unwrap().slots[&hole.key]
                .lit
                .clone()
        };
        assert_eq!(value(&d), Lit::Num(2.5));

        // Words become blocks, in one step that can be undone.
        d.click(at);
        d.frame(vec![Event::Text("2*sin(30)".into())]);
        d.key(Key::Enter, Modifiers::NONE);
        let on = |d: &Desk| {
            let b = d.app.project.block(step).unwrap().slots[&hole.key]
                .block
                .clone();
            b.map(|b| (b.op, b.slots["b"].block.as_ref().unwrap().op.clone()))
        };
        assert_eq!(on(&d), Some(("mul".into(), "math".into())));
        d.key(Key::Z, Modifiers::COMMAND);
        assert_eq!((on(&d), value(&d)), (None, Lit::Num(2.5)));

        // A block of the palette onto the slot.
        d.app.category = Category::Calc;
        d.frame(Vec::new());
        let sum = blocks::all()
            .iter()
            .find(|s| s.category == Category::Calc)
            .unwrap();
        assert!(matches!(sum.kind, Kind::Value(_)));
        let left = d.app.canvas.rect.left();
        let y = (60..300).map(|y| y as f32).find(|y| {
            // The first block of the shelf lies right of the sections.
            d.drag(pos2(126.0, *y), at);
            d.app.project.block(step).unwrap().slots[&hole.key]
                .block
                .is_some()
        });
        assert!(y.is_some() && left > 126.0);
        d.key(Key::Z, Modifiers::COMMAND);
        assert!(
            d.app.project.block(step).unwrap().slots[&hole.key]
                .block
                .is_none()
        );

        // Out of the canvas: gone. Undo brings it back.
        let from = d.rail(step);
        d.drag(from, pos2(200.0, 600.0));
        assert_eq!(ids(&d), [vec![head]]);
        d.key(Key::Z, Modifiers::COMMAND);
        assert_eq!(ids(&d), [vec![head, step]]);
        d.key(Key::Z, Modifiers::COMMAND | Modifiers::SHIFT);
        assert_eq!(ids(&d), [vec![head]]);
    }

    /// Keys while dragging take one block or a copy, and a copy from the menu stays in the hand until a click.
    #[test]
    fn hands_take_one_block_or_copies() {
        let mut d = Desk::new();
        let list = ["on_run", "wait", "say", "caption"].map(|op| block(&d.app, op));
        let list = d.app.project.renumbered(&list);
        let id: Vec<u64> = list.iter().map(|b| b.id).collect();
        let place = crate::program::Place::Loose(0, [0.0, 0.0]);
        d.app.project.put(list, &place);
        d.frame(Vec::new());
        let start = d.app.project.clone();
        let ops = |d: &Desk| -> Vec<Vec<String>> {
            let s = &d.app.project.sheets[0].stacks;
            s.iter()
                .map(|s| s.blocks.iter().map(|b| b.op.clone()).collect())
                .collect()
        };
        let all = vec!["on_run", "wait", "say", "caption"];
        let (from, free) = (d.rail(id[1]), pos2(700.0, 560.0));
        for (keys, left, taken) in [
            (
                Modifiers::NONE,
                vec!["on_run"],
                vec!["wait", "say", "caption"],
            ),
            (
                Modifiers::COMMAND,
                vec!["on_run", "say", "caption"],
                vec!["wait"],
            ),
            (Modifiers::ALT, all.clone(), vec!["wait", "say", "caption"]),
            (
                Modifiers::COMMAND | Modifiers::ALT,
                all.clone(),
                vec!["wait"],
            ),
        ] {
            d.modifiers = keys;
            d.drag(from, free);
            d.modifiers = Modifiers::NONE;
            assert_eq!(ops(&d), [left, taken], "{keys:?}");
            let mut seen = std::collections::HashSet::new();
            d.app.project.visit(&mut |b| assert!(seen.insert(b.id)));
            d.key(Key::Z, Modifiers::COMMAND);
            assert!(d.app.project == start);
        }

        // Follows the pointer without a button; a click over a slot only lets go.
        d.click(from);
        d.key(Key::D, Modifiers::COMMAND);
        d.frame(vec![Event::PointerMoved(pos2(720.0, 400.0))]);
        d.frame(vec![Event::PointerMoved(free)]);
        assert!(d.app.canvas.drag.is_some() && d.app.project == start);
        d.click(free);
        assert!(d.app.canvas.drag.is_none() && d.app.canvas.edit.is_none());
        assert_eq!(ops(&d), [all.clone(), vec!["wait"]]);
        d.key(Key::Z, Modifiers::COMMAND);
        // Escape gives it up.
        d.click(from);
        d.key(Key::D, Modifiers::COMMAND);
        d.key(Key::Escape, Modifiers::NONE);
        assert!(d.app.canvas.drag.is_none() && d.app.project == start);
        // A button of the window is not pressed by the click that lets go there.
        d.click(from);
        d.key(Key::D, Modifiers::COMMAND);
        let page = d.app.category;
        d.click(pos2(60.0, 330.0));
        assert!(d.app.category == page && d.app.canvas.drag.is_none());
        assert!(d.app.project == start);
    }

    /// Menus have room for their entries.
    #[test]
    fn menus_are_large_enough() {
        let mut d = Desk::new();
        for (op, least) in [("on_key", 250.0), ("math", 160.0), ("data", 400.0)] {
            d.app.project = Project::default();
            let b = block(&d.app, op);
            d.app.add(&[b]);
            d.frame(Vec::new());
            let laid = d.laid(0);
            let hole = laid.holes.iter().find(|h| h.take.is_picked()).unwrap();
            let at = d.app.zoom().point(hole.rect.center());
            d.click(at);
            d.frame(Vec::new());
            let r = d
                .ctx
                .memory(|m| m.area_rect(egui::Id::unique("slot")))
                .unwrap();
            assert!(r.height() > least && r.bottom() <= 920.0, "{op}: {r:?}");
            d.key(Key::Escape, Modifiers::NONE);
        }
    }

    /// A function with new values keeps the rest of its calls.
    #[test]
    fn functions_change_with_their_calls() {
        let mut d = Desk::new();
        let ctx = d.ctx.clone();
        let mut dialog = Dialog::function(None);
        if let Dialog::Function { f, .. } = &mut dialog {
            f.params.push(Param {
                key: "p0".into(),
                name: "高さ".into(),
            });
        }
        assert!(d.app.decide(dialog, &ctx).is_none());
        let f = d.app.project.functions[0].clone();
        let mut call = block(&d.app, &format!("{CALL}{}", f.id));
        call.slots.get_mut("p0").unwrap().lit = Lit::Num(7.0);
        d.app.add(&[call]);
        let id = d.app.canvas.chosen.unwrap();
        let mut g = f;
        g.params.push(Param {
            key: "p1".into(),
            name: "幅".into(),
        });
        d.app.change_function(g);
        let b = d.app.project.block(id).unwrap();
        assert_eq!(b.slots["p0"].lit, Lit::Num(7.0));
        assert_eq!(b.slots["p1"].lit, Lit::Num(0.0));
        d.frame(Vec::new());
    }
}
