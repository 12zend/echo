//! The canvas: moving blocks, joining them and changing their slots.

use std::collections::HashMap;

use eframe::egui::{
    self, Align2, Color32, FontId, Id, Key, LayerId, Order, PointerButton, Pos2, Rect, Sense,
    Stroke, StrokeKind, Ui, Vec2, pos2, vec2,
};

use super::app::{App, Dialog};
use super::layout::{self, BETWEEN, FONT, Hole, Laid};
use super::style::{self, ACCENT, BAD, CANVAS, Marks, Zoom};
use crate::blocks::{self, CALL, DEFINE, Kind, PARAM, Take};
use crate::formula::{self, Scope};
use crate::menus::{self, Choice};
use crate::program::{Block, Lit, Place, Project};

/// Width at which the wording of a block breaks.
pub const WRAP: f32 = 430.0;

/// Blocks in the hand.
pub(super) struct Drag {
    pub blocks: Vec<Block>,
    /// Pointer from the top left corner of the first block, on the canvas.
    pub grab: Vec2,
    /// The program before, to come back to.
    pub before: Project,
    /// They follow the pointer without a button, until the next click.
    pub held: bool,
}

/// Slot that is being changed.
pub(super) struct Edit {
    pub block: u64,
    pub key: String,
    pub take: Take,
    pub text: String,
    rect: Rect,
    fresh: bool,
    /// Entries of the menu, once: some menus are long.
    choices: Vec<Choice>,
}

pub(super) struct Canvas {
    pub pan: Vec2,
    pub zoom: f32,
    pub drag: Option<Drag>,
    pub edit: Option<Edit>,
    pub chosen: Option<u64>,
    /// Block to bring into view.
    pub go: Option<u64>,
    /// Put the stacks beside each other as soon as their sizes are known.
    pub tidy: bool,
    moving: bool,
    /// Place of the canvas in the last frame.
    pub rect: Rect,
    widths: HashMap<String, f32>,
}

impl Default for Canvas {
    fn default() -> Self {
        Self {
            pan: vec2(24.0, 24.0),
            zoom: 1.0,
            drag: None,
            edit: None,
            chosen: None,
            go: None,
            tidy: false,
            moving: false,
            rect: Rect::NOTHING,
            widths: HashMap::new(),
        }
    }
}

/// Number as people type it, also with the wide digits of a Japanese keyboard.
pub(super) fn number(text: &str) -> Option<f64> {
    let plain: String = text
        .trim()
        .chars()
        .map(|c| match c {
            '０'..='９' => char::from(b'0' + (c as u32 - '０' as u32) as u8),
            '．' => '.',
            '−' | 'ー' | '－' => '-',
            'ｅ' | 'Ｅ' => 'e',
            c => c,
        })
        .filter(|c| !matches!(c, ',' | '，'))
        .collect();
    plain.parse().ok().filter(|x: &f64| x.is_finite())
}

/// Takes the keyboard from the text field that has it.
pub(super) fn quiet(ctx: &egui::Context) {
    ctx.memory_mut(|m| {
        if let Some(id) = m.focused() {
            m.surrender_focus(id);
        }
    });
}

impl App {
    pub(super) fn zoom(&self) -> Zoom {
        Zoom {
            origin: self.canvas.rect.min + self.canvas.pan,
            scale: self.canvas.zoom,
        }
    }

    pub(super) fn lay(&mut self, ctx: &egui::Context, list: &[Block], at: Pos2, wrap: f32) -> Laid {
        let widths = std::cell::RefCell::new(std::mem::take(&mut self.canvas.widths));
        let measure = |t: &str| {
            if let Some(w) = widths.borrow().get(t) {
                return *w;
            }
            let font = FontId::proportional(FONT);
            let w = ctx.fonts_mut(|f| f.layout_no_wrap(t.into(), font, Color32::WHITE).size().x);
            widths.borrow_mut().insert(t.into(), w);
            w
        };
        let laid = layout::stack(&self.project, list, at, wrap, &measure);
        let mut widths = widths.into_inner();
        if widths.len() > 20_000 {
            widths.clear();
        }
        self.canvas.widths = widths;
        laid
    }

    pub(super) fn canvas(&mut self, ui: &mut Ui) {
        let ctx = ui.ctx().clone();
        let rect = ui.available_rect_before_wrap();
        self.canvas.rect = rect;
        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, CANVAS);
        self.move_view(&ctx, &response);
        self.sheet = self.sheet.min(self.project.sheets.len() - 1);
        let mut laid = self.lay_sheet(&ctx);
        if std::mem::take(&mut self.canvas.tidy) && !laid.is_empty() {
            self.tidy(&laid);
            self.arrived();
            laid = self.lay_sheet(&ctx);
        }
        if let Some(id) = self.canvas.go.take()
            && let Some(c) = laid.iter().find_map(|l| l.card(id))
        {
            let want = rect.size() * 0.5 - vec2(120.0, 0.0);
            self.canvas.pan = want - c.rect.min.to_vec2() * self.canvas.zoom;
        }
        self.dots(&painter);
        let z = self.zoom();
        let bad: Vec<u64> = self.problems().iter().map(|p| p.block).collect();
        let marks = Marks {
            chosen: self.canvas.chosen,
            live: &self.status.at,
            bad: &bad,
        };
        for l in &laid {
            style::paint(&painter, &z, l, &marks);
        }
        if laid.is_empty() && self.canvas.drag.is_none() {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "左からブロックを引いてきて、ここで組み立てます\n「ファイル → 見本」から始めることもできます",
                FontId::proportional(15.0),
                Color32::from_gray(130),
            );
        }
        self.touch(&ctx, &response, &laid);
        self.carry(&ctx, &laid);
        self.edit(&ctx);
        self.menu(&response, &laid);
    }

    fn lay_sheet(&mut self, ctx: &egui::Context) -> Vec<Laid> {
        let stacks = self.project.sheets[self.sheet].stacks.clone();
        stacks
            .iter()
            .map(|s| self.lay(ctx, &s.blocks, s.at.into(), WRAP))
            .collect()
    }

    /// Puts the stacks into columns.
    fn tidy(&mut self, laid: &[Laid]) {
        let (mut at, mut wide) = (pos2(0.0, 0.0), 0.0_f32);
        for (s, l) in self.project.sheets[self.sheet].stacks.iter_mut().zip(laid) {
            let size = l.rect.map_or(Vec2::ZERO, |r| r.size());
            if at.y > 0.0 && at.y + size.y > 900.0 {
                at = pos2(at.x + wide + 40.0, 0.0);
                wide = 0.0;
            }
            s.at = at.into();
            at.y += size.y + 32.0;
            wide = wide.max(size.x);
        }
        self.canvas.pan = vec2(24.0, 24.0);
    }

    fn dots(&self, p: &egui::Painter) {
        let z = self.zoom();
        let step = 24.0 * z.scale;
        if step < 10.0 {
            return;
        }
        let r = self.canvas.rect;
        let first = |lo: f32, o: f32| lo + (o - lo).rem_euclid(step);
        let mut y = first(r.top(), z.origin.y);
        while y < r.bottom() {
            let mut x = first(r.left(), z.origin.x);
            while x < r.right() {
                p.circle_filled(pos2(x, y), 0.9, Color32::from_white_alpha(16));
                x += step;
            }
            y += step;
        }
    }

    fn move_view(&mut self, ctx: &egui::Context, response: &egui::Response) {
        let held = self.canvas.drag.as_ref().is_some_and(|d| d.held);
        let over = |p| held && self.canvas.rect.contains(p);
        let over =
            response.contains_pointer() || ctx.input(|i| i.pointer.hover_pos()).is_some_and(over);
        if over && self.canvas.edit.is_none() {
            let (scroll, zoom, at) = ctx.input(|i| {
                (
                    i.smooth_scroll_delta(),
                    i.zoom_delta(),
                    i.pointer.hover_pos(),
                )
            });
            if let (true, Some(at)) = (zoom != 1.0, at) {
                let new = (self.canvas.zoom * zoom).clamp(0.2, 2.5);
                let from = at - self.canvas.rect.min;
                self.canvas.pan = from - (from - self.canvas.pan) * (new / self.canvas.zoom);
                self.canvas.zoom = new;
            } else {
                self.canvas.pan += scroll;
            }
        }
        if self.canvas.moving || response.dragged_by(PointerButton::Middle) {
            self.canvas.pan += ctx.input(|i| i.pointer.delta());
            self.canvas.moving &= ctx.input(|i| i.pointer.any_down());
        }
    }

    fn touch(&mut self, ctx: &egui::Context, response: &egui::Response, laid: &[Laid]) {
        // The click that lets go of blocks does nothing else.
        if self.canvas.drag.is_some() {
            return;
        }
        let z = self.zoom();
        let hit = |p: Pos2| {
            let p = z.back(p);
            laid.iter().rev().find_map(|l| Some((l, l.card_at(p)?)))
        };
        if response.drag_started_by(PointerButton::Primary) {
            let press = ctx.input(|i| i.pointer.press_origin());
            match press.and_then(|p| Some((p, hit(p)?.1.clone()))) {
                Some((p, card)) => {
                    let before = self.project.clone();
                    // Command: this block only. Option: a copy.
                    let (alone, copy) = ctx.input(|i| (i.modifiers.command, i.modifiers.alt));
                    let blocks = if copy {
                        self.copies(card.id, !alone)
                    } else {
                        self.project.take(card.id, !alone)
                    };
                    self.canvas.chosen = blocks.first().map(|b| b.id);
                    self.canvas.edit = None;
                    quiet(ctx);
                    self.canvas.drag = Some(Drag {
                        blocks,
                        grab: z.back(p) - card.rect.min,
                        before,
                        held: false,
                    });
                }
                None => self.canvas.moving = true,
            }
        }
        if response.clicked_by(PointerButton::Primary)
            && let Some(p) = response.interact_pointer_pos()
        {
            let found = hit(p).map(|(l, c)| (c.id, l.hole_at(z.back(p)).cloned()));
            self.close_edit(ctx, true);
            self.canvas.chosen = found.as_ref().map(|f| f.0);
            if let Some((_, Some(h))) = found {
                self.open_edit(&h);
            }
        }
        if response.secondary_clicked()
            && let Some(p) = response.interact_pointer_pos()
        {
            self.canvas.chosen = hit(p).map(|(_, c)| c.id);
        }
        // What a block does, for those who wait on it.
        if self.canvas.drag.is_none() && self.canvas.edit.is_none() {
            let about = response
                .hover_pos()
                .and_then(hit)
                .and_then(|(_, c)| self.project.block(c.id))
                .and_then(|b| blocks::form(&self.project, &b.op));
            if let Some(f) = about {
                response.clone().on_hover_ui_at_pointer(|ui| {
                    ui.set_max_width(320.0);
                    ui.label(f.about);
                });
            }
        }
    }

    /// Place for the blocks in the hand, if they are close to one.
    fn target(&self, laid: &[Laid], at: Pos2, pointer: Pos2) -> Option<(Place, Rect)> {
        let drag = self.canvas.drag.as_ref()?;
        let kind = blocks::form(&self.project, &drag.blocks.first()?.op)?.kind;
        match kind {
            Kind::Head => None,
            Kind::Value(ty) => {
                let near = |h: &&Hole| {
                    h.take.accepts(ty)
                        && (h.rect.expand(3.0).contains(pointer)
                            || h.rect.expand(8.0).contains(at + vec2(6.0, 12.0)))
                };
                // The innermost one that fits.
                laid.iter()
                    .rev()
                    .find_map(|l| l.holes.iter().rev().find(near))
                    .map(|h| (Place::Slot(h.block, h.key.clone()), h.rect))
            }
            Kind::Step | Kind::Last => laid
                .iter()
                .flat_map(|l| &l.joints)
                .filter_map(|j| {
                    let d = at - j.at;
                    let ok = d.y.abs() < 22.0 && d.x > -50.0 && d.x < j.width.max(60.0);
                    ok.then(|| (d.y.abs() + 0.3 * d.x.abs(), j))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, j)| {
                    let r = Rect::from_min_size(j.at - vec2(0.0, 1.5), vec2(j.width, BETWEEN));
                    (j.place.clone(), r)
                }),
        }
    }

    /// Blocks in the hand.
    fn carry(&mut self, ctx: &egui::Context, laid: &[Laid]) {
        let Some(drag) = &mut self.canvas.drag else {
            return;
        };
        if drag.held {
            // Nothing below takes the click that lets go.
            let screen = ctx.content_rect();
            egui::Area::new(Id::unique("under the hand"))
                .order(Order::Foreground)
                .fixed_pos(screen.min)
                .show(ctx, |ui| ui.allocate_rect(screen, Sense::click_and_drag()));
            drag.held = !ctx.input(|i| i.pointer.primary_pressed());
        }
        let (held, grab, blocks) = (drag.held, drag.grab, drag.blocks.clone());
        let Some(pointer) = ctx.input(|i| i.pointer.latest_pos()) else {
            return;
        };
        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            if let Some(d) = self.canvas.drag.take() {
                self.project = d.before;
            }
            return;
        }
        let z = self.zoom();
        let at = z.back(pointer) - grab;
        let over = self.canvas.rect.contains(pointer);
        let target = over
            .then(|| self.target(laid, at, z.back(pointer)))
            .flatten();
        let layer = LayerId::new(Order::Tooltip, Id::unique("in the hand"));
        let painter = ctx.layer_painter(layer);
        if let Some((_, r)) = &target {
            let r = z.rect(*r).expand(1.5);
            painter.rect(
                r,
                4.0,
                ACCENT.gamma_multiply(0.35),
                Stroke::new(2.0, ACCENT),
                StrokeKind::Outside,
            );
        }
        let hand = self.lay(ctx, &blocks, at, WRAP);
        style::paint(&painter, &z, &hand, &Marks::default());
        if !over {
            let text = "ここで離すと消えます";
            painter.text(
                pointer + vec2(14.0, -14.0),
                Align2::LEFT_BOTTOM,
                text,
                FontId::proportional(13.0),
                style::BAD,
            );
        }
        ctx.request_repaint();
        ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
        if !held && !ctx.input(|i| i.pointer.any_down()) {
            self.canvas.drag = None;
            if over {
                let place = target.map_or(Place::Loose(self.sheet, at.into()), |t| t.0);
                self.canvas.chosen = blocks.first().map(|b| b.id);
                self.project.put(blocks, &place);
            }
        }
    }

    // Slots.

    fn open_edit(&mut self, h: &Hole) {
        let Some(b) = self.project.block(h.block) else {
            return;
        };
        if h.take == Take::Truth {
            return;
        }
        let text = b
            .slots
            .get(&h.key)
            .map(|s| s.lit.text())
            .unwrap_or_default();
        self.canvas.edit = Some(Edit {
            choices: menus::choices(&self.project, h.take),
            block: h.block,
            key: h.key.clone(),
            take: h.take,
            // A menu starts with an empty search.
            text: if matches!(h.take, Take::Var | Take::List | Take::Pick(_)) {
                String::new()
            } else {
                text
            },
            rect: h.rect,
            fresh: true,
        });
    }

    /// Ends the change of a slot, and keeps what was typed when `keep` is set.
    pub(super) fn close_edit(&mut self, ctx: &egui::Context, keep: bool) {
        let Some(e) = self.canvas.edit.take() else {
            return;
        };
        ctx.memory_mut(|m| m.surrender_focus(Id::unique("slot text")));
        if !keep {
            return;
        }
        let lit = match e.take {
            // A formula becomes blocks. What cannot be read stays as it was typed, and shows up under the
            // problems.
            Take::Num | Take::Field => match number(&e.text) {
                Some(x) => Lit::Num(x),
                None if e.text.trim().is_empty() => return,
                None => {
                    self.set_slot(e.block, &e.key, Lit::Text(e.text));
                    self.project.settle();
                    return;
                }
            },
            Take::Any => number(&e.text).map_or(Lit::Text(e.text), Lit::Num),
            Take::Text | Take::Thing | Take::Signal => Lit::Text(e.text),
            _ => return,
        };
        self.set_slot(e.block, &e.key, lit);
    }

    pub(super) fn set_slot(&mut self, block: u64, key: &str, lit: Lit) {
        let Some(s) = self
            .project
            .block_mut(block)
            .and_then(|b| b.slots.get_mut(key))
        else {
            return;
        };
        if s.lit != lit {
            s.lit = lit;
        }
    }

    fn edit(&mut self, ctx: &egui::Context) {
        let Some(mut e) = self.canvas.edit.take() else {
            return;
        };
        if self.project.block(e.block).is_none() {
            return;
        }
        let z = self.zoom();
        let r = z.rect(e.rect);
        let typed = matches!(
            e.take,
            Take::Num | Take::Field | Take::Any | Take::Text | Take::Thing | Take::Signal
        );
        let at = if typed {
            r.min
        } else {
            r.left_bottom() + vec2(0.0, 3.0)
        };
        let (mut done, mut keep) = (false, true);
        let mut set = None;
        let now = self.project.block(e.block).and_then(|b| b.fixed(&e.key));
        let area = egui::Area::new(Id::unique("slot"))
            .order(Order::Foreground)
            .fixed_pos(at)
            .constrain(true)
            .show(ctx, |ui| {
                let frame = egui::Frame::popup(ui.style()).inner_margin(if typed { 3 } else { 8 });
                frame.show(ui, |ui| {
                    if e.take == Take::Color {
                        set = color_picker(ui, &mut e.text);
                        return;
                    }
                    let formula = matches!(e.take, Take::Num | Take::Field);
                    let wide = if e.take == Take::Field {
                        (r.width() + 30.0).max(240.0)
                    } else if typed {
                        (r.width() + 30.0).max(140.0)
                    } else {
                        340.0
                    };
                    let mut field = egui::TextEdit::singleline(&mut e.text)
                        .id(Id::unique("slot text"))
                        .desired_width(wide);
                    if !typed {
                        field = field.hint_text("探す");
                    }
                    let out = field.show(ui);
                    if e.fresh {
                        out.response.request_focus();
                        let mut state = out.state;
                        let all = egui::text::CCursorRange::two(
                            egui::text::CCursor::new(0),
                            egui::text::CCursor::new(e.text.chars().count()),
                        );
                        state.cursor.set_char_range(Some(all));
                        state.store(ui.ctx(), out.response.id);
                    }
                    let (enter, escape) =
                        ui.input(|i| (i.key_pressed(Key::Enter), i.key_pressed(Key::Escape)));
                    if escape {
                        (done, keep) = (true, false);
                    }
                    if formula {
                        self.help(ui, &mut e, wide);
                    }
                    if formula || matches!(e.take, Take::Any | Take::Text) {
                        done |= enter;
                        return;
                    }
                    // Names are offered until something is typed; long menus are searched.
                    let word = e.text.to_lowercase();
                    let hit = |c: &&Choice| {
                        typed && e.fresh
                            || word.is_empty()
                            || [&c.label, &c.id, &c.group, &c.about]
                                .iter()
                                .any(|t| t.to_lowercase().contains(&word))
                    };
                    let list: Vec<&Choice> = e.choices.iter().filter(hit).collect();
                    if typed && enter {
                        done = true;
                    } else if enter && let Some(c) = list.first() {
                        set = Some(c.id.clone());
                        done = true;
                    }
                    if let Some(id) = choose(ui, &list, now.as_deref(), wide) {
                        set = Some(id);
                        done = true;
                    }
                    let what = match e.take {
                        Take::Var => "変数",
                        Take::List => "リスト",
                        _ => return,
                    };
                    if ui.button(format!("＋ 新しい{what}")).clicked() {
                        self.dialog = Some(Dialog::name(e.take, Some((e.block, e.key.clone()))));
                        (done, keep) = (true, false);
                    }
                });
            });
        let picked = set.is_some();
        if let Some(id) = set {
            self.set_slot(e.block, &e.key, Lit::Text(id.clone()));
            keep = false;
        }
        // A click beside it ends it; those on the canvas are seen there.
        let outside = !e.fresh
            && ctx.input(|i| i.pointer.any_pressed())
            && ctx
                .input(|i| i.pointer.interact_pos())
                .is_some_and(|p| !area.response.rect.contains(p) && !self.canvas.rect.contains(p));
        e.fresh = false;
        self.canvas.edit = Some(e);
        if done || outside {
            self.close_edit(ctx, keep && !picked);
        }
    }

    /// Under a formula: what is wrong with it, and words that begin like the last one.
    fn help(&self, ui: &mut Ui, e: &mut Edit, wide: f32) {
        ui.set_max_width(wide);
        let scope = Scope {
            project: &self.project,
            inside: self.function_of(e.block),
        };
        if number(&e.text).is_some() || e.text.trim().is_empty() {
            return;
        }
        ui.label(match scope.parse(&e.text) {
            Ok(_) => egui::RichText::new("Enter で、ブロックに組み上がります").small(),
            Err(why) => egui::RichText::new(why).small().color(BAD),
        });
        let word: String = e
            .text
            .chars()
            .rev()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        let word: String = word.chars().rev().collect();
        if word.is_empty() || word.starts_with(|c: char| c.is_ascii_digit()) {
            return;
        }
        let mut hit = formula::known_words(&scope);
        hit.retain(|(w, _)| w.starts_with(&word) && *w != word);
        for (w, about) in hit.iter().take(6) {
            let text = format!("{w}　{about}");
            if ui
                .selectable_label(false, egui::RichText::new(text).small())
                .clicked()
            {
                let name = w.split('(').next().unwrap_or(w);
                e.text.truncate(e.text.len() - word.len());
                e.text += name;
                if w.contains('(') {
                    e.text.push('(');
                }
                e.fresh = true;
            }
        }
    }

    /// Function whose steps hold a block.
    fn function_of(&self, id: u64) -> Option<usize> {
        let stack = self.project.stacks().find(|s| {
            let mut here = false;
            s.blocks
                .iter()
                .for_each(|b| b.visit(&mut |b| here |= b.id == id));
            here
        })?;
        let f = stack.blocks.first()?.op.strip_prefix(DEFINE)?;
        self.project.functions.iter().position(|g| g.id == f)
    }

    // Menu and keys.

    fn menu(&mut self, response: &egui::Response, laid: &[Laid]) {
        let chosen = self.canvas.chosen;
        let mut tidy = false;
        response.context_menu(|ui| {
            let Some(id) = chosen.filter(|id| laid.iter().any(|l| l.card(*id).is_some())) else {
                if ui.button("貼り付け").clicked() {
                    ui.ctx()
                        .send_viewport_cmd(egui::ViewportCommand::RequestPaste);
                }
                tidy = ui.button("ブロックを整列").clicked();
                return;
            };
            let Some(b) = self.project.block(id) else {
                return;
            };
            let (off, op) = (b.off, b.op.clone());
            let value =
                blocks::form(&self.project, &op).is_some_and(|f| matches!(f.kind, Kind::Value(_)));
            if !value && ui.button("この並びだけ実行").clicked() {
                self.run(Some(id));
            }
            if ui.button("複製　⌘D").clicked() {
                self.duplicate(ui.ctx(), false);
            }
            if !value && ui.button("ここから下を複製").clicked() {
                self.duplicate(ui.ctx(), true);
            }
            if ui.button("コピー").clicked() {
                self.copy(ui.ctx());
            }
            if ui
                .button(if off {
                    "使う"
                } else {
                    "使わない（飛ばす）"
                })
                .clicked()
                && let Some(b) = self.project.block_mut(id)
            {
                b.off = !off;
            }
            let function = [DEFINE, CALL, PARAM]
                .iter()
                .find_map(|p| op.strip_prefix(p));
            if let Some(f) = function
                && ui.button("関数を変える…").clicked()
            {
                let id = f.split(':').next().unwrap_or(f);
                self.dialog = self.project.function(id).map(|f| Dialog::function(Some(f)));
            }
            ui.separator();
            if ui.button("消す").clicked() {
                self.project.take(id, false);
            }
            if !value && ui.button("ここから下を消す").clicked() {
                self.project.take(id, true);
            }
        });
        if tidy {
            self.canvas.tidy = true;
        }
    }

    /// The chosen block, and what is inside it.
    fn picked(&self) -> Option<Block> {
        self.project.block(self.canvas.chosen?).cloned()
    }

    pub(super) fn copy(&mut self, ctx: &egui::Context) {
        if let Some(b) = self.picked() {
            ctx.copy_text(serde_json::to_string(&[b]).unwrap_or_default());
        }
    }

    pub(super) fn paste(&mut self, text: &str) {
        let Ok(list) = serde_json::from_str::<Vec<Block>>(text) else {
            return self.error("貼り付けられるブロックがありません");
        };
        self.add(&list);
    }

    /// Copies of a block, and of those below it when `rest` is set.
    fn copies(&self, id: u64, rest: bool) -> Vec<Block> {
        self.project
            .renumbered(&self.project.clone().take(id, rest))
    }

    /// Copies the chosen block into the hand: the next click puts it down.
    pub(super) fn duplicate(&mut self, ctx: &egui::Context, rest: bool) {
        let Some(id) = self.canvas.chosen.filter(|_| self.canvas.drag.is_none()) else {
            return;
        };
        let blocks = self.copies(id, rest);
        if blocks.is_empty() {
            return;
        }
        self.close_edit(ctx, true);
        self.canvas.drag = Some(Drag {
            blocks,
            grab: vec2(12.0, 12.0),
            before: self.project.clone(),
            held: true,
        });
    }

    /// Puts copies of blocks beside the chosen one, or into view.
    pub(super) fn add(&mut self, list: &[Block]) {
        let list = self.project.renumbered(list);
        let Some(first) = list.first().map(|b| b.id) else {
            return;
        };
        let r = self.canvas.rect;
        let n = (self.project.stacks().count() % 8) as f32;
        let at = self.zoom().back(r.min + r.size() * 0.35) + vec2(18.0, 18.0) * n;
        self.project.put(list, &Place::Loose(self.sheet, at.into()));
        self.canvas.chosen = Some(first);
    }
}

/// List of choices with headings, `now` marked. Returns the one that was clicked.
fn choose(ui: &mut Ui, list: &[&Choice], now: Option<&str>, wide: f32) -> Option<String> {
    let mut out = None;
    if list.is_empty() {
        return out;
    }
    let mut entry = |ui: &mut Ui, c: &Choice, size: Vec2| {
        let text = egui::Button::selectable(now == Some(&c.id), &c.label).min_size(size);
        let mut r = ui.add(text);
        if !c.about.is_empty() {
            r = r.on_hover_text(&c.about);
        }
        if r.clicked() {
            out = Some(c.id.clone());
        }
    };
    // A popup keeps the height of its first frame, so it has to be said.
    let height = (ui.ctx().content_rect().height() - 140.0).clamp(120.0, 520.0);
    let area = egui::ScrollArea::vertical()
        .max_height(height)
        .min_scrolled_height(height);
    let short = |c: &&Choice| c.group.is_empty() && c.label.chars().count() <= 5;
    area.show(ui, |ui| {
        ui.set_min_width(wide);
        if list.len() > 12 && list.iter().all(short) {
            // Many short ones, such as keys, stand beside each other.
            const COLUMNS: usize = 5;
            let gap = ui.spacing().item_spacing.x;
            let size = vec2((wide - 12.0) / COLUMNS as f32 - gap, 26.0);
            for row in list.chunks(COLUMNS) {
                ui.horizontal(|ui| row.iter().for_each(|c| entry(ui, c, size)));
            }
            return;
        }
        let mut group = "";
        for c in list {
            if c.group != group {
                group = &c.group;
                ui.label(egui::RichText::new(group).small().color(ACCENT));
            }
            entry(ui, c, vec2(wide - 12.0, 0.0));
        }
    });
    out
}

/// Colour picker for `#rrggbb`. Returns the new colour while it changes.
fn color_picker(ui: &mut Ui, text: &mut String) -> Option<String> {
    let c = menus::color(text).unwrap_or([0.5; 3]);
    let mut c = Color32::from_rgb(
        (c[0] * 255.0).round() as u8,
        (c[1] * 255.0).round() as u8,
        (c[2] * 255.0).round() as u8,
    );
    let mut out = None;
    ui.spacing_mut().slider_width = 220.0;
    let changed =
        egui::color_picker::color_picker_color32(ui, &mut c, egui::color_picker::Alpha::Opaque);
    if changed {
        *text = format!("#{:02x}{:02x}{:02x}", c.r(), c.g(), c.b());
        out = Some(text.clone());
    }
    if ui
        .add(egui::TextEdit::singleline(text).desired_width(90.0))
        .changed()
        && menus::color(text).is_some()
    {
        out = Some(text.clone());
    }
    out
}

/// Keeps only things in the palette that the search finds.
pub(super) fn found(words: &str, about: &str, search: &str) -> bool {
    let all = format!("{words} {about}").to_lowercase();
    search
        .to_lowercase()
        .split_whitespace()
        .all(|w| all.contains(w))
}
