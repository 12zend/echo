//! Menus, lists and property pages.

use std::path::Path;
use std::sync::Arc;

use eframe::egui::{
    self, Align, Color32, ComboBox, Context, DragValue, Layout, RichText, ScrollArea, Slider, Ui,
};
use glam::{DQuat, DVec3};

use super::ACCENT;
use super::app::{After, App, Mode, Page};
use super::view::Tool;
use crate::doc::{
    BaseColor, ClearKind, EmissionColor, EmissionSpec, Exposure, ImageData, Interior, LampShape,
    Material, MetalKind, Note, NoteLevel, ObjectKind, Scalar, Sky, Tone,
};
use crate::import::length;
use crate::library;
use crate::phenomena;
use crate::render::develop;

/// Kinds of material a user can choose. Each sets the shares; the numbers stay.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Matte,
    Metal,
    Clear,
    /// Metal in places, by an image of the file.
    Mixed,
}

impl Kind {
    fn of(m: &Material) -> Self {
        if m.transmission.value > 0.5 && m.metallic.value <= 0.5 {
            Self::Clear
        } else if m.metallic.value > 0.5 && m.metallic.texture.is_some() {
            Self::Mixed
        } else if m.metallic.value > 0.5 {
            Self::Metal
        } else {
            Self::Matte
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Matte => "つや消し",
            Self::Metal => "金属",
            Self::Clear => "透明体",
            Self::Mixed => "金属とつや消し（画像で塗り分け）",
        }
    }

    fn set(self, m: &mut Material) {
        if self != Self::Mixed {
            m.metallic = Scalar::new(f32::from(u8::from(self == Self::Metal)));
            m.transmission = Scalar::new(f32::from(u8::from(self == Self::Clear)));
        }
    }
}

fn grid<R>(ui: &mut Ui, id: &str, f: impl FnOnce(&mut Ui) -> R) -> R {
    egui::Grid::new(id)
        .num_columns(2)
        .spacing([10.0, 6.0])
        .min_col_width(86.0)
        .show(ui, f)
        .inner
}

/// Drag field whose step is 1 % of the value.
fn proportional<N: egui::emath::Numeric>(v: &mut N) -> DragValue<'_> {
    let step = (v.to_f64().abs() * 0.01).max(1e-7);
    DragValue::new(v).speed(step)
}

fn heading(ui: &mut Ui, text: &str) {
    ui.add_space(8.0);
    ui.label(RichText::new(text).strong().color(Color32::from_gray(235)));
}

fn hint(ui: &mut Ui, text: impl Into<String>) {
    ui.label(RichText::new(text).small().color(Color32::from_gray(150)));
}

fn vec_row(ui: &mut Ui, label: &str, v: &mut DVec3, speed: f64, suffix: &str) {
    ui.label(label);
    ui.horizontal(|ui| {
        for (i, c) in ["X", "Y", "Z"].iter().enumerate() {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.add(
                DragValue::new(&mut v[i])
                    .speed(speed)
                    .max_decimals(3)
                    .suffix(suffix),
            )
            .on_hover_text(*c);
        }
    });
    ui.end_row();
}

fn notes(ui: &mut Ui, list: &[Note]) {
    for (level, title, color) in [
        (NoteLevel::Assumed, "仮定", ACCENT),
        (
            NoteLevel::Dropped,
            "使わなかった",
            Color32::from_rgb(235, 120, 120),
        ),
        (
            NoteLevel::Converted,
            "そのまま変換",
            Color32::from_rgb(130, 200, 130),
        ),
    ] {
        let lines: Vec<&Note> = list.iter().filter(|n| n.level == level).collect();
        if lines.is_empty() {
            continue;
        }
        ui.label(RichText::new(title).small().strong().color(color));
        for n in lines {
            ui.horizontal_top(|ui| {
                ui.label(RichText::new("・").small().color(color));
                ui.add(egui::Label::new(RichText::new(&n.text).small()).wrap());
            });
        }
    }
}

fn emission_color(ui: &mut Ui, c: &mut EmissionColor) {
    ui.label("光の色");
    ui.horizontal(|ui| {
        let mut body = matches!(c, EmissionColor::Blackbody(_));
        if ui.selectable_value(&mut body, true, "色温度").clicked() {
            *c = EmissionColor::Blackbody(4000.0);
        }
        if ui.selectable_value(&mut body, false, "色").clicked() {
            *c = EmissionColor::Rgb([1.0; 3]);
        }
        match c {
            EmissionColor::Blackbody(k) => {
                ui.add(
                    DragValue::new(k)
                        .speed(20.0)
                        .range(1000.0..=20000.0)
                        .suffix(" K"),
                );
            }
            EmissionColor::Rgb(rgb) => {
                ui.color_edit_button_rgb(rgb);
            }
        }
    });
    ui.end_row();
}

/// Rows for the inputs of a catalogue entry. Values that equal the default are not stored.
fn inputs(
    ui: &mut Ui,
    list: &[echo_phenomena::Input],
    given: &mut std::collections::BTreeMap<String, f64>,
    can_set: impl Fn(&echo_phenomena::Input) -> bool,
) {
    for i in list {
        ui.label(i.label);
        let mut x = given.get(i.key).copied().unwrap_or(i.default);
        let unit = if i.unit == "1" {
            String::new()
        } else {
            format!(" {}", i.unit)
        };
        let wide = i.min > 0.0 && i.max / i.min > 100.0;
        let slider = Slider::new(&mut x, i.min..=i.max)
            .logarithmic(wide)
            .suffix(unit);
        let on = can_set(i);
        let r = ui.add_enabled(on, slider);
        if r.changed() {
            if x == i.default {
                given.remove(i.key);
            } else {
                given.insert(i.key.into(), x);
            }
        }
        if on {
            r.on_hover_text(format!(
                "現実の値 {} {}。右クリックで戻す",
                i.default, i.unit
            ))
            .context_menu(|ui| {
                if ui.button("現実の値に戻す").clicked() {
                    given.remove(i.key);
                    ui.close();
                }
            });
        } else {
            r.on_disabled_hover_text("「空と地面」の空気の設定で決まる");
        }
        ui.end_row();
    }
}

/// Choice of a finish of the catalogue.
fn finish(ui: &mut Ui, m: &mut Material) {
    use echo_phenomena::surfaces;
    let now = m.finish.as_ref().and_then(|f| surfaces::find(&f.id));
    grid(ui, "finish", |ui| {
        ui.label("仕上げ");
        ComboBox::from_id_salt("finish")
            .selected_text(now.map_or("なし（下の設定）", |f| f.label))
            .width(200.0)
            .show_ui(ui, |ui| {
                if ui
                    .selectable_label(now.is_none(), "なし（下の設定）")
                    .clicked()
                {
                    m.finish = None;
                }
                for f in surfaces::FINISHES {
                    let on = now.is_some_and(|n| n.id == f.id);
                    if ui
                        .selectable_label(on, f.label)
                        .on_hover_text(f.about)
                        .clicked()
                        && !on
                    {
                        m.finish = Some(phenomena::Finish {
                            id: f.id.into(),
                            inputs: std::collections::BTreeMap::new(),
                        });
                    }
                }
            });
        ui.end_row();
        if let (Some(f), Some(e)) = (&mut m.finish, now)
            && f.id == e.id
        {
            inputs(ui, e.inputs, &mut f.inputs, |_| true);
        }
    });
    if let Some(e) = now {
        hint(ui, e.about);
        if e.clear {
            hint(ui, "光が中を通るので、閉じた形にだけ使えます。");
        }
    }
}

/// Settings of the shared air.
fn air(ui: &mut Ui, a: &mut crate::doc::Air) {
    grid(ui, "air", |ui| {
        ui.label("気温");
        ui.add(
            DragValue::new(&mut a.celsius)
                .speed(0.2)
                .range(-60.0..=60.0)
                .suffix(" °C"),
        );
        ui.end_row();
        ui.label("湿度");
        ui.add(
            DragValue::new(&mut a.humidity)
                .speed(0.5)
                .range(0.0..=100.0)
                .suffix(" %"),
        );
        ui.end_row();
        ui.label("風（X と Z）");
        ui.horizontal(|ui| {
            for w in &mut a.wind {
                ui.add(
                    DragValue::new(w)
                        .speed(0.02)
                        .range(-40.0..=40.0)
                        .suffix(" m/s"),
                );
            }
        });
        ui.end_row();
        ui.label("動かす時間");
        ui.horizontal(|ui| {
            let mut auto = a.time.is_none();
            if ui.checkbox(&mut auto, "自動").changed() {
                a.time = (!auto).then_some(5.0);
            }
            if let Some(t) = &mut a.time {
                ui.add(DragValue::new(t).speed(0.1).range(0.0..=1e5).suffix(" 秒"));
            }
        });
        ui.end_row();
        ui.label("範囲");
        let mut auto = a.range.is_none();
        if ui.checkbox(&mut auto, "物のまわりに合わせる").changed() {
            a.range = (!auto).then_some([[-1.0, 0.0, -1.0], [1.0, 2.0, 1.0]]);
        }
        ui.end_row();
        if let Some(r) = &mut a.range {
            for (c, name) in r.iter_mut().zip(["低い角", "高い角"]) {
                ui.label(name);
                ui.horizontal(|ui| {
                    for x in c {
                        ui.add(DragValue::new(x).speed(0.05).suffix(" m"));
                    }
                });
                ui.end_row();
            }
        }
        ui.label("細かさ");
        ui.add(Slider::new(&mut a.cells, 24..=200).suffix(" 升"))
            .on_hover_text("一番長い辺の升の数。2 倍にすると時間は 10 倍ほどになる");
        ui.end_row();
        ui.label("陽炎");
        ui.checkbox(&mut a.haze, "暖かい空気で光を曲げる");
        ui.end_row();
        ui.label("横の端");
        let mut open = a.open;
        ui.horizontal(|ui| {
            ui.selectable_value(&mut open, true, "外の空気");
            ui.selectable_value(&mut open, false, "同じ景色が続く");
        });
        a.open = open;
        ui.end_row();
        ui.label("地面の湿り");
        ui.add(Slider::new(&mut a.wet, 0.0..=1.0))
            .on_hover_text("日なたの熱のうち水の蒸発に使われる割合。乾いた砂 0、草地 約 0.5");
        ui.end_row();
        ui.label("乱れの種");
        ui.add(DragValue::new(&mut a.seed).range(0..=999));
        ui.end_row();
    });
    hint(
        ui,
        "炎、電球、熱い物、湯気、線香が同じ空気を動かします。編集中は粗く、書き出しでは細かく計算します。",
    );
}

impl App {
    pub(super) fn panels(&mut self, ui: &mut Ui) {
        egui::Panel::top("top").show(ui, |ui| self.top(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status(ui));
        egui::Panel::left("list")
            .default_size(230.0)
            .show(ui, |ui| self.list(ui));
        egui::Panel::right("properties")
            .default_size(330.0)
            .show(ui, |ui| self.properties(ui));
    }

    fn top(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.menu_button("ファイル", |ui| {
                if ui.button("新規  ⌘N").clicked() {
                    self.leave(After::New);
                }
                if ui.button("開く…  ⌘O").clicked() {
                    self.choose_project();
                }
                if ui.button("保存  ⌘S").clicked() {
                    self.save(false);
                }
                if ui.button("別名で保存…  Shift+⌘S").clicked() {
                    self.save(true);
                }
                ui.separator();
                if ui.button("モデルを読み込む…  ⌘I").clicked() {
                    self.choose_models();
                }
                if ui.button("画像を保存…").clicked() {
                    self.save_picture();
                }
            });
            ui.menu_button("編集", |ui| {
                let (undo, redo) = self.history.len();
                if ui
                    .add_enabled(undo > 0, egui::Button::new("取り消す  ⌘Z"))
                    .clicked()
                {
                    self.undo();
                }
                if ui
                    .add_enabled(redo > 0, egui::Button::new("やり直す  Shift+⌘Z"))
                    .clicked()
                {
                    self.redo();
                }
                ui.separator();
                let some = self.selected.is_some();
                if ui
                    .add_enabled(some, egui::Button::new("複製  ⌘D"))
                    .clicked()
                {
                    self.duplicate();
                }
                if ui.add_enabled(some, egui::Button::new("削除  X")).clicked() {
                    self.delete();
                }
            });
            ui.separator();
            for (tool, name, key) in [
                (Tool::Move, "移動", "G"),
                (Tool::Rotate, "回転", "R"),
                (Tool::Scale, "拡大", "S"),
            ] {
                ui.selectable_value(&mut self.tool, tool, name)
                    .on_hover_text(format!(
                        "{key} キーですぐ動かす。続けて X / Y / Z で軸を固定"
                    ));
            }
            ui.separator();
            let mut free = self.free.is_some();
            if ui
                .selectable_label(!free, "カメラから見る")
                .on_hover_text("視点を動かすとカメラが動く")
                .clicked()
            {
                free = false;
            }
            if ui
                .selectable_label(free, "自由に見回す")
                .on_hover_text("カメラを置いたまま視点だけを動かす")
                .clicked()
            {
                free = true;
            }
            if free != self.free.is_some() {
                self.free = free.then_some(self.doc.camera);
            }
            if let Some(v) = self.free
                && ui.button("この視点をカメラにする").clicked()
            {
                self.doc.camera.eye = v.eye;
                self.doc.camera.target = v.target;
            }
            if ui.button("全体を表示  F").clicked() {
                self.frame_selection();
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let final_ =
                    egui::Button::new(RichText::new("レンダリング").strong().color(Color32::BLACK))
                        .fill(ACCENT);
                if ui
                    .add(final_)
                    .on_hover_text("書き出しの設定で最後まで計算する")
                    .clicked()
                {
                    self.start_final();
                }
                ui.separator();
                let mut mode = self.mode;
                ui.selectable_value(&mut mode, Mode::Live, "実際の光  2")
                    .on_hover_text("echo で光を計算して見せる。止まっている間、だんだん細かくなる");
                ui.selectable_value(&mut mode, Mode::Place, "配置  1")
                    .on_hover_text("軽い表示。材質と光は正確ではない");
                self.set_mode(mode);
            });
        });
    }

    fn status(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if self.loading > 0 {
                ui.spinner();
                ui.label("読み込んでいます");
            }
            if let Some((text, bad)) = &self.message {
                let color = if *bad {
                    Color32::from_rgb(240, 120, 110)
                } else {
                    Color32::from_gray(200)
                };
                ui.colored_label(color, text);
                if ui.small_button("×").clicked() {
                    self.message = None;
                }
            } else if self.loading == 0 {
                hint(
                    ui,
                    "ドラッグ: 見回す   Shift+ドラッグ: 横に動かす   スクロール: 近づく   クリック: 選ぶ",
                );
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if self.mode == Mode::Place {
                    return;
                }
                let p = &self.picture;
                if p.error.is_none() && !p.xyz.is_empty() {
                    let t = develop::shutter(&p.xyz, &self.doc.develop);
                    let t = if t < 0.4 {
                        format!("1/{:.0} 秒", 1.0 / t)
                    } else {
                        format!("{t:.1} 秒")
                    };
                    ui.label(format!(
                        "f/{} ・ {t} ・ ISO {:.0}",
                        self.doc.camera.f_number, self.doc.develop.iso
                    ));
                    ui.separator();
                    ui.label(format!(
                        "{} / {} サンプル ・ {:.0} 秒",
                        p.samples, p.spp, p.seconds
                    ));
                }
                if !p.done {
                    ui.spinner();
                }
            });
        });
    }

    fn list(&mut self, ui: &mut Ui) {
        ui.add_space(4.0);
        if ui
            .add_sized(
                [ui.available_width(), 28.0],
                egui::Button::new("＋ モデルを読み込む"),
            )
            .clicked()
        {
            self.choose_models();
        }
        ui.horizontal(|ui| {
            ui.label("照明を足す");
            if ui.button("面").clicked() {
                self.add_lamp(LampShape::Panel([1.0, 1.0]));
            }
            if ui.button("球").clicked() {
                self.add_lamp(LampShape::Ball(0.05));
            }
        });
        ui.menu_button("＋ 現象を足す", |ui| {
            for g in echo_phenomena::Group::ALL {
                ui.menu_button(g.label(), |ui| {
                    for p in echo_phenomena::entries().filter(|p| p.group == g) {
                        if ui.button(p.label).on_hover_text(p.about).clicked() {
                            self.add_phenomenon(p);
                            ui.close();
                        }
                    }
                });
            }
        });
        ui.separator();
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            let mut select = None;
            let air = self.doc.air();
            let changes = self.doc.world.changes.clone();
            for o in &mut self.doc.objects {
                let on = self.selected == Some(o.id);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut o.visible, "").on_hover_text("表示");
                    let icon = match o.kind {
                        ObjectKind::Model(_) => "",
                        ObjectKind::Lamp(_) => "照明: ",
                        ObjectKind::Phenomenon(_) => "現象: ",
                    };
                    if let ObjectKind::Phenomenon(u) = &o.kind {
                        let at = phenomena::placement(&o.transform);
                        match phenomena::peek(o.id, u, air.as_ref(), &at, &changes) {
                            None => {
                                ui.spinner().on_hover_text("計算しています");
                            }
                            Some(Err(e)) => {
                                ui.colored_label(Color32::from_rgb(240, 120, 110), "!")
                                    .on_hover_text(e);
                            }
                            Some(Ok(_)) => {}
                        }
                    }
                    let r = ui
                        .add(egui::Button::selectable(on, format!("{icon}{}", o.name)).truncate());
                    if r.clicked() {
                        select = Some((o.id, 0, Page::Object));
                    }
                });
                if let (true, ObjectKind::Model(parts)) = (on, &o.kind) {
                    for (i, p) in parts.iter().enumerate() {
                        let m = &self.doc.materials[p.material];
                        let warn = m.notes.iter().any(|n| n.level != NoteLevel::Converted);
                        ui.horizontal(|ui| {
                            ui.add_space(26.0);
                            let text = RichText::new(&m.name).small();
                            let r = ui.add(
                                egui::Button::selectable(
                                    self.part == i && self.page == Page::Material,
                                    text,
                                )
                                .truncate(),
                            );
                            if r.on_hover_text(&p.name).clicked() {
                                select = Some((o.id, i, Page::Material));
                            }
                            if warn && !m.suggestions.is_empty() {
                                ui.label(RichText::new("候補あり").small().color(ACCENT));
                            }
                        });
                    }
                }
            }
            if let Some((id, part, page)) = select {
                self.selected = Some(id);
                self.part = part;
                self.page = page;
            }
        });
    }

    fn properties(&mut self, ui: &mut Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            for (page, name) in [
                (Page::Object, "配置"),
                (Page::Material, "材質"),
                (Page::Sky, "空と地面"),
                (Page::Camera, "カメラ"),
                (Page::Output, "書き出し"),
            ] {
                ui.selectable_value(&mut self.page, page, name);
            }
        });
        ui.separator();
        ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| match self.page {
                Page::Object => self.object_page(ui),
                Page::Material => self.material_page(ui),
                Page::Sky => self.sky_page(ui),
                Page::Camera => self.camera_page(ui),
                Page::Output => self.output_page(ui),
            });
    }

    fn object_page(&mut self, ui: &mut Ui) {
        let Some(index) = self
            .doc
            .objects
            .iter()
            .position(|o| Some(o.id) == self.selected)
        else {
            hint(ui, "モデルか照明を選んでください。");
            return;
        };
        let bounds = self.doc.world_bounds(&self.doc.objects[index]);
        let materials: Vec<usize> = match &self.doc.objects[index].kind {
            ObjectKind::Model(parts) => parts.iter().map(|p| p.material).collect(),
            ObjectKind::Lamp(_) | ObjectKind::Phenomenon(_) => Vec::new(),
        };
        let shared = self.doc.world.air.is_some();
        let mut show = None;
        let o = &mut self.doc.objects[index];
        ui.text_edit_singleline(&mut o.name);
        heading(ui, "配置");
        grid(ui, "transform", |ui| {
            vec_row(ui, "位置", &mut o.transform.position, 0.01, " m");
            vec_row(ui, "回転", &mut o.transform.rotation_deg, 0.5, "°");
            vec_row(ui, "拡大率", &mut o.transform.scale, 0.01, "");
            ui.label("等倍で拡大");
            let mut k = o.transform.scale.x;
            let r = ui.add(
                DragValue::new(&mut k)
                    .speed(0.01)
                    .range(1e-6..=1e6)
                    .max_decimals(5),
            );
            if r.changed() && o.transform.scale.x != 0.0 {
                o.transform.scale *= k / o.transform.scale.x;
            }
            ui.end_row();
        });
        for k in 0..3 {
            if o.transform.scale[k].abs() < 1e-9 {
                o.transform.scale[k] = 1e-9;
            }
        }
        if let Some([lo, hi]) = bounds {
            let d = hi - lo;
            ui.horizontal(|ui| {
                ui.label(format!(
                    "大きさ  幅 {}  高さ {}  奥行 {}",
                    length(d.x),
                    length(d.y),
                    length(d.z)
                ));
            });
            ui.horizontal(|ui| {
                if ui.button("地面に置く").clicked() {
                    o.transform.position.y -= lo.y;
                }
                if ui.button("原点に戻す").clicked() {
                    o.transform.position -= (lo + hi) * 0.5;
                    o.transform.position.y += d.y * 0.5;
                }
            });
        }
        match &mut o.kind {
            ObjectKind::Model(_) => {
                heading(ui, "ファイルの単位と向き");
                let mut factor = None;
                ui.horizontal(|ui| {
                    for (name, k) in [
                        ("mm", 1e-3),
                        ("cm", 1e-2),
                        ("inch", 0.0254),
                        ("feet", 0.3048),
                    ] {
                        if ui
                            .button(name)
                            .on_hover_text(format!(
                                "1 を 1 {name} とみなす（いまの大きさの {k} 倍）"
                            ))
                            .clicked()
                        {
                            factor = Some(k);
                        }
                    }
                    if ui
                        .button("Z が上")
                        .on_hover_text("X 軸まわりに −90°")
                        .clicked()
                    {
                        let q = DQuat::from_rotation_x(-std::f64::consts::FRAC_PI_2);
                        o.transform.set_rotation(o.transform.rotation() * q);
                    }
                });
                hint(
                    ui,
                    "echo は実寸で計算します。ガラスの色の濃さ、ぼけ、影の境目は大きさで変わります。",
                );
                if let Some(k) = factor {
                    o.transform.scale *= k;
                    // Lengths inside the materials came in the same unit.
                    let mut done = Vec::new();
                    for m in materials {
                        if !done.contains(&m) {
                            done.push(m);
                            if let Some(i) = &mut self.doc.materials[m].interior {
                                i.distance *= k as f32;
                            }
                        }
                    }
                }
            }
            ObjectKind::Lamp(l) => {
                heading(ui, "照明");
                grid(ui, "lamp", |ui| {
                    ui.label("光束");
                    ui.add(proportional(&mut l.lumens).range(0.0..=1e9).suffix(" lm"));
                    ui.end_row();
                    emission_color(ui, &mut l.color);
                    match &mut l.shape {
                        LampShape::Panel(s) => {
                            ui.label("幅と奥行");
                            ui.horizontal(|ui| {
                                for x in s {
                                    ui.add(
                                        DragValue::new(x)
                                            .speed(0.01)
                                            .range(0.001..=1000.0)
                                            .suffix(" m"),
                                    );
                                }
                            });
                        }
                        LampShape::Ball(r) => {
                            ui.label("半径");
                            ui.add(
                                DragValue::new(r)
                                    .speed(0.001)
                                    .range(0.001..=100.0)
                                    .suffix(" m"),
                            );
                        }
                    }
                    ui.end_row();
                    ui.label("輝度");
                    ui.label(format!("{:.0} cd/m²", l.luminance()));
                    ui.end_row();
                });
                hint(
                    ui,
                    "60 W の白熱電球が約 800 lm。面の照明は下向きに光ります。小さな照明ほど、ざらつきが消えるのに時間がかかります。",
                );
            }
            ObjectKind::Phenomenon(u) => {
                heading(ui, "現象");
                let Some(p) = echo_phenomena::find(&u.id) else {
                    hint(ui, format!("「{}」はこの版にありません。", u.id));
                    return;
                };
                hint(ui, p.about);
                grid(ui, "phenomenon", |ui| {
                    // The time of things in the shared air is that of the air.
                    let clock = !(shared && p.group == echo_phenomena::Group::Air);
                    if let (Some(d), true) = (p.duration, clock) {
                        ui.label("時刻");
                        ui.add(Slider::new(&mut u.time, 0.0..=d).suffix(" 秒"));
                        ui.end_row();
                    }
                    inputs(ui, p.inputs, &mut u.inputs, |i| {
                        !shared || phenomena::own_input(p, i)
                    });
                });
                if ui
                    .button("見本の眺めにする")
                    .on_hover_text("カメラ、空、地面をこの現象に合う設定に変える")
                    .clicked()
                {
                    show = Some(o.id);
                }
                hint(
                    ui,
                    "既定の値は現実の値です。計算は裏で進み、終わると表示が変わります。",
                );
            }
        }
        if let Some(id) = show {
            self.doc.show(id);
        }
    }

    fn material_page(&mut self, ui: &mut Ui) {
        let part = self
            .selected
            .and_then(|id| self.doc.object(id))
            .and_then(|o| match &o.kind {
                ObjectKind::Model(parts) => parts.get(self.part).or(parts.first()),
                ObjectKind::Lamp(_) | ObjectKind::Phenomenon(_) => None,
            });
        let Some(index) = part.map(|p| p.material) else {
            hint(ui, "モデルを選び、左の一覧から材質を選んでください。");
            return;
        };
        self.edit_material(ui, index);
    }

    fn edit_material(&mut self, ui: &mut Ui, index: usize) {
        let m = &mut self.doc.materials[index];
        ui.push_id(index, |ui| {
            ui.text_edit_singleline(&mut m.name);
            if !m.suggestions.is_empty() {
                egui::Frame::new()
                    .fill(Color32::from_rgb(58, 44, 26))
                    .corner_radius(4)
                    .inner_margin(8)
                    .show(ui, |ui| {
                        ui.label("近い実測データがあります。使うと波長ごとの値が本物になります。");
                        for s in m.suggestions.clone() {
                            if ui.button(format!("{} の実測値を使う", s.label())).clicked() {
                                m.apply(&s);
                            }
                        }
                    });
            }
            finish(ui, m);
            if m.finish.is_some() {
                return;
            }
            let mut kind = Kind::of(m);
            let was = kind;
            grid(ui, "kind", |ui| {
                ui.label("種類");
                ComboBox::from_id_salt("kind")
                    .selected_text(kind.label())
                    .show_ui(ui, |ui| {
                        for k in [Kind::Matte, Kind::Metal, Kind::Clear, Kind::Mixed] {
                            if k != Kind::Mixed || was == k {
                                ui.selectable_value(&mut kind, k, k.label());
                            }
                        }
                    });
                ui.end_row();
            });
            if kind != was {
                kind.set(m);
            }
            heading(ui, "表面");
            grid(ui, "surface", |ui| surface(ui, m, kind));
            if kind == Kind::Clear && !m.thin {
                heading(ui, "内部");
                interior(ui, m);
            }
            heading(ui, "その他");
            grid(ui, "more", |ui| {
                ui.label("発光");
                let mut on = m.emission.is_some();
                if ui.checkbox(&mut on, "").changed() {
                    m.emission = on.then_some(EmissionSpec {
                        color: EmissionColor::Blackbody(4000.0),
                        luminance: 5000.0,
                        texture: None,
                    });
                }
                ui.end_row();
                if let Some(e) = &mut m.emission {
                    ui.label("輝度");
                    ui.add(
                        proportional(&mut e.luminance)
                            .range(0.0..=1e10)
                            .suffix(" cd/m²"),
                    )
                    .on_hover_text("画面の白 約 100〜500、蛍光灯 約 1 万、白熱電球の線 約 1000 万");
                    ui.end_row();
                    emission_color(ui, &mut e.color);
                }
            });
            if !m.notes.is_empty() {
                ui.add_space(8.0);
                egui::CollapsingHeader::new("読み込み時の変換")
                    .default_open(true)
                    .show(ui, |ui| notes(ui, &m.notes));
            }
        });
    }

    fn sky_page(&mut self, ui: &mut Ui) {
        heading(ui, "空");
        let kinds = [
            "現実の空（場所と時刻）",
            "一様な明るさ",
            "全方位画像 (HDR)",
            "真っ暗",
            "宇宙（太陽だけ）",
        ];
        let now = match &self.doc.world.sky {
            Sky::Physical { .. } => 0,
            Sky::Uniform(_) => 1,
            Sky::Panorama { .. } => 2,
            Sky::Black => 3,
            Sky::Space { .. } => 4,
        };
        let mut next = now;
        ComboBox::from_id_salt("sky")
            .selected_text(kinds[now])
            .width(220.0)
            .show_ui(ui, |ui| {
                for (i, k) in kinds.iter().enumerate() {
                    ui.selectable_value(&mut next, i, *k);
                }
            });
        if next != now {
            match next {
                0 => self.doc.world.sky = crate::doc::Document::default().world.sky,
                1 => self.doc.world.sky = Sky::Uniform(2000.0),
                2 => {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("全方位画像", &["hdr", "exr", "png", "jpg", "jpeg"])
                        .pick_file()
                    {
                        self.load_panorama(&p);
                    }
                }
                4 => {
                    self.doc.world.sky = Sky::Space {
                        elevation: 30.0,
                        azimuth: 0.0,
                    }
                }
                _ => self.doc.world.sky = Sky::Black,
            }
        }
        match &mut self.doc.world.sky {
            Sky::Physical {
                latitude,
                longitude,
                utc,
                north,
                visibility,
            } => {
                grid(ui, "place", |ui| {
                    ui.label("緯度");
                    ui.add(
                        DragValue::new(latitude)
                            .speed(0.1)
                            .range(-89.9..=89.9)
                            .suffix("° 北"),
                    );
                    ui.end_row();
                    ui.label("経度");
                    ui.add(
                        DragValue::new(longitude)
                            .speed(0.1)
                            .range(-180.0..=180.0)
                            .suffix("° 東"),
                    );
                    ui.end_row();
                    date_rows(ui, utc);
                    ui.label("北の向き");
                    ui.add(DragValue::new(north).speed(1.0).suffix("°"))
                        .on_hover_text("+X から +Z へ測った、北のある方角");
                    ui.end_row();
                    ui.label("見通し");
                    ui.add(proportional(visibility).range(0.05..=300.0).suffix(" km"))
                        .on_hover_text("遠くの物が霞んで消える距離。澄んだ日 40、もや 5、霧 1 未満、塵のない空気 300");
                    ui.end_row();
                });
                hint(
                    ui,
                    "太陽の位置と、大気の散乱による空の色を計算します。変えた後は数秒かかります。雲はありません。",
                );
            }
            Sky::Uniform(l) => {
                grid(ui, "uniform", |ui| {
                    ui.label("輝度");
                    ui.add(proportional(l).range(0.0..=1e7).suffix(" cd/m²"));
                    ui.end_row();
                });
                hint(
                    ui,
                    "全方向から同じ白い光が来る撮影用テントのような環境です。",
                );
            }
            Sky::Panorama {
                luminance,
                rotation,
                ..
            } => {
                grid(ui, "panorama", |ui| {
                    ui.label("値 1 の輝度");
                    ui.add(proportional(luminance).range(0.0..=1e9).suffix(" cd/m²"));
                    ui.end_row();
                    ui.label("回転");
                    ui.add(DragValue::new(rotation).speed(1.0).suffix("°"));
                    ui.end_row();
                });
                hint(
                    ui,
                    "HDR 画像の多くは絶対的な明るさを持たないので、値 1 の輝度を自分で決めます。",
                );
            }
            Sky::Black => hint(ui, "光は照明と発光する材質だけになります。"),
            Sky::Space { elevation, azimuth } => {
                grid(ui, "space", |ui| {
                    ui.label("太陽の高さ");
                    ui.add(
                        DragValue::new(elevation)
                            .speed(0.5)
                            .range(-90.0..=90.0)
                            .suffix("°"),
                    );
                    ui.end_row();
                    ui.label("太陽の方角");
                    ui.add(DragValue::new(azimuth).speed(0.5).suffix("°"))
                        .on_hover_text("+X から +Z へ測る");
                    ui.end_row();
                });
                hint(ui, "空気のない場所の太陽です。地球と同じ距離にあります。");
            }
        }

        heading(ui, "空気");
        let mut on = self.doc.world.air.is_some();
        if ui
            .checkbox(&mut on, "全ての物が一つの空気を分け合う")
            .on_hover_text("熱い物の上に空気が昇り、煙と湯気が風に流れ、物の後ろで渦を巻く")
            .changed()
        {
            self.doc.world.air = on.then(Default::default);
        }
        if let Some(a) = &mut self.doc.world.air {
            air(ui, a);
        }

        heading(ui, "地面");
        let mut on = self.doc.world.ground.is_some();
        if ui
            .checkbox(&mut on, "高さ 0 に無限に広い地面を置く")
            .changed()
        {
            self.doc.world.ground = on.then(|| {
                let m = crate::doc::Document::default().materials.remove(0);
                self.doc.materials.push(m);
                self.doc.materials.len() - 1
            });
        }
        if let Some(g) = self.doc.world.ground {
            self.edit_material(ui, g);
        }
    }

    pub(super) fn load_panorama(&mut self, path: &Path) {
        let loaded = std::fs::read(path)
            .map_err(|e| e.to_string())
            .and_then(|b| crate::render::texture::size(&b).map(|_| b));
        match loaded {
            Ok(b) => {
                self.doc.images.push(ImageData {
                    name: path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                    encoded: Arc::new(b),
                });
                self.doc.world.sky = Sky::Panorama {
                    image: self.doc.images.len() - 1,
                    luminance: 5000.0,
                    rotation: 0.0,
                };
            }
            Err(e) => self.error(format!("画像を読めません: {e}")),
        }
    }

    fn camera_page(&mut self, ui: &mut Ui) {
        let c = &mut self.doc.camera;
        heading(ui, "レンズ");
        grid(ui, "lens", |ui| {
            ui.label("焦点距離");
            ui.horizontal(|ui| {
                ui.add(
                    DragValue::new(&mut c.focal_mm)
                        .speed(0.5)
                        .range(4.0..=2000.0)
                        .suffix(" mm"),
                );
                for f in [24.0, 35.0, 50.0, 85.0] {
                    if ui.small_button(format!("{f:.0}")).clicked() {
                        c.focal_mm = f;
                    }
                }
            });
            ui.end_row();
            ui.label("絞り");
            ui.add(
                DragValue::new(&mut c.f_number)
                    .speed(0.05)
                    .range(0.7..=64.0)
                    .prefix("f/"),
            );
            ui.end_row();
            ui.label("ピント");
            ui.horizontal(|ui| {
                let mut auto = c.focus.is_none();
                if ui.checkbox(&mut auto, "見ている中心").changed() {
                    c.focus = (!auto).then(|| c.eye.distance(c.target));
                }
                if let Some(d) = &mut c.focus {
                    ui.add(DragValue::new(d).speed(0.01).range(0.01..=1e6).suffix(" m"));
                }
            });
            ui.end_row();
            ui.label("偏光フィルター");
            ui.horizontal(|ui| {
                let mut on = c.polarizer_deg.is_some();
                if ui.checkbox(&mut on, "").changed() {
                    c.polarizer_deg = on.then_some(0.0);
                }
                if let Some(a) = &mut c.polarizer_deg {
                    ui.add(DragValue::new(a).speed(1.0).suffix("°"));
                }
            })
            .response
            .on_hover_text(
                "echo の偏光パストレーサーで計算する。水やガラスの反射、青空の濃さが角度で変わる",
            );
            ui.end_row();
            ui.label("センサー幅");
            ui.add(
                DragValue::new(&mut c.sensor_mm)
                    .speed(0.1)
                    .range(1.0..=200.0)
                    .suffix(" mm"),
            );
            ui.end_row();
        });
        heading(ui, "位置");
        grid(ui, "pose", |ui| {
            vec_row(ui, "カメラ", &mut c.eye, 0.01, " m");
            vec_row(ui, "見る点", &mut c.target, 0.01, " m");
            ui.label("傾き");
            ui.add(DragValue::new(&mut c.roll).speed(0.5).suffix("°"));
            ui.end_row();
        });
        if c.eye.distance(c.target) < 1e-4 {
            c.eye.z += 1e-3;
        }

        let d = &mut self.doc.develop;
        heading(ui, "露出と現像");
        grid(ui, "develop", |ui| {
            ui.label("ISO");
            ui.add(DragValue::new(&mut d.iso).speed(5.0).range(1.0..=1e6));
            ui.end_row();
            ui.label("シャッター");
            ui.horizontal(|ui| {
                let mut auto = matches!(d.exposure, Exposure::Auto(_));
                if ui.checkbox(&mut auto, "自動").changed() {
                    d.exposure = if auto {
                        Exposure::Auto(0.0)
                    } else if self.picture.xyz.is_empty() {
                        Exposure::Manual(0.01)
                    } else {
                        Exposure::Manual(develop::shutter(&self.picture.xyz, d))
                    };
                }
                match &mut d.exposure {
                    Exposure::Auto(ev) => {
                        ui.add(
                            DragValue::new(ev)
                                .speed(0.05)
                                .range(-10.0..=10.0)
                                .prefix("補正 ")
                                .suffix(" 段"),
                        );
                    }
                    Exposure::Manual(t) => {
                        ui.add(
                            proportional(t)
                                .range(1e-7..=1e5)
                                .max_decimals(7)
                                .suffix(" 秒"),
                        );
                    }
                }
            });
            ui.end_row();
            ui.label("白の基準");
            ui.horizontal(|ui| {
                let mut on = d.white_k.is_some();
                if ui.checkbox(&mut on, "色温度").changed() {
                    d.white_k = on.then_some(5500.0);
                }
                match &mut d.white_k {
                    Some(k) => {
                        ui.add(
                            DragValue::new(k)
                                .speed(20.0)
                                .range(1500.0..=20000.0)
                                .suffix(" K"),
                        );
                    }
                    None => {
                        ui.checkbox(&mut d.auto_white, "自動")
                            .on_hover_text("絵の光の色から白を決める。切ると D65（補正なし）");
                    }
                }
            });
            ui.end_row();
            ui.label("レンズのにじみ");
            ui.add(
                DragValue::new(&mut d.glare)
                    .speed(0.05)
                    .range(0.0..=20.0)
                    .suffix(" %"),
            )
            .on_hover_text("レンズの中で散って絵全体に広がる光の割合。写真レンズは 0.5〜3 %");
            ui.end_row();
            ui.label("ざらつき除去");
            ui.add(Slider::new(&mut d.denoise, 0.0..=2.0))
                .on_hover_text("計算の回数が足りずに残るざらつきを、似た画素の平均で消す。推定なので、淡い影がぼけることがある。0 で切る");
            ui.end_row();
            ui.label("明暗の圧縮");
            ui.add(Slider::new(&mut d.local, 0.0..=1.0))
                .on_hover_text("明るい窓と暗い室内のような大きな明暗の差だけを縮め、細かい模様は残す。スマートフォンの HDR と同じ考え方。0 で切る（1 回の露光の写真）");
            ui.end_row();
            ui.label("センサーのざらつき");
            ui.checkbox(&mut d.grain, "光の粒と読み出しの雑音")
                .on_hover_text(
                    "光は粒で届くので、暗い所や高い ISO ほどざらつく。画素が小さいほど強い",
                );
            ui.end_row();
            ui.label("階調");
            ui.horizontal(|ui| {
                ui.selectable_value(&mut d.tone, Tone::Camera, "カメラ")
                    .on_hover_text("フィルムやカメラの S 字の応答");
                ui.selectable_value(&mut d.tone, Tone::Clip, "切り捨てる");
                ui.selectable_value(&mut d.tone, Tone::SoftHighlights, "なだらかに")
                    .on_hover_text("見た目の処理。物理的な記録ではない");
            });
            ui.end_row();
        });
    }

    fn output_page(&mut self, ui: &mut Ui) {
        let r = &mut self.doc.render;
        heading(ui, "画像");
        grid(ui, "size", |ui| {
            ui.label("大きさ");
            ui.horizontal(|ui| {
                ui.add(DragValue::new(&mut r.width).range(16..=16384));
                ui.label("×");
                ui.add(DragValue::new(&mut r.height).range(16..=16384));
            });
            ui.end_row();
            ui.label("");
            ui.horizontal(|ui| {
                for (name, w, h) in [
                    ("HD", 1280, 720),
                    ("フル HD", 1920, 1080),
                    ("4K", 3840, 2160),
                    ("正方形", 1080, 1080),
                ] {
                    if ui.small_button(name).clicked() {
                        (r.width, r.height) = (w, h);
                    }
                }
            });
            ui.end_row();
            ui.label("サンプル数");
            ui.add(DragValue::new(&mut r.spp).speed(4.0).range(1..=1_000_000))
                .on_hover_text("4 倍にするとざらつきが半分になる");
            ui.end_row();
            ui.label("乱数の種");
            ui.add(DragValue::new(&mut r.seed));
            ui.end_row();
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.button("レンダリング").clicked() {
                self.start_final();
            }
            if self.mode == Mode::Final && !self.picture.done && ui.button("止める").clicked() {
                self.stop();
            }
            if ui
                .add_enabled(
                    !self.picture.xyz.is_empty() && self.mode != Mode::Place,
                    egui::Button::new("画像を保存…"),
                )
                .clicked()
            {
                self.save_picture();
            }
        });
        if self.mode == Mode::Final {
            let p = &self.picture;
            ui.add(
                egui::ProgressBar::new(p.samples as f32 / p.spp.max(1) as f32).show_percentage(),
            );
            if !p.done && p.samples > 0 {
                let left = p.seconds / f64::from(p.samples) * f64::from(p.spp - p.samples);
                hint(ui, format!("残り およそ {left:.0} 秒"));
            }
            hint(
                ui,
                "計算中に編集しても、この画像は始めたときの内容のままです。露出と現像は後から変えられます。",
            );
        }
        hint(
            ui,
            "PNG は 16 bit。EXR は切り捨て前の線形の値（1 がその露出での白）です。",
        );
    }

    pub(super) fn windows(&mut self, ctx: &Context) {
        if let Some(r) = &self.report {
            let mut open = true;
            let mut material = None;
            egui::Window::new(format!("読み込み結果: {}", r.file))
                .open(&mut open)
                .default_width(460.0)
                .default_pos([260.0, 60.0])
                .default_height(420.0)
                .collapsible(true)
                .show(ctx, |ui| {
                    ScrollArea::vertical().show(ui, |ui| {
                        notes(ui, &r.notes);
                        let Some(o) = self.doc.object(r.object) else {
                            return;
                        };
                        let ObjectKind::Model(parts) = &o.kind else {
                            return;
                        };
                        let mut seen = Vec::new();
                        for (i, p) in parts.iter().enumerate() {
                            if seen.contains(&p.material) {
                                continue;
                            }
                            seen.push(p.material);
                            let m = &self.doc.materials[p.material];
                            let dropped = m
                                .notes
                                .iter()
                                .filter(|n| n.level == NoteLevel::Dropped)
                                .count();
                            let mut title = format!("{} — {}", m.name, Kind::of(m).label());
                            if dropped > 0 {
                                title += &format!("（使わなかった項目 {dropped}）");
                            }
                            egui::CollapsingHeader::new(title)
                                .id_salt(p.material)
                                .default_open(dropped > 0)
                                .show(ui, |ui| {
                                    notes(ui, &m.notes);
                                    if ui.button("材質を開く").clicked() {
                                        material = Some(i);
                                    }
                                });
                        }
                    });
                });
            if let Some(i) = material {
                self.selected = Some(r.object);
                self.part = i;
                self.page = Page::Material;
            }
            if !open {
                self.report = None;
            }
        }
        if let Some(what) = self.ask.clone() {
            egui::Modal::new(egui::Id::unique("unsaved")).show(ctx, |ui| {
                ui.label("保存していない変更があります。");
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("保存する").clicked() && self.save(false) {
                        self.ask = None;
                        self.go(what.clone());
                    }
                    if ui.button("保存しない").clicked() {
                        self.ask = None;
                        self.go(what);
                    }
                    if ui.button("やめる").clicked() {
                        self.ask = None;
                    }
                });
            });
        }
    }
}

fn surface(ui: &mut Ui, m: &mut Material, kind: Kind) {
    if kind != Kind::Metal || m.metal == MetalKind::FromColor {
        ui.label(match kind {
            Kind::Metal => "反射の色",
            Kind::Clear => "色",
            _ => "色",
        });
        ui.horizontal(|ui| match (&mut m.base, kind) {
            (_, Kind::Clear) if m.thin => hint(ui, "薄い板は無色"),
            (_, Kind::Clear) => hint(ui, "「内部」の吸収で付ける"),
            (BaseColor::Rgb { color, texture }, _) => {
                ui.color_edit_button_rgb(color);
                if texture.is_some() {
                    hint(ui, "× 画像");
                }
            }
            (BaseColor::Measured(_), _) => hint(ui, "実測の反射スペクトル"),
        });
        ui.end_row();
    }
    if kind == Kind::Matte {
        ui.label("実測の表面");
        let now = match &m.base {
            BaseColor::Measured(id) => id.clone(),
            BaseColor::Rgb { .. } => String::new(),
        };
        let mut next = now.clone();
        let label = |id: &str| {
            library::SURFACES
                .iter()
                .find(|s| s.0 == id)
                .map_or("使わない", |s| s.1)
        };
        ComboBox::from_id_salt("measured")
            .selected_text(label(&now))
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut next, String::new(), "使わない");
                for (id, name) in library::SURFACES {
                    ui.selectable_value(&mut next, id.to_string(), name);
                }
            });
        if next != now {
            m.base = if next.is_empty() {
                BaseColor::Rgb {
                    color: [0.5; 3],
                    texture: None,
                }
            } else {
                BaseColor::Measured(next)
            };
        }
        ui.end_row();
    }
    if kind == Kind::Metal {
        ui.label("金属");
        let label = |k: &MetalKind| match k {
            MetalKind::FromColor => "色から求める",
            MetalKind::Measured(id) => library::METALS
                .iter()
                .find(|s| s.0 == id)
                .map_or("?", |s| s.1),
        };
        ComboBox::from_id_salt("metal")
            .selected_text(label(&m.metal))
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut m.metal, MetalKind::FromColor, "色から求める");
                for (id, name) in library::METALS {
                    ui.selectable_value(
                        &mut m.metal,
                        MetalKind::Measured(id.into()),
                        format!("{name}（実測）"),
                    );
                }
            });
        ui.end_row();
    }
    if kind == Kind::Clear {
        ui.label("屈折率");
        ui.horizontal(|ui| {
            let label = match &m.clear {
                ClearKind::Constant(_) => "数値",
                ClearKind::Measured(id) => library::CLEARS
                    .iter()
                    .find(|s| s.0 == id)
                    .map_or("?", |s| s.1),
            };
            ComboBox::from_id_salt("clear")
                .selected_text(label)
                .show_ui(ui, |ui| {
                    if !matches!(m.clear, ClearKind::Constant(_))
                        && ui.selectable_label(false, "数値").clicked()
                    {
                        m.clear = ClearKind::Constant(1.5);
                    }
                    for (id, name) in library::CLEARS {
                        ui.selectable_value(
                            &mut m.clear,
                            ClearKind::Measured(id.into()),
                            format!("{name}（実測、分散あり）"),
                        );
                    }
                });
            if let ClearKind::Constant(n) = &mut m.clear {
                ui.add(DragValue::new(n).speed(0.005).range(1.0..=4.0));
            }
        });
        ui.end_row();
        ui.label("形");
        ui.horizontal(|ui| {
            ui.selectable_value(&mut m.thin, false, "中まで詰まった立体");
            ui.selectable_value(&mut m.thin, true, "薄い板");
        });
        ui.end_row();
    }
    if kind != Kind::Matte && !(kind == Kind::Clear && m.thin) {
        ui.label("粗さ");
        ui.horizontal(|ui| {
            ui.add(Slider::new(&mut m.roughness.value, 0.0..=1.0));
            if m.roughness.texture.is_some() {
                hint(ui, "× 画像");
            }
        });
        ui.end_row();
    }
}

fn interior(ui: &mut Ui, m: &mut Material) {
    let mut on = m.interior.is_some();
    if ui.checkbox(&mut on, "色や濁りがある").changed() {
        m.interior = on.then_some(Interior {
            color: [0.5, 0.85, 0.7],
            distance: 0.1,
            scattering: 0.0,
            g: 0.0,
        });
    }
    if let Some(i) = &mut m.interior {
        grid(ui, "interior", |ui| {
            ui.label("通った後の色");
            ui.color_edit_button_rgb(&mut i.color);
            ui.end_row();
            ui.label("その距離");
            ui.add(
                proportional(&mut i.distance)
                    .range(1e-6..=1e5)
                    .max_decimals(5)
                    .suffix(" m"),
            );
            ui.end_row();
            ui.label("濁り");
            ui.add(
                DragValue::new(&mut i.scattering)
                    .speed(0.5)
                    .range(0.0..=1e5)
                    .suffix(" /m"),
            )
            .on_hover_text(
                "1 m あたりの散乱の回数。牛乳や蝋のような不透明さになる。大きいほど計算が重い",
            );
            ui.end_row();
            ui.label("前方への偏り");
            ui.add(Slider::new(&mut i.g, -0.9..=0.95));
            ui.end_row();
        });
    }
}

/// Local clock time at UTC+9 is not assumed: the fields are UTC, as stored.
fn date_rows(ui: &mut Ui, utc: &mut String) {
    let n: Vec<i64> = utc
        .split(|c: char| !c.is_ascii_digit())
        .filter_map(|x| x.parse().ok())
        .collect();
    let [mut y, mut mo, mut d, mut h, mut mi] = [2026, 4, 20, 0, 30];
    if let [a, b, c, e, f, ..] = n[..] {
        [y, mo, d, h, mi] = [a, b, c, e, f];
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let last = match mo {
        2 => 28 + i64::from(leap),
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    let mut changed = false;
    ui.label("日付");
    ui.horizontal(|ui| {
        for (v, range, suffix) in [
            (&mut y, 1900..=2100, "年"),
            (&mut mo, 1..=12, "月"),
            (&mut d, 1..=last, "日"),
        ] {
            changed |= ui
                .add(DragValue::new(v).speed(0.05).range(range).suffix(suffix))
                .changed();
        }
    });
    ui.end_row();
    ui.label("時刻 (UTC)");
    ui.horizontal(|ui| {
        for (v, range, suffix) in [(&mut h, 0..=23, "時"), (&mut mi, 0..=59, "分")] {
            changed |= ui
                .add(DragValue::new(v).speed(0.1).range(range).suffix(suffix))
                .changed();
        }
        hint(ui, format!("日本時間 {}時", (h + 9) % 24));
    });
    ui.end_row();
    if changed {
        *utc = format!("{y:04}-{mo:02}-{:02}T{h:02}:{mi:02}:00Z", d.min(last));
    }
}
