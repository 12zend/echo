//! Colours of the window and drawing of the cards.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind,
    Vec2, pos2, vec2,
};

use super::layout::{Card, FONT, Hole, Laid, RAIL};
use crate::blocks::{Category, Kind, Take, Ty};

/// Colour of what is chosen.
pub const ACCENT: Color32 = Color32::from_rgb(255, 176, 74);
/// Colour of problems.
pub const BAD: Color32 = Color32::from_rgb(255, 98, 88);
/// Colour of what runs.
pub const LIVE: Color32 = Color32::from_rgb(122, 214, 138);
/// Ground of the canvas.
pub const CANVAS: Color32 = Color32::from_rgb(23, 25, 30);

/// Look of the window.
pub fn apply(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|s| {
        let v = &mut s.visuals;
        v.panel_fill = Color32::from_rgb(32, 35, 42);
        v.window_fill = Color32::from_rgb(38, 41, 49);
        v.extreme_bg_color = Color32::from_rgb(20, 22, 27);
        v.faint_bg_color = Color32::from_rgb(37, 40, 48);
        v.selection.bg_fill = Color32::from_rgb(134, 88, 28);
        v.selection.stroke = Stroke::new(1.0, Color32::WHITE);
        v.hyperlink_color = ACCENT;
        let line = Color32::from_rgb(52, 56, 66);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, line);
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, Color32::from_gray(205));
        for (w, c) in [
            (&mut v.widgets.inactive, Color32::from_rgb(54, 59, 70)),
            (&mut v.widgets.hovered, Color32::from_rgb(70, 76, 90)),
        ] {
            (w.bg_fill, w.weak_bg_fill) = (c, c);
            w.fg_stroke = Stroke::new(1.0, Color32::from_gray(222));
        }
        for w in [
            &mut v.widgets.inactive,
            &mut v.widgets.hovered,
            &mut v.widgets.active,
            &mut v.widgets.open,
            &mut v.widgets.noninteractive,
        ] {
            w.corner_radius = CornerRadius::same(5);
        }
        s.spacing.item_spacing = vec2(7.0, 6.0);
        s.spacing.button_padding = vec2(9.0, 4.0);
        s.spacing.interact_size.y = 24.0;
    });
}

/// Colour of a section.
pub fn color(c: Option<Category>) -> Color32 {
    let [r, g, b] = c.map_or([120; 3], Category::color);
    Color32::from_rgb(r, g, b)
}

fn mix(a: Color32, b: Color32, k: f32) -> Color32 {
    let m = |x: u8, y: u8| (f32::from(x) + (f32::from(y) - f32::from(x)) * k).round() as u8;
    Color32::from_rgb(m(a.r(), b.r()), m(a.g(), b.g()), m(a.b(), b.b()))
}

/// Map from the canvas to the screen.
#[derive(Debug, Clone, Copy)]
pub struct Zoom {
    /// Screen position of the origin.
    pub origin: Pos2,
    /// Magnification.
    pub scale: f32,
}

impl Zoom {
    /// Point on the screen.
    pub fn point(&self, p: Pos2) -> Pos2 {
        self.origin + p.to_vec2() * self.scale
    }

    /// Box on the screen.
    pub fn rect(&self, r: Rect) -> Rect {
        Rect::from_min_max(self.point(r.min), self.point(r.max))
    }

    /// Point on the canvas.
    pub fn back(&self, p: Pos2) -> Pos2 {
        ((p - self.origin) / self.scale).to_pos2()
    }
}

/// Marks on some of the cards.
#[derive(Default)]
pub struct Marks<'a> {
    /// Chosen block.
    pub chosen: Option<u64>,
    /// Blocks at which the program is.
    pub live: &'a [u64],
    /// Blocks with a problem.
    pub bad: &'a [u64],
}

/// Outline of a value by its type: numbers are round, truth has cut corners, text and names are square.
fn outline(p: &Painter, r: Rect, ty: Ty, fill: Color32, line: Stroke, k: f32) {
    let round = match ty {
        Ty::Truth => {
            let c = (0.5 * r.height()).min(9.0 * k);
            let (a, z) = (r.min, r.max);
            let corners = vec![
                pos2(a.x + c, a.y),
                pos2(z.x - c, a.y),
                pos2(z.x, a.y + c),
                pos2(z.x, z.y - c),
                pos2(z.x - c, z.y),
                pos2(a.x + c, z.y),
                pos2(a.x, z.y - c),
                pos2(a.x, a.y + c),
            ];
            p.add(Shape::convex_polygon(corners, fill, line));
            return;
        }
        Ty::Num => (0.5 * r.height()).min(13.0 * k),
        Ty::Text => 3.0 * k,
        Ty::Any => 8.0 * k,
    };
    p.rect(r, round, fill, line, StrokeKind::Inside);
}

fn type_of(t: Take) -> Ty {
    match t {
        Take::Num | Take::Field => Ty::Num,
        Take::Truth => Ty::Truth,
        Take::Any => Ty::Any,
        _ => Ty::Text,
    }
}

fn card(p: &Painter, z: &Zoom, c: &Card, marks: &Marks) {
    let (r, k) = (z.rect(c.rect), z.scale);
    let hue = if c.off {
        Color32::from_gray(92)
    } else {
        color(c.category)
    };
    let line = if marks.bad.contains(&c.id) {
        Stroke::new(2.0, BAD)
    } else if marks.chosen == Some(c.id) {
        Stroke::new(2.0, Color32::WHITE)
    } else if marks.live.contains(&c.id) {
        Stroke::new(2.0, LIVE)
    } else {
        Stroke::new(1.0, mix(hue, Color32::BLACK, 0.25))
    };
    match c.kind {
        Kind::Value(ty) => {
            // Values of one section on each other take turns between two shades.
            let fill = if c.depth.is_multiple_of(2) {
                hue
            } else {
                mix(hue, Color32::BLACK, 0.22)
            };
            outline(p, r, ty, fill, line, k);
        }
        kind => {
            let head = kind == Kind::Head;
            let round = 5.0 * k;
            p.rect_filled(r, round, mix(hue, Color32::BLACK, 0.28));
            let mut body = r;
            body.min.x += RAIL * k;
            let small = (round.round() as u8).min(20);
            let right = CornerRadius {
                nw: 0,
                sw: 0,
                ne: small,
                se: small,
            };
            p.rect_filled(body, right, hue);
            for a in &c.areas {
                p.rect_filled(z.rect(*a), 4.0 * k, mix(CANVAS, hue, 0.06));
            }
            p.rect_stroke(r, round, line, StrokeKind::Inside);
            if head {
                // The stack begins here.
                let at = pos2(r.left() + 0.5 * RAIL * k, r.top() + 11.0 * k);
                p.circle_filled(at, 1.9 * k, Color32::WHITE);
            }
        }
    }
}

fn hole(p: &Painter, z: &Zoom, h: &Hole) {
    let (r, k) = (z.rect(h.rect), z.scale);
    if let Some(c) = h.color {
        p.rect(
            r,
            5.0 * k,
            c,
            Stroke::new(1.5 * k, Color32::from_white_alpha(170)),
            StrokeKind::Inside,
        );
        return;
    }
    let picked = h.take.is_picked();
    let fill = if picked {
        Color32::from_black_alpha(56)
    } else {
        Color32::from_rgb(250, 251, 253)
    };
    let ink = if picked {
        Color32::WHITE
    } else {
        Color32::from_rgb(28, 31, 38)
    };
    let truth = h.take == Take::Truth;
    let fill = if truth {
        Color32::from_black_alpha(90)
    } else {
        fill
    };
    outline(p, r, type_of(h.take), fill, Stroke::NONE, k);
    let font = FontId::proportional(FONT * k);
    if truth {
        // An empty condition counts as no.
        let c = Color32::from_white_alpha(150);
        p.text(
            r.center(),
            Align2::CENTER_CENTER,
            &h.text,
            FontId::proportional(FONT * 0.8 * k),
            c,
        );
        return;
    }
    let mut left = r.left() + 8.0 * k;
    if h.take == Take::Thing {
        // The names of things carry a small cube.
        let c = pos2(left + 3.5 * k, r.center().y);
        let d = 4.0 * k;
        let corners = [vec2(0.0, -d), vec2(d, 0.0), vec2(0.0, d), vec2(-d, 0.0)];
        let corners = corners.iter().map(|v| c + *v).collect();
        p.add(Shape::convex_polygon(
            corners,
            color(Some(Category::Thing)),
            Stroke::NONE,
        ));
        left += 13.0 * k;
    }
    let (at, align) = if matches!(h.take, Take::Num | Take::Any | Take::Field) {
        (r.center(), Align2::CENTER_CENTER)
    } else {
        (pos2(left, r.center().y), Align2::LEFT_CENTER)
    };
    p.text(at, align, &h.text, font, ink);
    if picked {
        let c = pos2(r.right() - 9.0 * k, r.center().y);
        let v = |x: f32, y: f32| c + Vec2::new(x, y) * k;
        let corners = vec![v(-3.5, -2.0), v(3.5, -2.0), v(0.0, 2.8)];
        p.add(Shape::convex_polygon(
            corners,
            Color32::from_white_alpha(220),
            Stroke::NONE,
        ));
    }
}

/// Draws a stack.
pub fn paint(p: &Painter, z: &Zoom, laid: &Laid, marks: &Marks) {
    let seen = |r: Rect| p.clip_rect().intersects(z.rect(r));
    if laid.rect.is_some_and(|r| !seen(r)) {
        return;
    }
    for c in laid.cards.iter().filter(|c| seen(c.rect)) {
        card(p, z, c, marks);
    }
    // Open slots are never under a card of their own stack.
    for h in laid
        .holes
        .iter()
        .filter(|h| h.covered.is_none() && seen(h.rect))
    {
        hole(p, z, h);
    }
    if z.scale < 0.25 {
        return;
    }
    let font = FontId::proportional(FONT * z.scale);
    for w in &laid.words {
        let at = z.point(w.at);
        if at.y < p.clip_rect().top() - 20.0 || at.y > p.clip_rect().bottom() + 20.0 {
            continue;
        }
        let c = if w.off {
            Color32::from_gray(170)
        } else {
            Color32::WHITE
        };
        if let "+" | "-" | "*" | "/" = w.text.as_str() {
            // Signs are small beside the numbers; the asterisk also hangs high.
            let low = if w.text == "*" { 3.5 } else { 0.0 };
            let wide = p.layout_no_wrap(w.text.clone(), font.clone(), c).size().x;
            let middle = at + vec2(0.5 * wide, low * z.scale);
            let font = FontId::proportional(1.5 * FONT * z.scale);
            p.text(middle, Align2::CENTER_CENTER, &w.text, font, c);
            continue;
        }
        p.text(at, Align2::LEFT_CENTER, &w.text, font.clone(), c);
    }
}
