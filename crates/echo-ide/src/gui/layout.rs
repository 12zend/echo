//! Where the parts of a stack of blocks lie. Sizes are in points at zoom 1.
//!
//! A step is a card with a coloured rail on its left. Its wording flows in rows and breaks before the card
//! gets too wide; the blocks inside it stand in a sunken area of their own.

use std::cell::RefCell;
use std::collections::HashMap;

use eframe::egui::{Color32, Pos2, Rect, Vec2, pos2, vec2};

use crate::blocks::{self, Category, Form, Kind, Piece, Take};
use crate::menus;
use crate::program::{Block, Place, Project};

/// Size of the text.
pub const FONT: f32 = 13.5;
/// Width of the rail of a step.
pub const RAIL: f32 = 6.0;
const LEFT: f32 = RAIL + 9.0;
const RIGHT: f32 = 10.0;
const GAP: f32 = 6.0;
const ROW: f32 = 24.0;
const PAD: f32 = 5.0;
const VALUE_PAD: f32 = 9.0;
/// Space between two steps.
pub const BETWEEN: f32 = 3.0;
const EMPTY: f32 = 24.0;
const LONGEST: usize = 36;

/// Card of a block.
#[derive(Debug, Clone)]
pub struct Card {
    /// Block.
    pub id: u64,
    /// Place.
    pub rect: Rect,
    /// Colour of its section.
    pub category: Option<Category>,
    /// Role.
    pub kind: Kind,
    /// Skipped, or inside something that is.
    pub off: bool,
    /// How many values of the same section this value lies on without another one between.
    pub depth: usize,
    /// Areas for the blocks inside.
    pub areas: Vec<Rect>,
}

/// Words on a card, from the middle of their left side.
#[derive(Debug, Clone)]
pub struct Words {
    /// Place.
    pub at: Pos2,
    /// Text.
    pub text: String,
    /// On a skipped block.
    pub off: bool,
}

/// Slot of a card.
#[derive(Debug, Clone)]
pub struct Hole {
    /// Block and key.
    pub block: u64,
    /// Key.
    pub key: String,
    /// What it takes.
    pub take: Take,
    /// Place.
    pub rect: Rect,
    /// Text of the fixed value.
    pub text: String,
    /// Block on it.
    pub covered: Option<u64>,
    /// Colour that it holds.
    pub color: Option<Color32>,
}

/// Place where steps can go.
#[derive(Debug, Clone)]
pub struct Joint {
    /// Place in the program.
    pub place: Place,
    /// Left end of the seam.
    pub at: Pos2,
    /// Length of the seam.
    pub width: f32,
}

/// Stack with all its places.
#[derive(Debug, Clone, Default)]
pub struct Laid {
    /// Cards, inner ones after outer ones.
    pub cards: Vec<Card>,
    /// Words.
    pub words: Vec<Words>,
    /// Slots, inner ones after outer ones.
    pub holes: Vec<Hole>,
    /// Seams.
    pub joints: Vec<Joint>,
    /// Box around it.
    pub rect: Option<Rect>,
}

enum Item<'a> {
    Words(&'a str, f32),
    Slot(&'a str, Take, Vec2),
    Body(&'a str, Vec2),
}

struct Row<'a> {
    items: Vec<Item<'a>>,
    height: f32,
}

/// Width of a text.
pub type Measure<'a> = &'a dyn Fn(&str) -> f32;

struct Layouter<'a> {
    project: &'a Project,
    measure: Measure<'a>,
    wrap: f32,
    sizes: RefCell<HashMap<u64, Vec2>>,
    forms: RefCell<HashMap<String, Option<std::rc::Rc<Form>>>>,
    depth: usize,
    out: Laid,
}

/// Lays out a stack with its top left corner at `at`.
pub fn stack(project: &Project, list: &[Block], at: Pos2, wrap: f32, measure: Measure) -> Laid {
    let mut l = Layouter {
        project,
        measure,
        wrap,
        sizes: RefCell::default(),
        forms: RefCell::default(),
        depth: 0,
        out: Laid::default(),
    };
    let size = l.steps(list, at, false);
    if let Some(first) = list.first()
        && l.form(first)
            .is_none_or(|f| matches!(f.kind, Kind::Step | Kind::Last))
    {
        let width = l.size(first).x;
        l.out.joints.push(Joint {
            place: Place::Before(first.id),
            at: at - vec2(0.0, 2.0),
            width,
        });
    }
    l.out.rect = Some(Rect::from_min_size(at, size));
    l.out
}

/// Shortened for a slot.
fn short(text: &str) -> String {
    let line = text.replace('\n', " ");
    if line.chars().count() <= LONGEST {
        return line;
    }
    line.chars().take(LONGEST - 1).chain(['…']).collect()
}

impl Layouter<'_> {
    fn form(&self, b: &Block) -> Option<std::rc::Rc<Form>> {
        if let Some(f) = self.forms.borrow().get(&b.op) {
            return f.clone();
        }
        let f = blocks::form(self.project, &b.op).map(std::rc::Rc::new);
        self.forms.borrow_mut().insert(b.op.clone(), f.clone());
        f
    }

    fn text(&self, b: &Block, key: &str, take: Take) -> String {
        let text = b.slots.get(key).map(|s| s.lit.text()).unwrap_or_default();
        short(&menus::label(self.project, take, &text))
    }

    /// Size of an open slot.
    fn hole(&self, b: &Block, key: &str, take: Take) -> Vec2 {
        if take == Take::Color {
            return vec2(38.0, ROW - 4.0);
        }
        if take == Take::Truth {
            return vec2(44.0, ROW - 4.0);
        }
        let mut w = (self.measure)(&self.text(b, key, take)) + 16.0;
        // Mark of a menu or of a name.
        if take.is_picked() || take == Take::Thing {
            w += 13.0;
        }
        vec2(w.max(30.0), ROW - 4.0)
    }

    fn slot(&self, b: &Block, key: &str, take: Take) -> Vec2 {
        match b.slots.get(key).and_then(|s| s.block.as_deref()) {
            Some(v) if !take.is_picked() => self.size(v),
            _ => self.hole(b, key, take),
        }
    }

    fn rows<'b>(&self, b: &Block, form: &'b Form) -> Vec<Row<'b>> {
        let new = || Row {
            items: Vec::new(),
            height: ROW,
        };
        let mut rows = vec![new()];
        let mut x = 0.0;
        for p in &form.pieces {
            let (item, size) = match p {
                Piece::Words(w) => {
                    let width = (self.measure)(w);
                    (Item::Words(w, width), vec2(width, ROW))
                }
                Piece::Slot { key, take, .. } => {
                    let size = self.slot(b, key, *take);
                    (Item::Slot(key, *take, size), size)
                }
                Piece::Body(key) => {
                    let list = b.bodies.get(key).map_or(&[][..], Vec::as_slice);
                    let size = self.list_size(list) + vec2(14.0, 10.0);
                    (Item::Body(key, size), size)
                }
            };
            let last = rows.last().expect("there is a row");
            let body = |r: &Row| matches!(r.items.first(), Some(Item::Body(..)));
            let alone = matches!(item, Item::Body(..)) || body(last);
            if !last.items.is_empty() && (alone || x + size.x > self.wrap) {
                rows.push(new());
                x = 0.0;
            }
            let row = rows.last_mut().expect("there is a row");
            row.height = row.height.max(size.y);
            row.items.push(item);
            x += size.x + GAP;
        }
        rows
    }

    fn list_size(&self, list: &[Block]) -> Vec2 {
        if list.is_empty() {
            return vec2(150.0, EMPTY);
        }
        let mut s = Vec2::ZERO;
        for b in list {
            let z = self.size(b);
            s = vec2(s.x.max(z.x), s.y + z.y + BETWEEN);
        }
        s - vec2(0.0, BETWEEN)
    }

    fn size(&self, b: &Block) -> Vec2 {
        if let Some(s) = self.sizes.borrow().get(&b.id) {
            return *s;
        }
        let s = match self.form(b) {
            None => vec2((self.measure)(&unknown(b)) + LEFT + RIGHT, ROW + 2.0 * PAD),
            Some(form) => {
                let rows = self.rows(b, &form);
                let width = |r: &Row| {
                    let w = |i: &Item| match i {
                        Item::Words(_, w) => *w,
                        Item::Slot(_, _, s) | Item::Body(_, s) => s.x,
                    };
                    r.items.iter().map(w).sum::<f32>() + GAP * (r.items.len().max(1) - 1) as f32
                };
                let w = rows.iter().map(width).fold(0.0, f32::max);
                let h = rows.iter().map(|r| r.height).sum::<f32>() + 3.0 * (rows.len() - 1) as f32;
                if matches!(form.kind, Kind::Value(_)) {
                    vec2(w + 2.0 * VALUE_PAD, h + 2.0)
                } else {
                    vec2((w + LEFT + RIGHT).max(96.0), h + 2.0 * PAD)
                }
            }
        };
        self.sizes.borrow_mut().insert(b.id, s);
        s
    }

    fn steps(&mut self, list: &[Block], at: Pos2, off: bool) -> Vec2 {
        let mut p = at;
        for b in list {
            let s = self.size(b);
            self.place(b, p, off);
            p.y += s.y + BETWEEN;
            if self
                .form(b)
                .is_none_or(|f| matches!(f.kind, Kind::Head | Kind::Step))
            {
                self.out.joints.push(Joint {
                    place: Place::After(b.id),
                    at: p - vec2(0.0, 0.5 * BETWEEN),
                    width: s.x,
                });
            }
        }
        self.list_size(list)
    }

    fn place(&mut self, b: &Block, at: Pos2, off: bool) {
        let off = off || b.off;
        let rect = Rect::from_min_size(at, self.size(b));
        let form = self.form(b);
        let kind = form.as_ref().map_or(Kind::Step, |f| f.kind);
        let card = self.out.cards.len();
        self.out.cards.push(Card {
            id: b.id,
            rect,
            category: form.as_ref().map(|f| f.category),
            kind,
            off,
            depth: self.depth,
            areas: Vec::new(),
        });
        let Some(form) = form else {
            self.out.words.push(Words {
                at: pos2(at.x + LEFT, rect.center().y),
                text: unknown(b),
                off: true,
            });
            return;
        };
        let (left, top) = match kind {
            Kind::Value(_) => (VALUE_PAD, 1.0),
            _ => (LEFT, PAD),
        };
        let mut y = at.y + top;
        for row in self.rows(b, &form) {
            let mut x = at.x + left;
            let middle = y + 0.5 * row.height;
            for item in row.items {
                match item {
                    Item::Words(text, w) => {
                        self.out.words.push(Words {
                            at: pos2(x, middle),
                            text: text.into(),
                            off,
                        });
                        x += w + GAP;
                    }
                    Item::Slot(key, take, size) => {
                        let rect = Rect::from_min_size(pos2(x, middle - 0.5 * size.y), size);
                        let slot = b.slots.get(key);
                        let on = slot.and_then(|s| s.block.as_deref());
                        let on = on.filter(|_| !take.is_picked());
                        let fixed = slot.map(|s| s.lit.text()).unwrap_or_default();
                        let color = (take == Take::Color)
                            .then(|| menus::color(&fixed))
                            .flatten()
                            .map(|c| {
                                let [r, g, b] = c.map(|x| (x * 255.0).round() as u8);
                                Color32::from_rgb(r, g, b)
                            });
                        self.out.holes.push(Hole {
                            block: b.id,
                            key: key.into(),
                            take,
                            rect,
                            text: self.text(b, key, take),
                            covered: on.map(|b| b.id),
                            color,
                        });
                        if let Some(v) = on {
                            let around = self.depth;
                            let c = self.form(v).map(|f| f.category);
                            let same = matches!(kind, Kind::Value(_)) && c == Some(form.category);
                            self.depth = if same { around + 1 } else { 0 };
                            self.place(v, rect.min, off);
                            self.depth = around;
                        }
                        x += size.x + GAP;
                    }
                    Item::Body(key, size) => {
                        let area = Rect::from_min_max(
                            pos2(x, y),
                            pos2((x + size.x).max(rect.right() - RIGHT), y + size.y),
                        );
                        self.out.cards[card].areas.push(area);
                        let inner = area.min + vec2(7.0, 5.0);
                        let list = b.bodies.get(key).cloned().unwrap_or_default();
                        self.out.joints.push(Joint {
                            place: Place::Inside(b.id, key.into()),
                            at: inner - vec2(0.0, 1.0),
                            width: size.x - 14.0,
                        });
                        self.steps(&list, inner, off);
                    }
                }
            }
            y += row.height + 3.0;
        }
    }
}

fn unknown(b: &Block) -> String {
    format!("知らないブロック（{}）", b.op)
}

impl Laid {
    /// Innermost card at a point.
    pub fn card_at(&self, p: Pos2) -> Option<&Card> {
        let inside = |c: &&Card| c.rect.contains(p) && !c.areas.iter().any(|a| a.contains(p));
        self.cards.iter().rev().find(inside)
    }

    /// Open slot at a point.
    pub fn hole_at(&self, p: Pos2) -> Option<&Hole> {
        let card = self.card_at(p)?.id;
        let open = |h: &&Hole| h.block == card && h.covered.is_none() && h.rect.contains(p);
        self.holes.iter().find(open)
    }

    /// Card of a block.
    pub fn card(&self, id: u64) -> Option<&Card> {
        self.cards.iter().find(|c| c.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::examples;

    /// Nothing overlaps that should not, and everything inside a card stays there.
    #[test]
    fn cards_hold_their_parts() {
        let measure = |t: &str| 9.0 * t.chars().count() as f32;
        for e in examples::ALL {
            let p = (e.build)();
            for s in p.stacks() {
                let l = stack(&p, &s.blocks, pos2(10.0, 20.0), 420.0, &measure);
                let whole = l.rect.unwrap();
                let mut n = 0;
                s.blocks.iter().for_each(|b| b.visit(&mut |_| n += 1));
                assert_eq!(l.cards.len(), n);
                for c in &l.cards {
                    assert!(
                        whole.expand(0.1).contains_rect(c.rect),
                        "{} {:?}",
                        e.name,
                        c
                    );
                }
                for h in &l.holes {
                    let c = l.card(h.block).unwrap();
                    assert!(c.rect.contains_rect(h.rect), "{} {:?}", e.name, h);
                    if let Some(v) = h.covered {
                        assert_eq!(l.card(v).unwrap().rect, h.rect);
                    }
                }
                for w in l.cards.windows(2) {
                    let (a, b) = (w[0].rect, w[1].rect);
                    let nested = a.contains_rect(b);
                    let i = a.intersect(b);
                    assert!(
                        nested || i.width() <= 0.01 || i.height() <= 0.01,
                        "{a:?} {b:?}"
                    );
                }
                for (i, a) in l.holes.iter().enumerate() {
                    for b in l.holes[..i].iter().filter(|b| b.block == a.block) {
                        assert!(!a.rect.shrink(0.1).intersects(b.rect), "{a:?} {b:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn points_find_the_innermost() {
        let measure = |t: &str| 9.0 * t.chars().count() as f32;
        let p = (examples::ALL[2].build)();
        let l = stack(
            &p,
            &p.sheets[0].stacks[0].blocks,
            Pos2::ZERO,
            420.0,
            &measure,
        );
        for h in l.holes.iter().filter(|h| h.covered.is_none()) {
            let found = l.hole_at(h.rect.center()).unwrap();
            assert_eq!((found.block, &found.key), (h.block, &h.key));
        }
        assert!(l.card_at(pos2(-5.0, -5.0)).is_none());
    }
}
