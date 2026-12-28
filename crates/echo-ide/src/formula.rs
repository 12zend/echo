//! Formulas of a program: numbers that may differ from place to place and from wavelength to wavelength.
//!
//! A formula is written in words (`0.2 + 0.1*noise(x*40, y*40, z*40)`) or put together from blocks. Both
//! become a tree of [`Node`]s. When the program gets there, a [`World`] gives the values that the variables
//! have at that moment, and the tree becomes an [`echo_core::formula::Formula`]. Functions of the program
//! are written out where they are called, with their loops and conditions.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use echo_core::formula::{Builder, Cell, Formula, Label, One, Op, Table, Two};
use echo_params::ParamSet;

use crate::blocks::{self, CALL, DEFINE, PARAM, Take, Ty};
use crate::compile::Problem;
use crate::data::{self, NM};
use crate::menus;
use crate::program::{Block, Lit, Project, Slot};
use crate::value::Value;

/// Number of the input `u` of a surface; `v` follows.
pub const U: u8 = 4;
/// Inputs of a formula: `x`, `y`, `z`, wavelength in nm, `u`, `v`.
const INPUTS: usize = 6;

/// Part of a formula.
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    /// Fixed value.
    Value(Value),
    /// Input.
    Here(u8),
    /// Variable of the program.
    Var(usize),
    /// Parameter of the function.
    Param(usize),
    /// Entry of a list.
    Item(usize, Box<Node>),
    /// Function of one number.
    One(One, Box<Node>),
    /// Function of two numbers.
    Two(Two, Box<Node>, Box<Node>),
    /// Whether two values, also texts, are the same, or not the same.
    Same(Box<[Node; 2]>, bool),
    /// Condition and the two values.
    If(Box<[Node; 3]>),
    /// Smooth step from 0 at the first to 1 at the second.
    Smooth(Box<[Node; 3]>),
    /// The first for 0, the second for 1, linear between.
    Mix(Box<[Node; 3]>),
    /// Smooth noise at `x`, `y`, `z` with a seed.
    Noise(Box<[Node; 4]>),
    /// Strewn points, likewise.
    Cells(Cell, Box<[Node; 4]>),
    /// Curve at a number.
    Curve(Arc<Table>, Box<Node>),
    /// Picture at `u`, `v`: one channel, or the reflectance over the wavelength.
    Image(String, Box<[Node; 2]>, Option<u8>),
    /// Reflectance from red, green and blue.
    Rgb(Box<[Node; 3]>),
    /// Radiance of a black body of a temperature.
    Planck(Box<Node>),
    /// Light of this shape over the wavelength with this luminance.
    Shine(Box<[Node; 2]>),
    /// First one at the place and wavelength that the others give.
    At(Box<[Node; 5]>),
    /// Call of a function of the program.
    Call(usize, Vec<Node>),
    /// Any other block. Its value is asked for once, when the formula is made. An argument with `true` may
    /// differ from place to place.
    Ask(&'static str, Vec<(bool, Node)>),
}

impl Node {
    /// Calls `f` for the node and all below it.
    pub fn visit(&self, f: &mut dyn FnMut(&Node)) {
        f(self);
        let mut each = |list: &[Node]| list.iter().for_each(|n| n.visit(f));
        match self {
            Self::Value(_) | Self::Here(_) | Self::Var(_) | Self::Param(_) => {}
            Self::Item(_, a) | Self::One(_, a) | Self::Curve(_, a) | Self::Planck(a) => a.visit(f),
            Self::Two(_, a, b) => {
                a.visit(f);
                b.visit(f);
            }
            Self::Same(a, _) | Self::Image(_, a, _) | Self::Shine(a) => each(&a[..]),
            Self::If(a) | Self::Rgb(a) | Self::Smooth(a) | Self::Mix(a) => each(&a[..]),
            Self::Noise(a) | Self::Cells(_, a) => each(&a[..]),
            Self::At(a) => each(&a[..]),
            Self::Call(_, a) => each(a),
            Self::Ask(_, a) => a.iter().for_each(|a| a.1.visit(f)),
        }
    }
}

/// Step of a function inside a formula.
#[derive(Debug, Clone, PartialEq)]
pub enum Act {
    /// Gives a variable a value.
    Set(usize, Node),
    /// Adds to a variable.
    Add(usize, Node),
    /// Condition, and the two ways.
    If(Node, Vec<Act>, Vec<Act>),
    /// So many times.
    Times(Node, Vec<Act>),
    /// Variable, from, to, step.
    Count(usize, Box<[Node; 3]>, Vec<Act>),
    /// List, variable.
    Each(usize, usize, Vec<Act>),
    /// As long as this holds.
    While(Node, Vec<Act>),
    /// Leaves the loop.
    Break,
    /// Next turn of the loop.
    Continue,
    /// Gives the value and ends.
    Return(Node),
    /// Calls another function.
    Call(usize, Vec<Node>),
}

/// Steps of a function, or why it cannot be part of a formula.
pub type Routine = Result<Arc<Vec<Act>>, String>;

fn boxed(n: Node) -> Box<Node> {
    Box::new(n)
}

fn num(x: f64) -> Node {
    Node::Value(Value::Num(x))
}

fn one(f: One, a: Node) -> Node {
    Node::One(f, boxed(a))
}

fn two(f: Two, a: Node, b: Node) -> Node {
    Node::Two(f, boxed(a), boxed(b))
}

fn choose(c: Node, a: Node, b: Node) -> Node {
    Node::If(Box::new([c, a, b]))
}

fn smooth(a: Node, b: Node, x: Node) -> Node {
    Node::Smooth(Box::new([a, b, x]))
}

fn length(parts: Vec<Node>) -> Node {
    let square = |n| two(Two::Pow, n, num(2.0));
    let sum = parts
        .into_iter()
        .map(square)
        .reduce(|a, b| two(Two::Add, a, b));
    one(One::Sqrt, sum.unwrap_or_else(|| num(0.0)))
}

/// Points `400:0.1, 500:0.4` of a curve.
fn points(text: &str) -> Result<Arc<Table>, String> {
    let bad = || format!("表「{text}」は「値:答え」をコンマで並べてください");
    let mut list = text
        .split([',', '、'])
        .filter(|p| !p.trim().is_empty())
        .map(|p| {
            let (a, b) = p.split_once([':', '：']).ok_or_else(bad)?;
            let n = |t: &str| t.trim().parse().ok().filter(|x: &f64| x.is_finite());
            Ok([n(a).ok_or_else(bad)?, n(b).ok_or_else(bad)?])
        })
        .collect::<Result<Vec<[f64; 2]>, String>>()?;
    if list.is_empty() {
        return Err(bad());
    }
    list.sort_by(|a, b| a[0].total_cmp(&b[0]));
    if list.windows(2).any(|p| p[0][0] == p[1][0]) {
        return Err(format!("表「{text}」に同じ値が二回あります"));
    }
    Ok(Arc::new(Table::Curve(list)))
}

/// Linear value of an sRGB one. Source: IEC 61966-2-1.
pub fn linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn colour(text: &str) -> Result<Node, String> {
    let c = menus::color(text).ok_or_else(|| format!("「{text}」は色ではありません"))?;
    let c = c.map(|v| linear(f64::from(v)));
    Ok(Node::Curve(data::reflectance(c), boxed(Node::Here(NM))))
}

/// Tree of a block of the table from those of its slots; `None` for blocks that are only asked for.
///
/// # Errors
/// Fails for data that is not there.
pub fn block(op: &str, args: &[Node]) -> Result<Option<Node>, String> {
    let a = |i: usize| args[i].clone();
    let text = |i: usize| match &args[i] {
        Node::Value(v) => v.text(),
        _ => String::new(),
    };
    // `x`, `y`, `z` from slot `i` in units of the size in slot `i + 3`, and the seed after it.
    let place = |i: usize| {
        let part = |k: usize| match &args[i + 3] {
            Node::Value(Value::Num(1.0)) => a(i + k),
            _ => two(Two::Div, a(i + k), a(i + 3)),
        };
        Box::new([part(0), part(1), part(2), a(i + 4)])
    };
    Ok(Some(match op {
        "arith" => {
            let f = match text(1).as_str() {
                "add" => Two::Add,
                "sub" => Two::Sub,
                "mul" => Two::Mul,
                "div" => Two::Div,
                "rem" => Two::Rem,
                _ => Two::Pow,
            };
            two(f, a(0), a(2))
        }
        "compare" => {
            let f = match text(1).as_str() {
                "eq" => return Ok(Some(Node::Same(Box::new([a(0), a(2)]), true))),
                "ne" => return Ok(Some(Node::Same(Box::new([a(0), a(2)]), false))),
                "lt" => Two::Lt,
                "le" => Two::Le,
                "gt" => Two::Gt,
                _ => Two::Ge,
            };
            two(f, a(0), a(2))
        }
        "logic" => {
            let f = match text(1).as_str() {
                "and" => Two::And,
                "or" => Two::Or,
                _ => Two::Xor,
            };
            two(f, a(0), a(2))
        }
        "not" => one(One::Not, a(0)),
        "truth" => Node::Value(Value::Truth(text(0) == "1")),
        "math" => match named(&text(0)) {
            Some(f) => one(f, a(1)),
            None => two(Two::Mul, num(std::f64::consts::PI), a(1)),
        },
        "round" => {
            let k = two(Two::Pow, num(10.0), a(1));
            let x = two(Two::Add, two(Two::Mul, a(0), k.clone()), num(0.5));
            two(Two::Div, one(One::Floor, x), k)
        }
        "pick_max" => {
            let f = if text(2) == "max" { Two::Max } else { Two::Min };
            two(f, a(0), a(1))
        }
        "limit" => two(Two::Min, two(Two::Max, a(0), a(1)), a(2)),
        "remap" => {
            let part = two(
                Two::Div,
                two(Two::Sub, a(0), a(1)),
                two(Two::Sub, a(2), a(1)),
            );
            let span = two(Two::Sub, a(4), a(3));
            two(Two::Add, a(3), two(Two::Mul, part, span))
        }
        "choose" => choose(a(0), a(1), a(2)),
        "angle" => two(Two::Angle, a(0), a(1)),
        "field" => a(0),
        "x" => Node::Here(0),
        "y" => Node::Here(1),
        "z" => Node::Here(2),
        "nm" => Node::Here(NM),
        "u" => Node::Here(U),
        "v" => Node::Here(U + 1),
        "mix" => Node::Mix(Box::new([a(0), a(1), a(2)])),
        "at_place" => Node::At(Box::new([a(0), a(1), a(2), a(3), a(4)])),
        "noise" => Node::Noise(place(0)),
        "cells" => {
            let what = match text(0).as_str() {
                "near" => Cell::Near,
                "second" => Cell::Second,
                _ => Cell::Tone,
            };
            Node::Cells(what, place(1))
        }
        "smooth" => smooth(a(1), a(2), a(0)),
        "length" => length(vec![a(0), a(1), a(2)]),
        "curve" => Node::Curve(points(&text(0))?, boxed(a(1))),
        "data" => Node::Curve(data::curve(&text(0))?, boxed(Node::Here(NM))),
        "color" => colour(&text(0))?,
        "rgb" => Node::Rgb(Box::new([a(0), a(1), a(2)])),
        "image" => Node::Image(text(0), Box::new([a(1), a(2)]), text(3).parse().ok()),
        "planck" => Node::Planck(boxed(a(0))),
        "shine" => Node::Shine(Box::new([a(0), a(1)])),
        "var" => match &args[0] {
            Node::Value(v) => Node::Var(v.num()? as usize),
            _ => return Ok(None),
        },
        "list_get" => match &args[0] {
            Node::Value(v) => Node::Item(v.num()? as usize, boxed(a(1))),
            _ => return Ok(None),
        },
        _ => return Ok(None),
    }))
}

/// Blocks that only have a meaning inside a formula, or that make one.
const FIELDS: &[&str] = &[
    "field", "x", "y", "z", "nm", "u", "v", "at_place", "noise", "cells", "smooth", "mix",
    "length", "curve", "data", "color", "rgb", "image", "planck", "shine",
];
/// Blocks that go into a formula together with what is on their slots.
pub const LIFTED: &[&str] = &[
    "arith", "compare", "logic", "not", "math", "round", "pick_max", "limit", "remap", "choose",
    "angle",
];

/// Whether a block has to be computed as a formula because of what is in it. `calls` tells of a call whether
/// the function can be part of a formula.
pub fn is_field(b: &Block, calls: &dyn Fn(&str) -> bool) -> bool {
    let function = b.op.strip_prefix(CALL);
    FIELDS.contains(&b.op.as_str())
        || (LIFTED.contains(&b.op.as_str()) || function.is_some_and(calls))
            && b.slots
                .values()
                .filter_map(|s| s.block.as_deref())
                .any(|b| is_field(b, calls))
}

fn named(f: &str) -> Option<One> {
    Some(match f {
        "sqrt" => One::Sqrt,
        "abs" => One::Abs,
        "neg" => One::Neg,
        "sin" => One::Sin,
        "cos" => One::Cos,
        "tan" => One::Tan,
        "asin" => One::Asin,
        "acos" => One::Acos,
        "atan" => One::Atan,
        "ln" => One::Ln,
        "log10" => One::Log10,
        "exp" => One::Exp,
        "floor" => One::Floor,
        "ceil" => One::Ceil,
        "sign" => One::Sign,
        _ => return None,
    })
}

/// Words that a formula knows: name with its arguments, and the meaning.
#[rustfmt::skip]
pub const WORDS: &[(&str, &str)] = &[
    ("x", "物の座標 x（m）。空では向き"), ("y", "物の座標 y（m）。上が正"), ("z", "物の座標 z（m）"),
    ("nm", "波長（nm）"), ("u", "面を作る式で、横の割合 0〜1"), ("v", "面を作る式で、縦の割合 0〜1"), ("pi", "円周率"),
    ("sqrt(a)", "平方根"), ("abs(a)", "絶対値"), ("sin(度)", "角は度"), ("cos(度)", "角は度"), ("tan(度)", "角は度"),
    ("asin(a)", "答えは度"), ("acos(a)", "答えは度"), ("atan(a)", "答えは度"), ("angle(x,y)", "横 x、縦 y の向きの角、度"),
    ("ln(a)", "自然対数"), ("log10(a)", "常用対数"), ("exp(a)", "e の a 乗"),
    ("floor(a)", "切り下げ"), ("ceil(a)", "切り上げ"), ("sign(a)", "符号 −1、0、1"),
    ("min(a,b)", "小さい方。いくつでも"), ("max(a,b)", "大きい方。いくつでも"), ("mod(a,b)", "a を b で割った余り（0 以上）"),
    ("clamp(a,低,高)", "範囲に収める"), ("mix(a,b,t)", "t が 0 なら a、1 なら b、間は直線"),
    ("smooth(a,b,t)", "t が a から b へ変わる間に、0 から 1 へなめらかに"), ("length(a,b,c)", "二乗の和の平方根。1〜3 個"),
    ("if(条件,a,b)", "条件が成り立てば a、でなければ b"), ("not(a)", "0 なら 1、でなければ 0"),
    ("noise(x,y,z)", "なめらかな乱れ、およそ −1〜1。細かさ 1。四つ目は種"),
    ("near(x,y,z)", "散らばった点の、いちばん近い点までの距離"), ("second(x,y,z)", "二番目に近い点までの距離"),
    ("tone(x,y,z)", "いちばん近い点の番号 0〜1"),
    ("rgb(r,g,b)", "赤・緑・青の割合 0〜1 の反射率"), ("data(\"Au.n\")", "実測の値。名前は「実測の…」のメニューと同じ"),
    ("image(\"名前\",u,v)", "画像の反射率。四つ目に 0・1・2 と書くと、赤・緑・青の量"),
    ("curve(\"400:0,500:1\",a)", "表を引く"),
    ("planck(K)", "黒体の放射、W/(m²·sr·nm)"), ("shine(形,cd/m²)", "波長の形を、その明るさに合わせた放射"),
    ("random(a,b)", "a から b までの乱数。式を作るときに一度だけ決まり、場所では変わらない"),
    ("time()", "始めてからの秒。式を作ったときの値"), ("len(リスト)", "リストの長さ"),
    ("at(f,x,y,z)", "f の、別の場所での値。五つ目は波長"),
];

/// All words that a formula may use there, with their meaning.
pub fn known_words(scope: &Scope) -> Vec<(String, String)> {
    let p = scope.project;
    let mut out: Vec<(String, String)> = Vec::new();
    let taken = |n: &str| WORDS.iter().any(|w| w.0 == n);
    let own = |n: &str| if taken(n) { format!("${n}") } else { n.into() };
    if let Some(i) = scope.inside {
        let f = &p.functions[i];
        out.extend(f.params.iter().map(|a| (own(&a.name), "関数の値".into())));
    }
    out.extend(p.variables.iter().map(|n| (own(n), "変数".into())));
    out.extend(
        p.lists
            .iter()
            .map(|n| (format!("{n}[番目]"), "リスト".into())),
    );
    for f in p.functions.iter().filter(|f| f.returns) {
        let names: Vec<&str> = f.params.iter().map(|a| a.name.as_str()).collect();
        out.push((
            format!("{}({})", f.name, names.join(",")),
            "自分の関数".into(),
        ));
    }
    out.extend(WORDS.iter().map(|w| (w.0.into(), w.1.into())));
    out
}

/// Where a formula stands.
#[derive(Clone, Copy)]
pub struct Scope<'a> {
    /// Program.
    pub project: &'a Project,
    /// Function whose steps these are.
    pub inside: Option<usize>,
}

fn at(block: u64, text: impl Into<String>) -> Problem {
    Problem {
        block,
        text: text.into(),
    }
}

impl Scope<'_> {
    /// Tree of a value block.
    ///
    /// # Errors
    /// Fails with the block that cannot be part of a formula.
    pub fn value(&self, b: &Block) -> Result<Node, Problem> {
        if b.off {
            return Err(at(b.id, "使わない印のついたブロックが、値の所にあります"));
        }
        if let Some((function, key)) = b.op.strip_prefix(PARAM).and_then(|r| r.split_once(':')) {
            return self
                .inside
                .map(|i| &self.project.functions[i])
                .filter(|f| f.id == function)
                .and_then(|f| f.params.iter().position(|p| p.key == key))
                .map(Node::Param)
                .ok_or_else(|| at(b.id, "この値は、その関数の中身の中でだけ使えます"));
        }
        if let Some(id) = b.op.strip_prefix(CALL) {
            let f = self.project.functions.iter().position(|f| f.id == id);
            let f = f.ok_or_else(|| at(b.id, "この関数はもうありません"))?;
            if !self.project.functions[f].returns {
                return Err(at(b.id, "この関数は値を返しません"));
            }
            let args = self.slots(b)?.into_iter().map(|s| s.1).collect();
            return Ok(Node::Call(f, args));
        }
        let spec = blocks::find(&b.op)
            .ok_or_else(|| at(b.id, "この版の echo-ide にはないブロックです"))?;
        if !matches!(spec.kind, blocks::Kind::Value(_)) {
            return Err(at(b.id, "値ではないブロックが、値の所にあります"));
        }
        let slots = self.slots(b)?;
        let args: Vec<Node> = slots.iter().map(|s| s.1.clone()).collect();
        match block(spec.id, &args) {
            Ok(Some(n)) => Ok(n),
            Ok(None) => Ok(Node::Ask(spec.id, slots)),
            Err(e) => Err(at(b.id, e)),
        }
    }

    /// Trees of the slots in the order of the wording, and whether each may differ from place to place.
    fn slots(&self, b: &Block) -> Result<Vec<(bool, Node)>, Problem> {
        let form = blocks::form(self.project, &b.op)
            .ok_or_else(|| at(b.id, "この版の echo-ide にはないブロックです"))?;
        blocks::slots(&form.pieces)
            .map(|(key, take, default)| {
                let slot = b.slots.get(key).cloned();
                let slot = slot.unwrap_or_else(|| Slot::from(default.clone()));
                Ok((take == Take::Field, self.slot(b.id, take, &slot)?))
            })
            .collect()
    }

    /// Tree of a slot.
    ///
    /// # Errors
    /// Fails with the block that cannot be part of a formula.
    pub fn slot(&self, block: u64, take: Take, slot: &Slot) -> Result<Node, Problem> {
        if let (Some(b), false) = (&slot.block, take.is_picked()) {
            return self.value(b);
        }
        let text = slot.lit.text();
        let index = |names: &[String], what: &str| {
            let i = names.iter().position(|n| *n == text);
            i.map(|i| num(i as f64)).ok_or_else(|| {
                at(
                    block,
                    format!("{what}が選ばれていません。「変数とリスト」で作れます"),
                )
            })
        };
        Ok(match take {
            Take::Var => index(&self.project.variables, "変数")?,
            Take::List => index(&self.project.lists, "リスト")?,
            Take::Num | Take::Field => match &slot.lit {
                Lit::Text(t) => self.parse(t).map_err(|e| at(block, e))?,
                l => Node::Value(l.value()),
            },
            Take::Truth => Node::Value(Value::Truth(slot.lit.value().truth())),
            // A number typed into a slot for anything is a number.
            Take::Any => match &slot.lit {
                Lit::Text(t) => match t.trim().parse::<f64>() {
                    Ok(x) if x.is_finite() => num(x),
                    _ => Node::Value(slot.lit.value()),
                },
                l => Node::Value(l.value()),
            },
            Take::Pick(menu) if text.is_empty() => {
                return Err(at(
                    block,
                    match menu {
                        "image" | "model" => {
                            "ファイルが選ばれていません。「ファイル」から取り込めます"
                        }
                        _ => "メニューから選んでください",
                    },
                ));
            }
            _ => Node::Value(Value::from(text)),
        })
    }

    /// Steps of the function `i` for formulas.
    ///
    /// # Errors
    /// Fails with the block that cannot be part of a formula.
    pub fn routine(project: &Project, i: usize) -> Result<Vec<Act>, Problem> {
        let head = format!("{DEFINE}{}", project.functions[i].id);
        let scope = Scope {
            project,
            inside: Some(i),
        };
        let stack = project
            .stacks()
            .find(|s| s.blocks.first().is_some_and(|b| b.op == head && !b.off))
            .ok_or_else(|| at(0, "この関数の中身がまだありません"))?;
        scope.steps(&stack.blocks[1..])
    }

    fn steps(&self, list: &[Block]) -> Result<Vec<Act>, Problem> {
        let list = list.iter().filter(|b| !b.off && b.op != "note");
        list.map(|b| self.step(b)).collect()
    }

    fn step(&self, b: &Block) -> Result<Act, Problem> {
        let slots: Vec<Node> = self.slots(b)?.into_iter().map(|s| s.1).collect();
        let body = |key: &str| self.steps(b.bodies.get(key).map_or(&[], Vec::as_slice));
        let index = |i: usize| match &slots[i] {
            Node::Value(v) => v.num().unwrap_or(0.0) as usize,
            _ => 0,
        };
        let a = |i: usize| slots[i].clone();
        if let Some(id) = b.op.strip_prefix(CALL) {
            let f = self.project.functions.iter().position(|f| f.id == id);
            let f = f.ok_or_else(|| at(b.id, "この関数はもうありません"))?;
            return Ok(Act::Call(f, slots));
        }
        Ok(match b.op.as_str() {
            "var_set" => Act::Set(index(0), a(1)),
            "var_add" => Act::Add(index(0), a(1)),
            "if" => Act::If(a(0), body("then")?, Vec::new()),
            "if_else" => Act::If(a(0), body("then")?, body("else")?),
            "repeat" => Act::Times(a(0), body("body")?),
            "count" => Act::Count(index(0), Box::new([a(1), a(2), a(3)]), body("body")?),
            "each" => Act::Each(index(0), index(1), body("body")?),
            "while" => Act::While(a(0), body("body")?),
            "break" => Act::Break,
            "continue" => Act::Continue,
            "return" => Act::Return(a(0)),
            _ => {
                let words = blocks::find(&b.op).map(blocks::Spec::words);
                return Err(at(
                    b.id,
                    format!(
                        "「{}」は、式の中で呼ばれる関数では使えません",
                        words.unwrap_or_default()
                    ),
                ));
            }
        })
    }

    /// Tree of a formula in words.
    ///
    /// # Errors
    /// Fails with what cannot be read, for people.
    pub fn parse(&self, text: &str) -> Result<Node, String> {
        let slot = self.read(text)?;
        self.slot(0, Take::Field, &slot).map_err(|p| p.text)
    }

    /// Blocks that say the same as a formula in words, on a slot: words are a quick way to put blocks
    /// together, not a second language of programs. The new blocks have no identities yet.
    ///
    /// # Errors
    /// Fails with what cannot be read, for people.
    pub fn read(&self, text: &str) -> Result<Slot, String> {
        let mut p = Parser {
            scope: *self,
            words: words(text)?,
            at: 0,
            depth: 0,
        };
        if p.words.is_empty() {
            return Err("式が空です".into());
        }
        let n = p.either()?;
        match p.words.get(p.at) {
            None => Ok(n),
            Some(w) => Err(format!("式の「{}」の所が読めません", w.show())),
        }
    }

    /// Turns the words on the slots of a block, and of all blocks in it, into blocks. What cannot be read stays.
    pub fn settle(&self, b: &mut Block) {
        b.visit_mut(&mut |b| {
            let Some(form) = blocks::form(self.project, &b.op) else {
                return;
            };
            for (key, take, _) in blocks::slots(&form.pieces) {
                let Some(slot) = b.slots.get_mut(key) else {
                    continue;
                };
                // A block that only holds words gives way to what they say.
                if take == Take::Any
                    && let Some(inner) = slot.block.as_ref().filter(|b| b.op == "field")
                    && let Some(f) = inner.slots.get("f").filter(|f| f.block.is_none())
                    && let Lit::Text(t) = &f.lit
                    && let Ok(made) = self.read(t)
                {
                    *slot = made;
                }
                if matches!(take, Take::Num | Take::Field)
                    && slot.block.is_none()
                    && let Lit::Text(t) = &slot.lit
                    && let Ok(made) = self.read(t)
                {
                    *slot = made;
                }
            }
        });
    }
}

/// Word of a formula.
#[derive(Debug, Clone, PartialEq)]
enum Word {
    Num(f64),
    /// Name, and whether `$` says that it is one of the program.
    Name(String, bool),
    Text(String),
    Color(String),
    Sign(&'static str),
}

impl Word {
    fn show(&self) -> String {
        match self {
            Self::Num(x) => crate::value::number(*x),
            Self::Name(n, _) => n.clone(),
            Self::Text(t) => format!("\"{t}\""),
            Self::Color(c) => c.clone(),
            Self::Sign(s) => (*s).into(),
        }
    }
}

/// Half-width form of what a Japanese keyboard writes.
fn plain(c: char) -> char {
    match c {
        '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
        '\u{3000}' => ' ',
        '×' => '*',
        '÷' => '/',
        '−' => '-',
        '、' => ',',
        '“' | '”' => '"',
        _ => c,
    }
}

fn first_of_name(c: char) -> bool {
    c.is_alphabetic() || c == '_'
}

fn in_name(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

const SIGNS: &[&str] = &[
    "<=", ">=", "==", "!=", "&&", "||", "+", "-", "*", "/", "%", "^", "(", ")", "[", "]", ",", "<",
    ">", "=", "!", "≦", "≧", "≠",
];

/// Words of a formula.
fn words(text: &str) -> Result<Vec<Word>, String> {
    let c: Vec<char> = text.chars().map(plain).collect();
    let mut out = Vec::new();
    let mut i = 0;
    let run = |from: usize, f: &dyn Fn(char) -> bool| {
        from + c[from..].iter().take_while(|c| f(**c)).count()
    };
    while i < c.len() {
        let start = i;
        if c[i].is_whitespace() {
            i += 1;
            continue;
        }
        let word = if c[i].is_ascii_digit() || c[i] == '.' {
            i = run(i, &|c| c.is_ascii_digit());
            if c.get(i) == Some(&'.') {
                i = run(i + 1, &|c| c.is_ascii_digit());
            }
            if matches!(c.get(i), Some('e' | 'E')) {
                let sign = usize::from(matches!(c.get(i + 1), Some('+' | '-')));
                if c.get(i + 1 + sign).is_some_and(char::is_ascii_digit) {
                    i = run(i + 1 + sign, &|c| c.is_ascii_digit());
                }
            }
            let t: String = c[start..i].iter().collect();
            Word::Num(
                t.parse()
                    .map_err(|_| format!("「{t}」は数ではありません"))?,
            )
        } else if c[i] == '"' || c[i] == '$' && c.get(i + 1) == Some(&'"') {
            let own = c[i] == '$';
            let from = i + 1 + usize::from(own);
            i = run(from, &|c| c != '"');
            if i >= c.len() {
                return Err("式の \" が閉じていません".into());
            }
            // Names of files may be of any kind of letters.
            let t: String = text.chars().skip(from).take(i - from).collect();
            i += 1;
            if own {
                Word::Name(t, true)
            } else {
                Word::Text(t)
            }
        } else if c[i] == '#' {
            i = run(i + 1, &|c| c.is_ascii_hexdigit());
            Word::Color(c[start..i].iter().collect())
        } else if c[i] == '$' || first_of_name(c[i]) {
            let own = c[i] == '$';
            i = run(i + usize::from(own), &in_name);
            let from = start + usize::from(own);
            Word::Name(c[from..i].iter().collect(), own)
        } else {
            let rest: String = c[i..].iter().take(2).collect();
            let Some(s) = SIGNS.iter().find(|s| rest.starts_with(**s)) else {
                return Err(format!("式の「{}」の所が読めません", c[i]));
            };
            i += s.chars().count();
            Word::Sign(s)
        };
        out.push(word);
    }
    Ok(out)
}

struct Parser<'a> {
    scope: Scope<'a>,
    words: Vec<Word>,
    at: usize,
    depth: usize,
}

/// What a part of a formula becomes: a number, or a block.
type Part = Result<Slot, String>;

fn fixed(x: f64) -> Slot {
    Lit::Num(x).into()
}

/// Text or entry of a menu on a slot.
fn named_slot(t: impl Into<String>) -> Slot {
    Lit::Text(t.into()).into()
}

/// Block of the table with these on its slots, in the order of the wording.
fn made(op: &str, parts: Vec<Slot>) -> Slot {
    let spec = blocks::find(op).expect("the parser knows the table");
    let mut b = Block::new(op, 0);
    for ((key, take, default), part) in spec.slots().zip(parts) {
        b.slots.insert(key.into(), fitted(part, take, default));
    }
    over(b, &Lit::Num(0.0))
}

fn over(b: Block, lit: &Lit) -> Slot {
    Slot {
        lit: lit.clone(),
        block: Some(Box::new(b)),
    }
}

/// `part` for a slot of this type. Truth and numbers change into each other as formulas take them.
fn fitted(part: Slot, take: Take, default: &Lit) -> Slot {
    let Some(b) = part.block else {
        return match (take, &part.lit) {
            (Take::Truth, l) => Lit::Truth(l.value().truth()).into(),
            _ => part,
        };
    };
    // What shows when the block is taken away.
    let below = match default {
        Lit::Text(_) if matches!(take, Take::Num | Take::Field | Take::Any) => Lit::Num(0.0),
        l => l.clone(),
    };
    let ty = blocks::find(&b.op).map(|s| s.kind);
    match (take, ty) {
        (Take::Truth, Some(blocks::Kind::Value(Ty::Num))) => {
            let c = made(
                "compare",
                vec![over(*b, &below), named_slot("ne"), fixed(0.0)],
            );
            Slot { lit: below, ..c }
        }
        (Take::Num, Some(blocks::Kind::Value(Ty::Truth))) => {
            let c = made(
                "choose",
                vec![over(*b, &Lit::Truth(false)), fixed(1.0), fixed(0.0)],
            );
            Slot { lit: below, ..c }
        }
        _ => over(*b, &below),
    }
}

fn reckon(op: &str, a: Slot, b: Slot) -> Slot {
    made("arith", vec![a, named_slot(op), b])
}

fn math(f: &str, a: Slot) -> Slot {
    made("math", vec![named_slot(f), a])
}

impl Parser<'_> {
    fn sign(&mut self, list: &[&'static str]) -> Option<&'static str> {
        let Some(Word::Sign(s)) = self.words.get(self.at) else {
            return None;
        };
        list.contains(s).then(|| {
            self.at += 1;
            *s
        })
    }

    fn need(&mut self, s: &'static str) -> Result<(), String> {
        match self.sign(&[s]) {
            Some(_) => Ok(()),
            None => Err(match self.words.get(self.at) {
                Some(w) => format!("式の「{}」の前に「{s}」が要ります", w.show()),
                None => format!("式の最後に「{s}」が要ります"),
            }),
        }
    }

    fn either(&mut self) -> Part {
        self.depth += 1;
        if self.depth > 100 {
            return Err("式のかっこが深すぎます".into());
        }
        let mut a = self.both()?;
        while self.sign(&["||"]).is_some() {
            a = made("logic", vec![a, named_slot("or"), self.both()?]);
        }
        self.depth -= 1;
        Ok(a)
    }

    fn both(&mut self) -> Part {
        let mut a = self.compared()?;
        while self.sign(&["&&"]).is_some() {
            a = made("logic", vec![a, named_slot("and"), self.compared()?]);
        }
        Ok(a)
    }

    fn compared(&mut self) -> Part {
        let a = self.sum()?;
        let Some(s) = self.sign(&["<=", ">=", "==", "!=", "<", ">", "=", "≦", "≧", "≠"])
        else {
            return Ok(a);
        };
        let how = match s {
            "<" => "lt",
            "<=" | "≦" => "le",
            ">" => "gt",
            ">=" | "≧" => "ge",
            "!=" | "≠" => "ne",
            _ => "eq",
        };
        Ok(made("compare", vec![a, named_slot(how), self.sum()?]))
    }

    fn sum(&mut self) -> Part {
        let mut a = self.product()?;
        while let Some(s) = self.sign(&["+", "-"]) {
            a = reckon(if s == "+" { "add" } else { "sub" }, a, self.product()?);
        }
        Ok(a)
    }

    fn product(&mut self) -> Part {
        let mut a = self.signed()?;
        while let Some(s) = self.sign(&["*", "/", "%"]) {
            let f = match s {
                "*" => "mul",
                "/" => "div",
                _ => "rem",
            };
            a = reckon(f, a, self.signed()?);
        }
        Ok(a)
    }

    fn signed(&mut self) -> Part {
        let mut signs = Vec::new();
        while let Some(s) = self.sign(&["-", "!", "+"]) {
            signs.push(s);
        }
        let mut a = self.power()?;
        for s in signs.into_iter().rev() {
            a = match (s, &a) {
                (
                    "-",
                    Slot {
                        lit: Lit::Num(x),
                        block: None,
                    },
                ) => fixed(-x),
                ("-", _) => math("neg", a),
                ("!", _) => made("not", vec![a]),
                _ => a,
            };
        }
        Ok(a)
    }

    fn power(&mut self) -> Part {
        let a = self.atom()?;
        if self.sign(&["^"]).is_some() {
            return Ok(reckon("pow", a, self.signed()?));
        }
        Ok(a)
    }

    fn atom(&mut self) -> Part {
        let Some(w) = self.words.get(self.at).cloned() else {
            return Err("式が途中で終わっています".into());
        };
        self.at += 1;
        match w {
            Word::Num(x) => Ok(fixed(x)),
            Word::Color(c) => {
                colour(&c)?;
                Ok(made("color", vec![named_slot(c)]))
            }
            Word::Sign("(") => {
                let a = self.either()?;
                self.need(")")?;
                Ok(a)
            }
            Word::Name(n, own) => {
                if self.sign(&["("]).is_some() {
                    self.call(&n, own)
                } else {
                    self.name(&n, own)
                }
            }
            w => Err(format!("式の「{}」の所が読めません", w.show())),
        }
    }

    fn name(&mut self, n: &str, own: bool) -> Part {
        if !own {
            match n {
                "x" | "y" | "z" | "nm" | "u" | "v" => return Ok(made(n, Vec::new())),
                "λ" => return Ok(made("nm", Vec::new())),
                "pi" | "π" => return Ok(math("pi", fixed(1.0))),
                _ => {}
            }
        }
        let same = |o: &str| o.chars().map(plain).eq(n.chars().map(plain));
        let p = self.scope.project;
        if let Some(f) = self.scope.inside.map(|i| &p.functions[i])
            && let Some(a) = f.params.iter().find(|p| same(&p.name))
        {
            let b = Block::new(format!("{PARAM}{}:{}", f.id, a.key), 0);
            return Ok(over(b, &Lit::Num(0.0)));
        }
        if let Some(v) = p.variables.iter().find(|v| same(v)) {
            return Ok(made("var", vec![named_slot(v)]));
        }
        if let Some(l) = p.lists.iter().find(|l| same(l)) {
            if self.sign(&["["]).is_none() {
                return Err(format!(
                    "リスト「{n}」の値は、{n}[1] のように番目を付けて書きます"
                ));
            }
            let at = self.either()?;
            self.need("]")?;
            return Ok(made("list_get", vec![named_slot(l), at]));
        }
        Err(format!(
            "式の「{n}」という名前は、変数にも関数の値にもありません"
        ))
    }

    fn call(&mut self, n: &str, own: bool) -> Part {
        // Names of data come first, as texts.
        let mut text = String::new();
        if !own && matches!(n, "data" | "image" | "curve") {
            match self.words.get(self.at) {
                Some(Word::Text(t)) => {
                    text.clone_from(t);
                    self.at += 1;
                    self.sign(&[","]);
                }
                _ => {
                    return Err(format!(
                        "{n}( の次には、\" で囲んだ文字を書きます（例 data(\"Au.n\")）"
                    ));
                }
            }
        }
        if n == "len" && !own {
            let Some(Word::Name(list, _)) = self.words.get(self.at).cloned() else {
                return Err("len( ) には、リストの名前を書きます".into());
            };
            self.at += 1;
            self.need(")")?;
            let same = |o: &&String| o.chars().map(plain).eq(list.chars().map(plain));
            let l = self.scope.project.lists.iter().find(same);
            let l = l.ok_or_else(|| format!("「{list}」というリストはありません"))?;
            return Ok(made("list_len", vec![named_slot(l)]));
        }
        let mut args = Vec::new();
        while self.sign(&[")"]).is_none() {
            if !args.is_empty() {
                self.need(",")?;
            }
            args.push(self.either()?);
        }
        let count = args.len();
        let wrong = |need: String| format!("{n}( ) に渡す値は {need} 個です（今は {count} 個）");
        if !own && let Some((lo, hi)) = arity(n) {
            if !(lo..=hi).contains(&count) {
                return Err(wrong(if lo == hi {
                    lo.to_string()
                } else {
                    format!("{lo}〜{hi}")
                }));
            }
            return self.known(n, text, args);
        }
        let same = |o: &str| o.chars().map(plain).eq(n.chars().map(plain));
        let p = self.scope.project;
        let Some(f) = p.functions.iter().find(|f| same(&f.name)) else {
            return Err(format!("式の「{n}( )」という関数はありません"));
        };
        if !f.returns {
            return Err(format!("関数「{n}」は値を返しません"));
        }
        if count != f.params.len() {
            return Err(wrong(f.params.len().to_string()));
        }
        let mut b = Block::new(format!("{CALL}{}", f.id), 0);
        for (p, a) in f.params.iter().zip(args) {
            b.slots
                .insert(p.key.clone(), fitted(a, Take::Any, &Lit::Num(0.0)));
        }
        Ok(over(b, &Lit::Num(0.0)))
    }

    /// Block for a word of the table [`WORDS`]; `text` is what it has in quotes.
    fn known(&self, n: &str, text: String, mut a: Vec<Slot>) -> Part {
        let pairs = |a: Vec<Slot>, which: &str| {
            let one = |a, b| made("pick_max", vec![a, b, named_slot(which)]);
            a.into_iter().reduce(one).unwrap_or_else(|| fixed(0.0))
        };
        Ok(match n {
            "not" | "planck" | "random" | "time" | "angle" | "rgb" | "shine" | "mix" => made(n, a),
            "min" | "max" => pairs(a, n),
            "mod" => made("arith", {
                a.insert(1, named_slot("rem"));
                a
            }),
            "if" => made("choose", a),
            "clamp" => made("limit", a),
            "smooth" => {
                a.rotate_right(1);
                made(n, a)
            }
            "length" => {
                a.resize_with(3, || fixed(0.0));
                made(n, a)
            }
            "noise" | "near" | "second" | "tone" => {
                let seed = if a.len() == 4 { a.pop() } else { None };
                let size = common(&mut a);
                a.push(size);
                a.push(seed.unwrap_or_else(|| fixed(1.0)));
                if n == "noise" {
                    return Ok(made(n, a));
                }
                a.insert(0, named_slot(n));
                made("cells", a)
            }
            "at" => {
                if a.len() == 4 {
                    a.push(made("nm", Vec::new()));
                }
                made("at_place", a)
            }
            "data" => {
                data::curve(&text)?;
                made(n, vec![named_slot(text)])
            }
            "curve" => {
                points(&text)?;
                a.insert(0, named_slot(text));
                made(n, a)
            }
            "image" => {
                let channel = match a.get(2) {
                    None => "rgb".into(),
                    Some(Slot {
                        lit: Lit::Num(k),
                        block: None,
                    }) if [0.0, 1.0, 2.0].contains(k) => k.to_string(),
                    _ => return Err("image の四つ目は 0、1、2 のどれかです".into()),
                };
                if !self.scope.project.assets.iter().any(|a| a.name == text) {
                    return Err(format!("画像「{text}」がありません"));
                }
                a.truncate(2);
                a.insert(0, named_slot(text));
                a.push(named_slot(channel));
                made(n, a)
            }
            _ => math(n, a.remove(0)),
        })
    }
}

/// Takes the same factor out of all places, `noise(x*40, y*40, z*40)`: the size of a pattern has a slot of its
/// own. Returns the size.
fn common(a: &mut [Slot]) -> Slot {
    let zero = |s: &Slot| s.block.is_none() && s.lit == Lit::Num(0.0);
    let factor = |s: &Slot| {
        let b = s.block.as_ref().filter(|b| b.op == "arith")?;
        let how = b.fixed("op").filter(|o| o == "mul" || o == "div")?;
        Some((how, b.slots.get("b")?.clone()))
    };
    let many = a.iter().filter(|s| !zero(s)).count();
    let Some((how, by)) = a.iter().find(|s| !zero(s)).and_then(factor) else {
        return fixed(1.0);
    };
    let same = |s: &Slot| zero(s) || factor(s).is_some_and(|f| f.0 == how && f.1 == by);
    if !a.iter().all(same) {
        return fixed(1.0);
    }
    let size = match (&by.block, &by.lit) {
        _ if how == "div" => by,
        // As one number when that is a short one.
        (None, Lit::Num(k)) if *k > 0.0 && (1.0 / k).to_string().len() <= 7 => fixed(1.0 / k),
        _ if many > 1 => reckon("div", fixed(1.0), by),
        _ => return fixed(1.0),
    };
    for s in a.iter_mut().filter(|s| !zero(s)) {
        if let Some(inner) = s.block.as_mut().and_then(|b| b.slots.remove("a")) {
            *s = inner;
        }
    }
    size
}

/// How many values a word of a formula takes besides those in quotes, `None` for other names.
fn arity(n: &str) -> Option<(usize, usize)> {
    Some(match n {
        "time" | "data" => (0, 0),
        "not" | "planck" | "curve" => (1, 1),
        "random" | "mod" | "angle" | "shine" => (2, 2),
        "clamp" | "mix" | "smooth" | "if" | "rgb" => (3, 3),
        "noise" | "near" | "second" | "tone" => (3, 4),
        "min" | "max" => (1, 20),
        "length" => (1, 3),
        "at" => (4, 5),
        "image" => (2, 3),
        _ => return named(n).map(|_| (1, 1)),
    })
}

/// What a formula needs to know about the running program.
pub trait World {
    /// Value of a variable.
    fn var(&self, i: usize) -> Value;
    /// Contents of a list.
    fn list(&self, i: usize) -> Arc<Vec<Value>>;
    /// Steps of a function.
    fn routine(&self, i: usize) -> Routine;
    /// Value of a block.
    ///
    /// # Errors
    /// Fails when the block does.
    fn ask(&mut self, op: &'static str, args: &[Value]) -> Result<Value, String>;
    /// Constants and laws.
    ///
    /// # Errors
    /// Fails for a world that cannot be.
    fn laws(&self) -> Result<Arc<ParamSet>, String>;
    /// Picture of the project.
    ///
    /// # Errors
    /// Fails when there is none of that name.
    fn picture(&mut self, name: &str) -> Result<Arc<Table>, String>;
}

/// Value of a tree now: a number if it is the same everywhere, else a formula. `params` are those of the
/// running function.
///
/// # Errors
/// Fails with the reason for people.
pub fn weave(world: &mut dyn World, params: &[Value], n: &Node) -> Result<Value, String> {
    let mut w = Weaver {
        world,
        b: Builder::new(),
        here: [None; INPUTS],
        vars: HashMap::new(),
        hidden: HashSet::new(),
        params: params.iter().cloned().map(Bound::Value).collect(),
        loops: Vec::new(),
        level: 0,
        depth: 0,
        steps: 0,
    };
    w.alone(n)
}

/// Value of a parameter: known, or in a register of the builder of that level.
#[derive(Clone)]
enum Bound {
    Value(Value),
    Register(u8, usize),
}

/// How a function ends.
struct Exit {
    label: Label,
    register: u8,
    /// Some way jumps to the label.
    used: bool,
    /// The value lies on the stack.
    left: bool,
}

struct Weaver<'a> {
    world: &'a mut dyn World,
    b: Builder,
    /// Registers that stand for the inputs.
    here: [Option<u8>; INPUTS],
    /// Registers of the variables that the functions of the formula change.
    vars: HashMap<usize, u8>,
    /// Variables that a formula around this one changes.
    hidden: HashSet<usize>,
    params: Vec<Bound>,
    /// Ways out of the loops and on to their next turn.
    loops: Vec<(Label, Label)>,
    /// Number of the formulas around this one.
    level: usize,
    depth: usize,
    steps: usize,
}

const DEEPEST: usize = 64;
const MOST: usize = 200_000;

/// Messages of the builder for people.
fn told(e: String) -> String {
    match e.as_str() {
        "too many variables in one formula" => {
            "式の中の変数か、重なった関数の呼び出しが多すぎます。「写し取る」で途中までを格子にすると減らせます".into()
        }
        "the formula is nested too deeply" => "式が深すぎます".into(),
        "the formula is too long" => {
            "式が長すぎます。「写し取る」で途中までを格子にすると短くなります".into()
        }
        "too many tables in one formula" => "一つの式で使う表や画像が多すぎます".into(),
        _ => e,
    }
}

const INNER: &str = "場所や波長で変わる値は、ここでは使えません（一度だけ計算される所です）";

impl Weaver<'_> {
    /// Value of a tree as a formula of its own.
    fn alone(&mut self, n: &Node) -> Result<Value, String> {
        if let Some(v) = self.peek(n)
            && !matches!(v, Value::Truth(_))
        {
            return Ok(v);
        }
        let mut changed = HashSet::new();
        self.changed(n, &mut changed, &mut HashSet::new());
        let b = std::mem::take(&mut self.b);
        let here = std::mem::replace(&mut self.here, [None; INPUTS]);
        let vars = std::mem::take(&mut self.vars);
        let loops = std::mem::take(&mut self.loops);
        let hidden = self.hidden.clone();
        self.hidden.extend(vars.keys());
        self.level += 1;
        let made = self.whole(n, changed);
        let f = std::mem::replace(&mut self.b, b);
        (self.here, self.vars, self.loops, self.hidden) = (here, vars, loops, hidden);
        self.level -= 1;
        made?;
        let f = f.done().map_err(told)?;
        Ok(if (0..INPUTS as u8).any(|i| f.uses(i)) {
            Value::Field(Arc::new(f))
        } else {
            Value::Num(f.at(&[0.0; INPUTS]))
        })
    }

    fn whole(&mut self, n: &Node, changed: HashSet<usize>) -> Result<(), String> {
        let mut changed: Vec<usize> = changed.into_iter().collect();
        changed.sort_unstable();
        for i in changed {
            if self.hidden.contains(&i) {
                return Err(INNER.into());
            }
            // Only numbers can change on the way; what else it is now is of no use then.
            let now = self.world.var(i).num().unwrap_or(0.0);
            let r = self.register()?;
            self.b.push(Op::Const(now));
            self.b.push(Op::Store(r));
            self.vars.insert(i, r);
        }
        self.node(n)
    }

    /// Variables that the functions in a tree change.
    fn changed(&self, n: &Node, out: &mut HashSet<usize>, seen: &mut HashSet<usize>) {
        n.visit(&mut |n| {
            if let Node::Call(f, _) = n {
                self.routine_changes(*f, out, seen);
            }
        });
    }

    fn routine_changes(&self, f: usize, out: &mut HashSet<usize>, seen: &mut HashSet<usize>) {
        if seen.insert(f)
            && let Ok(list) = self.world.routine(f)
        {
            self.steps_change(&list, out, seen);
        }
    }

    fn steps_change(&self, list: &[Act], out: &mut HashSet<usize>, seen: &mut HashSet<usize>) {
        for a in list {
            match a {
                Act::Set(i, n) | Act::Add(i, n) => {
                    out.insert(*i);
                    self.changed(n, out, seen);
                }
                Act::If(n, a, b) => {
                    self.changed(n, out, seen);
                    self.steps_change(a, out, seen);
                    self.steps_change(b, out, seen);
                }
                Act::Times(n, a) | Act::While(n, a) => {
                    self.changed(n, out, seen);
                    self.steps_change(a, out, seen);
                }
                Act::Count(i, n, a) => {
                    out.insert(*i);
                    n.iter().for_each(|n| self.changed(n, out, seen));
                    self.steps_change(a, out, seen);
                }
                Act::Each(_, i, a) => {
                    out.insert(*i);
                    self.steps_change(a, out, seen);
                }
                Act::Return(n) => self.changed(n, out, seen),
                Act::Call(f, args) => {
                    args.iter().for_each(|n| self.changed(n, out, seen));
                    self.routine_changes(*f, out, seen);
                }
                Act::Break | Act::Continue => {}
            }
        }
    }

    fn register(&mut self) -> Result<u8, String> {
        self.b.register().map_err(told)
    }

    /// Value of a tree that is known without computing anything.
    fn peek(&self, n: &Node) -> Option<Value> {
        match n {
            Node::Value(v) => Some(v.clone()),
            Node::Var(i) if !self.vars.contains_key(i) && !self.hidden.contains(i) => {
                Some(self.world.var(*i))
            }
            Node::Param(i) => match self.params.get(*i) {
                Some(Bound::Value(v)) => Some(v.clone()),
                Some(Bound::Register(..)) => None,
                None => Some(Value::default()),
            },
            Node::Item(l, i) => {
                let i = self.peek(i)?.num().ok()?.round();
                let list = self.world.list(*l);
                (i >= 1.0 && i <= list.len() as f64).then(|| list[i as usize - 1].clone())
            }
            _ => None,
        }
    }

    fn known(&mut self, v: &Value) -> Result<(), String> {
        match v {
            Value::Field(f) => self.b.splice_with(f, &self.here).map_err(told),
            v => {
                self.b.push(Op::Const(v.num()?));
                Ok(())
            }
        }
    }

    /// Puts a value into a new register.
    fn kept(&mut self, n: &Node) -> Result<u8, String> {
        self.node(n)?;
        let r = self.register()?;
        self.b.push(Op::Store(r));
        Ok(r)
    }

    fn input(&mut self, i: u8) {
        let op = self.here[usize::from(i)].map_or(Op::Input(i), Op::Load);
        self.b.push(op);
    }

    fn many(&mut self, list: &[Node]) -> Result<(), String> {
        list.iter().try_for_each(|n| self.node(n))
    }

    /// Adds the steps that leave the value of a tree on the stack.
    fn node(&mut self, n: &Node) -> Result<(), String> {
        self.steps += 1;
        if self.steps > MOST {
            return Err("式が大きすぎます。関数が自分を呼び続けていませんか".into());
        }
        if let Some(v) = self.peek(n) {
            return self.known(&v);
        }
        let before = self.b.in_use();
        match n {
            Node::Value(_) => {}
            Node::Here(i) => self.input(*i),
            Node::Var(i) => match self.vars.get(i) {
                Some(r) => self.b.push(Op::Load(*r)),
                None => return Err(INNER.into()),
            },
            Node::Param(i) => match self.params.get(*i) {
                Some(Bound::Register(r, level)) if *level == self.level => {
                    self.b.push(Op::Load(*r));
                }
                _ => return Err(INNER.into()),
            },
            Node::Item(l, i) => {
                let list = self.world.list(*l);
                let list = list.iter().map(Value::num).collect::<Result<Vec<_>, _>>()?;
                self.node(i)?;
                self.b.table(Arc::new(Table::List(list))).map_err(told)?;
            }
            Node::One(f, a) => {
                self.node(a)?;
                self.b.push(Op::One(*f));
            }
            Node::Two(f, a, b) => {
                self.node(a)?;
                self.node(b)?;
                self.b.push(Op::Two(*f));
            }
            Node::Same(p, yes) => {
                let texts = |v: &Option<Value>| matches!(v, Some(Value::Text(_) | Value::List(_)));
                let (a, b) = (self.peek(&p[0]), self.peek(&p[1]));
                if texts(&a) || texts(&b) {
                    let (Some(a), Some(b)) = (a, b) else {
                        return Err("式の中では、文字と計算した値を比べられません".into());
                    };
                    self.b
                        .push(Op::Const(f64::from(u8::from(a.same(&b) == *yes))));
                } else {
                    self.many(&p[..])?;
                    self.b.push(Op::Two(if *yes { Two::Eq } else { Two::Ne }));
                }
            }
            Node::If(p) => {
                self.node(&p[0])?;
                if let Some(c) = self.b.take_known() {
                    return self.node(if c == 0.0 { &p[2] } else { &p[1] });
                }
                let (no, end) = (self.b.label(), self.b.label());
                self.b.unless(no);
                self.node(&p[1])?;
                self.b.jump(end);
                self.b.land(no);
                self.node(&p[2])?;
                self.b.land(end);
            }
            Node::Smooth(p) => {
                // t = (x − a) / (b − a) from 0 to 1, then t² (3 − 2 t).
                let a = self.kept(&p[0])?;
                self.node(&p[2])?;
                self.b.push(Op::Load(a));
                self.b.push(Op::Two(Two::Sub));
                self.node(&p[1])?;
                self.b.push(Op::Load(a));
                self.b.push(Op::Two(Two::Sub));
                for (x, f) in [
                    (None, Two::Div),
                    (Some(0.0), Two::Max),
                    (Some(1.0), Two::Min),
                ] {
                    if let Some(x) = x {
                        self.b.push(Op::Const(x));
                    }
                    self.b.push(Op::Two(f));
                }
                let t = self.register()?;
                self.b.push(Op::Store(t));
                for op in [
                    Op::Load(t),
                    Op::Load(t),
                    Op::Two(Two::Mul),
                    Op::Const(3.0),
                    Op::Load(t),
                    Op::Load(t),
                    Op::Two(Two::Add),
                    Op::Two(Two::Sub),
                    Op::Two(Two::Mul),
                ] {
                    self.b.push(op);
                }
            }
            Node::Mix(p) => {
                let a = self.kept(&p[0])?;
                self.b.push(Op::Load(a));
                self.node(&p[1])?;
                self.b.push(Op::Load(a));
                self.b.push(Op::Two(Two::Sub));
                self.node(&p[2])?;
                self.b.push(Op::Two(Two::Mul));
                self.b.push(Op::Two(Two::Add));
            }
            Node::Noise(p) => {
                self.many(&p[..])?;
                self.b.push(Op::Noise);
            }
            Node::Cells(what, p) => {
                self.many(&p[..])?;
                self.b.push(Op::Cells(*what));
            }
            Node::Curve(t, a) => {
                self.node(a)?;
                self.b.table(t.clone()).map_err(told)?;
            }
            Node::Image(name, p, channel) => {
                let t = self.world.picture(name)?;
                let (u, v) = (self.kept(&p[0])?, self.kept(&p[1])?);
                let texel = |w: &mut Self, k: u8| {
                    w.b.push(Op::Load(u));
                    w.b.push(Op::Load(v));
                    w.b.push(Op::Const(f64::from(k)));
                    w.b.table(t.clone()).map_err(told)
                };
                match channel {
                    Some(k) => texel(self, *k)?,
                    None => {
                        for k in 0..3 {
                            texel(self, k)?;
                            self.base(k, k > 0)?;
                        }
                    }
                }
            }
            Node::Rgb(p) => {
                for (k, n) in (0..).zip(p.iter()) {
                    self.node(n)?;
                    self.base(k, k > 0)?;
                }
            }
            Node::Planck(t) => {
                self.node(t)?;
                let laws = self.world.laws()?;
                let nm = match self.here[usize::from(NM)] {
                    Some(r) => r,
                    None => {
                        let r = self.register()?;
                        self.b.push(Op::Input(NM));
                        self.b.push(Op::Store(r));
                        r
                    }
                };
                data::planck(&mut self.b, &laws, nm).map_err(told)?;
            }
            Node::Shine(p) => {
                let shape = self.alone(&p[0])?;
                let f = match &shape {
                    Value::Field(f) => (**f).clone(),
                    v => Formula::from(v.num()?),
                };
                if (0..INPUTS as u8).any(|i| i != NM && f.uses(i)) {
                    return Err(
                        "光の形は、波長（nm）だけの式にしてください。明るさの方は場所で変えられます"
                            .into(),
                    );
                }
                let light = data::luminance(|nm| f.at(&[0.0, 0.0, 0.0, nm]).max(0.0));
                self.known(&shape)?;
                self.node(&p[1])?;
                self.b.push(Op::Two(Two::Mul));
                let k = if light > 0.0 { 1.0 / light } else { 0.0 };
                self.b.push(Op::Const(k));
                self.b.push(Op::Two(Two::Mul));
            }
            Node::At(p) => {
                let mut to = self.here;
                for (i, n) in p[1..].iter().enumerate() {
                    // What stays the same needs no register.
                    if *n != Node::Here(i as u8) {
                        to[i] = Some(self.kept(n)?);
                    }
                }
                let old = std::mem::replace(&mut self.here, to);
                let r = self.node(&p[0]);
                self.here = old;
                r?;
            }
            Node::Call(f, args) => self.call(*f, args)?,
            Node::Ask(op, args) => {
                let mut values = Vec::new();
                for (varies, a) in args {
                    let v = self.alone(a)?;
                    if matches!(v, Value::Field(_)) && !varies {
                        return Err(INNER.into());
                    }
                    values.push(v);
                }
                let v = self.world.ask(op, &values)?;
                self.known(&v)?;
            }
        }
        self.b.release(before);
        Ok(())
    }

    /// Multiplies with one of the three reflectances and adds it to the sum below.
    fn base(&mut self, k: u8, add: bool) -> Result<(), String> {
        self.input(NM);
        self.b.table(data::basis(usize::from(k))).map_err(told)?;
        self.b.push(Op::Two(Two::Mul));
        if add {
            self.b.push(Op::Two(Two::Add));
        }
        Ok(())
    }

    /// Writes a function out and leaves its value on the stack.
    fn call(&mut self, f: usize, args: &[Node]) -> Result<(), String> {
        let list = self.world.routine(f)?;
        if self.depth >= DEEPEST {
            return Err(format!(
                "式の中の関数の呼び出しが深すぎます（{DEEPEST} 段まで）"
            ));
        }
        let register = self.register()?;
        let mut params = Vec::new();
        for a in args {
            if let Some(v) = self.peek(a) {
                params.push(Bound::Value(v));
                continue;
            }
            self.node(a)?;
            params.push(match self.b.take_known() {
                Some(x) => Bound::Value(Value::Num(x)),
                None => {
                    let r = self.register()?;
                    self.b.push(Op::Store(r));
                    Bound::Register(r, self.level)
                }
            });
        }
        let params = std::mem::replace(&mut self.params, params);
        let loops = std::mem::take(&mut self.loops);
        self.depth += 1;
        let mut exit = Exit {
            label: self.b.label(),
            register,
            used: false,
            left: false,
        };
        let on = self.run(&list, &mut exit, true);
        self.depth -= 1;
        (self.params, self.loops) = (params, loops);
        let on = on?;
        if exit.left {
            return Ok(());
        }
        if on {
            self.b.push(Op::Const(0.0));
            if exit.used {
                self.b.push(Op::Store(register));
            }
        }
        if exit.used {
            self.b.land(exit.label);
            self.b.push(Op::Load(register));
        }
        Ok(())
    }

    /// Adds steps. Returns whether the end is reached. `straight`: every way so far leads here.
    fn run(&mut self, list: &[Act], exit: &mut Exit, straight: bool) -> Result<bool, String> {
        for a in list {
            self.steps += 1;
            let before = self.b.in_use();
            match a {
                Act::Set(i, n) => {
                    self.node(n)?;
                    self.store(*i)?;
                }
                Act::Add(i, n) => {
                    self.node(&Node::Var(*i))?;
                    self.node(n)?;
                    self.b.push(Op::Two(Two::Add));
                    self.store(*i)?;
                }
                Act::Return(n) => {
                    self.node(n)?;
                    if straight && !exit.used {
                        exit.left = true;
                    } else {
                        self.b.push(Op::Store(exit.register));
                        self.b.jump(exit.label);
                        exit.used = true;
                    }
                    return Ok(false);
                }
                Act::Call(f, args) => {
                    self.call(*f, args)?;
                    // Nobody wants the value.
                    let r = self.register()?;
                    self.b.push(Op::Store(r));
                }
                Act::If(c, a, b) => {
                    self.node(c)?;
                    if let Some(c) = self.b.take_known() {
                        if !self.run(if c == 0.0 { b } else { a }, exit, straight)? {
                            return Ok(false);
                        }
                        continue;
                    }
                    let (no, end) = (self.b.label(), self.b.label());
                    self.b.unless(no);
                    let x = self.run(a, exit, false)?;
                    if x {
                        self.b.jump(end);
                    }
                    self.b.land(no);
                    let y = self.run(b, exit, false)?;
                    self.b.land(end);
                    if !x && !y {
                        return Ok(false);
                    }
                }
                Act::While(c, body) => {
                    let (next, out) = (self.b.label(), self.b.label());
                    self.b.land(next);
                    self.node(c)?;
                    self.b.unless(out);
                    self.turn(body, exit, (out, next), next)?;
                }
                Act::Times(n, body) => {
                    self.node(n)?;
                    self.b.push(Op::Const(0.5));
                    self.b.push(Op::Two(Two::Add));
                    self.b.push(Op::One(One::Floor));
                    let left = self.register()?;
                    self.b.push(Op::Store(left));
                    let (top, out) = (self.b.label(), self.b.label());
                    self.b.land(top);
                    self.b.push(Op::Load(left));
                    self.b.push(Op::Const(0.0));
                    self.b.push(Op::Two(Two::Gt));
                    self.b.unless(out);
                    self.step(left, -1.0);
                    self.turn(body, exit, (out, top), top)?;
                }
                Act::Count(i, p, body) => {
                    let (now, to, by) = (self.kept(&p[0])?, self.kept(&p[1])?, self.kept(&p[2])?);
                    let (top, out) = (self.b.label(), self.b.label());
                    self.b.land(top);
                    // (to − now) · sign(by) ≥ −10⁻⁹ |by|, and a step of 0 never begins.
                    self.b.push(Op::Load(to));
                    self.b.push(Op::Load(now));
                    self.b.push(Op::Two(Two::Sub));
                    self.b.push(Op::Load(by));
                    self.b.push(Op::Two(Two::Div));
                    self.b.push(Op::Const(-1e-9));
                    self.b.push(Op::Two(Two::Ge));
                    self.b.push(Op::Load(by));
                    self.b.push(Op::Two(Two::And));
                    self.b.unless(out);
                    self.b.push(Op::Load(now));
                    self.store(*i)?;
                    self.b.push(Op::Load(now));
                    self.b.push(Op::Load(by));
                    self.b.push(Op::Two(Two::Add));
                    self.b.push(Op::Store(now));
                    self.turn(body, exit, (out, top), top)?;
                }
                Act::Each(l, i, body) => {
                    let list = self.world.list(*l);
                    let numbers = list.iter().map(Value::num).collect::<Result<Vec<_>, _>>()?;
                    let table = Arc::new(Table::List(numbers));
                    let now = self.register()?;
                    self.b.push(Op::Const(0.0));
                    self.b.push(Op::Store(now));
                    let (top, out) = (self.b.label(), self.b.label());
                    self.b.land(top);
                    self.step(now, 1.0);
                    self.b.push(Op::Load(now));
                    self.b.push(Op::Const(list.len() as f64));
                    self.b.push(Op::Two(Two::Le));
                    self.b.unless(out);
                    self.b.push(Op::Load(now));
                    self.b.table(table).map_err(told)?;
                    self.store(*i)?;
                    self.turn(body, exit, (out, top), top)?;
                }
                Act::Break | Act::Continue => {
                    let Some((out, next)) = self.loops.last() else {
                        return Err("くり返しの中でだけ使えます".into());
                    };
                    let to = if *a == Act::Break { *out } else { *next };
                    self.b.jump(to);
                    return Ok(false);
                }
            }
            self.b.release(before);
        }
        Ok(true)
    }

    fn step(&mut self, r: u8, by: f64) {
        self.b.push(Op::Load(r));
        self.b.push(Op::Const(by));
        self.b.push(Op::Two(Two::Add));
        self.b.push(Op::Store(r));
    }

    /// Body of a loop, the way back to `top`, and the way out.
    fn turn(
        &mut self,
        body: &[Act],
        exit: &mut Exit,
        ways: (Label, Label),
        top: Label,
    ) -> Result<(), String> {
        self.loops.push(ways);
        let on = self.run(body, exit, false);
        self.loops.pop();
        if on? {
            self.b.jump(top);
        }
        self.b.land(ways.0);
        Ok(())
    }

    fn store(&mut self, i: usize) -> Result<(), String> {
        let r = *self.vars.get(&i).ok_or(INNER)?;
        self.b.push(Op::Store(r));
        Ok(())
    }
}

/// Formulas without a program around them, for tests.
#[cfg(test)]
pub mod testing {
    use super::*;

    struct Nothing;

    impl World for Nothing {
        fn var(&self, _: usize) -> Value {
            Value::default()
        }
        fn list(&self, _: usize) -> Arc<Vec<Value>> {
            Arc::default()
        }
        fn routine(&self, _: usize) -> Routine {
            Err("no functions".into())
        }
        fn ask(&mut self, op: &'static str, _: &[Value]) -> Result<Value, String> {
            Err(op.into())
        }
        fn laws(&self) -> Result<Arc<ParamSet>, String> {
            Ok(Arc::new(echo_phenomena::library::params().clone()))
        }
        fn picture(&mut self, n: &str) -> Result<Arc<Table>, String> {
            Err(n.into())
        }
    }

    /// Value of a formula in words.
    pub fn value(text: &str) -> Value {
        let project = Project::default();
        let scope = Scope {
            project: &project,
            inside: None,
        };
        let n = scope.parse(text).unwrap_or_else(|e| panic!("{text}: {e}"));
        weave(&mut Nothing, &[], &n).unwrap_or_else(|e| panic!("{text}: {e}"))
    }

    /// The same as a formula.
    pub fn field(text: &str) -> Arc<Formula> {
        match value(text) {
            Value::Field(f) => f,
            v => Arc::new(v.num().unwrap().into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::{Function, Param, Place};

    struct Fixed {
        vars: Vec<Value>,
        lists: Vec<Vec<Value>>,
        project: Project,
    }

    impl World for Fixed {
        fn var(&self, i: usize) -> Value {
            self.vars[i].clone()
        }
        fn list(&self, i: usize) -> Arc<Vec<Value>> {
            Arc::new(self.lists[i].clone())
        }
        fn routine(&self, i: usize) -> Routine {
            Scope::routine(&self.project, i)
                .map(Arc::new)
                .map_err(|p| p.text)
        }
        fn ask(&mut self, op: &'static str, _: &[Value]) -> Result<Value, String> {
            assert_eq!(op, "time");
            Ok(3.0.into())
        }
        fn laws(&self) -> Result<Arc<ParamSet>, String> {
            Ok(Arc::new(echo_phenomena::library::params().clone()))
        }
        fn picture(&mut self, _: &str) -> Result<Arc<Table>, String> {
            Err("no pictures".into())
        }
    }

    fn world() -> Fixed {
        let project = Project {
            variables: vec!["半径".into(), "x".into(), "和".into()],
            lists: vec!["列".into()],
            ..Project::default()
        };
        Fixed {
            vars: vec![0.5.into(), 7.0.into(), 0.0.into()],
            lists: vec![vec![4.0.into(), 5.0.into()]],
            project,
        }
    }

    fn scope(w: &Fixed) -> Scope<'_> {
        Scope {
            project: &w.project,
            inside: None,
        }
    }

    fn at(w: &mut Fixed, text: &str, p: [f64; 6]) -> f64 {
        let n = scope(w)
            .parse(text)
            .unwrap_or_else(|e| panic!("{text}: {e}"));
        match weave(w, &[], &n).unwrap_or_else(|e| panic!("{text}: {e}")) {
            Value::Field(f) => f.at(&p),
            v => v.num().unwrap(),
        }
    }

    #[test]
    fn words_are_read_as_people_mean_them() {
        let w = &mut world();
        let p = [2.0, 3.0, 4.0, 550.0, 0.25, 0.75];
        for (text, want) in [
            ("1+2*3", 7.0),
            ("-2^2", -4.0),
            ("2^3^2", 512.0),
            ("2^-1", 0.5),
            ("(1+2)*3-4/2%3", 7.0),
            ("1e3+1.5E-1", 1000.15),
            ("x*10+y", 23.0),
            ("ｘ×１０＋ｙ", 23.0),
            ("$x + 半径", 7.5),
            ("列[2]+列[x-1]", 9.0),
            ("1<2 && !(3<=2)", 1.0),
            ("x=2 || 0", 1.0),
            ("if(z>3, u, v)", 0.25),
            ("clamp(9,0,1)+mix(2,4,0.5)", 4.0),
            ("smooth(0,1,0.5)", 0.5),
            ("smooth(1,0,x)", 0.0),
            ("length(3,4)", 5.0),
            ("max(1,x,y)-min(1,x)", 2.0),
            ("mod(-1,3)", 2.0),
            ("angle(0,1)+atan(1)", 135.0),
            ("at(x*nm, 1, 0, 0)", 550.0),
            ("at(x*nm, y, 0, 0, 10)", 30.0),
            ("curve(\"0:1,10:3\", 5)", 2.0),
            ("sin(30)", 0.5),
        ] {
            let got = at(w, text, p);
            assert!((got - want).abs() < 1e-9, "{text}: {got}");
        }
        for text in [
            "",
            "1+",
            "2x",
            "(1",
            "ない",
            "f(1)",
            "sin(1,2)",
            "列",
            "a b",
            "#12",
            "data(\"no\")",
            "\"",
            "1 @ 2",
            "image(\"a\",u,v)",
        ] {
            assert!(scope(w).parse(text).is_err(), "{text}");
        }
    }

    #[test]
    fn light_and_colour() {
        let w = &mut world();
        let n = scope(w).parse("shine(planck(3000), 100)").unwrap();
        let Value::Field(f) = weave(w, &[], &n).unwrap() else {
            panic!()
        };
        let got = data::luminance(|nm| f.at(&[0.0, 0.0, 0.0, nm]));
        assert!((got - 100.0).abs() < 1e-6, "{got}");
        let n = scope(w).parse("shine(x, 100)").unwrap();
        assert!(weave(w, &[], &n).is_err());
        let red = [0.0, 0.0, 0.0, 650.0, 0.0, 0.0];
        assert!((at(w, "#ffffff", red) - 1.0).abs() < 2e-3);
        assert!(at(w, "#c8553d", red) > 3.0 * at(w, "at(#c8553d,0,0,0,480)", red));
        let (a, b) = (
            at(w, "rgb(0.3,0.2,0.1)", red),
            at(w, "rgb(0.6,0.4,0.2)", red),
        );
        assert!((2.0 * a - b).abs() < 1e-9);
    }

    /// Function `名前(params)` with these steps.
    fn function(
        w: &mut Fixed,
        name: &str,
        params: &[&str],
        steps: impl Fn(&Project) -> Vec<Block>,
    ) {
        let id = format!("f{}", w.project.functions.len());
        w.project.functions.push(Function {
            id: id.clone(),
            name: name.into(),
            params: params
                .iter()
                .map(|n| Param {
                    key: (*n).into(),
                    name: (*n).into(),
                })
                .collect(),
            returns: true,
        });
        let mut list = vec![w.project.fresh(&format!("define:{id}")).unwrap()];
        list.extend(steps(&w.project));
        let list = w.project.renumbered(&list);
        w.project.put(list, &Place::Loose(0, [0.0; 2]));
    }

    fn step(p: &Project, op: &str, values: &[(&str, &str)]) -> Block {
        let mut b = p.fresh(op).unwrap();
        for (k, v) in values {
            b.slots.insert((*k).into(), Lit::Text((*v).into()).into());
        }
        b
    }

    fn field(p: &Project, text: &str) -> Box<Block> {
        Box::new(step(p, "field", &[("f", text)]))
    }

    #[test]
    fn functions_are_written_out() {
        let w = &mut world();
        // Sum of x·i for i from 1 to n, with a way out in the middle.
        function(w, "足す", &["n"], |p| {
            let mut inner = step(p, "var_add", &[("var", "和")]);
            inner.slots.get_mut("by").unwrap().lit = Lit::Text("x*$x".into());
            let mut out = step(p, "if", &[]);
            let mut c = step(p, "compare", &[("op", "gt")]);
            c.slots.get_mut("a").unwrap().block = Some(field(p, "和"));
            c.slots.get_mut("b").unwrap().lit = Lit::Num(100.0);
            out.slots.get_mut("cond").unwrap().block = Some(Box::new(c));
            let mut give = step(p, "return", &[]);
            give.slots.get_mut("value").unwrap().lit = Lit::Num(-1.0);
            out.bodies.insert("then".into(), vec![give]);
            let mut count = step(p, "count", &[("var", "x"), ("to", "n")]);
            count.bodies.insert("body".into(), vec![inner, out]);
            let mut give = step(p, "return", &[]);
            give.slots.get_mut("value").unwrap().block = Some(field(p, "和"));
            vec![
                step(p, "var_set", &[("var", "和"), ("value", "0")]),
                count,
                give,
            ]
        });
        let p = |x: f64| [x, 0.0, 0.0, 550.0, 0.0, 0.0];
        assert_eq!(at(w, "足す(4)", p(2.0)), 20.0);
        assert_eq!(at(w, "足す(4)+足す(2)*y", p(3.0)), 30.0);
        assert_eq!(at(w, "足す(y+3)", p(2.0)), 12.0);
        assert_eq!(at(w, "足す(40)", p(1.0)), -1.0);
        // The variables of the program stay what they were.
        assert_eq!(at(w, "$x", p(0.0)), 7.0);
        // A function that calls itself ends when the depth is a number.
        function(w, "木", &["n"], |p| {
            let mut give = step(p, "return", &[]);
            give.slots.get_mut("value").unwrap().block = Some(field(p, "if(n<1, x, 木(n-1)*2)"));
            vec![give]
        });
        // The function is known only now: its own steps were read before.
        assert_eq!(at(w, "木(5)", p(3.0)), 96.0);
        let n = scope(w).parse("木(x)").unwrap();
        let e = weave(w, &[], &n).unwrap_err();
        assert!(e.contains("呼び出しが多すぎます"), "{e}");
    }

    #[test]
    fn values_of_the_program_are_taken_as_they_are() {
        let w = &mut world();
        let n = scope(w).parse("x*x").unwrap();
        w.vars[0] = weave(w, &[], &n).unwrap();
        let p = [3.0, 0.0, 0.0, 550.0, 0.0, 0.0];
        assert_eq!(at(w, "半径+1", p), 10.0);
        assert_eq!(at(w, "at(半径, x+1, 0, 0)", p), 16.0);
        w.vars[0] = "赤".into();
        let yes = Node::Same(Box::new([Node::Var(0), Node::Value("赤".into())]), true);
        assert_eq!(weave(w, &[], &yes).unwrap(), Value::Num(1.0));
        let n = scope(w).parse("半径+1").unwrap();
        assert!(weave(w, &[], &n).is_err());
        let ask = Node::Ask("time", vec![(false, Node::Here(0))]);
        assert!(weave(w, &[], &ask).is_err());
        assert_eq!(
            weave(w, &[], &Node::Ask("time", vec![])).unwrap(),
            3.0.into()
        );
    }

    #[test]
    fn words_become_blocks() {
        let w = world();
        let on = |s: &Slot, key: &str| s.block.as_ref().unwrap().slots[key].clone();
        // The size of a pattern goes to its own slot.
        for (text, size) in [
            ("noise(x*40,0,z*40)", Lit::Num(0.025)),
            ("noise(x/3,y/3,z/3)", Lit::Num(3.0)),
            ("noise(x*40,y,z*40)", Lit::Num(1.0)),
        ] {
            assert_eq!(
                on(&scope(&w).read(text).unwrap(), "size").lit,
                size,
                "{text}"
            );
        }
        let s = scope(&w).read("noise(x/半径,y/半径,z/半径)").unwrap();
        assert_eq!(on(&s, "size").block.unwrap().op, "var");
        assert_eq!(on(&s, "x").block.unwrap().op, "x");
        // Truth and numbers fit each other.
        let s = scope(&w).read("(x<1)*3").unwrap();
        assert_eq!(on(&s, "a").block.unwrap().op, "choose");
        assert_eq!(scope(&w).read("-3").unwrap().lit, Lit::Num(-3.0));
        // What cannot be read stays as it was typed.
        let mut b = step(&w.project, "wait", &[("secs", "2x")]);
        scope(&w).settle(&mut b);
        assert_eq!(b.slots["secs"].lit, Lit::Text("2x".into()));
        assert!(b.slots["secs"].block.is_none());
    }
}
