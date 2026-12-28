//! A project: what the editor changes and a `.echo` file holds.
//!
//! A `.echo` file is JSON with one object. Blocks are a tree: a stack is a list of steps, a step holds its
//! slots and the lists of blocks inside it.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::blocks::{self, CALL, DEFINE, Kind, PARAM, Piece, Take};
use crate::value::{Value, number};

/// Version of the file format that this program writes.
pub const FORMAT: u32 = 1;

/// Fixed value of a slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Lit {
    /// Truth value.
    Truth(bool),
    /// Number.
    Num(f64),
    /// Text, colour, or name of a menu entry.
    Text(String),
}

impl Lit {
    /// As text.
    pub fn text(&self) -> String {
        match self {
            Self::Truth(b) => Value::Truth(*b).text(),
            Self::Num(x) => number(*x),
            Self::Text(t) => t.clone(),
        }
    }

    /// As a value.
    pub fn value(&self) -> Value {
        match self {
            Self::Truth(b) => Value::Truth(*b),
            Self::Num(x) => Value::Num(*x),
            Self::Text(t) => Value::from(t.as_str()),
        }
    }
}

/// Slot of a block: a fixed value, and perhaps a block that lies on it.
#[derive(Debug, Clone, PartialEq)]
pub struct Slot {
    /// The fixed value. It comes back when the block is taken away.
    pub lit: Lit,
    /// Block that gives the value.
    pub block: Option<Box<Block>>,
}

impl From<Lit> for Slot {
    fn from(lit: Lit) -> Self {
        Self { lit, block: None }
    }
}

#[derive(Serialize, Deserialize)]
struct Covered {
    lit: Lit,
    block: Box<Block>,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum SlotFile {
    Covered(Covered),
    Plain(Lit),
}

impl Serialize for Slot {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match &self.block {
            None => self.lit.serialize(s),
            Some(b) => Covered {
                lit: self.lit.clone(),
                block: b.clone(),
            }
            .serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for Slot {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(match SlotFile::deserialize(d)? {
            SlotFile::Plain(lit) => lit.into(),
            SlotFile::Covered(c) => Self {
                lit: c.lit,
                block: Some(c.block),
            },
        })
    }
}

/// Block of a program.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    /// Identity within the project.
    #[serde(default)]
    pub id: u64,
    /// Name in the table of blocks, or a call, head or parameter of a function.
    pub op: String,
    /// Slots by key.
    #[serde(rename = "in", default, skip_serializing_if = "BTreeMap::is_empty")]
    pub slots: BTreeMap<String, Slot>,
    /// Blocks inside, by key.
    #[serde(rename = "do", default, skip_serializing_if = "BTreeMap::is_empty")]
    pub bodies: BTreeMap<String, Vec<Block>>,
    /// Skipped when the program runs.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub off: bool,
}

impl Block {
    /// Block without slots.
    pub fn new(op: impl Into<String>, id: u64) -> Self {
        Self {
            id,
            op: op.into(),
            slots: BTreeMap::new(),
            bodies: BTreeMap::new(),
            off: false,
        }
    }

    /// Fixed text of a slot, `None` when a block lies on it.
    pub fn fixed(&self, key: &str) -> Option<String> {
        self.slots
            .get(key)
            .filter(|s| s.block.is_none())
            .map(|s| s.lit.text())
    }

    /// Calls `f` for the block and everything in it.
    pub fn visit<'a>(&'a self, f: &mut dyn FnMut(&'a Block)) {
        f(self);
        for b in self.slots.values().filter_map(|s| s.block.as_deref()) {
            b.visit(f);
        }
        self.bodies.values().flatten().for_each(|b| b.visit(f));
    }

    /// The same, to change them.
    pub fn visit_mut(&mut self, f: &mut dyn FnMut(&mut Block)) {
        f(self);
        for b in self
            .slots
            .values_mut()
            .filter_map(|s| s.block.as_deref_mut())
        {
            b.visit_mut(f);
        }
        self.bodies
            .values_mut()
            .flatten()
            .for_each(|b| b.visit_mut(f));
    }

    fn find_mut(&mut self, id: u64) -> Option<&mut Block> {
        if self.id == id {
            return Some(self);
        }
        for s in self.slots.values_mut() {
            if let Some(b) = s.block.as_deref_mut().and_then(|b| b.find_mut(id)) {
                return Some(b);
            }
        }
        self.bodies
            .values_mut()
            .flatten()
            .find_map(|b| b.find_mut(id))
    }

    /// The list of steps that contains the step `id` somewhere inside this block, with its index.
    fn list_of(&mut self, id: u64) -> Option<(&mut Vec<Block>, usize)> {
        for s in self.slots.values_mut() {
            if let Some(r) = s.block.as_deref_mut().and_then(|b| b.list_of(id)) {
                return Some(r);
            }
        }
        self.bodies.values_mut().find_map(|l| list_of(l, id))
    }

    fn take_value(&mut self, id: u64) -> Option<Block> {
        for s in self.slots.values_mut() {
            if s.block.as_ref().is_some_and(|b| b.id == id) {
                return s.block.take().map(|b| *b);
            }
            if let Some(b) = s.block.as_deref_mut().and_then(|b| b.take_value(id)) {
                return Some(b);
            }
        }
        self.bodies
            .values_mut()
            .flatten()
            .find_map(|b| b.take_value(id))
    }
}

fn list_of(list: &mut Vec<Block>, id: u64) -> Option<(&mut Vec<Block>, usize)> {
    if let Some(i) = list.iter().position(|b| b.id == id) {
        return Some((list, i));
    }
    list.iter_mut().find_map(|b| b.list_of(id))
}

/// Blocks that lie together on a sheet. A value block lies alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stack {
    /// Place on the sheet.
    pub at: [f32; 2],
    /// Blocks from top to bottom.
    pub blocks: Vec<Block>,
}

/// Page of stacks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sheet {
    /// Name.
    pub name: String,
    /// Stacks, the last one on top.
    #[serde(default)]
    pub stacks: Vec<Stack>,
}

/// Parameter of a function.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Param {
    /// Name in files, never changes.
    pub key: String,
    /// Name for people.
    pub name: String,
}

/// Block made by the user.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Function {
    /// Name in files, never changes.
    pub id: String,
    /// Name for people.
    pub name: String,
    /// Parameters.
    #[serde(default)]
    pub params: Vec<Param>,
    /// Gives a value.
    #[serde(default)]
    pub returns: bool,
}

/// Kind of an imported file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AssetKind {
    /// Shape with its materials, kept as a project of ECHO Studio.
    Model,
    /// Picture as it came.
    Image,
}

/// Imported file, kept inside the project.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Asset {
    /// Name in menus.
    pub name: String,
    /// Kind.
    pub kind: AssetKind,
    /// The bytes.
    #[serde(with = "bytes")]
    pub data: Arc<Vec<u8>>,
}

/// Identity of the bytes: they are never edited in place, and projects are compared often.
impl PartialEq for Asset {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.kind == other.kind && Arc::ptr_eq(&self.data, &other.data)
    }
}

mod bytes {
    use std::sync::Arc;

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &Arc<Vec<u8>>, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&STANDARD.encode(v.as_slice()))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<Vec<u8>>, D::Error> {
        let text = String::deserialize(d)?;
        STANDARD
            .decode(text)
            .map(Arc::new)
            .map_err(serde::de::Error::custom)
    }
}

/// Settings of a project.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Size of pictures, px.
    pub size: [u32; 2],
    /// Frames per second of the time on the stage.
    pub fps: u32,
    /// Seed of the random numbers.
    pub seed: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            size: [1280, 720],
            fps: 30,
            seed: 1,
        }
    }
}

/// The project.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Project {
    /// Version of the format.
    pub echo: u32,
    /// Settings.
    #[serde(default)]
    pub settings: Settings,
    /// Variables.
    #[serde(default)]
    pub variables: Vec<String>,
    /// Lists.
    #[serde(default)]
    pub lists: Vec<String>,
    /// Functions.
    #[serde(default)]
    pub functions: Vec<Function>,
    /// Pages.
    pub sheets: Vec<Sheet>,
    /// Imported files.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assets: Vec<Asset>,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            echo: FORMAT,
            settings: Settings::default(),
            variables: Vec::new(),
            lists: Vec::new(),
            functions: Vec::new(),
            sheets: vec![Sheet {
                name: "シート 1".into(),
                stacks: Vec::new(),
            }],
            assets: Vec::new(),
        }
    }
}

/// Where blocks go.
#[derive(Debug, Clone, PartialEq)]
pub enum Place {
    /// On their own.
    Loose(usize, [f32; 2]),
    /// Before the step.
    Before(u64),
    /// After the step.
    After(u64),
    /// First inside a block.
    Inside(u64, String),
    /// On a slot.
    Slot(u64, String),
}

impl Project {
    /// All stacks.
    pub fn stacks(&self) -> impl Iterator<Item = &Stack> {
        self.sheets.iter().flat_map(|s| &s.stacks)
    }

    fn stacks_mut(&mut self) -> impl Iterator<Item = &mut Stack> {
        self.sheets.iter_mut().flat_map(|s| &mut s.stacks)
    }

    /// Calls `f` for every block.
    pub fn visit<'a>(&'a self, f: &mut dyn FnMut(&'a Block)) {
        self.stacks()
            .flat_map(|s| &s.blocks)
            .for_each(|b| b.visit(f));
    }

    /// The same, to change them.
    pub fn visit_mut(&mut self, f: &mut dyn FnMut(&mut Block)) {
        self.stacks_mut()
            .flat_map(|s| &mut s.blocks)
            .for_each(|b| b.visit_mut(f));
    }

    /// Function by its id.
    pub fn function(&self, id: &str) -> Option<&Function> {
        self.functions.iter().find(|f| f.id == id)
    }

    /// Identity for a new block.
    pub fn next_id(&self) -> u64 {
        let mut top = 0;
        self.visit(&mut |b| top = top.max(b.id));
        top + 1
    }

    /// Block by its identity.
    pub fn block(&self, id: u64) -> Option<&Block> {
        let mut out = None;
        self.visit(&mut |b| {
            if b.id == id {
                out = Some(b);
            }
        });
        out
    }

    /// The same, to change it.
    pub fn block_mut(&mut self, id: u64) -> Option<&mut Block> {
        self.stacks_mut()
            .flat_map(|s| &mut s.blocks)
            .find_map(|b| b.find_mut(id))
    }

    /// Sheet on which a block lies.
    pub fn sheet_of(&self, id: u64) -> Option<usize> {
        self.sheets.iter().position(|s| {
            let mut here = false;
            s.stacks
                .iter()
                .flat_map(|s| &s.blocks)
                .for_each(|b| b.visit(&mut |b| here |= b.id == id));
            here
        })
    }

    /// Takes a block out of the project, with the steps below it when `rest` is set.
    pub fn take(&mut self, id: u64, rest: bool) -> Vec<Block> {
        let mut out = Vec::new();
        for s in self.stacks_mut() {
            if let Some((list, i)) = list_of(&mut s.blocks, id) {
                let end = if rest { list.len() } else { i + 1 };
                out = list.drain(i..end).collect();
                break;
            }
            if let Some(b) = s.blocks.iter_mut().find_map(|b| b.take_value(id)) {
                out = vec![b];
                break;
            }
        }
        for s in &mut self.sheets {
            s.stacks.retain(|s| !s.blocks.is_empty());
        }
        out
    }

    /// Puts blocks into the project. What was on a slot comes to lie beside.
    pub fn put(&mut self, mut blocks: Vec<Block>, place: &Place) {
        if blocks.is_empty() {
            return;
        }
        // Nothing can follow a last step: what would, goes on its own.
        let closed = blocks
            .last()
            .and_then(|b| blocks::form(self, &b.op))
            .is_some_and(|f| f.kind == Kind::Last);
        let sheet = match place {
            Place::Loose(sheet, _) => *sheet,
            Place::Before(id) | Place::After(id) | Place::Inside(id, _) | Place::Slot(id, _) => {
                self.sheet_of(*id).unwrap_or(0)
            }
        }
        .min(self.sheets.len() - 1);
        let (list, i) = match place {
            Place::Loose(_, at) => {
                self.sheets[sheet].stacks.push(Stack { at: *at, blocks });
                return;
            }
            Place::Slot(id, key) => {
                let Some(slot) = self.block_mut(*id).and_then(|b| b.slots.get_mut(key)) else {
                    return;
                };
                let old = slot.block.replace(Box::new(blocks.remove(0)));
                if let Some(old) = old {
                    let at = self.spare(sheet, *id);
                    self.sheets[sheet].stacks.push(Stack {
                        at,
                        blocks: vec![*old],
                    });
                }
                return;
            }
            Place::Inside(id, key) => {
                let Some(b) = self.block_mut(*id) else { return };
                (b.bodies.entry(key.clone()).or_default(), 0)
            }
            Place::Before(id) | Place::After(id) => {
                let after = usize::from(matches!(place, Place::After(_)));
                let Some((list, i)) = self.stacks_mut().find_map(|s| list_of(&mut s.blocks, *id))
                else {
                    return;
                };
                (list, i + after)
            }
        };
        let tail: Vec<Block> = if closed {
            list.drain(i..).collect()
        } else {
            Vec::new()
        };
        list.splice(i..i, blocks);
        if let (Some(_), Place::Before(id) | Place::After(id) | Place::Inside(id, _)) =
            (tail.first(), place)
        {
            let at = self.spare(sheet, *id);
            self.sheets[sheet].stacks.push(Stack { at, blocks: tail });
        }
    }

    /// Free place beside the stack of a block.
    fn spare(&self, sheet: usize, id: u64) -> [f32; 2] {
        let at = self.sheets[sheet]
            .stacks
            .iter()
            .find(|s| {
                let mut here = false;
                s.blocks
                    .iter()
                    .for_each(|b| b.visit(&mut |b| here |= b.id == id));
                here
            })
            .map_or([0.0; 2], |s| s.at);
        [at[0] + 60.0, at[1] - 46.0]
    }

    /// Copies of blocks with identities of their own.
    pub fn renumbered(&self, blocks: &[Block]) -> Vec<Block> {
        let mut next = self.next_id();
        let mut out = blocks.to_vec();
        for b in &mut out {
            b.visit_mut(&mut |b| {
                b.id = next;
                next += 1;
            });
        }
        out
    }

    /// New block of the table or of a function.
    pub fn fresh(&self, op: &str) -> Option<Block> {
        let form = blocks::form(self, op)?;
        let mut b = blocks::fresh(op, &form.pieces, self.next_id());
        // Variables and lists: the first one there is.
        for (key, take, _) in blocks::slots(&form.pieces) {
            let first = match take {
                Take::Var => self.variables.first(),
                Take::List => self.lists.first(),
                _ => continue,
            };
            if let (Some(name), Some(s)) = (first, b.slots.get_mut(key)) {
                s.lit = Lit::Text(name.clone());
            }
        }
        let mut next = b.id + 1;
        self.settled(std::slice::from_mut(&mut b), None, &mut next);
        Some(b)
    }

    /// Changes the name of a variable or a list everywhere.
    pub fn rename(&mut self, take: Take, from: &str, to: &str) {
        let names = if take == Take::Var {
            &mut self.variables
        } else {
            &mut self.lists
        };
        names
            .iter_mut()
            .filter(|n| *n == from)
            .for_each(|n| *n = to.into());
        self.visit_mut(&mut |b| {
            let Some(spec) = blocks::find(&b.op) else {
                return;
            };
            for (key, t, _) in spec.slots() {
                if t == take
                    && let Some(s) = b.slots.get_mut(key)
                    && s.lit == Lit::Text(from.into())
                {
                    s.lit = Lit::Text(to.into());
                }
            }
        });
    }

    /// Turns formulas in words into blocks ([`crate::formula::Scope::settle`]) and gives those identities.
    /// `inside` is the function whose steps these are.
    pub fn settled(&self, list: &mut [Block], inside: Option<&str>, next: &mut u64) {
        let scope = crate::formula::Scope {
            project: self,
            inside: inside.and_then(|id| self.functions.iter().position(|f| f.id == id)),
        };
        for b in list {
            scope.settle(b);
            b.visit_mut(&mut |b| {
                if b.id == 0 {
                    b.id = *next;
                    *next += 1;
                }
            });
        }
    }

    /// Does this to all formulas of the project.
    pub fn settle(&mut self) {
        let forms = self.clone();
        let mut next = self.next_id();
        for s in self.stacks_mut() {
            let head = s.blocks.first();
            let inside = head
                .and_then(|b| b.op.strip_prefix(DEFINE))
                .map(String::from);
            forms.settled(&mut s.blocks, inside.as_deref(), &mut next);
        }
    }

    /// How many blocks use a function, its head aside.
    pub fn uses(&self, function: &str) -> usize {
        let (call, param) = (format!("{CALL}{function}"), format!("{PARAM}{function}:"));
        let mut n = 0;
        self.visit(&mut |b| n += usize::from(b.op == call || b.op.starts_with(&param)));
        n
    }

    /// Head of a function.
    pub fn head(&self, function: &str) -> Option<u64> {
        let op = format!("{DEFINE}{function}");
        let mut out = None;
        self.visit(&mut |b| {
            if b.op == op {
                out = Some(b.id);
            }
        });
        out
    }

    /// Fills in what a file leaves out: slots, places for blocks and identities.
    fn complete(&mut self) {
        if self.sheets.is_empty() {
            self.sheets = Self::default().sheets;
        }
        let forms = self.clone();
        let mut seen = std::collections::HashSet::new();
        let mut next = self.next_id();
        self.visit_mut(&mut |b| {
            if b.id == 0 || !seen.insert(b.id) {
                b.id = next;
                seen.insert(next);
                next += 1;
            }
            // Before, one block had all of arithmetic in a menu.
            if b.op == "arith" {
                b.op = match b.slots.remove("op").map(|s| s.lit.text()).as_deref() {
                    Some(op @ ("sub" | "mul" | "div" | "rem" | "pow")) => op.into(),
                    _ => "add".into(),
                };
            }
            let Some(form) = blocks::form(&forms, &b.op) else {
                return;
            };
            for p in &form.pieces {
                match p {
                    Piece::Slot { key, default, .. } => {
                        b.slots
                            .entry(key.clone())
                            .or_insert_with(|| default.clone().into());
                    }
                    Piece::Body(key) => {
                        b.bodies.entry(key.clone()).or_default();
                    }
                    Piece::Words(_) => {}
                }
            }
        });
    }

    /// Reads the text of a `.echo` file.
    ///
    /// # Errors
    /// Fails for other files and for newer versions of the format.
    pub fn from_text(text: &str) -> Result<Self, String> {
        #[derive(Deserialize)]
        struct Head {
            echo: u32,
        }
        let head: Head = serde_json::from_str(text)
            .map_err(|e| format!("echo-ide のプロジェクトとして読めません: {e}"))?;
        if head.echo > FORMAT {
            return Err(format!(
                "このファイルは新しい版（形式 {}）で作られています。echo-ide を更新してください",
                head.echo
            ));
        }
        let mut p: Self =
            serde_json::from_str(text).map_err(|e| format!("内容を読めません: {e}"))?;
        let s = &mut p.settings;
        s.size = s.size.map(|x| x.clamp(16, 8192));
        s.fps = s.fps.clamp(1, 240);
        p.complete();
        p.settle();
        Ok(p)
    }

    /// Text of a `.echo` file.
    pub fn to_text(&self) -> String {
        serde_json::to_string_pretty(self).expect("a project is plain data")
    }

    /// Opens a file.
    ///
    /// # Errors
    /// Fails when it cannot be read.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("開けません: {e}"))?;
        Self::from_text(&text)
    }

    /// Writes a file. The old one stays until the new one is complete.
    ///
    /// # Errors
    /// Fails when it cannot be written.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let part = path.with_extension("echo.part");
        std::fs::write(&part, self.to_text())
            .and_then(|()| std::fs::rename(&part, path))
            .map_err(|e| {
                let _ = std::fs::remove_file(&part);
                format!("保存できません: {e}")
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(ops: &[&str]) -> Project {
        let mut p = Project::default();
        for (i, op) in ops.iter().enumerate() {
            let b = p.fresh(op).unwrap();
            let place = if i == 0 {
                Place::Loose(0, [0.0; 2])
            } else {
                Place::After(i as u64)
            };
            p.put(vec![b], &place);
        }
        p
    }

    fn ops(p: &Project) -> Vec<Vec<&str>> {
        p.stacks()
            .map(|s| s.blocks.iter().map(|b| b.op.as_str()).collect())
            .collect()
    }

    #[test]
    fn blocks_move_as_a_hand_would_move_them() {
        let mut p = project(&["on_run", "wait", "say"]);
        assert_eq!(ops(&p), [vec!["on_run", "wait", "say"]]);
        // From the middle, alone or with what follows.
        let one = p.take(2, false);
        assert_eq!(ops(&p), [vec!["on_run", "say"]]);
        p.put(one, &Place::After(1));
        let two = p.take(2, true);
        assert_eq!(two.len(), 2);
        let mut r = p.fresh("repeat").unwrap();
        r.id = 10;
        p.put(vec![r], &Place::After(1));
        p.put(two, &Place::Inside(10, "body".into()));
        assert_eq!(p.block(10).unwrap().bodies["body"].len(), 2);
        // A value on a slot, and another in its place.
        let mut a = p.fresh("time").unwrap();
        a.id = 20;
        p.put(vec![a], &Place::Slot(10, "n".into()));
        let mut b = p.fresh("frame").unwrap();
        b.id = 21;
        p.put(vec![b], &Place::Slot(10, "n".into()));
        assert_eq!(ops(&p).last().unwrap(), &["time"]);
        assert_eq!(p.take(21, true)[0].op, "frame");
        assert_eq!(p.block(10).unwrap().fixed("n").unwrap(), "10");
    }

    #[test]
    fn nothing_follows_a_last_step() {
        let mut p = project(&["on_run", "say"]);
        let b = p.fresh("forever").unwrap();
        p.put(vec![b], &Place::After(1));
        assert_eq!(ops(&p), [vec!["on_run", "forever"], vec!["say"]]);
    }

    #[test]
    fn files_come_back_the_same() {
        let mut p = project(&["on_run", "repeat", "say"]);
        let v = p.fresh("join").unwrap();
        p.put(vec![v], &Place::Slot(3, "text".into()));
        p.assets.push(Asset {
            name: "x".into(),
            kind: AssetKind::Image,
            data: Arc::new(vec![1, 2, 255]),
        });
        let back = Project::from_text(&p.to_text()).unwrap();
        assert_eq!(back.sheets, p.sheets);
        assert_eq!(back.assets[0].data, p.assets[0].data);
        // The arithmetic of older files.
        let old = r#"{"echo":1,"sheets":[{"name":"a","stacks":[{"at":[0,0],"blocks":[{"op":"wait","in":{"secs":
            {"lit":1,"block":{"op":"arith","in":{"a":6,"op":"div","b":2}}}}}]}]}]}"#;
        let p = Project::from_text(old).unwrap();
        let slot = &p.sheets[0].stacks[0].blocks[0].slots["secs"];
        let b = slot.block.as_ref().unwrap();
        assert_eq!((b.op.as_str(), b.fixed("b").as_deref()), ("div", Some("2")));
        assert_eq!(b.slots.len(), 2);
        // A short file written by hand, a newer one and a broken one.
        let hand = r#"{"echo":1,"sheets":[{"name":"a","stacks":[{"at":[0,0],
            "blocks":[{"op":"on_run"},{"op":"wait","in":{"secs":2}}]}]}]}"#;
        let p = Project::from_text(hand).unwrap();
        assert_eq!(p.next_id(), 3);
        assert_eq!(p.settings, Settings::default());
        assert!(
            Project::from_text(r#"{"echo":99,"sheets":[]}"#)
                .unwrap_err()
                .contains("99")
        );
        assert!(Project::from_text("{}").is_err() && Project::from_text("").is_err());
    }
}
