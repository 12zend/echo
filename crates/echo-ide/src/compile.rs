//! From the tree of blocks to a flat list of instructions.
//!
//! Every instruction knows the block that it comes from, so a problem that shows up while the program runs
//! can point at it.

use std::collections::HashMap;
use std::sync::Arc;

use crate::blocks::{self, CALL, DEFINE, Form, Kind, PARAM, Piece, Take};
use crate::formula::{self, Node, Routine, Scope};
use crate::program::{Block, Lit, Project, Slot};
use crate::value::Value;

/// What went wrong, and where.
#[derive(Debug, Clone, PartialEq)]
pub struct Problem {
    /// Block.
    pub block: u64,
    /// Message for people.
    pub text: String,
}

/// Instruction of the machine. Values pass over a stack.
#[derive(Debug, Clone, PartialEq)]
pub enum Ins {
    /// Puts a constant on the stack.
    Push(Value),
    /// Puts the value of a formula on the stack.
    Field(Arc<Node>),
    /// Puts a parameter of the running function on the stack.
    Param(usize),
    /// Block of the table: takes `n` values, gives one if `value` is set.
    Block {
        /// Name in the table.
        op: &'static str,
        /// Number of slots.
        n: usize,
        /// Gives a value.
        value: bool,
    },
    /// Goes on elsewhere.
    Jump(usize),
    /// Takes a value and goes on elsewhere unless it is true.
    Unless(usize),
    /// Begins a loop; takes the values that it needs.
    Begin(Repeat),
    /// Next turn of the innermost loop, or on elsewhere when there is none.
    Next(usize),
    /// Ends the innermost loop.
    Leave,
    /// Goes on in the next frame.
    Frame,
    /// Calls a function with `n` values.
    Call {
        /// Index of the function.
        function: usize,
        /// Number of parameters.
        n: usize,
        /// The caller wants the value.
        value: bool,
    },
    /// Ends the function with the value on the stack.
    Return,
    /// Ends the stack of blocks.
    End,
    /// Place of a problem that was already reported.
    Broken,
}

/// Kind of a loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Repeat {
    /// As often as the value says.
    Times,
    /// Variable, start, end, step.
    Count,
    /// List, variable.
    Each,
    /// Until something leaves it.
    Endless,
}

/// What starts a stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    /// The program.
    Run,
    /// A key.
    Key,
    /// A click on a thing.
    Click,
    /// A signal.
    Signal,
    /// A condition that becomes true.
    When,
    /// The clock.
    Every,
    /// A contact.
    Hit,
}

/// Stack of blocks that something starts.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    /// What starts it.
    pub start: Start,
    /// Instructions that compute the slots of its head.
    pub head: usize,
    /// Number of slots of the head.
    pub slots: usize,
    /// First instruction.
    pub at: usize,
    /// Head block.
    pub block: u64,
}

/// Program for the machine.
#[derive(Debug, Clone, Default)]
pub struct Code {
    /// Instructions and the blocks that they come from.
    pub ins: Vec<(Ins, u64)>,
    /// What can start.
    pub entries: Vec<Entry>,
    /// First instructions of the functions. `None`: there is no head for it.
    pub functions: Vec<Option<usize>>,
    /// The same functions for formulas.
    pub routines: Vec<Routine>,
    /// Problems found on the way.
    pub problems: Vec<Problem>,
}

struct Compiler<'a> {
    project: &'a Project,
    code: Code,
    forms: HashMap<String, Option<Form>>,
    /// Function that is being compiled.
    inside: Option<usize>,
    /// For each open loop: the target of `continue`, or the jumps that wait for it, and those of `break`.
    loops: Vec<(Vec<usize>, Vec<usize>)>,
}

/// Compiles a project. With `only`, just the stack with that block runs.
pub fn compile(project: &Project, only: Option<u64>) -> Code {
    let mut c = Compiler {
        project,
        code: Code::default(),
        forms: HashMap::new(),
        inside: None,
        loops: Vec::new(),
    };
    c.code.functions = vec![None; project.functions.len()];
    c.code.routines = (0..project.functions.len())
        .map(|i| {
            Scope::routine(project, i)
                .map(Arc::new)
                .map_err(|p| format!("関数「{}」: {}", project.functions[i].name, p.text))
        })
        .collect();
    for stack in project.stacks() {
        let Some(head) = stack.blocks.first() else {
            continue;
        };
        let define = head.op.strip_prefix(DEFINE);
        let chosen = only.is_none_or(|id| {
            let mut here = false;
            stack
                .blocks
                .iter()
                .for_each(|b| b.visit(&mut |b| here |= b.id == id));
            here
        });
        if head.off || (define.is_none() && !chosen) {
            continue;
        }
        let kind = c.form(&head.op).map(|f| f.kind);
        if let Some(id) = define {
            match project.functions.iter().position(|f| f.id == id) {
                Some(i) if c.code.functions[i].is_none() => {
                    c.code.functions[i] = Some(c.code.ins.len());
                    c.inside = Some(i);
                    c.steps(&stack.blocks[1..]);
                    c.emit(Ins::Push(Value::default()), head.id);
                    c.emit(Ins::Return, head.id);
                    c.inside = None;
                }
                Some(_) => c.problem(head.id, "同じ関数の中身が二つあります。上のものを使います"),
                None => c.problem(head.id, "この関数はもうありません"),
            }
            continue;
        }
        let (start, slots, head_at, rest) = match kind {
            Some(Kind::Head) => {
                let start = match head.op.as_str() {
                    "on_key" => Start::Key,
                    "on_click" => Start::Click,
                    "on_signal" => Start::Signal,
                    "on_when" => Start::When,
                    "on_every" => Start::Every,
                    "on_hit" => Start::Hit,
                    _ => Start::Run,
                };
                let at = c.code.ins.len();
                let n = c.slots(head);
                c.emit(Ins::End, head.id);
                (start, n, at, &stack.blocks[1..])
            }
            // Loose steps run only when they are asked for.
            Some(Kind::Step | Kind::Last) if only.is_some() => {
                (Start::Run, 0, 0, &stack.blocks[..])
            }
            None => {
                c.problem(head.id, "この版の echo-ide にはないブロックです");
                continue;
            }
            _ => continue,
        };
        let at = c.code.ins.len();
        c.steps(rest);
        c.emit(Ins::End, head.id);
        c.code.entries.push(Entry {
            start: if only.is_some() { Start::Run } else { start },
            head: head_at,
            slots,
            at,
            block: head.id,
        });
    }
    c.code
}

impl Compiler<'_> {
    fn form(&mut self, op: &str) -> Option<Form> {
        if let Some(f) = self.forms.get(op) {
            return f.clone();
        }
        let f = blocks::form(self.project, op);
        self.forms.insert(op.into(), f.clone());
        f
    }

    fn emit(&mut self, i: Ins, block: u64) -> usize {
        self.code.ins.push((i, block));
        self.code.ins.len() - 1
    }

    fn problem(&mut self, block: u64, text: impl Into<String>) {
        self.code.problems.push(Problem {
            block,
            text: text.into(),
        });
    }

    fn broken(&mut self, block: u64, text: impl Into<String>) {
        self.problem(block, text);
        self.emit(Ins::Broken, block);
    }

    fn here(&self) -> usize {
        self.code.ins.len()
    }

    /// Lets a jump go to the next instruction.
    fn land(&mut self, jump: usize) {
        let to = self.here();
        if let Ins::Jump(t) | Ins::Unless(t) | Ins::Next(t) = &mut self.code.ins[jump].0 {
            *t = to;
        }
    }

    /// Values of all slots in the order of the wording. Returns how many.
    fn slots(&mut self, b: &Block) -> usize {
        let Some(form) = self.form(&b.op) else {
            return 0;
        };
        let mut n = 0;
        for (key, take, default) in blocks::slots(&form.pieces) {
            let slot = b.slots.get(key).cloned();
            let slot = slot.unwrap_or_else(|| Slot::from(default.clone()));
            self.slot(b.id, take, &slot);
            n += 1;
        }
        n
    }

    fn slot(&mut self, block: u64, take: Take, slot: &Slot) {
        if let (Some(b), false) = (&slot.block, take.is_picked()) {
            if take == Take::Field {
                return self.field(self.scope().value(b), b.id);
            }
            self.value(b);
            return;
        }
        let text = slot.lit.text();
        if matches!(take, Take::Num | Take::Field)
            && matches!(&slot.lit, Lit::Text(_))
            && slot.lit.value().num().is_err()
        {
            return self.field(self.scope().slot(block, take, slot), block);
        }
        let index = |names: &[String]| names.iter().position(|n| *n == text);
        let v = match take {
            Take::Var => match index(&self.project.variables) {
                Some(i) => Value::Num(i as f64),
                None => {
                    let what = "変数が選ばれていません。「変数とリスト」で作れます";
                    return self.broken(block, what);
                }
            },
            Take::List => match index(&self.project.lists) {
                Some(i) => Value::Num(i as f64),
                None => {
                    return self.broken(
                        block,
                        "リストが選ばれていません。「変数とリスト」で作れます",
                    );
                }
            },
            Take::Num | Take::Field => match slot.lit.value().num() {
                Ok(x) => Value::Num(x),
                Err(e) => return self.broken(block, e),
            },
            Take::Truth => Value::Truth(slot.lit.value().truth()),
            // A number typed into a slot for anything is a number.
            Take::Any => match &slot.lit {
                Lit::Text(t) => match t.trim().parse::<f64>() {
                    Ok(x) if x.is_finite() => Value::Num(x),
                    _ => slot.lit.value(),
                },
                l => l.value(),
            },
            Take::Pick(menu) if text.is_empty() => {
                return self.broken(
                    block,
                    match menu {
                        "image" | "model" => {
                            "ファイルが選ばれていません。「ファイル」から取り込めます"
                        }
                        _ => "メニューから選んでください",
                    },
                );
            }
            _ => Value::from(text),
        };
        self.emit(Ins::Push(v), block);
    }

    fn scope(&self) -> Scope<'_> {
        Scope {
            project: self.project,
            inside: self.inside,
        }
    }

    /// Value of a formula. Numbers are known at once.
    fn field(&mut self, n: Result<Node, Problem>, block: u64) {
        match n {
            Ok(Node::Value(v)) => {
                self.emit(Ins::Push(v), block);
            }
            Ok(n) => {
                self.check(&n, block);
                self.emit(Ins::Field(Arc::new(n)), block);
            }
            Err(p) => self.broken(p.block, p.text),
        }
    }

    /// Reports functions that a formula calls and that cannot be part of one.
    fn check(&mut self, n: &Node, block: u64) {
        let mut bad = None;
        n.visit(&mut |n| {
            if let Node::Call(f, _) = n
                && let Err(e) = &self.code.routines[*f]
            {
                bad = Some(e.clone());
            }
        });
        if let Some(e) = bad {
            self.problem(block, e);
        }
    }

    fn value(&mut self, b: &Block) {
        if b.off {
            return self.broken(b.id, "使わない印のついたブロックが、値の所にあります");
        }
        let functions = &self.project.functions;
        let fits = |id: &str| {
            let i = functions.iter().position(|f| f.id == id);
            i.is_some_and(|i| functions[i].returns && self.code.routines[i].is_ok())
        };
        if formula::is_field(b, &fits) {
            return self.field(self.scope().value(b), b.id);
        }
        if let Some((function, key)) = b.op.strip_prefix(PARAM).and_then(|r| r.split_once(':')) {
            let inside = self.inside.map(|i| &self.project.functions[i]);
            let i = inside
                .filter(|f| f.id == function)
                .and_then(|f| f.params.iter().position(|p| p.key == key));
            match i {
                Some(i) => {
                    self.emit(Ins::Param(i), b.id);
                }
                None => self.broken(b.id, "この値は、その関数の中身の中でだけ使えます"),
            }
            return;
        }
        if b.op.starts_with(CALL) {
            return self.call(b, true);
        }
        match blocks::find(&b.op) {
            Some(s) if matches!(s.kind, Kind::Value(_)) => {
                let n = self.slots(b);
                let ins = Ins::Block {
                    op: s.id,
                    n,
                    value: true,
                };
                self.emit(ins, b.id);
            }
            Some(_) => self.broken(b.id, "値ではないブロックが、値の所にあります"),
            None => self.broken(b.id, "この版の echo-ide にはないブロックです"),
        }
    }

    fn call(&mut self, b: &Block, value: bool) {
        let id = b.op.strip_prefix(CALL).unwrap_or_default();
        let Some(function) = self.project.functions.iter().position(|f| f.id == id) else {
            return self.broken(b.id, "この関数はもうありません");
        };
        if value && !self.project.functions[function].returns {
            return self.broken(b.id, "この関数は値を返しません");
        }
        let n = self.slots(b);
        self.emit(Ins::Call { function, n, value }, b.id);
    }

    fn steps(&mut self, list: &[Block]) {
        for b in list.iter().filter(|b| !b.off) {
            self.step(b);
        }
    }

    fn body(&mut self, b: &Block, key: &str) {
        if let Some(list) = b.bodies.get(key) {
            self.steps(list);
        }
    }

    /// `top` is where a turn begins, `out` a jump that leaves when there is none.
    fn repeat(&mut self, b: &Block, top: usize, out: Option<usize>, frame: bool) {
        self.loops.push((Vec::new(), Vec::new()));
        self.body(b, "body");
        let (again, leave) = self.loops.pop().unwrap_or_default();
        again.into_iter().for_each(|j| self.land(j));
        if frame {
            self.emit(Ins::Frame, b.id);
        }
        self.emit(Ins::Jump(top), b.id);
        leave.into_iter().chain(out).for_each(|j| self.land(j));
        self.emit(Ins::Leave, b.id);
    }

    fn step(&mut self, b: &Block) {
        if b.op.starts_with(CALL) {
            return self.call(b, false);
        }
        let Some(spec) = blocks::find(&b.op) else {
            let text = if b.op.starts_with(DEFINE) {
                "関数の中身は、並びの一番上に置きます"
            } else {
                "この版の echo-ide にはないブロックです"
            };
            return self.broken(b.id, text);
        };
        match (spec.id, spec.kind) {
            (_, Kind::Head) => self.broken(b.id, "始まりのブロックは、並びの一番上に置きます"),
            (_, Kind::Value(_)) => self.broken(b.id, "値のブロックは、並びに置けません"),
            ("note", _) => {}
            ("repeat" | "count" | "each", _) => {
                self.slots(b);
                let kind = match spec.id {
                    "repeat" => Repeat::Times,
                    "count" => Repeat::Count,
                    _ => Repeat::Each,
                };
                self.emit(Ins::Begin(kind), b.id);
                let top = self.emit(Ins::Next(0), b.id);
                self.repeat(b, top, Some(top), false);
            }
            ("while", _) => {
                self.emit(Ins::Begin(Repeat::Endless), b.id);
                let top = self.here();
                self.slots(b);
                let out = self.emit(Ins::Unless(0), b.id);
                self.repeat(b, top, Some(out), false);
            }
            ("forever", _) => {
                self.emit(Ins::Begin(Repeat::Endless), b.id);
                let top = self.here();
                self.repeat(b, top, None, true);
            }
            ("wait_until", _) => {
                let top = self.here();
                self.slots(b);
                let no = self.emit(Ins::Unless(0), b.id);
                let done = self.emit(Ins::Jump(0), b.id);
                self.land(no);
                self.emit(Ins::Frame, b.id);
                self.emit(Ins::Jump(top), b.id);
                self.land(done);
            }
            ("if" | "if_else", _) => {
                self.slots(b);
                let no = self.emit(Ins::Unless(0), b.id);
                self.body(b, "then");
                if spec.id == "if" {
                    self.land(no);
                } else {
                    let done = self.emit(Ins::Jump(0), b.id);
                    self.land(no);
                    self.body(b, "else");
                    self.land(done);
                }
            }
            (id @ ("break" | "continue"), _) => {
                if self.loops.is_empty() {
                    return self.broken(b.id, "くり返しの中でだけ使えます");
                }
                let j = self.emit(Ins::Jump(0), b.id);
                if let Some(l) = self.loops.last_mut() {
                    if id == "break" { &mut l.1 } else { &mut l.0 }.push(j);
                }
            }
            ("return", _) => {
                if self.inside.is_none() {
                    return self.broken(b.id, "関数の中身の中でだけ使えます");
                }
                self.slots(b);
                self.emit(Ins::Return, b.id);
            }
            ("next_frame", _) => {
                self.emit(Ins::Frame, b.id);
            }
            _ => {
                debug_assert!(!spec.pieces.iter().any(|p| matches!(p, Piece::Body(_))));
                let n = self.slots(b);
                let ins = Ins::Block {
                    op: spec.id,
                    n,
                    value: false,
                };
                self.emit(ins, b.id);
            }
        }
    }
}

/// Shared code.
pub type Shared = Arc<Code>;
