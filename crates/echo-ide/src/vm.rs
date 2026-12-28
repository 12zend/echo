//! The machine: runs the instructions of a program, one frame of the stage after the other.
//!
//! The stacks of a program run side by side. In each frame every stack goes on until it has to wait, in a
//! fixed order, so a program does the same each time. The clock of the stage is the number of the frame.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use echo_core::formula::{Edge, Table};
use echo_core::rng::Rng;
use echo_params::ParamSet;
use echo_studio::doc::Document;

use crate::calc::{self, Args};
use crate::compile::{Code, Ins, Problem, Repeat, Start, compile};
use crate::data;
use crate::formula::{self, Node, Routine, World};
use crate::program::Project;
use crate::stage::Stage;
use crate::value::Value;

/// Instructions that one stack runs in a frame; then the others get their turn.
const BUDGET: usize = 100_000;
/// Depth of calls.
const DEPTH: usize = 500;
/// Stacks that run at once.
const THREADS: usize = 2_000;
/// Lines of the log.
const LOG: usize = 2_000;

/// Where the pointer points on the stage.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Pointer {
    /// Place on the ground, m.
    pub ground: Option<[f64; 2]>,
    /// Place in the picture, from the left and from the top, 0 to 1.
    pub at: [f64; 2],
    /// Pressed.
    pub down: bool,
}

/// What the user does on the stage.
#[derive(Debug, Clone, Default)]
pub struct Input {
    /// Keys held down.
    pub held: HashSet<String>,
    /// Keys pressed since the last frame.
    pub pressed: Vec<String>,
    /// Pointer.
    pub pointer: Pointer,
    /// Things clicked since the last frame.
    pub clicked: Vec<String>,
}

/// Picture that the program wants.
#[derive(Debug, Clone)]
pub struct Shot {
    /// The scene at that moment.
    pub doc: Arc<Document>,
    /// Name for the file.
    pub name: String,
    /// Number of the frame, for a film.
    pub frame: Option<u64>,
    /// Samples per pixel.
    pub spp: u32,
}

#[derive(Debug, Clone, PartialEq)]
enum Wait {
    None,
    /// Until the next frame.
    Frame,
    /// Until a time of the stage, s.
    Until(f64),
    /// Until these stacks are done.
    Stacks(Vec<u64>),
    /// Until the picture is taken.
    Photo,
    /// Until the question is answered; the variable for the answer.
    Answer(usize),
    /// Until another question is answered; then this one is asked.
    Turn(String, usize),
}

#[derive(Debug, Clone)]
enum Loop {
    Times(f64),
    Count {
        var: usize,
        next: f64,
        to: f64,
        step: f64,
    },
    Each {
        var: usize,
        list: Arc<Vec<Value>>,
        next: usize,
    },
    Endless,
}

#[derive(Debug, Clone, Default)]
struct Frame {
    back: usize,
    params: Vec<Value>,
    loops: Vec<Loop>,
    value: bool,
}

#[derive(Debug, Clone)]
struct Thread {
    id: u64,
    entry: usize,
    pc: usize,
    stack: Vec<Value>,
    frames: Vec<Frame>,
    wait: Wait,
    done: bool,
}

impl Thread {
    fn new(id: u64, entry: usize, pc: usize) -> Self {
        Self {
            id,
            entry,
            pc,
            stack: Vec::new(),
            frames: vec![Frame::default()],
            wait: Wait::None,
            done: false,
        }
    }

    fn pop(&mut self) -> Value {
        self.stack.pop().unwrap_or_default()
    }

    fn frame(&mut self) -> &mut Frame {
        self.frames.last_mut().expect("a stack has a frame")
    }
}

/// Running program.
pub struct Machine {
    code: Arc<Code>,
    /// Names of the variables and their values.
    pub vars: Vec<(String, Value)>,
    /// Names of the lists and their contents.
    pub lists: Vec<(String, Arc<Vec<Value>>)>,
    /// The scene.
    pub stage: Stage,
    /// Messages, each with the time of the stage.
    pub log: VecDeque<(f64, String)>,
    /// Text under the stage.
    pub caption: String,
    /// Question that waits for an answer.
    pub question: Option<String>,
    /// Problems found while running.
    pub problems: Vec<Problem>,
    /// Pictures to take before the time goes on.
    pub shots: VecDeque<Shot>,
    /// Finished.
    pub finished: bool,
    /// Blocks at which the stacks are.
    pub at: Vec<u64>,
    threads: Vec<Thread>,
    next_thread: u64,
    frame: u64,
    fps: f64,
    begun: bool,
    /// The turn of the stacks in this frame is not over.
    open: bool,
    film: Option<(String, u32, u64)>,
    input: Input,
    last_clicked: String,
    /// Last value of the conditions, and the number of the last turn of the clocks.
    seen: HashMap<usize, u64>,
    rng: Rng,
    drawn: u32,
}

impl Machine {
    /// Ready to run a project from the start. With `only`, just the stack with that block.
    pub fn new(project: &Project, only: Option<u64>) -> Self {
        let code = compile(project, only);
        let mut m = Self {
            vars: project
                .variables
                .iter()
                .map(|n| (n.clone(), Value::default()))
                .collect(),
            lists: project
                .lists
                .iter()
                .map(|n| (n.clone(), Arc::default()))
                .collect(),
            stage: Stage::new(project),
            log: VecDeque::new(),
            caption: String::new(),
            question: None,
            problems: code.problems.clone(),
            shots: VecDeque::new(),
            finished: false,
            at: Vec::new(),
            threads: Vec::new(),
            next_thread: 1,
            frame: 0,
            fps: f64::from(project.settings.fps.max(1)),
            begun: false,
            open: false,
            film: None,
            input: Input::default(),
            last_clicked: String::new(),
            seen: HashMap::new(),
            rng: Rng::new(project.settings.seed, 0),
            drawn: 0,
            code: Arc::new(code),
        };
        m.start_all(Start::Run);
        m
    }

    /// Time of the stage, s.
    pub fn time(&self) -> f64 {
        self.frame as f64 / self.fps
    }

    /// Number of the frame.
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// Length of a frame, s.
    pub fn frame_seconds(&self) -> f64 {
        1.0 / self.fps
    }

    fn entries(&self, start: Start) -> Vec<usize> {
        (0..self.code.entries.len())
            .filter(|&i| self.code.entries[i].start == start)
            .collect()
    }

    fn start_all(&mut self, start: Start) {
        for i in self.entries(start) {
            self.start(i);
        }
    }

    /// Starts a stack from the top. If it is still running, it begins again.
    fn start(&mut self, entry: usize) -> u64 {
        for t in &mut self.threads {
            t.done |= t.entry == entry;
        }
        let id = self.next_thread;
        self.next_thread += 1;
        let at = self.code.entries[entry].at;
        self.threads.push(Thread::new(id, entry, at));
        id
    }

    fn running(&self, entry: usize) -> bool {
        self.threads.iter().any(|t| t.entry == entry && !t.done)
    }

    fn problem(&mut self, block: u64, text: String) {
        let p = Problem { block, text };
        if !self.problems.contains(&p) && self.problems.len() < 200 {
            self.problems.push(p);
        }
    }

    /// Values of the slots of a head. A problem is reported and gives `None`.
    fn head(&mut self, entry: usize) -> Option<Vec<Value>> {
        let e = self.code.entries[entry].clone();
        let mut t = Thread::new(0, entry, e.head);
        self.run(&mut t);
        if t.wait != Wait::None {
            self.problem(e.block, "始まりの条件の中では待てません".into());
            return None;
        }
        (t.stack.len() == e.slots).then_some(t.stack)
    }

    /// Whether nothing can happen any more.
    pub fn idle(&self) -> bool {
        self.finished
            || !self.open
                && self.shots.is_empty()
                && self.threads.iter().all(|t| t.done)
                && self.code.entries.iter().all(|e| e.start == Start::Run)
                && !self.stage.moving()
    }

    /// Whether the next tick is a new frame, not the rest of one that waited for a picture.
    pub fn fresh(&self) -> bool {
        !self.open
    }

    /// Number of instructions.
    pub fn code_len(&self) -> usize {
        self.code.ins.len()
    }

    /// Ends the film.
    pub fn stop_film(&mut self) {
        self.film = None;
    }

    /// Answers the question.
    pub fn answer(&mut self, text: &str) {
        if self.question.take().is_none() {
            return;
        }
        let v = match text.trim().parse::<f64>() {
            Ok(x) if x.is_finite() => Value::Num(x),
            _ => Value::from(text),
        };
        for t in &mut self.threads {
            if let Wait::Answer(var) = t.wait {
                self.vars[var].1 = v;
                t.wait = Wait::None;
                break;
            }
        }
        for t in &mut self.threads {
            if let Wait::Turn(text, var) = &t.wait {
                self.question = Some(text.clone());
                t.wait = Wait::Answer(*var);
                break;
            }
        }
    }

    /// Runs one frame: first the time goes on, then what happened, then the stacks. While pictures have to
    /// be taken ([`Self::shots`]) nothing moves; afterwards the frame goes on where it stopped.
    pub fn tick(&mut self, input: Input) {
        if self.finished || !self.shots.is_empty() {
            return;
        }
        if self.open {
            // Goes on after a picture.
            for t in &mut self.threads {
                if t.wait == Wait::Photo {
                    t.wait = Wait::None;
                }
            }
        } else {
            if self.begun {
                self.frame += 1;
                let dt = self.frame_seconds();
                if let Err(e) = self.stage.advance(dt) {
                    self.problem(0, e);
                }
            }
            self.begun = true;
            self.input = input;
            for t in &mut self.threads {
                match t.wait {
                    Wait::Frame => t.wait = Wait::None,
                    Wait::Until(s) if self.frame as f64 / self.fps >= s - 1e-9 => {
                        t.wait = Wait::None;
                    }
                    _ => {}
                }
            }
            self.events();
            self.open = true;
        }
        self.turns();
        if self.shots.is_empty() || self.finished {
            self.open = false;
            self.stage.settle();
            if let Some((name, spp, n)) = &mut self.film {
                *n += 1;
                self.shots.push_back(Shot {
                    doc: Arc::new(self.stage.document()),
                    name: name.clone(),
                    frame: Some(*n),
                    spp: *spp,
                });
            }
        }
        self.threads.retain(|t| !t.done);
        self.at = self
            .threads
            .iter()
            .filter_map(|t| self.code.ins.get(t.pc).map(|i| i.1))
            .collect();
    }

    fn events(&mut self) {
        let pressed = std::mem::take(&mut self.input.pressed);
        let clicked = std::mem::take(&mut self.input.clicked);
        let hits = self.stage.take_hits();
        if let Some(c) = clicked.last() {
            self.last_clicked.clone_from(c);
        }
        if !pressed.is_empty() {
            for e in self.entries(Start::Key) {
                if self.head(e).is_some_and(|v| pressed.contains(&v[0].text())) {
                    self.start(e);
                }
            }
        }
        if !clicked.is_empty() {
            for e in self.entries(Start::Click) {
                if self.head(e).is_some_and(|v| clicked.contains(&v[0].text())) {
                    self.start(e);
                }
            }
        }
        if !hits.is_empty() {
            for e in self.entries(Start::Hit) {
                let Some(v) = self.head(e) else { continue };
                let (a, b) = (v[0].text(), v[1].text());
                let hit = |x: &str, y: &str| hits.iter().any(|h| h.0 == x && h.1 == y);
                if hit(&a, &b) || hit(&b, &a) {
                    self.start(e);
                }
            }
        }
        for e in self.entries(Start::When) {
            let Some(v) = self.head(e) else { continue };
            let now = u64::from(v[0].truth());
            if now > self.seen.insert(e, now).unwrap_or(0) {
                self.start(e);
            }
        }
        for e in self.entries(Start::Every) {
            let Some(secs) = self.head(e).and_then(|v| v[0].num().ok()) else {
                continue;
            };
            let turn = (self.time() / secs.max(self.frame_seconds()) + 1e-9).floor() as u64;
            if turn > self.seen.insert(e, turn).unwrap_or(0) && !self.running(e) {
                self.start(e);
            }
        }
    }

    /// Lets the stacks run until all of them wait.
    fn turns(&mut self) {
        // Signals sent back and forth must not hold the frame for ever.
        for _ in 0..100 {
            let mut moved = false;
            let mut i = 0;
            while i < self.threads.len() {
                if let Wait::Stacks(ids) = &self.threads[i].wait {
                    let busy = |id: &u64| self.threads.iter().any(|t| t.id == *id && !t.done);
                    if !ids.iter().any(busy) {
                        self.threads[i].wait = Wait::None;
                    }
                }
                if self.threads[i].done || self.threads[i].wait != Wait::None {
                    i += 1;
                    continue;
                }
                moved = true;
                let id = self.threads[i].id;
                let empty = Thread::new(id, self.threads[i].entry, 0);
                let mut t = std::mem::replace(&mut self.threads[i], empty);
                self.run(&mut t);
                // Something may have stopped it, or started its stack again, on the way.
                t.done |= self.threads[i].done;
                self.threads[i] = t;
                if self.finished {
                    return;
                }
                i += 1;
                if !self.shots.is_empty() {
                    return;
                }
            }
            if !moved {
                return;
            }
        }
    }

    /// Runs a stack until it waits or ends.
    fn run(&mut self, t: &mut Thread) {
        let code = self.code.clone();
        for _ in 0..BUDGET {
            let Some((ins, block)) = code.ins.get(t.pc) else {
                t.done = true;
                return;
            };
            t.pc += 1;
            if let Err(e) = self.one(t, ins) {
                self.problem(*block, e);
                t.stack.clear();
                t.done = true;
            }
            if t.done || t.wait != Wait::None {
                return;
            }
        }
        // A long computation goes on in the next frame.
        t.wait = Wait::Frame;
    }

    fn one(&mut self, t: &mut Thread, ins: &Ins) -> Result<(), String> {
        match ins {
            Ins::Push(v) => t.stack.push(v.clone()),
            Ins::Param(i) => {
                let v = t.frame().params.get(*i).cloned().unwrap_or_default();
                t.stack.push(v);
            }
            Ins::Field(n) => {
                let params = t.frame().params.clone();
                let v = formula::weave(self, &params, n)?;
                t.stack.push(v);
            }
            Ins::Jump(to) => t.pc = *to,
            Ins::Unless(to) => {
                if !t.pop().truth() {
                    t.pc = *to;
                }
            }
            Ins::Begin(kind) => {
                let l = match kind {
                    Repeat::Endless => Loop::Endless,
                    Repeat::Times => Loop::Times(t.pop().num()?.round()),
                    Repeat::Count => {
                        let step = t.pop().num()?;
                        let (to, next) = (t.pop().num()?, t.pop().num()?);
                        if step == 0.0 {
                            return Err("0 ずつでは、いつまでも終わりません".into());
                        }
                        let var = t.pop().num()? as usize;
                        Loop::Count {
                            var,
                            next,
                            to,
                            step,
                        }
                    }
                    Repeat::Each => {
                        let var = t.pop().num()? as usize;
                        let list = self.lists[t.pop().num()? as usize].1.clone();
                        Loop::Each { var, list, next: 0 }
                    }
                };
                t.frame().loops.push(l);
            }
            Ins::Next(out) => {
                let more = match t.frame().loops.last_mut() {
                    Some(Loop::Times(n)) => {
                        *n -= 1.0;
                        *n >= 0.0
                    }
                    Some(Loop::Count {
                        var,
                        next,
                        to,
                        step,
                    }) => {
                        // Steps like 0.1 add up with small errors.
                        let more = (*to - *next) * step.signum() >= -1e-9 * step.abs();
                        if more {
                            self.vars[*var].1 = Value::Num(*next);
                            *next += *step;
                        }
                        more
                    }
                    Some(Loop::Each { var, list, next }) => {
                        let v = list.get(*next).cloned();
                        *next += 1;
                        let more = v.is_some();
                        if let Some(v) = v {
                            self.vars[*var].1 = v;
                        }
                        more
                    }
                    _ => true,
                };
                if !more {
                    t.pc = *out;
                }
            }
            Ins::Leave => {
                t.frame().loops.pop();
            }
            Ins::Frame => t.wait = Wait::Frame,
            Ins::Call { function, n, value } => {
                let Some(at) = self.code.functions[*function] else {
                    return Err("この関数の中身がまだありません".into());
                };
                if t.frames.len() >= DEPTH {
                    return Err(format!("関数の呼び出しが深すぎます（{DEPTH} 段まで）"));
                }
                let params = t.stack.split_off(t.stack.len().saturating_sub(*n));
                t.frames.push(Frame {
                    back: t.pc,
                    params,
                    loops: Vec::new(),
                    value: *value,
                });
                t.pc = at;
            }
            Ins::Return => {
                let v = t.pop();
                if let Some(f) = t.frames.pop() {
                    t.pc = f.back;
                    if f.value {
                        t.stack.push(v);
                    }
                }
            }
            Ins::End | Ins::Broken => t.done = true,
            Ins::Block { op, n, value } => {
                let args = t.stack.split_off(t.stack.len().saturating_sub(*n));
                if *value {
                    let v = self.ask(op, Args(&args))?;
                    t.stack.push(v);
                } else {
                    self.act(t, op, Args(&args))?;
                }
            }
        }
        if t.stack.len() > 10_000 {
            return Err("式が大きすぎます".into());
        }
        Ok(())
    }

    fn random(&mut self) -> f64 {
        self.drawn = self.drawn.wrapping_add(1);
        self.rng.uniform_f64(self.drawn, 0, 0)
    }

    fn ask(&mut self, op: &str, a: Args) -> Result<Value, String> {
        // Reckoning with values that differ from place to place makes another one.
        if formula::LIFTED.contains(&op) && a.0.iter().any(|v| matches!(v, Value::Field(_))) {
            let args: Vec<Node> = a.0.iter().cloned().map(Node::Value).collect();
            if let Some(n) = formula::block(op, &args)? {
                return formula::weave(self, &[], &n);
            }
        }
        if let Some(v) = calc::ask(op, a) {
            return v;
        }
        Ok(match op {
            "random" => {
                let (x, y) = (a.num(0)?, a.num(1)?);
                (x + (y - x) * self.random()).into()
            }
            "random_int" => {
                let (x, y) = (a.num(0)?.round(), a.num(1)?.round());
                let (lo, hi) = (x.min(y), x.max(y));
                (lo + (self.random() * (hi - lo + 1.0)).floor())
                    .min(hi)
                    .into()
            }
            "var" => self.vars[a.index(0)].1.clone(),
            "list_get" | "list_len" | "list_has" | "list_find" | "list_sum" | "list_all" => {
                return calc::ask_list(op, &self.lists[a.index(0)].1, a);
            }
            "time" => self.time().into(),
            "frame" => (self.frame as f64).into(),
            "frame_secs" => self.frame_seconds().into(),
            "key_down" => self.input.held.contains(&a.text(0)).into(),
            "mouse_down" => self.input.pointer.down.into(),
            "mouse" => {
                let p = self.input.pointer;
                let g = p.ground.unwrap_or_default();
                match a.text(0).as_str() {
                    "x" => g[0],
                    "z" => g[1],
                    "u" => p.at[0],
                    _ => p.at[1],
                }
                .into()
            }
            "bake" => {
                let edge = match a.text(7).as_str() {
                    "zero" => Edge::Zero,
                    "wrap" => Edge::Wrap,
                    _ => Edge::Hold,
                };
                let (size, cells) = (a.vec(1)?.to_array(), a.vec(4)?.to_array());
                let g = data::sampled(&*a.place(0)?, size, cells, edge)?;
                Value::Field(Arc::new(data::over_place(g)?))
            }
            "fold" => {
                let (size, cells) = (a.vec(2)?.to_array(), a.vec(5)?.to_array());
                let v = data::sampled(&*a.place(0)?, size, cells, Edge::Hold)?.values;
                let sum = v.iter().sum::<f64>();
                match a.text(1).as_str() {
                    "sum" => sum,
                    "mean" => sum / v.len() as f64,
                    "max" => v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    _ => v.iter().copied().fold(f64::INFINITY, f64::min),
                }
                .into()
            }
            "last_clicked" => self.last_clicked.as_str().into(),
            _ => return self.stage.ask(op, a),
        })
    }

    fn act(&mut self, t: &mut Thread, op: &'static str, a: Args) -> Result<(), String> {
        match op {
            "send" | "send_wait" => {
                let signal = a.text(0);
                let mut ids = Vec::new();
                for e in self.entries(Start::Signal) {
                    if self.head(e).is_some_and(|v| v[0].text() == signal) {
                        if self.threads.len() >= THREADS {
                            return Err("同時に進む並びが多すぎます".into());
                        }
                        // The sender itself may listen to the signal: then it begins again.
                        t.done |= t.entry == e;
                        ids.push(self.start(e));
                    }
                }
                if op == "send_wait" && !ids.is_empty() {
                    t.wait = Wait::Stacks(ids);
                }
            }
            "wait" => {
                let s = a.num(0)?;
                if s > 0.0 {
                    t.wait = Wait::Until(self.time() + s);
                }
            }
            "stop" => match a.text(0).as_str() {
                "this" => t.done = true,
                "others" => self.threads.iter_mut().for_each(|o| o.done |= o.id != t.id),
                _ => {
                    t.done = true;
                    self.finished = true;
                }
            },
            "var_set" => self.vars[a.index(0)].1 = a.0[1].clone(),
            "var_add" => {
                let v = &mut self.vars[a.index(0)].1;
                *v = Value::Num(v.num()? + a.num(1)?);
            }
            "list_add" | "list_insert" | "list_set" | "list_remove" | "list_clear"
            | "list_split" | "list_sort" => {
                calc::act_list(op, &mut self.lists[a.index(0)].1, a)?;
            }
            "say" => {
                if self.log.len() >= LOG {
                    self.log.pop_front();
                }
                self.log.push_back((self.time(), a.text(0)));
            }
            "caption" => self.caption = a.text(0),
            "ask" => {
                // One question at a time.
                t.wait = if self.question.is_some() {
                    Wait::Turn(a.text(0), a.index(1))
                } else {
                    self.question = Some(a.text(0));
                    Wait::Answer(a.index(1))
                };
            }
            "photo" | "film_on" => {
                let name = a.text(0);
                let spp = a.num(1)?.round().clamp(1.0, 100_000.0) as u32;
                if op == "film_on" {
                    self.film = Some((name, spp, 0));
                    return Ok(());
                }
                self.stage.settle();
                self.shots.push_back(Shot {
                    doc: Arc::new(self.stage.document()),
                    name,
                    frame: None,
                    spp,
                });
                t.wait = Wait::Photo;
            }
            "film_off" => self.film = None,
            "glide" => {
                let s = a.num(1)?.max(0.0);
                self.stage.glide(&a.text(0), a.vec(2)?, s)?;
                t.wait = Wait::Until(self.time() + s);
            }
            "cam_glide" => {
                let s = a.num(0)?.max(0.0);
                self.stage.glide_camera(a.vec(1)?, s);
                t.wait = Wait::Until(self.time() + s);
            }
            "put_hull" | "put_faces" => {
                // The stage gets the contents of the lists.
                let mut args = a.0.to_vec();
                for v in &mut args[..if op == "put_hull" { 1 } else { 2 }] {
                    *v = Value::List(self.lists[v.num()? as usize].1.clone());
                }
                self.stage.act(op, Args(&args))?;
            }
            _ => self.stage.act(op, a)?,
        }
        Ok(())
    }
}

impl World for Machine {
    fn var(&self, i: usize) -> Value {
        self.vars.get(i).map(|v| v.1.clone()).unwrap_or_default()
    }

    fn list(&self, i: usize) -> Arc<Vec<Value>> {
        self.lists.get(i).map(|l| l.1.clone()).unwrap_or_default()
    }

    fn routine(&self, i: usize) -> Routine {
        self.code.routines[i].clone()
    }

    fn ask(&mut self, op: &'static str, args: &[Value]) -> Result<Value, String> {
        Self::ask(self, op, Args(args))
    }

    fn laws(&self) -> Result<Arc<ParamSet>, String> {
        self.stage.laws()
    }

    fn picture(&mut self, name: &str) -> Result<Arc<Table>, String> {
        self.stage.picture(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::{Block, Function, Lit, Param, Place};

    /// Block with fixed values in the order of its slots.
    fn b(p: &Project, op: &str, values: &[Lit]) -> Block {
        let mut b = p.fresh(op).unwrap();
        let form = crate::blocks::form(p, op).unwrap();
        for ((key, ..), v) in crate::blocks::slots(&form.pieces).zip(values) {
            b.slots.insert(key.into(), v.clone().into());
        }
        b
    }

    fn on(mut b: Block, key: &str, v: Block) -> Block {
        b.slots.get_mut(key).unwrap().block = Some(Box::new(v));
        b
    }

    fn with(mut b: Block, key: &str, list: Vec<Block>) -> Block {
        b.bodies.insert(key.into(), list);
        b
    }

    fn stack(p: &mut Project, blocks: Vec<Block>) {
        let blocks = p.renumbered(&blocks);
        p.put(blocks, &Place::Loose(0, [0.0; 2]));
    }

    fn n(x: f64) -> Lit {
        Lit::Num(x)
    }

    fn s(x: &str) -> Lit {
        Lit::Text(x.into())
    }

    fn project() -> Project {
        Project {
            variables: vec!["i".into(), "和".into()],
            lists: vec!["列".into()],
            ..Project::default()
        }
    }

    fn run(p: &Project, frames: usize) -> Machine {
        let mut m = Machine::new(p, None);
        for _ in 0..frames {
            m.tick(Input::default());
        }
        m
    }

    fn log(m: &Machine) -> Vec<&str> {
        m.log.iter().map(|l| l.1.as_str()).collect()
    }

    #[test]
    fn loops_and_branches() {
        let mut p = project();
        let var = |p: &Project, v: &str| b(p, "var", &[s(v)]);
        let odd = on(
            b(&p, "arith", &[n(0.0), s("rem"), n(2.0)]),
            "a",
            var(&p, "i"),
        );
        let odd = on(b(&p, "compare", &[n(0.0), s("eq"), n(1.0)]), "a", odd);
        let body = with(
            with(
                on(b(&p, "if_else", &[]), "cond", odd),
                "then",
                vec![on(b(&p, "var_add", &[s("和")]), "by", var(&p, "i"))],
            ),
            "else",
            vec![b(&p, "continue", &[])],
        );
        let big = on(
            b(&p, "compare", &[n(0.0), s("gt"), n(20.0)]),
            "a",
            var(&p, "和"),
        );
        let leave = with(
            on(b(&p, "if", &[]), "cond", big),
            "then",
            vec![b(&p, "break", &[])],
        );
        let count = with(
            b(&p, "count", &[s("i"), n(1.0), n(100.0), n(1.0)]),
            "body",
            vec![body, leave],
        );
        let show = on(b(&p, "say", &[]), "text", var(&p, "和"));
        let blocks = vec![b(&p, "on_run", &[]), count, show.clone()];
        stack(&mut p, blocks);
        let m = run(&p, 1);
        // 1 + 3 + 5 + 7 + 9 = 25 is the first above 20.
        assert_eq!(log(&m), ["25"]);
        assert!(m.problems.is_empty() && m.idle());
    }

    #[test]
    fn fractions_are_counted_to_the_end() {
        let mut p = project();
        let show = on(b(&p, "say", &[]), "text", b(&p, "var", &[s("i")]));
        let c = with(
            b(&p, "count", &[s("i"), n(0.0), n(0.3), n(0.1)]),
            "body",
            vec![show],
        );
        let blocks = vec![b(&p, "on_run", &[]), c];
        stack(&mut p, blocks);
        assert_eq!(log(&run(&p, 1)), ["0", "0.1", "0.2", "0.3"]);
    }

    #[test]
    fn functions_call_themselves() {
        let mut p = project();
        p.functions.push(Function {
            id: "f".into(),
            name: "階乗".into(),
            params: vec![Param {
                key: "n".into(),
                name: "n".into(),
            }],
            returns: true,
        });
        let me = |p: &Project| b(p, "param:f:n", &[]);
        let less = on(b(&p, "compare", &[n(0.0), s("lt"), n(2.0)]), "a", me(&p));
        let stop = with(
            on(b(&p, "if", &[]), "cond", less),
            "then",
            vec![b(&p, "return", &[n(1.0)])],
        );
        let down = on(b(&p, "arith", &[n(0.0), s("sub"), n(1.0)]), "a", me(&p));
        let next = on(b(&p, "call:f", &[]), "n", down);
        let mul = on(
            on(b(&p, "arith", &[n(0.0), s("mul"), n(0.0)]), "a", me(&p)),
            "b",
            next,
        );
        let give = on(b(&p, "return", &[]), "value", mul);
        let head = b(&p, "define:f", &[]);
        stack(&mut p, vec![head, stop, give]);
        let show = |p: &Project, x: f64| on(b(p, "say", &[]), "text", b(p, "call:f", &[n(x)]));
        let blocks = vec![b(&p, "on_run", &[]), show(&p, 5.0), show(&p, 1e4)];
        stack(&mut p, blocks);
        let m = run(&p, 2);
        assert_eq!(log(&m), ["120"]);
        assert!(
            m.problems[0].text.contains("深すぎます"),
            "{:?}",
            m.problems
        );
    }

    #[test]
    fn stacks_wait_and_signal() {
        let mut p = project();
        let blocks = vec![
            b(&p, "on_run", &[]),
            b(&p, "send_wait", &[s("行け")]),
            b(&p, "say", &[s("後")]),
        ];
        stack(&mut p, blocks);
        let blocks = vec![
            b(&p, "on_signal", &[s("行け")]),
            b(&p, "wait", &[n(0.5)]),
            b(&p, "say", &[s("先")]),
        ];
        stack(&mut p, blocks);
        let blocks = vec![b(&p, "on_every", &[n(0.2)]), b(&p, "say", &[s("時計")])];
        stack(&mut p, blocks);
        let m = run(&p, 16);
        assert_eq!(log(&m), ["時計", "時計", "先", "後"]);
        assert!((m.log[2].0 - 0.5).abs() < 1e-9);
    }

    #[test]
    fn forever_goes_frame_by_frame_and_a_long_loop_lets_others_run() {
        let mut p = project();
        let f = with(
            b(&p, "forever", &[]),
            "body",
            vec![b(&p, "var_add", &[s("i"), n(1.0)])],
        );
        let blocks = vec![b(&p, "on_run", &[]), f];
        stack(&mut p, blocks);
        let yes = b(&p, "truth", &[s("1")]);
        let w = with(
            on(b(&p, "while", &[]), "cond", yes),
            "body",
            vec![b(&p, "var_add", &[s("和"), n(1.0)])],
        );
        let blocks = vec![b(&p, "on_run", &[]), w];
        stack(&mut p, blocks);
        let m = run(&p, 5);
        assert!(m.vars[0].1.same(&5.0.into()), "{:?}", m.vars);
        assert!(m.vars[1].1.num().unwrap() > 1000.0);
    }

    #[test]
    fn a_problem_stops_one_stack_and_names_the_block() {
        let mut p = project();
        let zero = b(&p, "arith", &[n(1.0), s("div"), n(0.0)]);
        let bad = on(b(&p, "say", &[]), "text", zero);
        let blocks = vec![b(&p, "on_run", &[]), bad, b(&p, "say", &[s("来ない")])];
        stack(&mut p, blocks);
        let blocks = vec![b(&p, "on_run", &[]), b(&p, "say", &[s("来る")])];
        stack(&mut p, blocks);
        let m = run(&p, 1);
        assert_eq!(log(&m), ["来る"]);
        assert_eq!(p.block(m.problems[0].block).unwrap().op, "arith");
    }

    #[test]
    fn questions_keys_and_pictures() {
        let mut p = project();
        let blocks = vec![
            b(&p, "on_run", &[]),
            b(&p, "ask", &[s("いくつ？"), s("i")]),
            b(&p, "photo", &[s("絵"), n(8.0)]),
            b(&p, "say", &[s("撮った")]),
        ];
        stack(&mut p, blocks);
        let blocks = vec![b(&p, "on_key", &[s("a")]), b(&p, "say", &[s("A")])];
        stack(&mut p, blocks);
        let mut m = run(&p, 3);
        assert_eq!(m.question.as_deref(), Some("いくつ？"));
        m.answer("12");
        m.tick(Input::default());
        assert!(m.vars[0].1.same(&12.0.into()));
        let (frame, shot) = (m.frame(), m.shots[0].clone());
        assert_eq!((shot.name.as_str(), shot.spp, shot.frame), ("絵", 8, None));
        // The time stands still until the picture is there.
        m.tick(Input::default());
        assert_eq!(m.frame(), frame);
        m.shots.clear();
        m.tick(Input::default());
        assert_eq!((m.frame(), log(&m)), (frame, vec!["撮った"]));
        let key = Input {
            pressed: vec!["a".into()],
            ..Input::default()
        };
        m.tick(key);
        assert_eq!(log(&m), ["撮った", "A"]);
    }

    #[test]
    fn chance_repeats_with_the_seed() {
        let mut p = project();
        let r = |p: &Project| {
            on(
                b(p, "say", &[]),
                "text",
                b(p, "random_int", &[n(1.0), n(6.0)]),
            )
        };
        let c = with(b(&p, "repeat", &[n(200.0)]), "body", vec![r(&p)]);
        let blocks = vec![b(&p, "on_run", &[]), c];
        stack(&mut p, blocks);
        let (a, z) = (run(&p, 1), run(&p, 1));
        assert_eq!(log(&a), log(&z));
        for k in 1..=6 {
            assert!(log(&a).contains(&k.to_string().as_str()));
        }
        p.settings.seed = 2;
        assert_ne!(log(&a), log(&run(&p, 1)));
    }

    /// Every block of the table does something: none ends in "does not work yet", and with the things that it
    /// names on the stage, each runs with its default values.
    #[test]
    fn every_block_runs() {
        use rayon::prelude::*;

        use crate::blocks::{self, Kind, Take, Ty};
        use crate::program::{Asset, AssetKind};
        // Before the block: what it needs.
        fn needs(op: &str) -> &'static [&'static str] {
            match op {
                "mat_inside" => &["mat_glass"],
                "mat_grooves" => &["mat_conductor"],
                "sky_disk" => &["sky_own"],
                "air_wind" | "air_haze" | "air_time" | "air_box" | "air_open" | "air_layers" => {
                    &["air_on"]
                }
                "push" | "force" | "velocity" | "spin" | "drag_set" => &["phys_on"],
                "spring" | "rope" | "unlink" => &["phys_on", "phys_fixed"],
                "list_get" | "list_set" | "list_remove" | "list_sum" => &["list_add"],
                _ => &[],
            }
        }
        let png = {
            let mut out = std::io::Cursor::new(Vec::new());
            image::RgbImage::from_pixel(2, 2, image::Rgb([200, 90, 40]))
                .write_to(&mut out, image::ImageFormat::Png)
                .unwrap();
            out.into_inner()
        };
        blocks::all().par_iter().for_each(|spec| {
            let mut p = project();
            p.lists.extend(["点".into(), "面".into()]);
            p.assets.push(Asset {
                name: "絵".into(),
                kind: AssetKind::Image,
                data: Arc::new(png.clone()),
            });
            let mut blocks = vec![b(&p, "on_run", &[])];
            for (name, x) in [("物", 0.0), ("玉", 1.0)] {
                blocks.push(b(&p, "put_solid", &[n(1.0), s(name), n(x)]));
            }
            blocks.push(b(&p, "put_gas", &[]));
            // A plate with a corner on each side, and its two triangles.
            for (name, text) in [("点", "0,0,0,1,0,0,1,1,1,0,1,0"), ("面", "1,2,3,1,3,4")] {
                blocks.push(b(&p, "list_split", &[s(name), s(text)]));
            }
            let make = |op: &str| {
                let mut x = b(&p, op, &[]);
                for (key, take, _) in blocks::find(op).unwrap().slots() {
                    let slot = x.slots.get_mut(key).unwrap();
                    match (op, take) {
                        (_, Take::Pick("image")) => slot.lit = s("絵"),
                        ("put_faces", Take::List) if key == "faces" => slot.lit = s("面"),
                        ("put_hull" | "put_faces", Take::List) => slot.lit = s("点"),
                        _ => {}
                    }
                }
                x
            };
            blocks.extend(needs(spec.id).iter().map(|op| make(op)));
            // The model of the menu does not exist here, and these stand elsewhere.
            if matches!(spec.id, "put_model" | "return" | "break" | "continue") {
                return;
            }
            let x = make(spec.id);
            let head = matches!(spec.kind, Kind::Head);
            match spec.kind {
                Kind::Head => blocks.push(b(&p, "note", &[])),
                Kind::Value(Ty::Truth) => blocks.push(on(b(&p, "if", &[]), "cond", x.clone())),
                Kind::Value(_) => blocks.push(on(b(&p, "say", &[]), "text", x.clone())),
                _ => blocks.push(x.clone()),
            }
            stack(&mut p, blocks);
            if head {
                let list = vec![x, b(&p, "say", &[])];
                stack(&mut p, list);
            }
            let mut m = Machine::new(&p, None);
            for _ in 0..3 {
                m.tick(Input::default());
                m.shots.clear();
            }
            assert_eq!(m.problems, [], "{}", spec.id);
        });
    }

    #[test]
    fn contacts_start_a_stack() {
        let mut p = project();
        let blocks = vec![
            b(&p, "on_run", &[]),
            b(
                &p,
                "put_solid",
                &[
                    s("0.1-length(x,y,z)"),
                    s("玉"),
                    n(0.0),
                    n(1.0),
                    n(0.0),
                    n(0.2),
                    n(0.2),
                    n(0.2),
                ],
            ),
            b(&p, "phys_on", &[s("玉"), n(1.0)]),
        ];
        stack(&mut p, blocks);
        let blocks = vec![
            b(&p, "on_hit", &[s("地面"), s("玉")]),
            b(&p, "say", &[s("音")]),
        ];
        stack(&mut p, blocks);
        let m = run(&p, 16);
        assert_eq!(log(&m), ["音"]);
    }

    /// Steps of a grid: diffusion keeps the sum and makes the peak lower.
    #[test]
    fn grids_go_on_from_grids() {
        let mut p = project();
        let bake = |f: &str| {
            let one = n(1.0);
            let v = [
                s(f),
                one.clone(),
                one.clone(),
                one,
                n(16.0),
                n(16.0),
                n(1.0),
                s("wrap"),
            ];
            b(&p, "bake", &v)
        };
        let set = |f: &str| on(b(&p, "var_set", &[s("和")]), "value", bake(f));
        let fold = |what: &str| {
            let one = n(1.0);
            let v = [
                s("和"),
                s(what),
                one.clone(),
                one.clone(),
                one,
                n(16.0),
                n(16.0),
                n(1.0),
            ];
            on(b(&p, "say", &[]), "text", b(&p, "fold", &v))
        };
        let next =
            "和+0.2*(at(和,x+1/16,y,z)+at(和,x-1/16,y,z)+at(和,x,y+1/16,z)+at(和,x,y-1/16,z)-4*和)";
        let blocks = vec![
            b(&p, "on_run", &[]),
            set("length(x-0.03125,y-0.03125)<0.01"),
            fold("sum"),
            fold("max"),
            with(b(&p, "repeat", &[n(20.0)]), "body", vec![set(next)]),
            fold("sum"),
            fold("max"),
        ];
        stack(&mut p, blocks);
        let m = run(&p, 1);
        assert_eq!(m.problems, []);
        let v: Vec<f64> = log(&m).iter().map(|t| t.parse().unwrap()).collect();
        assert_eq!(v[..2], [1.0, 1.0]);
        assert!(
            (v[2] - 1.0).abs() < 1e-9 && v[3] < 0.1 && v[3] > 0.01,
            "{v:?}"
        );
    }

    #[test]
    fn blocks_and_words_make_the_same_formula() {
        let mut p = project();
        // i = x, then i · 2 + 1 with blocks of numbers.
        let set = on(
            b(&p, "var_set", &[s("i")]),
            "value",
            b(&p, "field", &[s("x")]),
        );
        let twice = on(
            b(&p, "arith", &[n(0.0), s("mul"), n(2.0)]),
            "a",
            b(&p, "var", &[s("i")]),
        );
        let more = on(b(&p, "arith", &[n(0.0), s("add"), n(1.0)]), "a", twice);
        let read = on(b(&p, "at_place", &[n(0.0), n(3.0)]), "f", more);
        let blocks = vec![
            b(&p, "on_run", &[]),
            set,
            on(b(&p, "say", &[]), "text", read),
            b(&p, "say", &[s("終")]),
        ];
        stack(&mut p, blocks);
        let m = run(&p, 1);
        assert_eq!((log(&m), m.problems.len()), (vec!["7", "終"], 0));
    }
}
