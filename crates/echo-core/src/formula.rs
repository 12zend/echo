//! Formulas over a place, a wavelength or anything else that has a few numbers: made while a program runs,
//! evaluated millions of times, for instance at every point that a ray meets.
//!
//! A formula is a list of simple steps on a stack of numbers, with registers, jumps and tables. It has no
//! state: the same inputs give the same value on every thread. Where a step has no finite answer (division by
//! zero, the root of a negative number) the formula goes on, and a result that is not finite counts as 0.
//!
//! Terms: PH-01-039, PH-19-016

use std::sync::Arc;

use crate::math::Vec3;
use crate::noise;

/// Function of one number. Angles are in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum One {
    /// Square root.
    Sqrt,
    /// Absolute value.
    Abs,
    /// Negative.
    Neg,
    /// Sine.
    Sin,
    /// Cosine.
    Cos,
    /// Tangent.
    Tan,
    /// Arc sine.
    Asin,
    /// Arc cosine.
    Acos,
    /// Arc tangent.
    Atan,
    /// Natural logarithm.
    Ln,
    /// Decimal logarithm.
    Log10,
    /// Exponential.
    Exp,
    /// Largest whole number at or below.
    Floor,
    /// Smallest whole number at or above.
    Ceil,
    /// −1, 0 or 1.
    Sign,
    /// 1 for 0, else 0.
    Not,
}

/// Function of two numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Two {
    /// Sum.
    Add,
    /// Difference.
    Sub,
    /// Product.
    Mul,
    /// Quotient.
    Div,
    /// Rest of the division, never negative.
    Rem,
    /// Power.
    Pow,
    /// Smaller one.
    Min,
    /// Larger one.
    Max,
    /// Equal, 1 or 0 like all comparisons.
    Eq,
    /// Not equal.
    Ne,
    /// Less.
    Lt,
    /// Less or equal.
    Le,
    /// Greater.
    Gt,
    /// Greater or equal.
    Ge,
    /// Both differ from 0.
    And,
    /// One of them differs from 0.
    Or,
    /// Just one of them differs from 0.
    Xor,
    /// Angle of the direction with the parts `x` (first) and `y`, degrees.
    Angle,
}

/// What [`Op::Cells`] tells about strewn points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cell {
    /// Distance to the nearest point.
    Near,
    /// Distance to the second nearest.
    Second,
    /// Number of the nearest, 0 to 1.
    Tone,
}

/// Step of a formula.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    /// Puts a number on the stack.
    Const(f64),
    /// Puts an input on the stack; 0 where the caller gives none.
    Input(u8),
    /// Puts a register on the stack.
    Load(u8),
    /// Takes a number into a register.
    Store(u8),
    /// Function of one number.
    One(One),
    /// Function of two numbers.
    Two(Two),
    /// Takes a condition and two numbers; leaves the first if the condition differs from 0.
    Select,
    /// Takes `x`, `y`, `z` and a seed; leaves smooth noise of the unit size.
    Noise,
    /// The same for strewn points.
    Cells(Cell),
    /// Looks something up in a table; takes as many numbers as the table needs.
    Table(u8),
    /// Goes on elsewhere.
    Jump(u32),
    /// Takes a number and goes on elsewhere if it is 0.
    Unless(u32),
}

/// What a grid is beyond its box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    /// The value at the edge.
    Hold,
    /// 0.
    Zero,
    /// The other side of the grid.
    Wrap,
}

/// Values on a grid of cells around the origin.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    /// Cells along the axes.
    pub cells: [usize; 3],
    /// Size of the box, m.
    pub size: [f64; 3],
    /// Beyond the box.
    pub edge: Edge,
    /// Values at the middles of the cells, `x` first.
    pub values: Vec<f64>,
}

impl Grid {
    /// Size of a cell.
    pub fn cell(&self) -> [f64; 3] {
        std::array::from_fn(|i| self.size[i] / self.cells[i] as f64)
    }

    /// Middle of a cell.
    pub fn middle(&self, index: usize) -> [f64; 3] {
        let [nx, ny, _] = self.cells;
        let at = [index % nx, index / nx % ny, index / (nx * ny)];
        let h = self.cell();
        std::array::from_fn(|i| (at[i] as f64 + 0.5) * h[i] - 0.5 * self.size[i])
    }

    /// Value at a place, linear between the middles of the cells.
    pub fn at(&self, p: [f64; 3]) -> f64 {
        let mut low = [0; 3];
        let mut high = [0; 3];
        let mut part = [0.0; 3];
        for i in 0..3 {
            let n = self.cells[i];
            if n == 1 {
                continue;
            }
            let x = (p[i] / self.size[i] + 0.5) * n as f64 - 0.5;
            if !x.is_finite() {
                return 0.0;
            }
            let last = (n - 1) as f64;
            match self.edge {
                Edge::Wrap => {
                    let x = x.rem_euclid(n as f64);
                    low[i] = (x as usize).min(n - 1);
                    high[i] = (low[i] + 1) % n;
                    part[i] = x - low[i] as f64;
                }
                Edge::Zero if !(-0.5..=last + 0.5).contains(&x) => return 0.0,
                Edge::Zero | Edge::Hold => {
                    let x = x.clamp(0.0, last);
                    low[i] = (x as usize).min(n - 2);
                    high[i] = low[i] + 1;
                    part[i] = x - low[i] as f64;
                }
            }
        }
        let [nx, ny, _] = self.cells;
        let mut sum = 0.0;
        for corner in 0..8 {
            let mut weight = 1.0;
            let at: [usize; 3] = std::array::from_fn(|i| {
                if corner >> i & 1 == 1 {
                    weight *= part[i];
                    high[i]
                } else {
                    weight *= 1.0 - part[i];
                    low[i]
                }
            });
            if weight != 0.0 {
                sum += weight * self.values[at[0] + nx * (at[1] + ny * at[2])];
            }
        }
        sum
    }
}

/// Numbers that a formula looks up.
#[derive(Debug, Clone, PartialEq)]
pub enum Table {
    /// Takes `x`, `y`, `z`.
    Grid(Grid),
    /// Takes `x`: points in ascending order, linear between them and constant beyond the ends.
    Curve(Vec<[f64; 2]>),
    /// Takes the number of the entry, counted from 1. There is 0 beyond the ends.
    List(Vec<f64>),
    /// Takes `u` from the left and `v` from the top, 0 to 1 and then again, and the channel 0, 1 or 2.
    Image {
        /// Texels in a row.
        width: usize,
        /// Rows from the top.
        texels: Vec<[f32; 3]>,
    },
}

impl Table {
    /// Numbers that it takes.
    pub fn takes(&self) -> usize {
        match self {
            Self::Grid(_) | Self::Image { .. } => 3,
            Self::Curve(_) | Self::List(_) => 1,
        }
    }

    /// Value for those numbers.
    pub fn at(&self, q: [f64; 3]) -> f64 {
        match self {
            Self::Grid(g) => g.at(q),
            Self::Curve(points) => curve(points, q[0]),
            Self::List(list) => {
                let i = q[0].round();
                if i >= 1.0 && i <= list.len() as f64 {
                    list[i as usize - 1]
                } else {
                    0.0
                }
            }
            Self::Image { width, texels } => {
                let height = texels.len() / width;
                if !(q[0].is_finite() && q[1].is_finite()) || height == 0 {
                    return 0.0;
                }
                let side = |q: f64, n: usize| {
                    let x = (q.rem_euclid(1.0) * n as f64 - 0.5).rem_euclid(n as f64);
                    let i = (x as usize).min(n - 1);
                    (i, (i + 1) % n, (x - i as f64).clamp(0.0, 1.0))
                };
                let ((a, b, s), (c, d, t)) = (side(q[0], *width), side(q[1], height));
                let k = (q[2].max(0.0) as usize).min(2);
                let texel = |x: usize, y: usize| f64::from(texels[y * width + x][k]);
                (texel(a, c) * (1.0 - s) + texel(b, c) * s) * (1.0 - t)
                    + (texel(a, d) * (1.0 - s) + texel(b, d) * s) * t
            }
        }
    }
}

fn curve(points: &[[f64; 2]], x: f64) -> f64 {
    let i = points.partition_point(|p| p[0] <= x);
    match (i.checked_sub(1).map(|i| points[i]), points.get(i)) {
        (Some(a), Some(b)) => a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]),
        (Some(p), None) => p[1],
        (None, Some(p)) => p[1],
        (None, None) => 0.0,
    }
}

/// Most numbers on the stack and in registers together.
const ROOM: usize = 96;
/// Most jumps back in one evaluation, so that a loop without an end ends.
const TURNS: u32 = 20_000;

/// Formula that is ready to be evaluated.
#[derive(Debug, Clone)]
pub struct Formula {
    ops: Vec<Op>,
    tables: Vec<Arc<Table>>,
    /// Registers; the stack begins behind them.
    registers: usize,
}

impl PartialEq for Formula {
    fn eq(&self, other: &Self) -> bool {
        // Tables are large and never change: mostly the same one is meant.
        let same = |(a, b): (&Arc<Table>, &Arc<Table>)| Arc::ptr_eq(a, b) || a == b;
        std::ptr::eq(self, other)
            || self.registers == other.registers
                && self.ops == other.ops
                && self.tables.len() == other.tables.len()
                && self.tables.iter().zip(&other.tables).all(same)
    }
}

impl From<f64> for Formula {
    fn from(x: f64) -> Self {
        Self {
            ops: vec![Op::Const(x)],
            tables: Vec::new(),
            registers: 0,
        }
    }
}

fn one(f: One, x: f64) -> f64 {
    match f {
        One::Sqrt => x.sqrt(),
        One::Abs => x.abs(),
        One::Neg => -x,
        One::Sin => x.to_radians().sin(),
        One::Cos => x.to_radians().cos(),
        One::Tan => x.to_radians().tan(),
        One::Asin => x.asin().to_degrees(),
        One::Acos => x.acos().to_degrees(),
        One::Atan => x.atan().to_degrees(),
        One::Ln => x.ln(),
        One::Log10 => x.log10(),
        One::Exp => x.exp(),
        One::Floor => x.floor(),
        One::Ceil => x.ceil(),
        One::Sign => {
            if x == 0.0 {
                0.0
            } else {
                x.signum()
            }
        }
        One::Not => f64::from(u8::from(x == 0.0)),
    }
}

fn two(f: Two, a: f64, b: f64) -> f64 {
    let truth = |t: bool| f64::from(u8::from(t));
    match f {
        Two::Add => a + b,
        Two::Sub => a - b,
        Two::Mul => a * b,
        Two::Div => a / b,
        Two::Rem => a.rem_euclid(b),
        // Whole powers are common and much quicker.
        Two::Pow if b == 2.0 => a * a,
        Two::Pow => a.powf(b),
        Two::Min => a.min(b),
        Two::Max => a.max(b),
        Two::Eq => truth(a == b),
        Two::Ne => truth(a != b),
        Two::Lt => truth(a < b),
        Two::Le => truth(a <= b),
        Two::Gt => truth(a > b),
        Two::Ge => truth(a >= b),
        Two::And => truth(a != 0.0 && b != 0.0),
        Two::Or => truth(a != 0.0 || b != 0.0),
        Two::Xor => truth((a != 0.0) != (b != 0.0)),
        Two::Angle => b.atan2(a).to_degrees(),
    }
}

fn seed(x: f64) -> u32 {
    x.round() as i64 as u32
}

impl Formula {
    /// The number, if it is the same everywhere.
    pub fn constant(&self) -> Option<f64> {
        match self.ops[..] {
            [Op::Const(x)] => Some(if x.is_finite() { x } else { 0.0 }),
            _ => None,
        }
    }

    /// Whether the value depends on input `i`.
    pub fn uses(&self, i: u8) -> bool {
        self.ops.contains(&Op::Input(i))
    }

    /// Number of steps.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether there are no steps. Formulas from a [`Builder`] always have some.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Value for the inputs.
    ///
    /// Terms: PH-19-016
    pub fn at(&self, inputs: &[f64]) -> f64 {
        let x = match self.ops[..] {
            [Op::Const(x)] => x,
            _ => self.run(inputs),
        };
        if x.is_finite() { x } else { 0.0 }
    }

    fn run(&self, inputs: &[f64]) -> f64 {
        // The builder has checked that all of it fits.
        let mut room = [0.0_f64; ROOM];
        let mut top = self.registers;
        let mut pc = 0;
        let mut turns = 0;
        while let Some(op) = self.ops.get(pc) {
            pc += 1;
            match *op {
                Op::Const(x) => {
                    room[top] = x;
                    top += 1;
                }
                Op::Input(i) => {
                    room[top] = inputs.get(usize::from(i)).copied().unwrap_or(0.0);
                    top += 1;
                }
                Op::Load(i) => {
                    room[top] = room[usize::from(i)];
                    top += 1;
                }
                Op::Store(i) => {
                    top -= 1;
                    room[usize::from(i)] = room[top];
                }
                Op::One(f) => room[top - 1] = one(f, room[top - 1]),
                Op::Two(f) => {
                    top -= 1;
                    room[top - 1] = two(f, room[top - 1], room[top]);
                }
                Op::Select => {
                    top -= 2;
                    room[top - 1] = room[if room[top - 1] != 0.0 { top } else { top + 1 }];
                }
                Op::Noise | Op::Cells(_) => {
                    top -= 3;
                    let p = Vec3::new(room[top - 1], room[top], room[top + 1]);
                    let s = seed(room[top + 2]);
                    room[top - 1] = match *op {
                        Op::Cells(what) => {
                            let (a, b, id) = noise::cells(p, s);
                            match what {
                                Cell::Near => a,
                                Cell::Second => b,
                                Cell::Tone => noise::unit(id.wrapping_mul(0x85EB_CA6B)),
                            }
                        }
                        _ => noise::gradient(p, s),
                    };
                }
                Op::Table(i) => {
                    let t = &self.tables[usize::from(i)];
                    let n = t.takes();
                    top -= n;
                    let mut q = [0.0; 3];
                    q[..n].copy_from_slice(&room[top..top + n]);
                    room[top] = t.at(q);
                    top += 1;
                }
                Op::Jump(to) => {
                    let to = to as usize;
                    if to < pc {
                        turns += 1;
                        if turns > TURNS {
                            return 0.0;
                        }
                    }
                    pc = to;
                }
                Op::Unless(to) => {
                    top -= 1;
                    if room[top] == 0.0 {
                        pc = to as usize;
                    }
                }
            }
        }
        room[top - 1]
    }
}

/// Place in a formula that jumps go to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Label(usize);

/// Puts a formula together.
#[derive(Debug, Clone, Default)]
pub struct Builder {
    ops: Vec<Op>,
    tables: Vec<Arc<Table>>,
    registers: usize,
    used: usize,
    /// Step of each label once it is known.
    labels: Vec<Option<usize>>,
    /// Steps before this one may be jumped over or repeated.
    fixed: usize,
}

/// Most steps of a formula.
const LONGEST: usize = 100_000;

impl Builder {
    /// Empty.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number that the last step leaves, if it is known now.
    pub fn known(&self) -> Option<f64> {
        match self.ops.last() {
            Some(Op::Const(x)) if self.ops.len() > self.fixed => Some(*x),
            _ => None,
        }
    }

    /// Takes back the last step if it was a number.
    pub fn take_known(&mut self) -> Option<f64> {
        let x = self.known()?;
        self.ops.pop();
        Some(x)
    }

    /// Adds a step. What is the same for all inputs is computed at once.
    pub fn push(&mut self, op: Op) {
        let n = match op {
            Op::One(_) => 1,
            Op::Two(_) => 2,
            Op::Select => 3,
            Op::Noise | Op::Cells(_) => 4,
            Op::Table(i) => self.tables[usize::from(i)].takes(),
            _ => 0,
        };
        self.ops.push(op);
        let from = self.ops.len() - 1 - n.min(self.ops.len() - 1);
        let steps = &self.ops[from..];
        if n > 0
            && steps.len() == n + 1
            && from >= self.fixed
            && steps[..n].iter().all(|s| matches!(s, Op::Const(_)))
        {
            let f = Formula {
                ops: steps.to_vec(),
                tables: self.tables.clone(),
                registers: 0,
            };
            let x = f.run(&[]);
            self.ops.truncate(from);
            self.ops.push(Op::Const(x));
        }
    }

    /// Adds a look into a table.
    ///
    /// # Errors
    /// Fails for more than 256 tables.
    pub fn table(&mut self, t: Arc<Table>) -> Result<(), String> {
        let known = self.tables.iter().position(|k| Arc::ptr_eq(k, &t));
        let i = known.unwrap_or(self.tables.len());
        let id = u8::try_from(i).map_err(|_| "too many tables in one formula")?;
        if known.is_none() {
            self.tables.push(t);
        }
        self.push(Op::Table(id));
        Ok(())
    }

    /// New register.
    ///
    /// # Errors
    /// Fails when there are too many.
    pub fn register(&mut self) -> Result<u8, String> {
        if self.used >= ROOM / 2 {
            return Err("too many variables in one formula".into());
        }
        self.used += 1;
        self.registers = self.registers.max(self.used);
        Ok(self.used as u8 - 1)
    }

    /// Registers in use, for [`Self::release`].
    pub fn in_use(&self) -> usize {
        self.used
    }

    /// Gives back the registers that were made since [`Self::in_use`] was `n`.
    pub fn release(&mut self, n: usize) {
        self.used = n;
    }

    /// New label without a place.
    pub fn label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    /// Puts a label before the next step.
    pub fn land(&mut self, l: Label) {
        self.labels[l.0] = Some(self.ops.len());
        self.fixed = self.ops.len();
    }

    /// Goes on at a label.
    pub fn jump(&mut self, l: Label) {
        self.ops.push(Op::Jump(l.0 as u32));
        self.fixed = self.ops.len();
    }

    /// Takes a number and goes on at a label if it is 0.
    pub fn unless(&mut self, l: Label) {
        self.ops.push(Op::Unless(l.0 as u32));
        self.fixed = self.ops.len();
    }

    /// Adds all of another formula with the same inputs.
    ///
    /// # Errors
    /// Fails when there are too many registers or tables.
    pub fn splice(&mut self, f: &Formula) -> Result<(), String> {
        self.splice_with(f, &[])
    }

    /// The same with registers in place of some inputs: the value of the formula elsewhere.
    ///
    /// # Errors
    /// Fails when there are too many registers or tables.
    pub fn splice_with(&mut self, f: &Formula, inputs: &[Option<u8>]) -> Result<(), String> {
        let before = self.in_use();
        let registers: Vec<u8> = (0..f.registers)
            .map(|_| self.register())
            .collect::<Result<_, _>>()?;
        let mut targets: Vec<usize> = f
            .ops
            .iter()
            .filter_map(|o| match o {
                Op::Jump(t) | Op::Unless(t) => Some(*t as usize),
                _ => None,
            })
            .collect();
        targets.sort_unstable();
        targets.dedup();
        let labels: Vec<Label> = targets.iter().map(|_| self.label()).collect();
        let label = |t: u32| labels[targets.partition_point(|x| *x < t as usize)];
        for (i, op) in f.ops.iter().enumerate() {
            if let Ok(k) = targets.binary_search(&i) {
                self.land(labels[k]);
            }
            match *op {
                Op::Input(i) if matches!(inputs.get(usize::from(i)), Some(Some(_))) => {
                    self.push(inputs[usize::from(i)].map_or(*op, Op::Load));
                }
                Op::Load(r) => self.push(Op::Load(registers[usize::from(r)])),
                Op::Store(r) => self.push(Op::Store(registers[usize::from(r)])),
                Op::Table(t) => self.table(f.tables[usize::from(t)].clone())?,
                Op::Jump(t) => self.jump(label(t)),
                Op::Unless(t) => self.unless(label(t)),
                o => self.push(o),
            }
        }
        if let Ok(k) = targets.binary_search(&f.ops.len()) {
            self.land(labels[k]);
        }
        self.release(before);
        Ok(())
    }

    /// The formula: its value is what the steps leave on the stack.
    ///
    /// # Errors
    /// Fails when the steps do not leave exactly one number or need too much room.
    pub fn done(self) -> Result<Formula, String> {
        if self.ops.len() > LONGEST {
            return Err("the formula is too long".into());
        }
        let mut ops = self.ops;
        for op in &mut ops {
            if let Op::Jump(l) | Op::Unless(l) = op {
                *l = self.labels[*l as usize].ok_or("a jump goes nowhere")? as u32;
            }
        }
        // Numbers on the stack before each step, along all ways.
        let mut depth: Vec<Option<usize>> = vec![None; ops.len() + 1];
        let mut open = vec![(0, 0)];
        while let Some((at, n)) = open.pop() {
            match depth[at] {
                Some(d) if d == n => continue,
                Some(_) => return Err("the ways of the formula do not fit together".into()),
                None => depth[at] = Some(n),
            }
            let Some(op) = ops.get(at) else { continue };
            let (takes, gives) = match *op {
                Op::Const(_) | Op::Input(_) | Op::Load(_) => (0, 1),
                Op::Store(_) | Op::Unless(_) => (1, 0),
                Op::One(_) => (1, 1),
                Op::Two(_) => (2, 1),
                Op::Select => (3, 1),
                Op::Noise | Op::Cells(_) => (4, 1),
                Op::Table(i) => (self.tables[usize::from(i)].takes(), 1),
                Op::Jump(_) => (0, 0),
            };
            let left = n.checked_sub(takes).ok_or("a step lacks a number")?;
            if n.max(left + gives) + self.registers > ROOM {
                return Err("the formula is nested too deeply".into());
            }
            match *op {
                Op::Jump(to) => open.push((to as usize, left)),
                Op::Unless(to) => open.extend([(to as usize, left), (at + 1, left)]),
                _ => open.push((at + 1, left + gives)),
            }
        }
        match depth[ops.len()] {
            Some(1) => Ok(Formula {
                ops,
                tables: self.tables,
                registers: self.registers,
            }),
            _ => Err("the formula has no value".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn formula(ops: &[Op]) -> Formula {
        let mut b = Builder::new();
        ops.iter().for_each(|&o| b.push(o));
        b.done().unwrap()
    }

    #[test]
    fn numbers_are_folded_and_inputs_are_not() {
        use Op::{Const, Input};
        let f = formula(&[
            Const(2.0),
            Const(3.0),
            Op::Two(Two::Mul),
            Input(0),
            Op::Two(Two::Add),
        ]);
        assert_eq!(f.len(), 3);
        assert_eq!((f.at(&[1.0]), f.at(&[])), (7.0, 6.0));
        assert!(f.uses(0) && !f.uses(1) && f.constant().is_none());
        let f = formula(&[Const(1.0), Const(0.0), Op::Two(Two::Div)]);
        assert_eq!(f.constant(), Some(0.0));
        let f = formula(&[Const(4.0), Input(0), Op::Two(Two::Div)]);
        assert_eq!((f.at(&[2.0]), f.at(&[0.0])), (2.0, 0.0));
    }

    #[test]
    fn what_cannot_work_is_refused() {
        let done = |ops: &[Op]| {
            let mut b = Builder::new();
            ops.iter().for_each(|&o| b.push(o));
            b.done()
        };
        assert!(done(&[]).is_err());
        assert!(done(&[Op::Input(0), Op::Two(Two::Add)]).is_err());
        assert!(done(&[Op::Input(0), Op::Input(1)]).is_err());
        assert!(done(&vec![Op::Input(0); ROOM + 1]).is_err());
    }

    /// Sum of the whole numbers up to the input, with registers and jumps.
    fn sum() -> Formula {
        let mut b = Builder::new();
        let (n, s) = (b.register().unwrap(), b.register().unwrap());
        let (top, out) = (b.label(), b.label());
        b.push(Op::Input(0));
        b.push(Op::Store(n));
        b.push(Op::Const(0.0));
        b.push(Op::Store(s));
        b.land(top);
        b.push(Op::Load(n));
        b.push(Op::Const(0.0));
        b.push(Op::Two(Two::Gt));
        b.unless(out);
        b.push(Op::Load(s));
        b.push(Op::Load(n));
        b.push(Op::Two(Two::Add));
        b.push(Op::Store(s));
        b.push(Op::Load(n));
        b.push(Op::Const(1.0));
        b.push(Op::Two(Two::Sub));
        b.push(Op::Store(n));
        b.jump(top);
        b.land(out);
        b.push(Op::Load(s));
        b.done().unwrap()
    }

    #[test]
    fn loops_run_and_end() {
        let f = sum();
        assert_eq!(f.at(&[10.0]), 55.0);
        // Nobody waits for this one.
        assert_eq!(f.at(&[1e12]), 0.0);
        let mut b = Builder::new();
        let r = b.register().unwrap();
        b.push(Op::Const(3.0));
        b.push(Op::Store(r));
        b.splice(&f).unwrap();
        b.push(Op::Load(r));
        b.push(Op::Two(Two::Mul));
        assert_eq!(b.done().unwrap().at(&[4.0]), 30.0);
    }

    #[test]
    fn grids_are_linear_and_know_their_edge() {
        let grid = |edge| Grid {
            cells: [4, 1, 2],
            size: [4.0, 1.0, 2.0],
            edge,
            values: vec![1.0, 2.0, 3.0, 4.0, 11.0, 12.0, 13.0, 14.0],
        };
        let g = grid(Edge::Hold);
        for i in 0..8 {
            assert_eq!(g.at(g.middle(i)), g.values[i]);
        }
        assert_eq!(g.at([0.0, 9.0, 0.0]), 7.5);
        assert_eq!(g.at([-9.0, 0.0, -0.5]), 1.0);
        assert_eq!(grid(Edge::Zero).at([-9.0, 0.0, -0.5]), 0.0);
        assert_eq!(grid(Edge::Wrap).at([-2.0, 0.0, -0.5]), 2.5);
        assert_eq!(grid(Edge::Wrap).at([5.5, 0.0, -0.5]), 4.0);
    }

    #[test]
    fn tables_are_looked_up() {
        let look = |t: Table, q: &[f64]| {
            let mut b = Builder::new();
            (0..t.takes()).for_each(|i| b.push(Op::Input(i as u8)));
            b.table(Arc::new(t)).unwrap();
            b.done().unwrap().at(q)
        };
        let curve = || Table::Curve(vec![[400.0, 1.0], [500.0, 3.0]]);
        assert_eq!(look(curve(), &[450.0]), 2.0);
        assert_eq!((look(curve(), &[0.0]), look(curve(), &[900.0])), (1.0, 3.0));
        let list = || Table::List(vec![5.0, 6.0]);
        assert_eq!((look(list(), &[2.0]), look(list(), &[3.0])), (6.0, 0.0));
        let image = || Table::Image {
            width: 2,
            texels: vec![[0.0; 3], [1.0, 0.5, 0.0], [0.0; 3], [1.0, 0.5, 0.0]],
        };
        assert_eq!(look(image(), &[0.75, 0.3, 1.0]), 0.5);
        assert_eq!(look(image(), &[1.5, 0.3, 0.0]), 0.5);
    }

    #[test]
    fn noise_is_smooth_and_the_same_each_time() {
        let f = formula(&[
            Op::Input(0),
            Op::Input(1),
            Op::Input(2),
            Op::Const(7.0),
            Op::Noise,
        ]);
        let mut most: f64 = 0.0;
        for i in 0..1000 {
            let p = [0.37 * f64::from(i), 0.11 * f64::from(i), 5.3];
            let (a, b) = (f.at(&p), f.at(&[p[0] + 1e-6, p[1], p[2]]));
            assert!((a - b).abs() < 1e-5 && a.abs() < 1.5);
            assert_eq!(a, f.at(&p));
            most = most.max(a.abs());
        }
        assert!(most > 0.4);
    }
}
