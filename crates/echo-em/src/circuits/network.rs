//! Lumped circuits by modified nodal analysis (MNA).
//!
//! Elements: resistors, capacitors, inductors with mutual coupling, voltage
//! sources, and two-state ideal diodes (on/off resistances). Two solvers:
//!
//! - [`Transient`]: time domain with the trapezoidal rule (second order,
//!   A-stable). Inductors use the full inductance matrix, so mutual coupling
//!   enters the same implicit step.
//! - [`solve_ac`]: steady-state phasors at one angular frequency.
//!
//! Sign convention: a branch current `i` is the current flowing from terminal
//! `a` through the element to terminal `b`. The voltage is `v = v_a − v_b`.
//! For a source that delivers power, `i` is negative, so the delivered power
//! is `−v · i`.
//!
//! Terms: PH-07-006, PH-07-007, PH-07-013, PH-07-014, PH-07-015, PH-07-066

use echo_core::units::{ElectricCurrent, Time};

use super::complex::Complex;
use super::linalg::Matrix;
use super::{Capacitance, CircuitError, Inductance, Resistance, Voltage};

/// Maximum number of diode-state corrections within one time step.
const MAX_STATE_ITERATIONS: usize = 20;

/// A source waveform: voltage as a function of time (SI).
///
/// Terms: PH-07-013
pub type Waveform = Box<dyn Fn(Time<f64>) -> Voltage<f64>>;

/// Complex amplitude of a sinusoidal source, `re + j·im` (SI volts, peak).
///
/// Terms: PH-07-066
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Phasor {
    /// Real part.
    pub re: Voltage<f64>,
    /// Imaginary part.
    pub im: Voltage<f64>,
}

impl Phasor {
    /// Zero amplitude.
    pub const ZERO: Self = Self {
        re: Voltage::new(0.0),
        im: Voltage::new(0.0),
    };

    fn complex(self) -> Complex {
        Complex::new(self.re.value(), self.im.value())
    }
}

struct Resistor {
    a: usize,
    b: usize,
    g: f64,
}

struct CapacitorEl {
    a: usize,
    b: usize,
    c: f64,
}

struct SourceEl {
    a: usize,
    b: usize,
    waveform: Option<Waveform>,
    phasor: Complex,
}

struct DiodeEl {
    anode: usize,
    cathode: usize,
    g_on: f64,
    g_off: f64,
}

/// A lumped circuit. Node 0 is ground; nodes `1..=nodes` are the unknowns.
///
/// Terms: PH-07-006, PH-07-013
pub struct Circuit {
    nodes: usize,
    resistors: Vec<Resistor>,
    capacitors: Vec<CapacitorEl>,
    /// Symmetric inductance matrix `L[k][j]` (H); the diagonal is self-inductance.
    lmat: Vec<Vec<f64>>,
    /// Terminal pairs of the inductors (`a`, `b`).
    inductor_nodes: Vec<(usize, usize)>,
    sources: Vec<SourceEl>,
    diodes: Vec<DiodeEl>,
}

impl Circuit {
    /// Creates a circuit with `nodes` non-ground nodes (ids `1..=nodes`).
    ///
    /// Terms: PH-07-006
    #[must_use]
    pub fn new(nodes: usize) -> Self {
        Self {
            nodes,
            resistors: Vec::new(),
            capacitors: Vec::new(),
            lmat: Vec::new(),
            inductor_nodes: Vec::new(),
            sources: Vec::new(),
            diodes: Vec::new(),
        }
    }

    fn check_node(&self, n: usize) -> Result<(), CircuitError> {
        if n <= self.nodes {
            Ok(())
        } else {
            Err(CircuitError::InvalidParameter("node id"))
        }
    }

    /// Adds a resistor between nodes `a` and `b`.
    ///
    /// Terms: PH-07-007
    pub fn add_resistor(&mut self, a: usize, b: usize, r: Resistance) -> Result<(), CircuitError> {
        self.check_node(a)?;
        self.check_node(b)?;
        let r = r.value();
        if !(r > 0.0 && r.is_finite()) {
            return Err(CircuitError::InvalidParameter(
                "resistance must be positive",
            ));
        }
        self.resistors.push(Resistor { a, b, g: 1.0 / r });
        Ok(())
    }

    /// Adds a capacitor between nodes `a` and `b`.
    ///
    /// Terms: PH-07-066
    pub fn add_capacitor(
        &mut self,
        a: usize,
        b: usize,
        c: Capacitance,
    ) -> Result<(), CircuitError> {
        self.check_node(a)?;
        self.check_node(b)?;
        let c = c.value();
        if !(c > 0.0 && c.is_finite()) {
            return Err(CircuitError::InvalidParameter(
                "capacitance must be positive",
            ));
        }
        self.capacitors.push(CapacitorEl { a, b, c });
        Ok(())
    }

    /// Adds an inductor between nodes `a` and `b`. Returns its index.
    ///
    /// Terms: PH-07-014
    pub fn add_inductor(
        &mut self,
        a: usize,
        b: usize,
        l: Inductance,
    ) -> Result<usize, CircuitError> {
        self.check_node(a)?;
        self.check_node(b)?;
        let l = l.value();
        if !(l > 0.0 && l.is_finite()) {
            return Err(CircuitError::InvalidParameter(
                "inductance must be positive",
            ));
        }
        let k = self.inductor_nodes.len();
        for row in &mut self.lmat {
            row.push(0.0);
        }
        self.lmat.push(vec![0.0; k + 1]);
        self.lmat[k][k] = l;
        self.inductor_nodes.push((a, b));
        Ok(k)
    }

    /// Sets the mutual inductance `M` between inductors `k` and `j`.
    ///
    /// Fails when `|M| > √(L_k L_j)`, which would give a coupling coefficient above 1.
    ///
    /// Terms: PH-07-015
    pub fn couple(&mut self, k: usize, j: usize, m: Inductance) -> Result<(), CircuitError> {
        let count = self.inductor_nodes.len();
        if k >= count || j >= count || k == j {
            return Err(CircuitError::InvalidParameter("inductor pair"));
        }
        let m = m.value();
        if !m.is_finite() || m.abs() > (self.lmat[k][k] * self.lmat[j][j]).sqrt() * (1.0 + 1e-12) {
            return Err(CircuitError::OutOfRange("coupling coefficient above 1"));
        }
        self.lmat[k][j] = m;
        self.lmat[j][k] = m;
        Ok(())
    }

    /// Adds an ideal voltage source (`v_a − v_b = waveform(t)` for transient, and
    /// `phasor` for AC). Returns its index.
    ///
    /// Terms: PH-07-013
    pub fn add_voltage_source(
        &mut self,
        a: usize,
        b: usize,
        waveform: Option<Waveform>,
        phasor: Phasor,
    ) -> Result<usize, CircuitError> {
        self.check_node(a)?;
        self.check_node(b)?;
        self.sources.push(SourceEl {
            a,
            b,
            waveform,
            phasor: phasor.complex(),
        });
        Ok(self.sources.len() - 1)
    }

    /// Adds an ideal diode: conducts with `r_on` when the anode is above the
    /// cathode, and blocks with `r_off` otherwise. A two-state model; it has no
    /// forward knee.
    ///
    /// Terms: PH-07-006
    pub fn add_diode(
        &mut self,
        anode: usize,
        cathode: usize,
        r_on: Resistance,
        r_off: Resistance,
    ) -> Result<(), CircuitError> {
        self.check_node(anode)?;
        self.check_node(cathode)?;
        let (on, off) = (r_on.value(), r_off.value());
        if !(on > 0.0 && off > on && off.is_finite()) {
            return Err(CircuitError::InvalidParameter(
                "diode resistances must satisfy 0 < r_on < r_off",
            ));
        }
        self.diodes.push(DiodeEl {
            anode,
            cathode,
            g_on: 1.0 / on,
            g_off: 1.0 / off,
        });
        Ok(())
    }

    /// Number of inductors.
    #[must_use]
    pub fn inductor_count(&self) -> usize {
        self.inductor_nodes.len()
    }

    /// Number of capacitors.
    #[must_use]
    pub fn capacitor_count(&self) -> usize {
        self.capacitors.len()
    }

    /// Number of non-ground nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes
    }

    fn unknowns(&self) -> usize {
        self.nodes + self.inductor_nodes.len() + self.sources.len()
    }
}

/// Stamps an admittance `y` between nodes `a` and `b` (ground is skipped).
fn stamp_admittance(m: &mut Matrix, a: usize, b: usize, y: Complex) {
    if a != 0 {
        m.add(a - 1, a - 1, y);
    }
    if b != 0 {
        m.add(b - 1, b - 1, y);
    }
    if a != 0 && b != 0 {
        m.add(a - 1, b - 1, -y);
        m.add(b - 1, a - 1, -y);
    }
}

/// Adds `v` to a node row and column pair, ignoring ground.
fn stamp_node_branch(m: &mut Matrix, a: usize, b: usize, col: usize, value: f64) {
    // Node rows: branch current `i` leaves `a` and enters `b`.
    if a != 0 {
        m.add(a - 1, col, Complex::real(value));
    }
    if b != 0 {
        m.add(b - 1, col, Complex::real(-value));
    }
    // Branch row: v_a − v_b contributes to the branch equation.
    if a != 0 {
        m.add(col, a - 1, Complex::real(value));
    }
    if b != 0 {
        m.add(col, b - 1, Complex::real(-value));
    }
}

fn node_value(v: &[f64], n: usize) -> f64 {
    if n == 0 { 0.0 } else { v[n - 1] }
}

/// Time-domain state of a circuit, advanced by the trapezoidal rule.
///
/// Terms: PH-07-013, PH-07-014, PH-07-066
pub struct Transient<'c> {
    circuit: &'c Circuit,
    h: f64,
    time: f64,
    node_v: Vec<f64>,
    inductor_i: Vec<f64>,
    capacitor_i: Vec<f64>,
    source_i: Vec<f64>,
    diode_on: Vec<bool>,
}

impl<'c> Transient<'c> {
    /// Creates the state at `t = 0` from the initial node voltages, inductor
    /// currents and capacitor currents. The initial node voltages must be
    /// consistent with the initial capacitor voltages and inductor currents.
    ///
    /// Terms: PH-07-066
    pub fn new(
        circuit: &'c Circuit,
        dt: Time<f64>,
        node_voltages: &[Voltage<f64>],
        inductor_currents: &[ElectricCurrent<f64>],
        capacitor_currents: &[ElectricCurrent<f64>],
    ) -> Result<Self, CircuitError> {
        let h = dt.value();
        if !(h > 0.0 && h.is_finite()) {
            return Err(CircuitError::InvalidParameter("time step must be positive"));
        }
        if node_voltages.len() != circuit.nodes
            || inductor_currents.len() != circuit.inductor_nodes.len()
            || capacitor_currents.len() != circuit.capacitors.len()
        {
            return Err(CircuitError::InvalidParameter("initial state length"));
        }
        Ok(Self {
            circuit,
            h,
            time: 0.0,
            node_v: node_voltages.iter().map(|v| v.value()).collect(),
            inductor_i: inductor_currents.iter().map(|i| i.value()).collect(),
            capacitor_i: capacitor_currents.iter().map(|i| i.value()).collect(),
            source_i: vec![0.0; circuit.sources.len()],
            diode_on: vec![false; circuit.diodes.len()],
        })
    }

    /// Current time.
    #[must_use]
    pub fn time(&self) -> Time<f64> {
        Time::new(self.time)
    }

    /// Voltage at node `n` (ground is 0).
    #[must_use]
    pub fn node_voltage(&self, n: usize) -> Voltage<f64> {
        Voltage::new(node_value(&self.node_v, n))
    }

    /// Current through inductor `k` (from `a` to `b`).
    #[must_use]
    pub fn inductor_current(&self, k: usize) -> ElectricCurrent<f64> {
        ElectricCurrent::new(self.inductor_i[k])
    }

    /// Current through capacitor `k` (from `a` to `b`).
    #[must_use]
    pub fn capacitor_current(&self, k: usize) -> ElectricCurrent<f64> {
        ElectricCurrent::new(self.capacitor_i[k])
    }

    /// Voltage across capacitor `k`.
    #[must_use]
    pub fn capacitor_voltage(&self, k: usize) -> Voltage<f64> {
        let c = &self.circuit.capacitors[k];
        Voltage::new(node_value(&self.node_v, c.a) - node_value(&self.node_v, c.b))
    }

    /// Voltage across inductor `k`.
    #[must_use]
    pub fn inductor_voltage(&self, k: usize) -> Voltage<f64> {
        let (a, b) = self.circuit.inductor_nodes[k];
        Voltage::new(node_value(&self.node_v, a) - node_value(&self.node_v, b))
    }

    /// Current delivered into the circuit by source `s` (`−i` in the branch convention).
    #[must_use]
    pub fn source_delivered_current(&self, s: usize) -> ElectricCurrent<f64> {
        ElectricCurrent::new(-self.source_i[s])
    }

    /// Voltage across source `s`.
    #[must_use]
    pub fn source_voltage(&self, s: usize) -> Voltage<f64> {
        let src = &self.circuit.sources[s];
        Voltage::new(node_value(&self.node_v, src.a) - node_value(&self.node_v, src.b))
    }

    /// Advances one step of length `dt`.
    ///
    /// Diode states are corrected by repeating the solve until the on/off
    /// states agree with the solution.
    ///
    /// Terms: PH-07-066
    pub fn step(&mut self) -> Result<(), CircuitError> {
        let t_new = self.time + self.h;
        let mut on = self.diode_on.clone();
        for _ in 0..MAX_STATE_ITERATIONS {
            let x = self.solve(t_new, &on)?;
            let nn = self.circuit.nodes;
            let new_on: Vec<bool> = self
                .circuit
                .diodes
                .iter()
                .map(|d| node_value(&x[..nn], d.anode) - node_value(&x[..nn], d.cathode) > 0.0)
                .collect();
            if new_on == on {
                self.commit(&x, t_new, on);
                return Ok(());
            }
            on = new_on;
        }
        Err(CircuitError::NoConvergence)
    }

    fn commit(&mut self, x: &[f64], t_new: f64, on: Vec<bool>) {
        let nn = self.circuit.nodes;
        let nl = self.circuit.inductor_nodes.len();
        let h = self.h;
        let new_v = x[..nn].to_vec();
        // Trapezoidal capacitor current: i_new = (2C/h)(v_new − v_old) − i_old.
        for (k, c) in self.circuit.capacitors.iter().enumerate() {
            let dv = (node_value(&new_v, c.a) - node_value(&new_v, c.b))
                - (node_value(&self.node_v, c.a) - node_value(&self.node_v, c.b));
            self.capacitor_i[k] = 2.0 * c.c / h * dv - self.capacitor_i[k];
        }
        self.node_v = new_v;
        self.inductor_i = x[nn..nn + nl].to_vec();
        self.source_i = x[nn + nl..].to_vec();
        self.diode_on = on;
        self.time = t_new;
    }

    /// Builds and solves the trapezoidal companion system at `t_new`.
    fn solve(&self, t_new: f64, on: &[bool]) -> Result<Vec<f64>, CircuitError> {
        let c = self.circuit;
        let nn = c.nodes;
        let nl = c.inductor_nodes.len();
        let m = c.unknowns();
        let mut a = Matrix::zeros(m);
        let mut rhs = vec![Complex::ZERO; m];
        let h = self.h;

        for r in &c.resistors {
            stamp_admittance(&mut a, r.a, r.b, Complex::real(r.g));
        }
        for (d, &state) in c.diodes.iter().zip(on) {
            let g = if state { d.g_on } else { d.g_off };
            stamp_admittance(&mut a, d.anode, d.cathode, Complex::real(g));
        }
        for (k, cap) in c.capacitors.iter().enumerate() {
            let gc = 2.0 * cap.c / h;
            let v_old = node_value(&self.node_v, cap.a) - node_value(&self.node_v, cap.b);
            let ieq = gc * v_old + self.capacitor_i[k];
            stamp_admittance(&mut a, cap.a, cap.b, Complex::real(gc));
            if cap.a != 0 {
                rhs[cap.a - 1] = rhs[cap.a - 1] + Complex::real(ieq);
            }
            if cap.b != 0 {
                rhs[cap.b - 1] = rhs[cap.b - 1] - Complex::real(ieq);
            }
        }
        for (k, &(na, nb)) in c.inductor_nodes.iter().enumerate() {
            let row = nn + k;
            stamp_node_branch(&mut a, na, nb, row, 1.0);
            let mut rhs_k = -(node_value(&self.node_v, na) - node_value(&self.node_v, nb));
            for (j, (lkj, ij)) in c.lmat[k].iter().zip(&self.inductor_i).enumerate() {
                let coef = 2.0 * lkj / h;
                a.add(row, nn + j, Complex::real(-coef));
                rhs_k -= coef * ij;
            }
            rhs[row] = Complex::real(rhs_k);
        }
        for (s, src) in c.sources.iter().enumerate() {
            let row = nn + nl + s;
            stamp_node_branch(&mut a, src.a, src.b, row, 1.0);
            let value = match &src.waveform {
                Some(w) => w(Time::new(t_new)).value(),
                None => 0.0,
            };
            rhs[row] = Complex::real(value);
        }
        let x = a.solve(rhs)?;
        Ok(x.into_iter().map(|z| z.re).collect())
    }
}

/// Steady-state phasor solution at one angular frequency.
///
/// Terms: PH-07-066
#[derive(Debug, Clone)]
pub struct AcSolution {
    node_v: Vec<Complex>,
    inductor_i: Vec<Complex>,
    source_i: Vec<Complex>,
}

impl AcSolution {
    /// Complex voltage at node `n` as `(re, im)` in volts. Ground is zero.
    #[must_use]
    pub fn node_voltage(&self, n: usize) -> (Voltage<f64>, Voltage<f64>) {
        if n == 0 {
            return (Voltage::new(0.0), Voltage::new(0.0));
        }
        (
            Voltage::new(self.node_v[n - 1].re),
            Voltage::new(self.node_v[n - 1].im),
        )
    }

    /// Magnitude of the complex voltage at node `n` (V).
    #[must_use]
    pub fn node_voltage_abs(&self, n: usize) -> Voltage<f64> {
        if n == 0 {
            Voltage::new(0.0)
        } else {
            Voltage::new(self.node_v[n - 1].abs())
        }
    }

    /// Magnitude of the complex current through inductor `k` (A).
    #[must_use]
    pub fn inductor_current_abs(&self, k: usize) -> ElectricCurrent<f64> {
        ElectricCurrent::new(self.inductor_i[k].abs())
    }

    /// Magnitude of the complex current through source `s` (A).
    #[must_use]
    pub fn source_current_abs(&self, s: usize) -> ElectricCurrent<f64> {
        ElectricCurrent::new(self.source_i[s].abs())
    }
}

/// Solves the circuit in phasor form at angular frequency `omega` (rad s⁻¹).
/// Sources contribute their [`Phasor`]; diodes are not allowed in AC.
///
/// Terms: PH-07-066, PH-07-015
pub fn solve_ac(circuit: &Circuit, omega: f64) -> Result<AcSolution, CircuitError> {
    if !(omega > 0.0 && omega.is_finite()) {
        return Err(CircuitError::InvalidParameter(
            "angular frequency must be positive",
        ));
    }
    if !circuit.diodes.is_empty() {
        return Err(CircuitError::OutOfRange(
            "diodes are not linear; no AC solution",
        ));
    }
    let nn = circuit.nodes;
    let nl = circuit.inductor_nodes.len();
    let m = circuit.unknowns();
    let mut a = Matrix::zeros(m);
    let mut rhs = vec![Complex::ZERO; m];
    let jw = Complex::new(0.0, omega);

    for r in &circuit.resistors {
        stamp_admittance(&mut a, r.a, r.b, Complex::real(r.g));
    }
    for cap in &circuit.capacitors {
        stamp_admittance(&mut a, cap.a, cap.b, jw.scale(cap.c));
    }
    for (k, &(na, nb)) in circuit.inductor_nodes.iter().enumerate() {
        let row = nn + k;
        stamp_node_branch(&mut a, na, nb, row, 1.0);
        for (j, lkj) in circuit.lmat[k].iter().enumerate() {
            a.add(row, nn + j, -(jw.scale(*lkj)));
        }
    }
    for (s, src) in circuit.sources.iter().enumerate() {
        let row = nn + nl + s;
        stamp_node_branch(&mut a, src.a, src.b, row, 1.0);
        rhs[row] = src.phasor;
    }
    let x = a.solve(rhs)?;
    Ok(AcSolution {
        node_v: x[..nn].to_vec(),
        inductor_i: x[nn..nn + nl].to_vec(),
        source_i: x[nn + nl..].to_vec(),
    })
}
