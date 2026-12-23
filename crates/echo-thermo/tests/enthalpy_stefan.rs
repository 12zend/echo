//! Phase change in 1-D against the Neumann and Stefan analytic solutions.
//!
//! Terms: PH-06-002, PH-06-005, PH-06-009, PH-06-018
//!
//! The analytic solutions are built from error functions. Their similarity parameter λ is a root of a
//! transcendental equation, found by bisection in `common::bisect`. The test material is a set of constant test
//! values, not physical properties. It has different solid and liquid conductivities and diffusivities, and the
//! initial liquid temperature is not the melting point.

mod common;

use common::material::material;
use common::{bisect, erf, erfc};
use echo_core::units::{Length, Temperature, Time};
use echo_thermo::enthalpy::{Boundary, EnthalpySolver, Mesh};
use std::f64::consts::PI;

// Test constants (not physical defaults). Solid and liquid differ in every property.
const RHO: f64 = 1000.0;
const CP_S: f64 = 2100.0;
const CP_L: f64 = 4200.0;
const K_S: f64 = 2.2;
const K_L: f64 = 0.6;
const T_M: f64 = 273.15;
const LATENT: f64 = 3.34e5;

fn alpha_s() -> f64 {
    K_S / (RHO * CP_S)
}
fn alpha_l() -> f64 {
    K_L / (RHO * CP_L)
}

/// Two-phase Neumann problem.
/// Solid (x < s) at T0 < Tm on the left wall. Liquid (x > s) initially at T1 > Tm.
/// Solution: T_s = T0 + (Tm − T0) erf(x/(2√α_s t))/erf λ, T_l = T1 − (T1 − Tm) erfc(x/(2√α_l t))/erfc β,
/// with s = 2λ√(α_s t) and β = λ√(α_s/α_l). λ is the root of the interface energy balance.
struct Neumann {
    t0: f64,
    t1: f64,
    lambda: f64,
}

impl Neumann {
    fn new(t0: f64, t1: f64, latent: f64) -> Self {
        let a_s = alpha_s();
        let a_l = alpha_l();
        let beta = |lam: f64| lam * (a_s / a_l).sqrt();
        // Interface balance: ρL λ√α_s = k_s(Tm − T0) e^{−λ²}/(√(π α_s) erf λ) − k_l(T1 − Tm) e^{−β²}/(√(π α_l) erfc β)
        let f = |lam: f64| {
            let b = beta(lam);
            RHO * latent * lam * a_s.sqrt()
                + K_L * (t1 - T_M) * (-b * b).exp() / ((PI * a_l).sqrt() * erfc(b))
                - K_S * (T_M - t0) * (-lam * lam).exp() / ((PI * a_s).sqrt() * erf(lam))
        };
        let lambda = bisect(f, 1e-6, 2.0);
        Self { t0, t1, lambda }
    }

    /// Interface position at time t.
    fn interface(&self, t: f64) -> f64 {
        2.0 * self.lambda * (alpha_s() * t).sqrt()
    }

    fn temperature(&self, x: f64, t: f64) -> f64 {
        if x < self.interface(t) {
            self.t0 + (T_M - self.t0) * erf(x / (2.0 * (alpha_s() * t).sqrt())) / erf(self.lambda)
        } else {
            let beta = self.lambda * (alpha_s() / alpha_l()).sqrt();
            self.t1 - (self.t1 - T_M) * erfc(x / (2.0 * (alpha_l() * t).sqrt())) / erfc(beta)
        }
    }
}

/// Liquid fraction crossing (0.5) located by linear interpolation between cell centres.
/// `solid_on_left` is true when the solid is at small x.
fn front_position(phi: &[f64], h: f64, solid_on_left: bool) -> f64 {
    let n = phi.len();
    for i in 1..n {
        let (a, b) = (phi[i - 1], phi[i]);
        let crossed = if solid_on_left {
            a < 0.5 && b >= 0.5
        } else {
            a >= 0.5 && b < 0.5
        };
        if crossed {
            let frac = (0.5 - a) / (b - a);
            return ((i - 1) as f64 + 0.5 + frac) * h;
        }
    }
    panic!("no front found");
}

/// Runs the Neumann problem and returns (interface error, max temperature error) for an N-cell grid.
fn run_neumann(
    n: usize,
    latent: f64,
    t_end: f64,
    steps: usize,
    neumann: &Neumann,
) -> (f64, f64, f64) {
    let length = 0.2;
    let h = length / n as f64;
    let mut sides = [Boundary::Insulated; 6];
    sides[0] = Boundary::Temperature(Temperature::new(neumann.t0));
    sides[1] = Boundary::Temperature(Temperature::new(neumann.t1));
    let mesh = Mesh::cartesian([n, 1, 1], Length::new(h), sides);
    // The material is the same in both phases. Its phase is set by the initial enthalpy.
    let mat = material(RHO, CP_S, CP_L, K_S, K_L, T_M, latent);
    let initial = vec![Temperature::new(neumann.t1); n];
    let mut solver = EnthalpySolver::new(mesh, &[mat], &vec![0; n], &initial).unwrap();
    let dt = t_end / steps as f64;
    for _ in 0..steps {
        solver.step(Time::new(dt)).expect("step converges");
    }
    let phi: Vec<f64> = solver.liquid_fraction().iter().map(|x| x.value()).collect();
    let numeric_front = front_position(&phi, h, true);
    let exact_front = neumann.interface(t_end);
    let temps: Vec<f64> = solver.temperatures().iter().map(|t| t.value()).collect();
    let max_t_err = (0..n)
        .map(|i| {
            let x = (i as f64 + 0.5) * h;
            (temps[i] - neumann.temperature(x, t_end)).abs()
        })
        .fold(0.0, f64::max);
    (
        (numeric_front - exact_front).abs(),
        max_t_err,
        numeric_front,
    )
}

#[test]
fn two_phase_neumann_front_and_profile() {
    let neumann = Neumann::new(263.15, 293.15, LATENT);
    let t_end = 600.0;
    let steps = 6000; // time error is much smaller than the spatial error here
    let exact_front = neumann.interface(t_end);
    eprintln!(
        "Neumann: λ = {:.6}, exact front s = {:.6e} m",
        neumann.lambda, exact_front
    );
    let mut front_err = Vec::new();
    let mut temp_err = Vec::new();
    for &n in &[100usize, 200, 400] {
        let (fe, te, front) = run_neumann(n, LATENT, t_end, steps, &neumann);
        eprintln!(
            "Neumann: N = {n:4}, front = {front:.6e} m, |front error| = {fe:.3e} m ({:.3e} of s), max |T error| = {te:.3e} K",
            fe / exact_front
        );
        front_err.push(fe);
        temp_err.push(te);
    }
    // Grid refinement 100 → 400 is a factor of 4 in h.
    let order = (front_err[0] / front_err[2]).ln() / 4.0_f64.ln();
    eprintln!(
        "Neumann: front error ratio N=100→400 = {:.2}, empirical order = {:.2}",
        front_err[0] / front_err[2],
        order
    );
    assert!(
        front_err[2] < front_err[0],
        "front error must shrink with refinement: {front_err:?}"
    );
    assert!(
        front_err[2] / exact_front < 0.05,
        "finest front error {:.3e} relative",
        front_err[2] / exact_front
    );
    // ΔT = T1 − T0 = 30 K. The measured max error is spatial (order about 0.8), so the bound is 2 % of ΔT.
    assert!(
        temp_err[2] < 0.6,
        "finest max temperature error {:.3e} K",
        temp_err[2]
    );
}

/// Mutation check: the front must depend on the latent heat. Doubling L must give a clearly wrong front.
#[test]
fn doubling_latent_heat_is_detected() {
    let neumann = Neumann::new(263.15, 293.15, LATENT);
    let t_end = 600.0;
    let n = 400;
    let (good, _, _) = run_neumann(n, LATENT, t_end, 6000, &neumann);
    let (bad, _, _) = run_neumann(n, 2.0 * LATENT, t_end, 6000, &neumann);
    eprintln!("mutation: front error correct L = {good:.3e} m, doubled L = {bad:.3e} m");
    assert!(
        bad > 5.0 * good,
        "doubled latent heat should fail clearly: {bad:e} vs {good:e}"
    );
}

/// Energy balance over the whole Neumann run, including latent heat.
#[test]
fn neumann_energy_balance_is_exact() {
    let neumann = Neumann::new(263.15, 293.15, LATENT);
    let n = 200;
    let h = 0.2 / n as f64;
    let mut sides = [Boundary::Insulated; 6];
    sides[0] = Boundary::Temperature(Temperature::new(neumann.t0));
    sides[1] = Boundary::Temperature(Temperature::new(neumann.t1));
    let mesh = Mesh::cartesian([n, 1, 1], Length::new(h), sides);
    let mat = material(RHO, CP_S, CP_L, K_S, K_L, T_M, LATENT);
    let initial = vec![Temperature::new(neumann.t1); n];
    let mut solver = EnthalpySolver::new(mesh, &[mat], &vec![0; n], &initial).unwrap();
    let mut worst_residual = 0.0_f64;
    for _ in 0..600 {
        let r = solver.step(Time::new(1.0)).expect("step converges");
        worst_residual = worst_residual.max(r.relative_residual);
    }
    let change = solver.stored_energy_change().value();
    let supplied = solver.supplied_energy().value();
    let balance = (change - supplied).abs() / change.abs().max(supplied.abs());
    eprintln!(
        "Neumann energy: ΔE = {change:.6e} J, boundary supply = {supplied:.6e} J, relative mismatch = {balance:.3e}, worst Newton residual = {worst_residual:.3e}"
    );
    assert!(balance < 1e-10, "energy balance mismatch {balance:e}");
}

/// One-phase Stefan problem. The solid is at Tm, and the liquid grows from a wall held at Tb > Tm.
/// Solution: T_l = Tb − (Tb − Tm) erf(x/(2√α_l t))/erf λ, s = 2λ√(α_l t),
/// with λ e^{λ²} erf λ = c_l (Tb − Tm)/(L√π).
#[test]
fn one_phase_stefan_front_and_profile() {
    let (t_b, t_end) = (T_M + 10.0, 1000.0);
    let a_l = alpha_l();
    let ste_term = CP_L * (t_b - T_M) / (LATENT * PI.sqrt());
    let lambda = bisect(
        |lam| lam * (lam * lam).exp() * erf(lam) - ste_term,
        1e-9,
        2.0,
    );
    let exact_front = 2.0 * lambda * (a_l * t_end).sqrt();
    let exact_temp = |x: f64| {
        if x < exact_front {
            t_b - (t_b - T_M) * erf(x / (2.0 * (a_l * t_end).sqrt())) / erf(lambda)
        } else {
            T_M
        }
    };
    eprintln!("Stefan: λ = {lambda:.6}, exact front s = {exact_front:.6e} m");
    let mut errs = Vec::new();
    for &n in &[100usize, 200, 400] {
        let h = 0.2 / n as f64;
        let mut sides = [Boundary::Insulated; 6];
        sides[0] = Boundary::Temperature(Temperature::new(t_b));
        sides[1] = Boundary::Temperature(Temperature::new(T_M));
        let mesh = Mesh::cartesian([n, 1, 1], Length::new(h), sides);
        let mat = material(RHO, CP_S, CP_L, K_S, K_L, T_M, LATENT);
        // Solid at exactly Tm: the initial enthalpy sits at the solidus edge.
        let initial = vec![Temperature::new(T_M); n];
        let mut solver = EnthalpySolver::new(mesh, &[mat], &vec![0; n], &initial).unwrap();
        let steps = 10_000;
        for _ in 0..steps {
            solver
                .step(Time::new(t_end / steps as f64))
                .expect("step converges");
        }
        let phi: Vec<f64> = solver.liquid_fraction().iter().map(|x| x.value()).collect();
        let front = front_position(&phi, h, false);
        let temps: Vec<f64> = solver.temperatures().iter().map(|t| t.value()).collect();
        let max_t = (0..n)
            .map(|i| (temps[i] - exact_temp((i as f64 + 0.5) * h)).abs())
            .fold(0.0, f64::max);
        let front_err = (front - exact_front).abs();
        eprintln!(
            "Stefan: N = {n:4}, front = {front:.6e} m, |front error| = {front_err:.3e} m ({:.3e} of s), max |T error| = {max_t:.3e} K",
            front_err / exact_front
        );
        errs.push((front_err, max_t));
    }
    assert!(errs[2].0 < errs[0].0, "front error must shrink: {errs:?}");
    assert!(
        errs[2].0 / exact_front < 0.05,
        "finest front error {:.3e} relative",
        errs[2].0 / exact_front
    );
    assert!(
        errs[2].1 < 0.3,
        "finest max temperature error {:.3e} K",
        errs[2].1
    );
}
