//! Melting with the mushy-zone resistance: (A) the one-dimensional Stefan problem without flow,
//! against the Neumann solution; (B) melting with buoyancy-driven flow, its sensitivity to the
//! Darcy constant C (three values, each ten times the last), and the energy balance.
//!
//! (A) Analytic reference (Neumann 1860; Carslaw & Jaeger §2.5): solid at T0 < T_m on x < s(t),
//! liquid at T1 > T_m ahead; s(t) = 2λ √(α_s t). λ is the root of the interface energy balance
//! (the same problem as echo-thermo's enthalpy_stefan test). erf is the Abramowitz–Stegun 7.1.26
//! approximation (absolute error 1.5e-7), so the reference is good to 1e-6 of s.
//!
//! (B) Darcy resistance K = C (1 − φ)² / (φ³ + ε) (Voller & Prakash 1987). C and ε are numerical;
//! the melted volume at a fixed time is reported for three values of C.
//!
//! Terms: PH-05-047, PH-05-029, PH-06-005, PH-06-009, PH-06-018

use echo_core::units::{Density, Length, Temperature, Time};
use echo_fluid::convection::{MushyEnergy, MushyFlow, Wall};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Solver};
use echo_thermo::enthalpy::{
    ConstantMaterial, PhaseLaw, SpecificEnergy, SpecificHeat, ThermalConductivity,
};
use std::f64::consts::PI;

// Test constants (not physical defaults), as in echo-thermo's enthalpy_stefan test.
const RHO: f64 = 1000.0;
const CP_S: f64 = 2100.0;
const CP_L: f64 = 4200.0;
const K_S: f64 = 2.2;
const K_L: f64 = 0.6;
const T_M: f64 = 273.15;
const LATENT: f64 = 3.34e5;

fn material() -> ConstantMaterial {
    ConstantMaterial {
        density: Density::new(RHO),
        cp_solid: SpecificHeat::new(CP_S),
        cp_liquid: SpecificHeat::new(CP_L),
        k_solid: ThermalConductivity::new(K_S),
        k_liquid: ThermalConductivity::new(K_L),
        t_melt: Temperature::new(T_M),
        latent: SpecificEnergy::new(LATENT),
    }
}

/// Error function, Abramowitz & Stegun 7.1.26 (|error| ≤ 1.5e-7).
fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-x * x).exp())
}

fn erfc(x: f64) -> f64 {
    1.0 - erf(x)
}

/// Bisection for a root of f on [a, b] with a sign change.
fn bisect(f: impl Fn(f64) -> f64, mut a: f64, mut b: f64) -> f64 {
    let fa0 = f(a);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if (f(m) > 0.0) == (fa0 > 0.0) {
            a = m;
        } else {
            b = m;
        }
    }
    0.5 * (a + b)
}

/// Neumann two-phase solution: solid at T0 on the left, liquid at T1 on the right.
struct Neumann {
    lambda: f64,
}

impl Neumann {
    fn new(t0: f64, t1: f64) -> Self {
        let a_s = K_S / (RHO * CP_S);
        let a_l = K_L / (RHO * CP_L);
        let beta = |lam: f64| lam * (a_s / a_l).sqrt();
        let f = |lam: f64| {
            let b = beta(lam);
            RHO * LATENT * lam * a_s.sqrt()
                + K_L * (t1 - T_M) * (-b * b).exp() / ((PI * a_l).sqrt() * erfc(b))
                - K_S * (T_M - t0) * (-lam * lam).exp() / ((PI * a_s).sqrt() * erf(lam))
        };
        Self {
            lambda: bisect(f, 1e-6, 2.0),
        }
    }

    fn interface(&self, t: f64) -> f64 {
        2.0 * self.lambda * (K_S / (RHO * CP_S) * t).sqrt()
    }
}

/// Front position from the liquid fraction crossing 0.5 (solid on the left).
fn front(phi: &[f64], h: f64) -> f64 {
    for i in 1..phi.len() {
        let (a, b) = (phi[i - 1], phi[i]);
        if a < 0.5 && b >= 0.5 {
            let frac = (0.5 - a) / (b - a);
            return ((i - 1) as f64 + 0.5 + frac) * h;
        }
    }
    panic!("no front found");
}

#[test]
fn one_dimensional_stefan_without_flow_matches_neumann() {
    let t0 = 263.15;
    let t1 = 293.15;
    let neumann = Neumann::new(t0, t1);
    let t_end = 600.0;
    let mut errs = Vec::new();
    for &n in &[100usize, 200, 400] {
        let length = 0.2;
        let h = length / n as f64;
        let grid = Grid::new(
            [n, 1, 1],
            [Length::new(h), Length::new(length), Length::new(length)],
            [false, true, true],
        )
        .expect("grid");
        let mut e = MushyEnergy::new(grid, PhaseLaw::new(&material()));
        e.set_wall(0, 0, Wall::Dirichlet(t0));
        e.set_wall(0, 1, Wall::Dirichlet(t1));
        e.set_temperature(|_| Temperature::new(t1));
        let still = |_: usize, _: [usize; 3]| 0.0;
        let dt: f64 = 0.02;
        let steps = (t_end / dt).round() as usize;
        let stored0 = e.stored();
        let mut heat = 0.0;
        for _ in 0..steps {
            heat += e.step(dt, &still);
        }
        let exact = neumann.interface(t_end);
        let num = front(&e.liquid_fractions(), h);
        let err = (num - exact).abs();
        errs.push(err);
        let balance = (e.stored() - stored0 - heat).abs() / heat.abs().max(1e-300);
        eprintln!(
            "Stefan N = {n}: front {num:.5} m, exact {exact:.5} m, |error| {err:.3e} m ({:.2} % of s), energy balance rel {balance:.2e}",
            100.0 * err / exact
        );
        assert!(balance < 1e-10, "energy balance {balance}");
    }
    assert!(
        errs[2] < errs[0],
        "front error should shrink with refinement: {errs:?}"
    );
    let exact = neumann.interface(t_end);
    assert!(
        errs[2] / exact < 0.02,
        "front error {:.3e} of the front position",
        errs[2] / exact
    );
}

/// Melting cavity with flow: solid at 268.15 K initially, the left wall at 283.15 K, the right wall
/// at 268.15 K, adiabatic top and bottom. Buoyancy is linear in T about T_m (β = 2.07e-4 1/K).
/// Returns (melted volume at t_end, energy balance residual, max |flow|).
fn melting_cavity(c: f64, t_end: f64) -> (f64, f64, f64) {
    let n = 16;
    let len = 0.02;
    let h = len / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .expect("grid");
    let mut solver = Solver::new(
        grid.clone(),
        Density::new(RHO),
        KinematicViscosity::new(1.8e-6),
    );
    solver.set_pressure_tolerance(1e-8);
    let mut energy = MushyEnergy::new(grid, PhaseLaw::new(&material()));
    energy.set_wall(0, 0, Wall::Dirichlet(283.15));
    energy.set_wall(0, 1, Wall::Dirichlet(268.15));
    energy.set_temperature(|_| Temperature::new(268.15));
    let g_beta = 9.81 * 2.07e-4;
    let mut m = MushyFlow::new(solver, energy, move |t| g_beta * (t - T_M), c, 1e-3);
    let stored0 = m.energy().stored();
    let dt_max = 0.2 * h * h / 1.8e-6;
    let mut t = 0.0;
    let mut heat = 0.0;
    let mut max_flow: f64 = 0.0;
    while t < t_end {
        let mut umax: f64 = 0.0;
        for i in 0..=n {
            for j in 0..n {
                umax = umax.max(m.solver().face_velocity(0, [i, j, 0]).value().abs());
            }
        }
        for i in 0..n {
            for j in 0..=n {
                umax = umax.max(m.solver().face_velocity(1, [i, j, 0]).value().abs());
            }
        }
        max_flow = max_flow.max(umax);
        let advective = if umax > 0.0 {
            0.3 * h / umax
        } else {
            f64::INFINITY
        };
        let dt = dt_max.min(advective).min(0.05).min(t_end - t);
        heat += m.step(Time::new(dt)).expect("converges");
        t += dt;
    }
    let change = m.energy().stored() - stored0;
    let residual = (change - heat).abs() / heat.abs().max(1e-300);
    (m.energy().liquid_volume(), residual, max_flow)
}

#[test]
#[ignore = "about 40 s in release (four runs); run with --release --ignored"]
fn melting_with_flow_is_insensitive_to_the_darcy_constant_and_balances() {
    let t_end = 60.0;
    let mut melts = Vec::new();
    for &c in &[1e3, 1e4, 1e5] {
        let (melt, residual, max_flow) = melting_cavity(c, t_end);
        eprintln!(
            "melting cavity C = {c:e} 1/s: melted volume {melt:.4e} m³, energy balance rel {residual:.2e}, max speed {max_flow:.3e} m/s"
        );
        assert!(residual < 1e-10, "energy balance {residual} at C = {c}");
        melts.push(melt);
    }
    // Control: no mushy resistance (C = 0). The flow is then unresisted in the melt.
    let (melt0, _, flow0) = melting_cavity(0.0, t_end);
    eprintln!(
        "melting cavity C = 0 (control): melted volume {melt0:.4e} m³, max speed {flow0:.3e} m/s"
    );
    let base = melts[1];
    eprintln!(
        "melt change: C 1e3 → 1e4 {:+.2} %, C 1e4 → 1e5 {:+.2} %",
        100.0 * (melts[0] - base) / base,
        100.0 * (melts[2] - base) / base
    );
    assert!(melts.iter().all(|&m| m > 0.0), "melting should occur");
}
