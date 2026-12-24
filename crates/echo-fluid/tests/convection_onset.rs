//! Onset of Rayleigh–Bénard convection: a layer heated from below between rigid isothermal walls.
//!
//! Analytic reference: for rigid–rigid isothermal boundaries the neutral curve has its minimum
//! Ra_c = 1707.76 at the horizontal wavenumber k ≈ 3.117 (Chandrasekhar 1961, §25; Sparrow et al.
//! 1964 for the exact neutral curve). The test box is periodic in x with L_x = 2, so its lowest
//! mode has k = π, which lies within a percent of the minimum. The critical Ra for this mode is
//! therefore within a fraction of a percent of 1707.76. Ra = 1500 must decay and Ra = 2000 must
//! grow, since both are well away from the critical value.
//!
//! Method: Ra = g β ΔT H³/(ν α) with H = ΔT = 1 and Pr = ν/α = 0.71. The growth rate σ of the
//! kinetic energy (E ∝ e^{2σt}) is fitted in the linear regime after the initial transient.
//!
//! Terms: PH-05-029, PH-05-030, PH-06-003

use std::f64::consts::PI;

use echo_core::units::{Density, Length, Temperature, Time};
use echo_fluid::convection::{Boussinesq, Energy, Wall};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Solver};

const PR: f64 = 0.71;

/// Growth rate σ of the kinetic energy at Rayleigh number `ra`.
fn growth_rate(ra: f64, t_end: f64, window: (f64, f64)) -> f64 {
    let (nx, ny) = (32usize, 16usize);
    let h = 1.0 / ny as f64;
    let grid = Grid::new(
        [nx, ny, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [true, false, true],
    )
    .expect("valid grid");
    let alpha = 1.0;
    let nu = PR * alpha;
    let solver = Solver::new(grid.clone(), Density::new(1.0), KinematicViscosity::new(nu));
    let mut energy = Energy::new(grid, KinematicViscosity::new(alpha));
    energy.set_wall(1, 0, Wall::Dirichlet(1.0));
    energy.set_wall(1, 1, Wall::Dirichlet(0.0));
    let lx = nx as f64 * h;
    let k = 2.0 * PI / lx;
    // Conduction profile plus a small perturbation of the lowest mode.
    energy.set_field(|x| {
        let (px, py) = (x[0].value(), x[1].value());
        Temperature::new(1.0 - py + 1e-4 * (k * px).cos() * (PI * py).sin())
    });
    // g β ΔT H³ / (ν α) = Ra, so g β = Ra ν α with ΔT = H = 1; buoyancy relative to T_ref = 0.5.
    let gb = ra * nu * alpha;
    let mut model = Boussinesq::new(solver, energy, move |t| gb * (t - 0.5));
    let dt = 5e-4;
    let steps = (t_end / dt) as usize;
    let mut times = Vec::new();
    let mut logs = Vec::new();
    for s in 0..steps {
        model.step(Time::new(dt)).expect("converges");
        if s % 100 == 0 {
            let ke = model.solver().kinetic_energy().value();
            times.push(s as f64 * dt);
            logs.push(ke.max(1e-300).ln());
        }
    }
    if std::env::var("ONSET_TRACE").is_ok() {
        for (t, l) in times.iter().zip(&logs).step_by(10) {
            eprintln!("trace Ra {ra}: t {t:.2} lnKE {l:.4}");
        }
    }
    // Least-squares slope of ln E over the window, so the growth rate σ = slope / 2.
    let pts: Vec<(f64, f64)> = times
        .iter()
        .zip(&logs)
        .filter(|(t, _)| **t >= window.0 && **t <= window.1)
        .map(|(t, l)| (*t, *l))
        .collect();
    let n = pts.len() as f64;
    let (sx, sy): (f64, f64) = pts.iter().fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
    let (mx, my) = (sx / n, sy / n);
    let num: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let den: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    0.5 * num / den
}

#[test]
#[ignore = "18 s in release, 138 s in debug; run with --release --ignored"]
fn ra_1500_decays_and_ra_2000_grows() {
    // The linear window is 2 ≤ t ≤ 3: at Ra 2000 the perturbation grows by e^4 there and saturates
    // near t = 5, so later windows measure the nonlinear state (σ ≈ 0).
    let s_low = growth_rate(1500.0, 3.0, (2.0, 3.0));
    let s_high = growth_rate(2000.0, 3.0, (2.0, 3.0));
    eprintln!("growth rate sigma: Ra 1500 {s_low:.4e}, Ra 2000 {s_high:.4e}");
    assert!(s_low < 0.0, "Ra 1500 should decay, sigma {s_low}");
    assert!(s_high > 0.0, "Ra 2000 should grow, sigma {s_high}");
}
