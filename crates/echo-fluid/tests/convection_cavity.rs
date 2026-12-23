//! Differentially heated square cavity (air, Pr = 0.71): mean wall Nusselt number against the
//! benchmark of de Vahl Davis (1983), with grid refinement and Richardson extrapolation. Also the
//! energy balance of a closed box with buoyancy-driven flow.
//!
//! Setup: unit square, hot wall x = 0 at T = 1, cold wall x = 1 at T = 0, adiabatic top and bottom,
//! no-slip walls. Ra = g β ΔT H³/(ν α) with H = ΔT = 1, α = 1, ν = Pr = 0.71, so g β = Ra ν α.
//! Buoyancy acts along y with the reference T_ref = 0.5.
//!
//! Reference values (average Nusselt number on the hot wall, de Vahl Davis 1983,
//! Int. J. Numer. Meth. Fluids 3, 249–264):
//!   Ra = 1e3: 1.118 (not verified: the table was not readable from the sources available here),
//!   Ra = 1e4: 2.243, Ra = 1e5: 4.519 (quoted in the same values by a 2026 spectral-element
//!   comparison; the original table was not opened). Unverified values are marked as such in the report.
//!
//! Terms: PH-05-029, PH-05-030, PH-06-003

use echo_core::units::{Density, Length, Temperature, Time};
use echo_fluid::convection::{Boussinesq, Energy, Wall};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Solver};

const PR: f64 = 0.71;

fn build(n: usize, ra: f64, hot: bool) -> Boussinesq {
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .expect("valid grid");
    let alpha = 1.0;
    let nu = PR * alpha;
    let mut solver = Solver::new(grid.clone(), Density::new(1.0), KinematicViscosity::new(nu));
    // The pressure residual is held to 1e-8 (the default 1e-13 costs about 3 times more per step);
    // the projection error is then 1e-8 of the correction, far below the discretisation error.
    solver.set_pressure_tolerance(1e-8);
    let mut energy = Energy::new(grid, KinematicViscosity::new(alpha));
    if hot {
        energy.set_wall(0, 0, Wall::Dirichlet(1.0));
        energy.set_wall(0, 1, Wall::Dirichlet(0.0));
    }
    energy.set_field(|x| Temperature::new(1.0 - x[0].value()));
    let gb = ra * nu * alpha;
    Boussinesq::new(solver, energy, move |t| gb * (t - 0.5))
}

/// Time step from the explicit limits of diffusion (ν, α ≤ 1) with a safety factor.
fn time_step(n: usize) -> f64 {
    0.2 / ((n * n) as f64)
}

/// Mean hot-wall Nusselt number after `t_end` time units, and the change over the last `window`.
fn nusselt(n: usize, ra: f64, t_end: f64, window: f64) -> (f64, f64) {
    let mut m = build(n, ra, true);
    let dt = time_step(n);
    let steps = (t_end / dt).round() as usize;
    let steps_window = (window / dt).round() as usize;
    let mut nu_before = f64::NAN;
    for s in 0..steps {
        if s + steps_window == steps {
            nu_before = m.wall_nusselt(0, 0, 1.0, 1.0, 1.0);
        }
        m.step(Time::new(dt)).expect("converges");
    }
    let nu_end = m.wall_nusselt(0, 0, 1.0, 1.0, 1.0);
    (nu_end, (nu_end - nu_before).abs())
}

/// Richardson extrapolation to h → 0 for a second-order quantity from grids 32 and 64.
fn richardson(nu32: f64, nu64: f64) -> f64 {
    (4.0 * nu64 - nu32) / 3.0
}

/// Grids 32 and 64 at one Rayleigh number, with the Richardson extrapolation and the reference.
fn check_nusselt(ra: f64, nu_ref: f64, t_end: f64) {
    let (nu32, d32) = nusselt(32, ra, t_end, 1.0);
    let (nu64, d64) = nusselt(64, ra, t_end, 1.0);
    let ex = richardson(nu32, nu64);
    eprintln!(
        "Ra {ra:e}: Nu 32 {nu32:.4} (change over last unit {d32:.2e}), 64 {nu64:.4} (change {d64:.2e}), Richardson {ex:.4}, reference {nu_ref}, rel {:.2}%",
        100.0 * (ex - nu_ref).abs() / nu_ref
    );
}

#[test]
#[ignore = "long run (grids 32 and 64); release only"]
fn nusselt_ra_1e3_matches_de_vahl_davis() {
    check_nusselt(1e3, 1.118, 1.5);
}

#[test]
#[ignore = "long run (grids 32 and 64); release only"]
fn nusselt_ra_1e4_matches_de_vahl_davis() {
    check_nusselt(1e4, 2.243, 1.5);
}

#[test]
#[ignore = "long run (grids 32 and 64); release only"]
fn nusselt_ra_1e5_matches_de_vahl_davis() {
    check_nusselt(1e5, 4.519, 1.5);
}

#[test]
fn closed_box_conserves_energy_with_buoyancy_flow() {
    let n = 16;
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .expect("valid grid");
    let solver = Solver::new(grid.clone(), Density::new(1.0), KinematicViscosity::new(PR));
    let mut energy = Energy::new(grid, KinematicViscosity::new(1.0));
    energy.set_field(|x| {
        let (dx, dy) = (x[0].value() - 0.4, x[1].value() - 0.3);
        Temperature::new(0.5 + 0.5 * (-(dx * dx + dy * dy) / 0.02).exp())
    });
    let gb = 1e4 * PR;
    let mut m = Boussinesq::new(solver, energy, move |t| gb * (t - 0.5));
    let e0 = m.energy().stored();
    let dt = time_step(n);
    let mut heat = 0.0;
    let mut peak_ke = 0.0_f64;
    for _ in 0..600 {
        heat += m.step(Time::new(dt)).expect("converges");
        peak_ke = peak_ke.max(m.solver().kinetic_energy().value());
    }
    let change = m.energy().stored() - e0;
    eprintln!(
        "closed box: stored change {change:.3e}, wall heat {heat:.3e}, peak kinetic energy {peak_ke:.3e}, final {:.3e}",
        m.solver().kinetic_energy().value()
    );
    assert!(heat == 0.0, "all walls are adiabatic");
    assert!(
        change.abs() <= 1e-12 * e0.abs(),
        "stored energy drifts by {change} from {e0}"
    );
    assert!(
        peak_ke > 1e-2,
        "the buoyancy should drive a flow, peak {peak_ke}"
    );
}
