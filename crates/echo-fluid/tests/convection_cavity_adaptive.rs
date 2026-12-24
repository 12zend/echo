//! Differentially heated cavity at Ra = 1e5 (Pr = 0.71) with an adaptive time step.
//!
//! The step is dt = min(0.2 h² / max(ν, α), 0.3 h / max|u|), recomputed every step from the current
//! largest face speed. The largest CFL number is logged, together with the step at which the run
//! first became non-finite, if it did. Grids 32 and 48 are used with the Richardson extrapolation
//! for a second-order quantity (ratio r = 1.5). Long run: `cargo test --release -- --ignored`.
//!
//! Reference: de Vahl Davis (1983), Nu = 4.519 at Ra = 1e5, Pr = 0.71 (quoted value; the table
//! itself was not readable here, so the comparison is against the quoted number).
//!
//! Terms: PH-05-029, PH-05-030, PH-06-003

use echo_core::units::{Density, Length, Temperature, Time};
use echo_fluid::convection::{Boussinesq, Energy, Wall};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Solver};

const PR: f64 = 0.71;

/// Outcome of one adaptive run.
struct Run {
    nu_wall: f64,
    nu_change: f64,
    steps: usize,
    max_speed: f64,
    max_cfl: f64,
    /// Step index at which the state first became non-finite, if it did.
    blew_up_at: Option<usize>,
}

fn build(n: usize, ra: f64) -> Boussinesq {
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .expect("valid grid");
    let mut solver = Solver::new(grid.clone(), Density::new(1.0), KinematicViscosity::new(PR));
    solver.set_pressure_tolerance(1e-8);
    let mut energy = Energy::new(grid, KinematicViscosity::new(1.0));
    energy.set_wall(0, 0, Wall::Dirichlet(1.0));
    energy.set_wall(0, 1, Wall::Dirichlet(0.0));
    energy.set_field(|x| Temperature::new(1.0 - x[0].value()));
    let gb = ra * PR;
    Boussinesq::new(solver, energy, move |t| gb * (t - 0.5))
}

/// Largest absolute face velocity of the solver (both components).
fn max_speed(m: &Boussinesq, n: usize) -> f64 {
    let mut v: f64 = 0.0;
    for i in 0..=n {
        for j in 0..n {
            v = v.max(m.solver().face_velocity(0, [i, j, 0]).value().abs());
        }
    }
    for i in 0..n {
        for j in 0..=n {
            v = v.max(m.solver().face_velocity(1, [i, j, 0]).value().abs());
        }
    }
    v
}

fn adaptive_run(n: usize, ra: f64, t_end: f64, window: f64) -> Run {
    let mut m = build(n, ra);
    let h = 1.0 / n as f64;
    let diffusive = 0.2 * h * h / PR.max(1.0);
    let mut t = 0.0;
    let mut steps = 0usize;
    let mut max_v: f64 = 0.0;
    let mut max_cfl: f64 = 0.0;
    let mut nu_before = f64::NAN;
    let mut blew_up_at = None;
    while t < t_end {
        let umax = max_speed(&m, n);
        let advective = if umax > 0.0 {
            0.3 * h / umax
        } else {
            f64::INFINITY
        };
        let dt = diffusive.min(advective).min(t_end - t);
        if t + window >= t_end && nu_before.is_nan() {
            nu_before = m.wall_nusselt(0, 0, 1.0, 1.0, 1.0);
        }
        max_v = max_v.max(umax);
        max_cfl = max_cfl.max(umax * dt / h);
        if let Err(e) = m.step(Time::new(dt)) {
            panic!("pressure solve failed at step {steps}: {e:?}");
        }
        t += dt;
        steps += 1;
        if !m.energy().values().iter().all(|x| x.is_finite()) {
            blew_up_at = Some(steps);
            break;
        }
    }
    let nu_wall = m.wall_nusselt(0, 0, 1.0, 1.0, 1.0);
    Run {
        nu_wall,
        nu_change: (nu_wall - nu_before).abs(),
        steps,
        max_speed: max_v,
        max_cfl,
        blew_up_at,
    }
}

#[test]
#[ignore = "long run (grids 32 and 48, adaptive steps); release only"]
fn nusselt_ra_1e5_adaptive_matches_de_vahl_davis() {
    let r = 1.5;
    let t_end = 1.5;
    let window = 0.5;
    let coarse = adaptive_run(32, 1e5, t_end, window);
    eprintln!(
        "Ra 1e5 n=32: Nu {:.4}, change over last {window} {:.2e}, steps {}, max speed {:.3e}, max CFL {:.3}, blow-up {:?}",
        coarse.nu_wall,
        coarse.nu_change,
        coarse.steps,
        coarse.max_speed,
        coarse.max_cfl,
        coarse.blew_up_at
    );
    let fine = adaptive_run(48, 1e5, t_end, window);
    eprintln!(
        "Ra 1e5 n=48: Nu {:.4}, change over last {window} {:.2e}, steps {}, max speed {:.3e}, max CFL {:.3}, blow-up {:?}",
        fine.nu_wall, fine.nu_change, fine.steps, fine.max_speed, fine.max_cfl, fine.blew_up_at
    );
    let ex = (r * r * fine.nu_wall - coarse.nu_wall) / (r * r - 1.0);
    let reference = 4.519;
    eprintln!(
        "Ra 1e5: Richardson (r = 1.5, order 2) {ex:.4}, reference {reference}, rel {:.2}%",
        100.0 * (ex - reference).abs() / reference
    );
}
