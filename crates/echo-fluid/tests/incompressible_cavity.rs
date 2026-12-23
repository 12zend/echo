//! Lid-driven square cavity (2-D, Re = 100 and 1000) against Ghia, Ghia & Shin (1982),
//! J. Comput. Phys. 48, 387–411, Tables I and II; and a transposition symmetry check.
//!
//! Reference values (unit square, lid speed U = 1 on y = 1, Re = U L / ν):
//! - Table I (u along x = 0.5): the Re = 1000 column is printed identically in
//!   Motif (arXiv:2610.08326, Table 8.16, "Ghia" column) and in a transcription of Table I
//!   (gist ivan-pi/3e9326d18a366ffe6a8e5bfda6353219). The Re = 100 column is from that
//!   transcription only (single source; not cross-checked).
//! - Table II (v along y = 0.5), Re = 1000: from Motif, Table 8.16, "Ghia" column only
//!   (single source; not cross-checked against the original paper).
//!
//! Terms: PH-05-027, PH-05-013, PH-05-026

use echo_core::units::{Density, Length, Time, Velocity};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Side, Solver, Walls};

/// Ghia Table I, Re = 1000: (y, u) at x = 0.5 (interior points only).
const GHIA_U_RE1000: [(f64, f64); 15] = [
    (0.9766, 0.65928),
    (0.9688, 0.57492),
    (0.9609, 0.51117),
    (0.9531, 0.46604),
    (0.8516, 0.33304),
    (0.7344, 0.18719),
    (0.6172, 0.05702),
    (0.5000, -0.06080),
    (0.4531, -0.10648),
    (0.2813, -0.27805),
    (0.1719, -0.38289),
    (0.1016, -0.29730),
    (0.0703, -0.22220),
    (0.0625, -0.20196),
    (0.0547, -0.18109),
];

/// Ghia Table I, Re = 100 (transcription only; see the module note).
const GHIA_U_RE100: [(f64, f64); 15] = [
    (0.9766, 0.84123),
    (0.9688, 0.78871),
    (0.9609, 0.73722),
    (0.9531, 0.68717),
    (0.8516, 0.23151),
    (0.7344, 0.00332),
    (0.6172, -0.13641),
    (0.5000, -0.20581),
    (0.4531, -0.21090),
    (0.2813, -0.15662),
    (0.1719, -0.10150),
    (0.1016, -0.06434),
    (0.0703, -0.04775),
    (0.0625, -0.04192),
    (0.0547, -0.03717),
];

/// Ghia Table II, Re = 1000: (x, v) at y = 0.5 (interior points only).
const GHIA_V_RE1000: [(f64, f64); 15] = [
    (0.9688, -0.21388),
    (0.9609, -0.27669),
    (0.9531, -0.33714),
    (0.9453, -0.39188),
    (0.9063, -0.51550),
    (0.8594, -0.42665),
    (0.8047, -0.31966),
    (0.5000, 0.02526),
    (0.2344, 0.32235),
    (0.2266, 0.33075),
    (0.1563, 0.37095),
    (0.0938, 0.32627),
    (0.0781, 0.30353),
    (0.0703, 0.29012),
    (0.0625, 0.27485),
];

fn cavity(n: usize, nu: f64) -> Solver {
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .expect("valid grid");
    let mut s = Solver::new(grid, Density::new(1.0), KinematicViscosity::new(nu));
    let mut walls = Walls::stationary();
    walls.set(
        1,
        Side::High,
        [Velocity::new(1.0), Velocity::new(0.0), Velocity::new(0.0)],
    );
    s.set_walls(walls);
    s
}

/// Advance to `t_max` or until the velocity changes by less than `tol` over one time unit.
/// Returns the solver and the time reached.
fn run_to_steady(s: &mut Solver, dt: f64, t_max: f64, tol: f64) -> f64 {
    let snapshot = |s: &Solver| -> Vec<f64> {
        let n = s.grid().cells_per_axis();
        let mut v = Vec::new();
        for c in 0..2 {
            let dims = [n[0] + usize::from(c == 0), n[1] + usize::from(c == 1)];
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    v.push(s.face_velocity(c, [i, j, 0]).value());
                }
            }
        }
        v
    };
    let per_unit = (1.0 / dt).round() as usize;
    let mut t = 0.0;
    while t < t_max - 1e-12 {
        let before = snapshot(s);
        for _ in 0..per_unit {
            s.step(Time::new(dt)).expect("pressure solve converges");
        }
        t += 1.0;
        let after = snapshot(s);
        let change = before
            .iter()
            .zip(&after)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        if change < tol {
            break;
        }
    }
    s.time().value()
}

/// u at the node y = j/n on x = 0.5 (average of the two adjacent cell-centred values).
fn u_at_node(s: &Solver, y: f64) -> f64 {
    let n = s.grid().cells_per_axis()[1];
    let j = (y * n as f64).round() as usize;
    let face = s.grid().cells_per_axis()[0] / 2; // x = 0.5 is the face with this index
    if j == 0 {
        return 0.0;
    }
    if j == n {
        return 1.0;
    }
    0.5 * (s.face_velocity(0, [face, j - 1, 0]).value() + s.face_velocity(0, [face, j, 0]).value())
}

/// v at the node x = i/n on y = 0.5 (average of the two adjacent cell-centred values).
fn v_at_node(s: &Solver, x: f64) -> f64 {
    let n = s.grid().cells_per_axis()[0];
    let i = (x * n as f64).round() as usize;
    let face = s.grid().cells_per_axis()[1] / 2;
    if i == 0 || i == n {
        return 0.0;
    }
    0.5 * (s.face_velocity(1, [i - 1, face, 0]).value() + s.face_velocity(1, [i, face, 0]).value())
}

fn compare(label: &str, s: &Solver, table: &[(f64, f64)], vertical: bool) -> f64 {
    let mut worst = 0.0_f64;
    for &(c, reference) in table {
        let num = if vertical {
            u_at_node(s, c)
        } else {
            v_at_node(s, c)
        };
        let e = (num - reference).abs();
        worst = worst.max(e);
        eprintln!(
            "{label} at {c:.4}: num {num:+.5} ghia {reference:+.5} diff {:+.2e}",
            num - reference
        );
    }
    worst
}

/// Tolerance on |u_num − u_Ghia| in units of the lid speed, fixed before the run.
/// Grid 128 uniform; the second-order central scheme on this grid is expected to be within a few percent.
const TOL: f64 = 0.03;

#[test]
#[ignore = "slow: about 15 min in the test profile; run with --ignored"]
fn cavity_re100_matches_ghia_table_i() {
    let mut s = cavity(128, 0.01);
    let t = run_to_steady(&mut s, 0.0012, 30.0, 1e-6);
    let worst = compare("Re100 u", &s, &GHIA_U_RE100, true);
    let (budget, largest) = closed_budget(&s, 128, 0.01);
    eprintln!(
        "Re100: t_reached {t}, worst |du| {worst:.4e}, closed budget {budget:.3e} (largest term {largest:.3e})"
    );
    assert!(worst < TOL, "Re=100 u-profile deviates by {worst}");
    assert!(
        budget.abs() < 1e-6 * largest,
        "closed budget does not balance: {budget}"
    );
}

#[test]
#[ignore = "slow: about 15 min in the test profile; run with --ignored"]
fn cavity_re1000_matches_ghia_tables_i_and_ii() {
    let mut s = cavity(128, 0.001);
    let t = run_to_steady(&mut s, 0.004, 100.0, 1e-6);
    let worst_u = compare("Re1000 u", &s, &GHIA_U_RE1000, true);
    let worst_v = compare("Re1000 v", &s, &GHIA_V_RE1000, false);
    let (budget, largest) = closed_budget(&s, 128, 0.001);
    eprintln!(
        "Re1000: t_reached {t}, worst |du| {worst_u:.4e}, worst |dv| {worst_v:.4e}, closed budget {budget:.3e} (largest term {largest:.3e}), max div {:.2e}",
        s.max_divergence().value()
    );
    assert!(
        worst_u < TOL && worst_v < TOL,
        "Re=1000 deviates: {worst_u} {worst_v}"
    );
    assert!(
        budget.abs() < 1e-6 * largest,
        "closed budget does not balance: {budget}"
    );
}

/// Closed x-momentum budget of the lid-driven cavity, summed over the interior columns i = 1..n-1
/// (the control volumes of the interior u-faces), at a steady state. Every term is evaluated
/// from the face values; the end columns are excluded, so the identity is exact by telescoping:
///   friction on the lid and bottom: Σ_i 2ν (U − u[i, n−1] − u[i, 0])
///   x-viscous ends:                 −ν Σ_j (u[1, j] + u[n−1, j])
///   x-advective ends:              −h Σ_j (u[n−1, j]² − u[1, j]²) / 4
///   pressure ends:                 −h Σ_j (φ[n−1, j] − φ[0, j])
/// The sum must vanish at steady state (ρ = 1). Returns the sum and the magnitude of the largest term.
fn closed_budget(s: &Solver, n: usize, nu: f64) -> (f64, f64) {
    let h = 1.0 / n as f64;
    let u = |i: usize, j: usize| s.face_velocity(0, [i, j, 0]).value();
    let p = |i: usize, j: usize| s.pressure([i, j, 0]).value();
    let mut friction = 0.0;
    for i in 1..n {
        friction += 2.0 * nu * (1.0 - u(i, n - 1) - u(i, 0));
    }
    let mut xvisc = 0.0;
    let mut xadv = 0.0;
    let mut press = 0.0;
    for j in 0..n {
        xvisc += -nu * (u(1, j) + u(n - 1, j));
        xadv += -h * (u(n - 1, j).powi(2) - u(1, j).powi(2)) / 4.0;
        press += -h * (p(n - 1, j) - p(0, j));
    }
    let total = friction + xvisc + xadv + press;
    let largest = [friction, xvisc, xadv, press]
        .iter()
        .fold(0.0_f64, |a, b| a.max(b.abs()));
    (total, largest)
}

#[test]
fn cavity_closed_momentum_budget_balances_at_steady_state() {
    // n = 32 converges quickly; the budget is a discrete identity, so the steady state is what matters.
    let n = 32;
    let nu = 0.01;
    let mut s = cavity(n, nu);
    let t = run_to_steady(&mut s, 0.005, 40.0, 1e-9);
    let (total, largest) = closed_budget(&s, n, nu);
    eprintln!("closed budget n={n}: t={t:.3}, residual {total:.3e} vs largest term {largest:.3e}");
    assert!(
        total.abs() < 1e-8 * largest,
        "budget does not close: {total}"
    );
}

#[test]
fn cavity_is_symmetric_under_transposition_of_axes() {
    // A: lid on y = 1 moving in +x. B: the same problem with x and y exchanged, so the lid is on
    // x = 1 moving in +y. Then u_B(i, j) = v_A(j, i) and v_B(i, j) = u_A(j, i).
    let n = 24;
    let nu = 0.01;
    let mut a = cavity(n, nu);
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .expect("valid grid");
    let mut b = Solver::new(grid, Density::new(1.0), KinematicViscosity::new(nu));
    let mut walls = Walls::stationary();
    walls.set(
        0,
        Side::High,
        [Velocity::new(0.0), Velocity::new(1.0), Velocity::new(0.0)],
    );
    b.set_walls(walls);
    for _ in 0..300 {
        a.step(Time::new(0.001)).expect("converges");
        b.step(Time::new(0.001)).expect("converges");
    }
    let mut worst = 0.0_f64;
    for i in 0..=n {
        for j in 0..n {
            // u_B at x-face i, y-cell j versus v_A at x-cell j, y-face i.
            let ub = b.face_velocity(0, [i, j, 0]).value();
            let va = a.face_velocity(1, [j, i, 0]).value();
            worst = worst.max((ub - va).abs());
        }
    }
    for i in 0..n {
        for j in 0..=n {
            let vb = b.face_velocity(1, [i, j, 0]).value();
            let ua = a.face_velocity(0, [j, i, 0]).value();
            worst = worst.max((vb - ua).abs());
        }
    }
    eprintln!("transposition symmetry: worst difference {worst:.3e}");
    assert!(worst < 1e-10, "symmetry broken: {worst}");
}
