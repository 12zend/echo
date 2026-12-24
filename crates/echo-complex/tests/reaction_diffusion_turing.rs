//! Turing instability: the linear analysis predicts the boundary and the most unstable
//! wavenumber, and the grid simulation reproduces the growth rate of single Fourier modes.
//!
//! Reference values are computed independently: the Turing boundary from the closed-form
//! quadratic in sqrt(D_v) (Murray 2003, condition on D_v f_u + D_u g_v), and the grid growth
//! rates from an amplitude ratio of a seeded mode in the full nonlinear simulation.
//!
//! Terms: PH-19-007, PH-19-006

use echo_complex::reaction_diffusion::linear::{
    discrete_mu, growth_rate, most_unstable_wavenumber,
};
use echo_complex::reaction_diffusion::{Grid, Kinetics, ReactionDiffusion, Schnakenberg};
use echo_core::units::{Length, Quantity, Time};
use std::f64::consts::PI;

/// Schnakenberg with a = 0.1, b = 0.9: steady state (1, 0.9), f_u = 0.8, f_v = 1, g_u = -1.8, g_v = -1.
/// Terms: PH-19-007
const KIN: Schnakenberg = Schnakenberg { a: 0.1, b: 0.9 };
const D_U: f64 = 0.05;

/// Jacobian at the steady state, written out from the model equations (not from the code path
/// under test): f_u = -1 + 2 u v, f_v = u^2, g_u = -2 u v, g_v = -u^2 with u = 1, v = 0.9.
/// Terms: PH-19-007
fn jacobian_by_hand() -> [[f64; 2]; 2] {
    let (u, v) = (1.0, 0.9);
    [[-1.0 + 2.0 * u * v, u * u], [-2.0 * u * v, -u * u]]
}

/// Closed-form Turing threshold for the diffusivity ratio: the smallest D_v with
/// D_v f_u + D_u g_v = 2 sqrt(D_u D_v det) at equality, taken as the positive root in
/// x = sqrt(D_v): f_u x^2 - 2 sqrt(D_u det) x + D_u g_v = 0.
/// Terms: PH-19-007
fn turing_threshold_dv(jac: [[f64; 2]; 2], d_u: f64) -> f64 {
    let fu = jac[0][0];
    let gv = jac[1][1];
    let det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
    let b = 2.0 * (d_u * det).sqrt();
    let disc = b * b - 4.0 * fu * d_u * gv;
    let x = (b + disc.sqrt()) / (2.0 * fu);
    x * x
}

/// Terms: PH-19-007
#[test]
fn hand_jacobian_matches_kinetics_jacobian() {
    let j = KIN.jacobian(KIN.steady_state());
    let h = jacobian_by_hand();
    for r in 0..2 {
        for c in 0..2 {
            assert!(
                (j[r][c] - h[r][c]).abs() < 1e-12,
                "entry {r}{c}: {} vs {}",
                j[r][c],
                h[r][c]
            );
        }
    }
}

/// The steady state is a zero of the kinetics (sanity of the model under test).
/// Terms: PH-19-007
#[test]
fn steady_state_is_a_zero_of_the_rates() {
    let s = KIN.steady_state();
    let r = KIN.rate(s);
    assert!(r[0].abs() < 1e-14 && r[1].abs() < 1e-14, "{r:?}");
}

/// Turing boundary: no unstable wavenumber below the threshold D_v, and one above it.
/// Terms: PH-19-007
#[test]
fn turing_boundary_separates_stable_and_unstable_ratios() {
    let jac = jacobian_by_hand();
    let dv_star = turing_threshold_dv(jac, D_U);
    let below = most_unstable_wavenumber(jac, [D_U, 0.9 * dv_star], 40.0, 40_000);
    let above = most_unstable_wavenumber(jac, [D_U, 1.1 * dv_star], 40.0, 40_000);
    assert!(below.is_none(), "unstable below threshold: {below:?}");
    assert!(above.is_some(), "stable above threshold: D_v* = {dv_star}");
}

/// The most unstable wavenumber is positive and lies in the band where sigma > 0.
/// Terms: PH-19-007
#[test]
fn most_unstable_wavenumber_is_inside_the_band() {
    let jac = jacobian_by_hand();
    let dv_star = turing_threshold_dv(jac, D_U);
    let d = [D_U, 1.0];
    let (k_max, s_max) = most_unstable_wavenumber(jac, d, 40.0, 40_000).expect("unstable");
    assert!(k_max > 0.0 && s_max > 0.0);
    assert!(d[1] > dv_star, "chosen ratio must be above threshold");
    // Growth rate at k_max is a maximum: neighbours are smaller.
    let s_left = growth_rate(jac, d, (k_max * 0.98).powi(2));
    let s_right = growth_rate(jac, d, (k_max * 1.02).powi(2));
    assert!(
        s_max > s_left && s_max > s_right,
        "not a maximum: {s_left} {s_max} {s_right}"
    );
}

/// Discrete linear prediction for a Fourier mode: the growth rate and the eigenvector ratio
/// `v/u` of the fastest eigenmode of `J - mu diag(D)` (used only as the initial condition, so that
/// the measured ratio is not contaminated by the slower transient of the 2 x 2 system).
/// Returns `(sigma, ratio, discriminant)`; the discriminant must be non-negative for a real mode.
/// Terms: PH-19-007
fn discrete_prediction(jac: [[f64; 2]; 2], d: [f64; 2], mu: f64) -> (f64, f64, f64) {
    let m11 = jac[0][0] - mu * d[0];
    let m22 = jac[1][1] - mu * d[1];
    let tr = m11 + m22;
    let det = m11 * m22 - jac[0][1] * jac[1][0];
    let disc = 0.25 * tr * tr - det;
    let sigma = growth_rate(jac, d, mu);
    // Row 1 of (M - sigma) x = 0: (m11 - sigma) u + m12 v = 0.
    let ratio = -(m11 - sigma) / jac[0][1];
    (sigma, ratio, disc)
}

/// Grid growth rate of a seeded Fourier mode in the nonlinear simulation, from the amplitude
/// ratio over `[1, 2]`. The seed follows the fastest discrete eigenvector.
/// Terms: PH-19-006, PH-19-007
fn measured_growth(nx: usize, h: f64, jac: [[f64; 2]; 2], d_v: f64, mode: usize) -> f64 {
    let grid = Grid::new(nx, 4, Length::new(h)).expect("grid");
    let mu = discrete_mu(&grid, mode, 0);
    let (_, ratio, _) = discrete_prediction(jac, [D_U, d_v], mu);
    let mut sys = ReactionDiffusion::new(grid, Quantity::new(D_U), Quantity::new(d_v), KIN);
    let [us, vs] = KIN.steady_state();
    let eps = 1e-6;
    for j in 0..grid.ny() {
        for i in 0..nx {
            let phase = (2.0 * PI * mode as f64 * i as f64 / nx as f64).cos();
            sys.set(i, j, [us + eps * phase, vs + eps * ratio * phase]);
        }
    }
    let amplitude = |sys: &ReactionDiffusion<Schnakenberg>| -> f64 {
        let u = sys.field(0);
        let mut acc = 0.0;
        for j in 0..grid.ny() {
            for i in 0..nx {
                let phase = (2.0 * PI * mode as f64 * i as f64 / nx as f64).cos();
                acc += (u.get(i, j) - us) * phase;
            }
        }
        2.0 * acc / (nx * grid.ny()) as f64
    };
    let dt = 0.005;
    let (t1, t2) = (1.0, 2.0);
    let steps1 = (t1 / dt) as usize;
    let steps2 = (t2 / dt) as usize;
    for _ in 0..steps1 {
        sys.step(Time::new(dt));
    }
    let a1 = amplitude(&sys);
    for _ in steps1..steps2 {
        sys.step(Time::new(dt));
    }
    let a2 = amplitude(&sys);
    assert!(a1 > 0.0 && a2 > 0.0, "amplitude changed sign: {a1} {a2}");
    (a2 / a1).ln() / (t2 - t1)
}

/// Grid growth rates match the discrete linear analysis, and the fastest mode is the one the
/// continuum analysis predicts to within one mode spacing.
/// Terms: PH-19-007, PH-19-006
#[test]
fn grid_growth_matches_discrete_linear_analysis() {
    let jac = jacobian_by_hand();
    let d = [D_U, 1.0];
    let nx = 128;
    let h = 0.05;
    let length = nx as f64 * h;
    let grid = Grid::new(nx, 4, Length::new(h)).expect("grid");

    let (k_cont, _) = most_unstable_wavenumber(jac, d, 40.0, 40_000).expect("unstable");
    let mut best_pred = (0usize, f64::NEG_INFINITY);
    let mut best_meas = (0usize, f64::NEG_INFINITY);
    let mut rows = Vec::new();
    for mode in 1..=12usize {
        let mu = discrete_mu(&grid, mode, 0);
        let (pred, _, disc) = discrete_prediction(jac, d, mu);
        assert!(
            disc >= 0.0,
            "mode {mode} has complex eigenvalues; seed is not valid"
        );
        let meas = measured_growth(nx, h, jac, d[1], mode);
        rows.push((mode, pred, meas));
        if pred > best_pred.1 {
            best_pred = (mode, pred);
        }
        if meas > best_meas.1 {
            best_meas = (mode, meas);
        }
    }
    eprintln!("mode  sigma_discrete  sigma_measured");
    for (m, p, q) in &rows {
        eprintln!("{m:4}  {p:14.6e}  {q:14.6e}");
    }
    assert_eq!(
        best_meas.0, best_pred.0,
        "fastest discrete mode differs: {rows:?}"
    );
    let k_grid = 2.0 * PI * best_meas.0 as f64 / length;
    assert!(
        (k_grid - k_cont).abs() <= 2.0 * PI / length,
        "fastest measured k {k_grid} vs continuum {k_cont}"
    );
    for (m, p, q) in &rows {
        let rel = (q - p).abs() / p.abs();
        assert!(
            rel < 2e-2,
            "mode {m}: measured {q} vs discrete {p} (relative {rel})"
        );
    }
}

/// Sign test across the boundary on the grid. Below threshold every mode with a real discrete
/// eigenvalue decays; above threshold the fastest real mode grows. Modes with complex eigenvalues
/// (oscillatory) are excluded because the amplitude ratio is not a growth rate for them.
/// Terms: PH-19-007
#[test]
fn grid_sign_flips_across_turing_threshold() {
    let jac = jacobian_by_hand();
    let dv_star = turing_threshold_dv(jac, D_U);
    let nx = 128;
    let h = 0.05;
    let grid = Grid::new(nx, 4, Length::new(h)).expect("grid");
    let real_modes = |dv: f64| -> Vec<(usize, f64)> {
        (1..=12usize)
            .filter_map(|m| {
                let (sigma, _, disc) =
                    discrete_prediction(jac, [D_U, dv], discrete_mu(&grid, m, 0));
                (disc >= 0.0).then_some((m, sigma))
            })
            .collect()
    };

    let below = real_modes(0.9 * dv_star);
    assert!(!below.is_empty());
    for &(m, sigma) in &below {
        let meas = measured_growth(nx, h, jac, 0.9 * dv_star, m);
        assert!(
            sigma < 0.0 && meas < 0.0,
            "mode {m} grows below threshold: {sigma} {meas}"
        );
    }

    let above = real_modes(1.1 * dv_star);
    let mut fastest = (0usize, f64::NEG_INFINITY);
    for &(m, sigma) in &above {
        if sigma > fastest.1 {
            fastest = (m, sigma);
        }
    }
    let (fastest, sigma) = fastest;
    let meas = measured_growth(nx, h, jac, 1.1 * dv_star, fastest);
    assert!(
        sigma > 0.0 && meas > 0.0,
        "fastest mode {fastest} does not grow above threshold: {sigma} {meas}"
    );
    eprintln!(
        "below: {} real modes decay; above: mode {fastest} grows at {meas}",
        below.len()
    );
}
