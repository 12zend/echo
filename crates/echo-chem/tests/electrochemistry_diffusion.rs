//! Cottrell current and charge checked against an independent implicit finite-difference
//! solution of the diffusion equation for the consumed species.
//!
//! The two species are given different diffusion coefficients and bulk concentrations
//! (the oxidized and reduced forms in the asymmetric case), so the test also checks
//! which parameter enters each term.
//!
//! Terms: PH-24-003

use echo_chem::electrochemistry::diffusion::{
    cottrell_charge, cottrell_current, limiting_current_density,
};
use echo_chem::electrochemistry::units::{Concentration, Diffusivity};
use echo_core::units::{Area, Length, Time};

/// Independent solver: implicit Euler, uniform grid, Dirichlet c = 0 at the electrode
/// (x = 0), c = c_b at the far end. Returns the consumed amount per unit area,
/// `M(t) = ∫ (c_b − c) dx` (mol m⁻²), at the requested times.
fn fd_consumed_amount(d: f64, c_b: f64, t_end: f64, times: &[f64]) -> Vec<f64> {
    let length = 12.0 * (d * t_end).sqrt();
    let nx = 1200;
    let h = length / nx as f64;
    let nt = 4000;
    let dt = t_end / nt as f64;
    let r = d * dt / (h * h);
    // Unknowns c_1..c_{nx-1} (interior); c_0 = 0, c_nx = c_b.
    let m = nx - 1;
    let mut c = vec![c_b; nx + 1];
    c[0] = 0.0;
    let mut out = Vec::new();
    let mut next_index = 0;
    let mut t = 0.0;
    let amount = |c: &[f64]| -> f64 {
        // Trapezoid rule on (c_b − c).
        let mut s = 0.0;
        for i in 0..nx {
            let f0 = c_b - c[i];
            let f1 = c_b - c[i + 1];
            s += 0.5 * (f0 + f1) * h;
        }
        s
    };
    for _ in 0..nt {
        // Thomas algorithm for (1 + 2r) c_i − r c_{i−1} − r c_{i+1} = c_i^old.
        let mut cp = vec![0.0; m];
        let mut dp = vec![0.0; m];
        let mut rhs = vec![0.0; m];
        rhs.copy_from_slice(&c[1..nx]);
        rhs[m - 1] += r * c_b;
        let diag = 1.0 + 2.0 * r;
        let off = -r;
        cp[0] = off / diag;
        dp[0] = rhs[0] / diag;
        for i in 1..m {
            let denom = diag - off * cp[i - 1];
            cp[i] = off / denom;
            dp[i] = (rhs[i] - off * dp[i - 1]) / denom;
        }
        let mut x = vec![0.0; m];
        x[m - 1] = dp[m - 1];
        for i in (0..m - 1).rev() {
            x[i] = dp[i] - cp[i] * x[i + 1];
        }
        c[0] = 0.0;
        c[nx] = c_b;
        c[1..nx].copy_from_slice(&x);
        t += dt;
        while next_index < times.len() && (t - times[next_index]).abs() < 0.5 * dt + 1e-12 {
            out.push(amount(&c));
            next_index += 1;
        }
    }
    out
}

#[test]
fn cottrell_coefficient_and_exponent_are_analytic() {
    let area = Area::new(1.0e-4);
    let c = Concentration::new(2.0);
    let d = Diffusivity::new(2.0e-9);
    let i1 = cottrell_current(1, area, c, d, Time::new(1.0))
        .expect("valid")
        .value();
    let expected = 1.0 * 96_485.332_12 * 1.0e-4 * 2.0 * (2.0e-9 / std::f64::consts::PI).sqrt();
    assert!(((i1 - expected) / expected).abs() < 1.0e-12);
    // Exponent −1/2: i(t)/i(4t) = 2 exactly.
    let i4 = cottrell_current(1, area, c, d, Time::new(4.0))
        .expect("valid")
        .value();
    assert!(((i1 / i4) - 2.0).abs() < 1.0e-12);
}

#[test]
fn cottrell_charge_is_time_integral_of_current() {
    let area = Area::new(2.0e-4);
    let c = Concentration::new(1.5);
    let d = Diffusivity::new(5.0e-10);
    let t_end = 3.0_f64;
    // Substitute t = u²: ∫_0^T i(t) dt = ∫_0^{√T} i(u²) 2u du, integrand smooth in u.
    let n = 20_000;
    let umax = t_end.sqrt();
    let h = umax / n as f64;
    let mut sum = 0.0;
    for k in 0..=n {
        let u = k as f64 * h;
        let w = if k == 0 || k == n {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        // i(u²)·2u = 2K for every u, with K = i(1 s); the limit at u = 0 is this constant.
        let f = if u == 0.0 {
            2.0 * cottrell_current(1, area, c, d, Time::new(1.0))
                .expect("valid")
                .value()
        } else {
            cottrell_current(1, area, c, d, Time::new(u * u))
                .expect("valid")
                .value()
                * 2.0
                * u
        };
        sum += w * f;
    }
    let numeric = sum * h / 3.0;
    let analytic = cottrell_charge(1, area, c, d, Time::new(t_end))
        .expect("valid")
        .value();
    assert!(
        ((numeric - analytic) / analytic).abs() < 1.0e-6,
        "numeric {numeric} analytic {analytic}"
    );
}

#[test]
fn cottrell_consumed_amount_matches_independent_fd_for_both_species() {
    // Two species with different D and c: the oxidized form (consumed on reduction) and
    // the reduced form (consumed on oxidation). Both are tested on the same grid.
    let t_end = 1.0;
    let times = [0.25, 0.5, 1.0];
    let cases = [(2.0e-9_f64, 2.0_f64), (5.0e-10_f64, 3.5_f64)];
    for &(d_val, c_val) in &cases {
        let fd = fd_consumed_amount(d_val, c_val, t_end, &times);
        assert_eq!(fd.len(), times.len());
        for (k, &t) in times.iter().enumerate() {
            // Consumed amount per area = Q / (nFA) with Q = cottrell_charge, so compare the
            // charge divided by nF A using the same closed form, but read via the function.
            let q = cottrell_charge(
                1,
                Area::new(1.0),
                Concentration::new(c_val),
                Diffusivity::new(d_val),
                Time::new(t),
            )
            .expect("valid")
            .value();
            let amount_analytic = q / (96_485.332_12);
            let rel = ((fd[k] - amount_analytic) / amount_analytic).abs();
            assert!(
                rel < 1.0e-2,
                "D {d_val} c {c_val} t {t}: fd {} analytic {amount_analytic} rel {rel}",
                fd[k]
            );
        }
    }
}

#[test]
fn fd_current_decays_as_inverse_root_time() {
    // Current from the FD amount by differencing; log-log slope between t = 0.25 and 1.0 is −1/2.
    let d = 2.0e-9;
    let c = 2.0;
    let times = [0.2, 0.4, 0.8];
    let m = fd_consumed_amount(d, c, 1.0, &[0.2, 0.4, 0.8]);
    // The amount M(t) = 2c√(Dt/π) so the rate dM/dt ∝ t^(−1/2): compare the ratio of
    // successive differences of the FD amounts.
    let rate_a = (m[1] - m[0]) / (times[1] - times[0]);
    let rate_b = (m[2] - m[1]) / (times[2] - times[1]);
    // Midpoint times 0.3 and 0.6: ratio rate_a / rate_b = sqrt(0.6/0.3) (secant, small error).
    let ratio = rate_a / rate_b;
    let expected = (0.6_f64 / 0.3).sqrt();
    assert!(
        (ratio - expected).abs() / expected < 2.0e-2,
        "ratio {ratio} expected {expected}"
    );
}

#[test]
fn limiting_current_is_nfdc_over_layer() {
    let i_l = limiting_current_density(
        2,
        Concentration::new(10.0),
        Diffusivity::new(1.0e-9),
        Length::new(1.0e-4),
    )
    .expect("valid");
    let expected = 2.0 * 96_485.332_12 * 1.0e-9 * 10.0 / 1.0e-4;
    assert!(((i_l.value() - expected) / expected).abs() < 1.0e-12);
    // Positive, and it scales inversely with the layer thickness.
    let thicker = limiting_current_density(
        2,
        Concentration::new(10.0),
        Diffusivity::new(1.0e-9),
        Length::new(2.0e-4),
    )
    .expect("valid")
    .value();
    assert!((i_l.value() / thicker - 2.0).abs() < 1.0e-12);
}
