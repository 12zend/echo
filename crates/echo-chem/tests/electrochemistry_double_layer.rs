//! Double layer: Gouy–Chapman closed forms checked against a numerical solution of the
//! Poisson–Boltzmann equation (Newton iteration on a finite-difference grid, written
//! here independently of the crate), plus Helmholtz and series-capacitance checks.
//!
//! Dimensionless form (ξ = x/λ_D, y = eψ/k_BT): y'' = sinh y, y(0) = y₀, y(∞) = 0.
//! The diffuse charge is σ_d = ε (k_BT/e)(1/λ_D) y'(0), which must equal the
//! Gouy–Chapman value −√(8 ε k_BT n₀) sinh(y₀/2) with n₀ = N_A c.
//!
//! Terms: PH-24-010

use echo_chem::electrochemistry::constants::{BOLTZMANN, ELEMENTARY_CHARGE, VACUUM_PERMITTIVITY};
use echo_chem::electrochemistry::double_layer::{
    debye_length, gouy_chapman_capacitance, gouy_chapman_surface_charge, helmholtz_capacitance,
    series_capacitance,
};
use echo_chem::electrochemistry::units::{Concentration, Voltage};
use echo_core::units::{Length, Temperature};

/// 試験用: relative permittivity of water at 25 °C, 78.5 (unverified; cards quote the same value).
const EPS_R: f64 = 78.5;
/// 試験用: 0.1 mol L⁻¹ 1:1 electrolyte, i.e. 100 mol m⁻³.
const CONC: f64 = 100.0;

fn temperature() -> Temperature {
    Temperature::new(298.15)
}

/// Solves y'' = sinh y on [0, L] with y(0) = y0, y(L) = 0 by Newton iteration on a
/// uniform grid (central second differences). Returns (h, y) with y[0] = y0.
fn solve_poisson_boltzmann(y0: f64, l: f64, n: usize) -> (f64, Vec<f64>) {
    let h = l / n as f64;
    let inner = n - 1;
    // Initial guess: linearized decay.
    let mut y: Vec<f64> = (0..=n).map(|i| y0 * (-(i as f64) * h).exp()).collect();
    for _ in 0..200 {
        // Residual F_i = (y_{i+1} − 2y_i + y_{i−1})/h² − sinh(y_i), i = 1..n−1.
        let mut rhs = vec![0.0; inner];
        for i in 1..n {
            let lap = (y[i + 1] - 2.0 * y[i] + y[i - 1]) / (h * h);
            rhs[i - 1] = -(lap - y[i].sinh());
        }
        // Jacobian: tridiagonal, sub/super = 1/h², diagonal = −2/h² − cosh(y_i).
        let mut diag = vec![0.0; inner];
        for i in 1..n {
            diag[i - 1] = -2.0 / (h * h) - y[i].cosh();
        }
        let off = 1.0 / (h * h);
        let delta = thomas(&diag, off, &rhs);
        let mut change: f64 = 0.0;
        for i in 1..n {
            y[i] += delta[i - 1];
            change = change.max(delta[i - 1].abs());
        }
        if change < 1.0e-13 {
            break;
        }
    }
    (h, y)
}

/// Thomas algorithm for a symmetric tridiagonal system with constant off-diagonals.
fn thomas(diag: &[f64], off: f64, rhs: &[f64]) -> Vec<f64> {
    let m = diag.len();
    let mut cp = vec![0.0; m];
    let mut dp = vec![0.0; m];
    cp[0] = off / diag[0];
    dp[0] = rhs[0] / diag[0];
    for i in 1..m {
        let denom = diag[i] - off * cp[i - 1];
        cp[i] = off / denom;
        dp[i] = (rhs[i] - off * dp[i - 1]) / denom;
    }
    let mut x = vec![0.0; m];
    x[m - 1] = dp[m - 1];
    for i in (0..m - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    x
}

/// Numerical diffuse charge σ_d (C m⁻²) from the PB solution at surface potential ψ₀.
fn numeric_diffuse_charge(psi0: f64) -> f64 {
    let kt_e = BOLTZMANN * temperature().value() / ELEMENTARY_CHARGE; // V
    let lambda = debye_length(EPS_R, temperature(), Concentration::new(CONC))
        .expect("valid")
        .value();
    let y0 = psi0 / kt_e;
    let l = 40.0; // in units of λ_D; y decays as exp(−ξ)
    let (h, y) = solve_poisson_boltzmann(y0, l, 8000);
    // Second-order one-sided derivative at the surface.
    let dy0 = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * h);
    let eps = EPS_R * VACUUM_PERMITTIVITY;
    eps * kt_e / lambda * dy0
}

#[test]
fn debye_length_matches_cited_empirical_value() {
    // λ_D = 0.304 nm / √(c / mol L⁻¹) for water at 25 °C (empirical; unverified source).
    let lambda = debye_length(EPS_R, temperature(), Concentration::new(CONC)).expect("valid");
    let empirical = 0.304e-9 / (CONC / 1000.0).sqrt();
    assert!(
        ((lambda.value() - empirical) / empirical).abs() < 5.0e-3,
        "λ_D = {}",
        lambda.value()
    );
}

#[test]
fn gouy_chapman_surface_charge_matches_poisson_boltzmann_numerics() {
    for &psi0 in &[0.02_f64, 0.05, 0.1] {
        let gc = gouy_chapman_surface_charge(
            EPS_R,
            temperature(),
            Concentration::new(CONC),
            Voltage::new(psi0),
        )
        .expect("valid")
        .value();
        let pb = numeric_diffuse_charge(psi0);
        assert!(
            ((gc - pb) / gc).abs() < 2.0e-3,
            "psi0 {psi0}: GC {gc} vs PB {pb}"
        );
        // Sign: positive surface potential gives a negative diffuse charge.
        assert!(gc < 0.0 && pb < 0.0);
    }
}

#[test]
fn gouy_chapman_capacitance_is_derivative_of_numeric_charge() {
    for &psi0 in &[0.03_f64, 0.08] {
        let dpsi = 1.0e-3;
        let s_plus = numeric_diffuse_charge(psi0 + dpsi);
        let s_minus = numeric_diffuse_charge(psi0 - dpsi);
        let c_numeric = (s_plus - s_minus) / (2.0 * dpsi);
        // The diffuse-layer capacitance is the derivative of the diffuse charge magnitude;
        // the sign of σ_d is negative, so C = −dσ_d/dψ₀ = |dσ_d/dψ₀| > 0.
        let c_analytic = gouy_chapman_capacitance(
            EPS_R,
            temperature(),
            Concentration::new(CONC),
            Voltage::new(psi0),
        )
        .expect("valid")
        .value();
        let magnitude = -c_numeric;
        assert!(
            ((magnitude - c_analytic) / c_analytic).abs() < 5.0e-3,
            "psi0 {psi0}: C_D analytic {c_analytic} numeric {magnitude}"
        );
    }
}

#[test]
fn diffuse_capacitance_tends_to_eps_over_debye_length_at_zero_potential() {
    let lambda = debye_length(EPS_R, temperature(), Concentration::new(CONC))
        .expect("valid")
        .value();
    let eps = EPS_R * VACUUM_PERMITTIVITY;
    let c0 = gouy_chapman_capacitance(
        EPS_R,
        temperature(),
        Concentration::new(CONC),
        Voltage::new(0.0),
    )
    .expect("valid")
    .value();
    assert!(((c0 - eps / lambda) / (eps / lambda)).abs() < 1.0e-12);
}

#[test]
fn helmholtz_and_series_capacitance_combine_as_reciprocal_sum() {
    let d = Length::new(3.0e-10);
    let c_h = helmholtz_capacitance(EPS_R, d).expect("valid");
    // C_H = ε_r ε₀ / d; with d = 0.3 nm this is about 2.3 F m⁻² (≈ 230 µF cm⁻²).
    let expected_h = EPS_R * VACUUM_PERMITTIVITY / 3.0e-10;
    assert!(((c_h.value() - expected_h) / expected_h).abs() < 1.0e-12);

    let c_d = gouy_chapman_capacitance(
        EPS_R,
        temperature(),
        Concentration::new(CONC),
        Voltage::new(0.0),
    )
    .expect("valid");
    let total = series_capacitance(c_h, c_d).value();
    let reciprocal = 1.0 / (1.0 / c_h.value() + 1.0 / c_d.value());
    assert!(((total - reciprocal) / reciprocal).abs() < 1.0e-12);
    // Series total is smaller than either layer alone.
    assert!(total < c_h.value().min(c_d.value()));
}
