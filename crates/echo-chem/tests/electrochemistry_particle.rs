//! Single-particle diffusion: the analytic series checked against an independent implicit
//! finite-volume solver (written here, not in the crate), with spatial convergence order
//! and the lithium-inventory balance.
//!
//! 試験用 values: R = 5 µm, D = 1e-14 m² s⁻¹, j = 1e-4 mol m⁻² s⁻¹ (test-only inputs).
//!
//! Terms: PH-24-001

use echo_chem::electrochemistry::particle::SphericalParticle;
use echo_chem::electrochemistry::units::{Diffusivity, MolarFlux};
use echo_core::units::{Length, Time};

const R: f64 = 5.0e-6; // 試験用
const D: f64 = 1.0e-14; // 試験用
const J: f64 = 1.0e-4; // 試験用, mol m⁻² s⁻¹, outward

/// Implicit finite-volume solution of the deviation u(r,t) with zero initial value and
/// outward flux J at r = R. Returns (Δr, centre radii, u at centres, u(R) by extrapolation).
fn finite_volume(n: usize, t_end: f64, steps: usize) -> (f64, Vec<f64>, Vec<f64>) {
    let dr = R / n as f64;
    let dt = t_end / steps as f64;
    // Cell i spans [i dr, (i+1) dr]. Volume weights V_i = ((i+1)³ − i³) dr³ / 3.
    let vol: Vec<f64> = (0..n)
        .map(|i| {
            let a = (i as f64 + 1.0).powi(3) - (i as f64).powi(3);
            a * dr.powi(3) / 3.0
        })
        .collect();
    // Face areas (up to a common factor 4π, which cancels): A_f = (f dr)² for face f = 0..n.
    let area: Vec<f64> = (0..=n).map(|f| (f as f64 * dr).powi(2)).collect();
    let mut u = vec![0.0_f64; n];
    for _ in 0..steps {
        // Coefficients: a_left[i] = A_i D/dr, a_right[i] = A_{i+1} D/dr.
        let mut lower = vec![0.0; n];
        let mut diag = vec![0.0; n];
        let mut upper = vec![0.0; n];
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            let a_l = area[i] * D / dr;
            let a_r = area[i + 1] * D / dr;
            diag[i] = vol[i] + dt * (a_l + if i + 1 < n { a_r } else { 0.0 });
            if i > 0 {
                lower[i] = -dt * a_l;
            }
            if i + 1 < n {
                upper[i] = -dt * a_r;
            }
            rhs[i] = vol[i] * u[i];
        }
        // Outward flux at the last face.
        rhs[n - 1] -= dt * area[n] * J;
        u = thomas_general(&lower, &diag, &upper, &rhs);
    }
    let r_centres: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) * dr).collect();
    // Boundary value from the flux condition: ∂u/∂r(R) = −J/D, extrapolated over Δr/2.
    let u_surface = u[n - 1] - 0.5 * dr * J / D;
    let mut out = u.clone();
    out.push(u_surface);
    (dr, r_centres, out)
}

/// Generic tridiagonal solver (Thomas algorithm).
fn thomas_general(lower: &[f64], diag: &[f64], upper: &[f64], rhs: &[f64]) -> Vec<f64> {
    let n = diag.len();
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];
    c[0] = upper[0] / diag[0];
    d[0] = rhs[0] / diag[0];
    for i in 1..n {
        let denom = diag[i] - lower[i] * c[i - 1];
        c[i] = if i + 1 < n { upper[i] / denom } else { 0.0 };
        d[i] = (rhs[i] - lower[i] * d[i - 1]) / denom;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = d[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d[i] - c[i] * x[i + 1];
    }
    x
}

fn particle() -> SphericalParticle {
    SphericalParticle::new(Length::new(R), Diffusivity::new(D)).expect("valid")
}

fn flux() -> MolarFlux {
    MolarFlux::new(J)
}

/// Surface deviation from the series and from the finite-volume solver at Dt/R² values.
#[test]
fn series_matches_independent_finite_volume_solution() {
    let scale = J * R / D; // 試験用 natural scale of the deviation
    for &tau in &[0.05_f64, 0.2, 1.0] {
        let t_end = tau * R * R / D;
        let (_dr, _r, fv) = finite_volume(400, t_end, 4000);
        let fv_surface = *fv.last().expect("surface value");
        let series_surface = particle()
            .concentration_change(Length::new(R), Time::new(t_end), flux())
            .value();
        let err = (fv_surface - series_surface).abs() / scale;
        assert!(
            err < 3.0e-3,
            "Dt/R² = {tau}: surface FV {fv_surface} series {series_surface} err/scale {err}"
        );
        // Interior point at r = R/2 via the centre cell nearest to R/2 (n = 400 is fine enough).
        let idx = 199; // centre at (199.5) dr = 0.4988 R
        let r_mid = (idx as f64 + 0.5) * R / 400.0;
        let fv_mid = fv[idx];
        let series_mid = particle()
            .concentration_change(Length::new(r_mid), Time::new(t_end), flux())
            .value();
        let err_mid = (fv_mid - series_mid).abs() / scale;
        assert!(
            err_mid < 3.0e-3,
            "interior Dt/R² = {tau}: err/scale {err_mid}"
        );
    }
}

/// Spatial convergence of the independent solver: halving Δr reduces the error by about 4
/// (second order). The series is the reference (exact up to truncation).
#[test]
fn finite_volume_is_second_order_in_space_against_series() {
    let scale = J * R / D;
    let t_end = 0.1 * R * R / D;
    let reference = particle()
        .concentration_change(Length::new(R), Time::new(t_end), flux())
        .value();
    // Use a very fine time step so the time error is negligible in both runs.
    let (_, _, coarse) = finite_volume(50, t_end, 20_000);
    let (_, _, fine) = finite_volume(100, t_end, 20_000);
    let e_coarse = (coarse.last().expect("v") - reference).abs() / scale;
    let e_fine = (fine.last().expect("v") - reference).abs() / scale;
    let ratio = e_coarse / e_fine;
    assert!(
        ratio > 3.0 && ratio < 5.0,
        "order ratio {ratio} (coarse {e_coarse}, fine {e_fine})"
    );
}

/// Series truncation: 200 terms agree with 400 terms to high accuracy at Dt/R² ≥ 0.01.
#[test]
fn series_converges_in_number_of_terms() {
    let t_end = 0.01 * R * R / D;
    let p200 = particle();
    let p400 =
        SphericalParticle::with_terms(Length::new(R), Diffusivity::new(D), 400).expect("valid");
    let a = p200
        .concentration_change(Length::new(0.7 * R), Time::new(t_end), flux())
        .value();
    let b = p400
        .concentration_change(Length::new(0.7 * R), Time::new(t_end), flux())
        .value();
    let scale = J * R / D;
    assert!(
        (a - b).abs() / scale < 1.0e-8,
        "truncation difference {}",
        (a - b).abs() / scale
    );
}

/// The mean deviation is exactly −3 j t / R, and the series integral gives the same mean.
#[test]
fn series_mean_matches_exact_mean_and_inventory_balance() {
    let t_end = 0.3 * R * R / D;
    let p = particle();
    // Simpson rule over r of 3 r² u / R³ gives the mean deviation of the series.
    let n = 2000;
    let h = R / n as f64;
    let mut acc = 0.0;
    for k in 0..=n {
        let r = k as f64 * h;
        let w = if k == 0 || k == n {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let u = p
            .concentration_change(Length::new(r), Time::new(t_end), flux())
            .value();
        acc += w * r * r * u;
    }
    let integral = acc * h / 3.0; // ∫₀^R r² u dr
    let mean_numeric = 3.0 * integral / (R * R * R);
    let mean_exact = p
        .mean_concentration_change(Time::new(t_end), flux())
        .value();
    let scale = J * R / D;
    assert!(
        (mean_numeric - mean_exact).abs() / scale < 1.0e-6,
        "numeric mean {mean_numeric} exact {mean_exact}"
    );
    // Inventory: ∫ r² u dr = −j t R² exactly, so the mean equals −3 j t / R.
    let inventory_exact = -J * t_end * R * R;
    assert!(
        (integral - inventory_exact).abs() / inventory_exact.abs() < 1.0e-6,
        "inventory numeric {integral} exact {inventory_exact}"
    );
}

/// The finite-volume scheme conserves the lithium inventory to machine precision, which
/// checks the flux bookkeeping against the expected −j R² t.
#[test]
fn finite_volume_inventory_change_matches_flux_balance_to_round_off() {
    let n = 200;
    let steps = 2000;
    let t_end = 0.2 * R * R / D;
    let dr = R / n as f64;
    let (_, _, u_plus) = finite_volume(n, t_end, steps);
    // Inventory Σ V_i u_i, with V_i the shell volumes (up to the common 4π/3 · dr³ factor).
    let mut inventory = 0.0;
    for (i, &ui) in u_plus.iter().take(n).enumerate() {
        let a = (i as f64 + 1.0).powi(3) - (i as f64).powi(3);
        inventory += a * dr.powi(3) / 3.0 * ui;
    }
    let exact = -J * R * R * t_end; // from −j · 4π R² t divided by 4π, the same factor
    assert!(
        (inventory - exact).abs() / exact.abs() < 1.0e-9,
        "FV inventory {inventory} exact {exact}"
    );
}
