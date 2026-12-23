//! Tests of the one-row advection of the water vapour column (T-0297, PH-08-007, PH-09-035).
//!
//! The expected values are analytic: the exponential decay of the column inland with the
//! residence length `L = |u| τ`, the orographic loss `exp(−Δh / H)` of a ramp, and the
//! sinh form of the cell-averaged decay (the error of a sample at the cell centre is `h²/24`).
//! None of them is the discrete update itself.

use echo_core::units::{InverseLength, Length, Time, Velocity};
use echo_geo::surface_climate::moisture::{MassFlux, advect_row};

const TAU_S: f64 = 9.0 * 86_400.0;

fn zeros_flux(n: usize) -> Vec<MassFlux> {
    vec![MassFlux::new(0.0); n]
}

fn zeros_kappa(n: usize) -> Vec<InverseLength> {
    vec![InverseLength::new(0.0); n]
}

/// Sea cells (source `s0`) in the first half of the ring, land cells (no source) in the second.
/// With an eastward wind the vapour comes from the sea and decays inland.
#[test]
fn inland_precipitation_decays_with_the_residence_length_and_the_cell_average_is_exact() {
    let n = 4000;
    let ds = 10_000.0; // 10 km cells, a 40 000 km ring
    let u = 5.0;
    let s0 = 1.0e-4;
    let mut source = zeros_flux(n);
    for s in source.iter_mut().take(n / 2) {
        *s = MassFlux::new(s0);
    }
    let sol = advect_row(
        Velocity::new(u),
        Length::new(ds),
        Time::new(TAU_S),
        &source,
        &zeros_kappa(n),
    )
    .expect("row");
    let len = u * TAU_S; // residence length L = |u| τ (m)
    // Coast value of the column from the ring: sea of length F and land of length G.
    let f = (n / 2) as f64 * ds;
    let g = f;
    let w_c = s0 * TAU_S * (1.0 - (-f / len).exp()) / (1.0 - (-(f + g) / len).exp());
    for m in [0usize, 1, 50, 200, 400] {
        let k = n / 2 + m;
        let x = m as f64 * ds;
        let h = ds / len;
        // Exact average of (W_c / τ) exp(−x/L) over the cell.
        let expected = (w_c / TAU_S) * (-x / len).exp() * (len / ds) * (1.0 - (-h).exp());
        let got = sol.precipitation[k].value();
        assert!(
            (got - expected).abs() <= 1e-9 * expected,
            "cell {m}: got {got:e}, expected {expected:e}"
        );
    }
    // Decay length from the ratio of two cells, independent of the coast value.
    let p0 = sol.precipitation[n / 2 + 100].value();
    let p1 = sol.precipitation[n / 2 + 300].value();
    let fitted_len = 200.0 * ds / (p0 / p1).ln();
    assert!(
        (fitted_len / len - 1.0).abs() < 1e-9,
        "L fitted {fitted_len} vs {len}"
    );
}

/// The cell average differs from the sample at the cell centre by the factor
/// `sinh(h/2)/(h/2)` with `h = Δs/L`, i.e. by `h²/24` to leading order. Halving the cell must
/// divide the relative error by four: a second-order result, checked against the sinh form.
#[test]
fn the_cell_average_error_is_the_second_order_sinh_form() {
    let len = 1.0e6; // residence length L = |u| τ (m)
    let u = 5.0;
    let tau = len / u;
    let s0 = 1.0e-4;
    let errors: Vec<f64> = [10_000.0_f64, 5_000.0]
        .iter()
        .map(|&ds| {
            // Sea fetch and land of 6 L each, so the coast value is the exact ring value.
            let n_half = (6.0 * len / ds).round() as usize;
            let n = 2 * n_half;
            let mut source = zeros_flux(n);
            for s in source.iter_mut().take(n_half) {
                *s = MassFlux::new(s0);
            }
            let sol = advect_row(
                Velocity::new(u),
                Length::new(ds),
                Time::new(tau),
                &source,
                &zeros_kappa(n),
            )
            .expect("row");
            let (f, g) = (n_half as f64 * ds, n_half as f64 * ds);
            let w_c = s0 * tau * (1.0 - (-f / len).exp()) / (1.0 - (-(f + g) / len).exp());
            let m = (len / ds).round() as usize; // one decay length inland
            let k = n_half + m;
            let x_centre = (m as f64 + 0.5) * ds;
            let sample = (w_c / tau) * (-x_centre / len).exp();
            let got = sol.precipitation[k].value();
            let h = ds / len;
            let expected_ratio = (h / 2.0).sinh() / (h / 2.0);
            // Both the discrete cell value and its analytic cell average are compared to the sample.
            assert!(
                (got / sample / expected_ratio - 1.0).abs() < 1e-9,
                "cell average vs sinh form: {}",
                got / sample / expected_ratio - 1.0
            );
            got / sample - 1.0
        })
        .collect();
    let order = errors[0] / errors[1];
    assert!(
        (order - 4.0).abs() < 0.05,
        "error ratio {order}, errors {errors:?}"
    );
}

/// A pure orographic ramp (no source, no sink except the lift) removes the fraction
/// `1 − exp(−Δh/H)` of the column: the loss only depends on the height climbed.
#[test]
fn upslope_ramp_removes_exp_minus_height_over_scale_height() {
    let n = 400;
    let ds = 1_000.0;
    let h_scale = 2000.0;
    let dh = 1000.0;
    // Source only upstream so the column is W_in at the ramp: a sea fetch of 200 cells.
    let mut source = zeros_flux(n);
    for s in source.iter_mut().take(200) {
        *s = MassFlux::new(1.0e-4);
    }
    // Ramp over cells 200..300, rising by dh in total: κ = (dh/ds)/H on the ramp.
    let mut kappa = zeros_kappa(n);
    let ramp_len = 100.0 * ds;
    for k in kappa.iter_mut().take(300).skip(200) {
        *k = InverseLength::new((dh / ramp_len) / h_scale);
    }
    // A huge residence time, so the only sink is the lift.
    let tau = 1.0e12;
    let sol = advect_row(
        Velocity::new(10.0),
        Length::new(ds),
        Time::new(tau),
        &source,
        &kappa,
    )
    .expect("row");
    // Column just before the ramp and after it.
    let before = sol.column[199].value();
    let after = sol.column[299].value();
    let ratio = after / before;
    let expected = (-dh / h_scale).exp();
    assert!(
        (ratio / expected - 1.0).abs() < 1e-6,
        "ratio {ratio} vs exp(−Δh/H) = {expected}"
    );
    // The lee (descending) side removes nothing more: κ = 0 there, so the column stays put.
    let lee = sol.column[399].value();
    assert!(
        (lee / after - 1.0).abs() < 1e-6,
        "lee column changed: {lee} vs {after}"
    );
}

/// The same ramp taken downhill (dh < 0 along the flow, κ = 0) loses nothing to the lift.
#[test]
fn downslope_does_not_lift_out_vapour() {
    let n = 300;
    let ds = 1_000.0;
    let mut source = zeros_flux(n);
    for s in source.iter_mut().take(100) {
        *s = MassFlux::new(1.0e-4);
    }
    let kappa = zeros_kappa(n); // the caller sets κ = max(0, dh/ds)/H: zero on a descent
    let sol = advect_row(
        Velocity::new(10.0),
        Length::new(ds),
        Time::new(1.0e12),
        &source,
        &kappa,
    )
    .expect("row");
    let a = sol.column[150].value();
    let b = sol.column[250].value();
    assert!((a / b - 1.0).abs() < 1e-6);
}

/// The periodic steady state of the ring: the column entering the first cell equals the column
/// leaving the last cell, and the precipitation closes the source exactly.
#[test]
fn ring_is_periodic_and_the_row_budget_closes() {
    let n = 360;
    let ds = 20_000.0;
    let source: Vec<MassFlux> = (0..n)
        .map(|j| MassFlux::new(2.0e-5 * (1.0 + (j as f64 * 0.37).sin())))
        .collect();
    let kappa: Vec<InverseLength> = (0..n)
        .map(|j| InverseLength::new(1.0e-6 * ((j as f64) * 0.11).cos().max(0.0)))
        .collect();
    let sol = advect_row(
        Velocity::new(-6.0),
        Length::new(ds),
        Time::new(TAU_S),
        &source,
        &kappa,
    )
    .expect("row");
    let src_sum: f64 = source.iter().map(|s| s.value() * ds).sum();
    let prec_sum: f64 = sol.precipitation.iter().map(|p| p.value() * ds).sum();
    assert!(
        (prec_sum / src_sum - 1.0).abs() < 1e-12,
        "budget {prec_sum} vs {src_sum}"
    );
    assert!(sol.precipitation.iter().all(|p| p.value() >= 0.0));
}

/// Shifting every input by `m` cells shifts the output by `m` cells (the ring has no start).
#[test]
fn rotating_the_ring_rotates_the_solution() {
    let n = 120;
    let ds = 30_000.0;
    let base: Vec<MassFlux> = (0..n)
        .map(|j| MassFlux::new(if j % 17 < 9 { 3.0e-5 } else { 0.0 }))
        .collect();
    let kappa: Vec<InverseLength> = (0..n)
        .map(|j| InverseLength::new(if j % 23 < 4 { 2.0e-6 } else { 0.0 }))
        .collect();
    let m = 37;
    let shifted_source: Vec<MassFlux> = (0..n).map(|j| base[(j + n - m) % n]).collect();
    let shifted_kappa: Vec<InverseLength> = (0..n).map(|j| kappa[(j + n - m) % n]).collect();
    let wind = Velocity::new(7.0);
    let t = Time::new(TAU_S);
    let a = advect_row(wind, Length::new(ds), t, &base, &kappa).expect("a");
    let b = advect_row(wind, Length::new(ds), t, &shifted_source, &shifted_kappa).expect("b");
    for j in 0..n {
        let p = a.precipitation[(j + n - m) % n].value();
        let q = b.precipitation[j].value();
        assert!(
            (p - q).abs() <= 1e-12 * p.abs().max(1e-30),
            "cell {j}: {p} vs {q}"
        );
    }
}

/// A westward wind is the mirror image of an eastward wind on the reversed row.
#[test]
fn westward_wind_is_the_mirror_of_eastward_wind() {
    let n = 96;
    let ds = 25_000.0;
    let source: Vec<MassFlux> = (0..n)
        .map(|j| MassFlux::new(1.0e-5 + 4.0e-5 * ((j as f64) * 0.29).sin().powi(2)))
        .collect();
    let kappa: Vec<InverseLength> = (0..n)
        .map(|j| InverseLength::new(5.0e-7 * ((j as f64) * 0.19).sin().max(0.0)))
        .collect();
    let rev_source: Vec<MassFlux> = source.iter().rev().copied().collect();
    let rev_kappa: Vec<InverseLength> = kappa.iter().rev().copied().collect();
    let t = Time::new(TAU_S);
    let west = advect_row(Velocity::new(-4.0), Length::new(ds), t, &source, &kappa).expect("w");
    let east = advect_row(
        Velocity::new(4.0),
        Length::new(ds),
        t,
        &rev_source,
        &rev_kappa,
    )
    .expect("e");
    for j in 0..n {
        let a = west.precipitation[j].value();
        let b = east.precipitation[n - 1 - j].value();
        assert!(
            (a - b).abs() <= 1e-12 * a.abs().max(1e-30),
            "cell {j}: {a} vs {b}"
        );
    }
}

/// A very short residence time means no transport: the precipitation equals the source.
#[test]
fn short_residence_gives_local_precipitation_equal_to_the_source() {
    let n = 50;
    let source: Vec<MassFlux> = (0..n)
        .map(|j| MassFlux::new(1e-5 * (1 + j) as f64))
        .collect();
    let sol = advect_row(
        Velocity::new(5.0),
        Length::new(10_000.0),
        Time::new(1.0e-6),
        &source,
        &zeros_kappa(n),
    )
    .expect("row");
    for (j, p) in sol.precipitation.iter().enumerate() {
        assert!(
            (p.value() / source[j].value() - 1.0).abs() < 1e-6,
            "cell {j}"
        );
    }
}

/// Wrong inputs are refused: sizes, negative sources, zero spacing.
#[test]
fn invalid_row_inputs_are_errors() {
    let s = zeros_flux(4);
    let k = zeros_kappa(4);
    let t = Time::new(TAU_S);
    assert!(advect_row(Velocity::new(1.0), Length::new(1.0), t, &s, &zeros_kappa(3)).is_err());
    assert!(advect_row(Velocity::new(1.0), Length::new(0.0), t, &s, &k).is_err());
    let neg = vec![MassFlux::new(-1.0); 4];
    assert!(advect_row(Velocity::new(1.0), Length::new(1.0), t, &neg, &k).is_err());
}
