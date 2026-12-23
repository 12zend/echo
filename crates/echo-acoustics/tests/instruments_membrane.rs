//! Tests for the circular membrane (PH-17-036).
//! The reference zeros are found from the power series of J_m, independent of the table
//! in the crate. The finite-volume estimates must converge at second order.

use echo_acoustics::instruments::membrane::{bessel_zero, mode_frequency, polar_eigen_estimates};
use echo_acoustics::instruments::{AreaDensity, TensionPerLength};
use echo_core::units::Length;

/// J_m(x) from the power series, which does not depend on the crate's table.
fn bessel_j(m: u32, x: f64) -> f64 {
    let half = x / 2.0;
    let mut term = half.powi(m as i32) / factorial(m);
    let mut sum = term;
    for k in 1..60_u32 {
        term *= -half * half / (f64::from(k) * f64::from(k + m));
        sum += term;
    }
    sum
}

fn factorial(n: u32) -> f64 {
    (1..=n).map(f64::from).product()
}

/// The n-th positive zero of J_m, by a sign scan and bisection.
fn reference_zero(m: u32, n: u32) -> f64 {
    let step = 1e-3;
    let mut x = 1e-3;
    let mut found = 0;
    let mut prev = bessel_j(m, x);
    loop {
        let next_x = x + step;
        let next = bessel_j(m, next_x);
        if prev.signum() != next.signum() {
            found += 1;
            if found == n {
                let (mut lo, mut hi) = (x, next_x);
                for _ in 0..80 {
                    let mid = 0.5 * (lo + hi);
                    if bessel_j(m, lo).signum() == bessel_j(m, mid).signum() {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return 0.5 * (lo + hi);
            }
        }
        prev = next;
        x = next_x;
        assert!(x < 30.0, "zero not found");
    }
}

#[test]
fn table_zeros_match_series_zeros() {
    for (m, n) in [(0_u32, 1_u32), (0, 2), (0, 3), (1, 1), (1, 2), (2, 1)] {
        let table = bessel_zero(m, n).expect("tabulated");
        let series = reference_zero(m, n);
        assert!(
            (table - series).abs() < 1e-9,
            "J_{m} zero {n}: table {table}, series {series}"
        );
    }
}

#[test]
fn polar_estimates_converge_second_order() {
    let cases = [(0_u32, 1_usize), (0, 2), (1, 1), (2, 1)];
    for (m, n) in cases {
        let exact = reference_zero(m, n as u32);
        let mut errs = Vec::new();
        for cells in [100_usize, 200, 400] {
            let est = polar_eigen_estimates(m, cells, n);
            errs.push((est[n - 1] - exact).abs() / exact);
        }
        assert!(errs[2] < 2e-5, "m={m} n={n}: fine-grid error {}", errs[2]);
        let r1 = errs[0] / errs[1];
        let r2 = errs[1] / errs[2];
        assert!((3.6..4.4).contains(&r1), "m={m} n={n}: order ratio {r1}");
        assert!((3.6..4.4).contains(&r2), "m={m} n={n}: order ratio {r2}");
    }
}

#[test]
fn drum_frequencies_match_hand_values() {
    // a = 0.150 m, T = 5.00e3 N/m, σ = 0.250 kg/m²: c_m = 141.42 m/s.
    let a = Length::new(0.150);
    let t = TensionPerLength::new(5.00e3);
    let s = AreaDensity::new(0.250);
    let f01 = mode_frequency(a, t, s, bessel_zero(0, 1).expect("table")).value();
    let f11 = mode_frequency(a, t, s, bessel_zero(1, 1).expect("table")).value();
    let f02 = mode_frequency(a, t, s, bessel_zero(0, 2).expect("table")).value();
    // Hand values from the card: 361 Hz, 575 Hz, 828 Hz.
    assert!((f01 - 361.0).abs() < 0.5, "f01 = {f01}");
    assert!((f11 - 575.0).abs() < 0.5, "f11 = {f11}");
    assert!((f02 - 828.0).abs() < 0.5, "f02 = {f02}");
    assert!((f11 / f01 - 1.5933).abs() < 1e-4, "ratio {}", f11 / f01);
}

#[test]
fn discrete_and_series_agree_on_the_lowest_mode_with_a_fine_grid() {
    // The fine-grid estimate must be close to the series zero: the check that the
    // discretization itself is not the source of the agreement.
    let est = polar_eigen_estimates(0, 800, 1)[0];
    let exact = reference_zero(0, 1);
    assert!(
        (est - exact).abs() / exact < 1e-5,
        "est {est}, exact {exact}"
    );
}
