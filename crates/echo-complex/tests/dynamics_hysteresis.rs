//! Hysteresis (play operator and Prandtl–Ishlinskii sum) tests.

use echo_complex::dynamics::hysteresis::{PlayOperator, PrandtlIshlinskii};
use echo_core::units::Dimensionless;

fn d(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

/// Drives a play operator around a symmetric triangular loop between -A and +A
/// and returns (signed loop area, output at x=0 rising, output at x=0 falling).
fn play_loop(threshold: f64, amplitude: f64, n: usize) -> (f64, f64, f64) {
    assert!(n % 2 == 0);
    let mut op =
        PlayOperator::with_initial(d(threshold), d(-amplitude + threshold)).expect("play initial");
    let mut prev_x = -amplitude;
    let mut prev_y = -amplitude + threshold;
    let mut area = 0.0_f64;
    let mut y_up = 0.0_f64;
    let mut y_down = 0.0_f64;
    for i in 1..=n {
        let x = -amplitude + 2.0 * amplitude * i as f64 / n as f64;
        let y = op.apply(d(x)).value();
        if i == n / 2 {
            y_up = y;
        }
        area += 0.5 * (prev_y + y) * (x - prev_x);
        prev_x = x;
        prev_y = y;
    }
    for i in 1..=n {
        let x = amplitude - 2.0 * amplitude * i as f64 / n as f64;
        let y = op.apply(d(x)).value();
        if i == n / 2 {
            y_down = y;
        }
        area += 0.5 * (prev_y + y) * (x - prev_x);
        prev_x = x;
        prev_y = y;
    }
    (area, y_up, y_down)
}

#[test]
fn play_operator_loop_area_and_history_dependence() {
    let r = 1.0;
    let a = 2.0;
    let (area, y_up, y_down) = play_loop(r, a, 4000);
    let expected = 4.0 * r * (a - r);
    let rel = ((-area) - expected).abs() / expected;
    assert!(
        rel < 1.0e-4,
        "play area={area} expected=-{expected} rel={rel}"
    );
    // Same input x=0, different output on the rising and falling branches.
    assert!((y_up - (-1.0)).abs() < 1.0e-12, "y_up={y_up}");
    assert!((y_down - 1.0).abs() < 1.0e-12, "y_down={y_down}");
    assert!((y_down - y_up - 2.0 * r).abs() < 1.0e-12);
    println!(
        "play loop: area={area} expected={} rel={rel:.3e} y_up={y_up} y_down={y_down}",
        -expected
    );
}

#[test]
fn prandtl_ishlinskii_loop_area_is_weighted_sum() {
    let thresholds = [d(0.5), d(1.0)];
    let weights = [d(0.5), d(0.5)];
    let amplitude = 2.0_f64;
    let n = 4000_usize;
    let initial: Vec<Dimensionless> = thresholds
        .iter()
        .map(|r| d(-amplitude + r.value()))
        .collect();
    let mut sum = PrandtlIshlinskii::new(&thresholds, &weights, Some(&initial)).expect("PI");
    assert_eq!(sum.len(), 2);
    assert!(!sum.is_empty());

    let mut prev_x = -amplitude;
    let mut prev_y = sum.apply(d(-amplitude)).value();
    let mut area = 0.0_f64;
    for i in 1..=n {
        let x = -amplitude + 2.0 * amplitude * i as f64 / n as f64;
        let y = sum.apply(d(x)).value();
        area += 0.5 * (prev_y + y) * (x - prev_x);
        prev_x = x;
        prev_y = y;
    }
    for i in 1..=n {
        let x = amplitude - 2.0 * amplitude * i as f64 / n as f64;
        let y = sum.apply(d(x)).value();
        area += 0.5 * (prev_y + y) * (x - prev_x);
        prev_x = x;
        prev_y = y;
    }
    let expected: f64 = thresholds
        .iter()
        .zip(weights.iter())
        .map(|(r, w)| w.value() * 4.0 * r.value() * (amplitude - r.value()))
        .sum();
    let rel = ((-area) - expected).abs() / expected;
    assert!(
        rel < 1.0e-4,
        "PI area={area} expected=-{expected} rel={rel}"
    );
    println!("PI loop: area={area} expected={} rel={rel:.3e}", -expected);
}
