//! Tests for the Munk SOFAR channel (PH-17-030).

use echo_acoustics::propagation::underwater::{
    MunkProfile, UnderwaterError, horizontal_invariant, paraxial_focus_spacing,
    paraxial_ray_period, trace_munk_ray, turning_depths, turning_sound_speed,
};
use echo_core::units::{Dimensionless, Length, Velocity};

fn deg(x: f64) -> Dimensionless {
    Dimensionless::new(x.to_radians())
}

#[test]
fn munk_profile_matches_card_values() {
    let munk = MunkProfile::standard();
    // Card: surface sound speed c(0) = 1548.5 m/s, c(z_a) = 1500 m/s.
    let c0 = munk.sound_speed(Length::new(0.0)).value();
    assert!((c0 - 1548.5).abs() < 0.05, "c(0) = {c0}");
    assert!((munk.sound_speed(Length::new(1300.0)).value() - 1500.0).abs() < 1.0e-9);
    // The axis is the minimum.
    assert!(munk.gradient(Length::new(1300.0)).abs() < 1.0e-12);
    assert!(munk.sound_speed(Length::new(1000.0)).value() > 1500.0);
    assert!(munk.sound_speed(Length::new(1600.0)).value() > 1500.0);
}

#[test]
fn turning_sound_speed_and_depths_match_card() {
    let munk = MunkProfile::standard();
    let ct = turning_sound_speed(Velocity::new(1500.0), deg(10.0)).unwrap();
    // Card: c_t = 1523.14 m/s for θ_a = 10°.
    assert!((ct.value() - 1523.14).abs() < 0.01, "c_t = {}", ct.value());
    let (upper, lower) = turning_depths(&munk, Velocity::new(1500.0), deg(10.0)).unwrap();
    // Card: 304.6 m (upper) and 3279.6 m (lower).
    assert!(
        (upper.value() - 304.6).abs() < 0.5,
        "upper = {}",
        upper.value()
    );
    assert!(
        (lower.value() - 3279.6).abs() < 0.5,
        "lower = {}",
        lower.value()
    );
    // At both turning depths c(z_t) equals c_t.
    assert!((munk.sound_speed(upper).value() - ct.value()).abs() < 1.0e-6);
    assert!((munk.sound_speed(lower).value() - ct.value()).abs() < 1.0e-6);
    // Zero angle has no turning depth (double root at axis).
    assert_eq!(
        turning_depths(&munk, Velocity::new(1500.0), Dimensionless::new(0.0)),
        Err(UnderwaterError::NoTurningDepth)
    );
    assert!(turning_sound_speed(Velocity::new(1500.0), deg(90.0)).is_err());
}

#[test]
fn numerical_ray_turning_depths_and_invariant_match_analytic() {
    let munk = MunkProfile::standard();
    let axis = Length::new(1300.0);
    let states = trace_munk_ray(&munk, axis, deg(10.0), Length::new(10.0), 7000).unwrap();
    let mut min_depth = f64::INFINITY;
    let mut max_depth = f64::NEG_INFINITY;
    let inv0 = horizontal_invariant(states[0].angle, munk.sound_speed(states[0].depth)).value();
    let mut max_inv_drift = 0.0_f64;
    for s in &states {
        min_depth = min_depth.min(s.depth.value());
        max_depth = max_depth.max(s.depth.value());
        let inv = horizontal_invariant(s.angle, munk.sound_speed(s.depth)).value();
        max_inv_drift = max_inv_drift.max((inv - inv0).abs() / inv0.abs());
    }
    // Card L1: agreement within 3 m.
    assert!(
        (min_depth - 304.6).abs() < 3.0,
        "numeric upper = {min_depth}"
    );
    assert!(
        (max_depth - 3279.6).abs() < 3.0,
        "numeric lower = {max_depth}"
    );
    // Card L3: invariant conserved to 1e-6.
    assert!(max_inv_drift < 1.0e-6, "invariant drift {max_inv_drift}");
}

fn hermite(v0: f64, v1: f64, m0: f64, m1: f64, u: f64) -> f64 {
    let u2 = u * u;
    let u3 = u2 * u;
    (2.0 * u3 - 3.0 * u2 + 1.0) * v0
        + (u3 - 2.0 * u2 + u) * m0
        + (-2.0 * u3 + 3.0 * u2) * v1
        + (u3 - u2) * m1
}

fn axis_crossing_spacing(
    angle: Dimensionless,
    step: f64,
    max_steps: usize,
    munk: &MunkProfile,
) -> f64 {
    let axis = munk.axis_depth.value();
    let states =
        trace_munk_ray(munk, munk.axis_depth, angle, Length::new(step), max_steps).unwrap();
    let mut crossings = Vec::new();
    for w in states.windows(2) {
        let d0 = w[0].depth.value() - axis;
        let d1 = w[1].depth.value() - axis;
        if d0 == 0.0 {
            continue;
        }
        if (d0 > 0.0) != (d1 > 0.0) {
            // Cubic Hermite interpolation using dz/ds = sin θ and dx/ds = cos θ.
            let m0 = step * w[0].angle.value().sin();
            let m1 = step * w[1].angle.value().sin();
            let r0 = step * w[0].angle.value().cos();
            let r1 = step * w[1].angle.value().cos();
            let mut lo = 0.0_f64;
            let mut hi = 1.0_f64;
            let mut flo = d0;
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                let fm = hermite(d0, d1, m0, m1, mid);
                if (fm > 0.0) == (flo > 0.0) {
                    lo = mid;
                    flo = fm;
                } else {
                    hi = mid;
                }
            }
            let u = 0.5 * (lo + hi);
            let x = hermite(w[0].range.value(), w[1].range.value(), r0, r1, u);
            crossings.push(x);
        }
    }
    assert!(crossings.len() >= 2, "crossings {crossings:?}");
    // crossings[0] is the first return to the axis (half-cycle), crossings[1]
    // the second return (full ray period).
    crossings[1]
}

#[test]
fn paraxial_focus_spacing_agrees_with_ray_tracing() {
    let munk = MunkProfile::standard();
    let expected = paraxial_focus_spacing(&munk).unwrap().value();
    assert!(
        (expected - 23_786.44).abs() < 0.5,
        "focus spacing {expected}"
    );
    assert!((paraxial_ray_period(&munk).unwrap().value() - 47_572.88).abs() < 1.0);

    // A small-angle ray (0.5°) returns to the axis with the full paraxial ray
    // period; the average focus spacing is half of it. The Munk profile is
    // slightly asymmetric about the axis, so the deep and shallow half-cycles
    // differ, but the full period is close to 2π/ω.
    let period_coarse = axis_crossing_spacing(deg(0.5), 40.0, 2000, &munk);
    let period_mid = axis_crossing_spacing(deg(0.5), 20.0, 3000, &munk);
    let period_fine = axis_crossing_spacing(deg(0.5), 10.0, 6000, &munk);
    let expected_period = paraxial_ray_period(&munk).unwrap().value();
    let rel_fine = (period_fine - expected_period).abs() / expected_period;
    assert!(
        rel_fine < 0.005,
        "period {period_fine} vs paraxial {expected_period} (rel {rel_fine})"
    );
    // Half the full period is the focus spacing within the asymmetry.
    assert!((period_fine / 2.0 - expected).abs() / expected < 0.005);
    // Fourth-order RK4 step refinement: the coarse-to-mid change is about 16
    // times the mid-to-fine change.
    let d1 = (period_coarse - period_mid).abs();
    let d2 = (period_mid - period_fine).abs();
    assert!(d2 < d1, "d1 {d1}, d2 {d2}");
    if d2 > 1.0e-6 {
        let order_ratio = d1 / d2;
        assert!(
            (order_ratio - 16.0).abs() < 6.0,
            "step refinement ratio {order_ratio}"
        );
    }
}

#[test]
fn ray_trace_validates_inputs() {
    let munk = MunkProfile::standard();
    assert_eq!(
        trace_munk_ray(&munk, Length::new(1300.0), deg(10.0), Length::new(0.0), 10),
        Err(UnderwaterError::InvalidStep)
    );
    assert_eq!(
        trace_munk_ray(&munk, Length::new(1300.0), deg(-10.0), Length::new(0.0), 10),
        Err(UnderwaterError::InvalidStep)
    );
}
