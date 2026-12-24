//! Tests for point-source and aperture radiation (`waves::radiation`).
//!
//! Reference values:
//! - the free-space spherical wave satisfies the 1-D wave equation for `rp`
//!   (checked by finite differences, independent of the closed form),
//! - two in-phase sources give fringes `cos²(π d sinθ/λ)` in the far field,
//! - the single-slit closed form `sinc²β` against a numerical aperture integral.
//!
//! Terms: PH-17-001, PH-17-009, PH-17-010

use core::f64::consts::PI;

use echo_acoustics::waves::Medium;
use echo_acoustics::waves::radiation::{
    slit_intensity_numeric, slit_intensity_ratio, spherical_wave_pressure,
    two_source_intensity_ratio,
};
use echo_core::units::{Density, Dimensionless, Frequency, Length, Pressure, Time, Velocity};

fn air() -> Medium {
    Medium::new(Density::new(1.204), Velocity::new(343.0))
}

#[test]
fn spherical_wave_falls_as_one_over_r_and_matches_at_zero_phase() {
    let p_ref = Pressure::new(2.0);
    let r_ref = Length::new(1.0);
    for r in [1.0, 2.0, 10.0, 37.5] {
        // At t = r/c the phase is zero, so p = p_ref r_ref / r exactly.
        let t = Time::new(r / 343.0);
        let p = spherical_wave_pressure(
            p_ref,
            r_ref,
            Length::new(r),
            air(),
            Frequency::new(500.0),
            t,
        );
        assert!((p.value() - 2.0 / r).abs() < 1e-12, "r={r}: {}", p.value());
    }
}

#[test]
fn rp_obeys_the_one_dimensional_wave_equation() {
    // f(r, t) = r p(r, t) must satisfy ∂²f/∂r² = (1/c²) ∂²f/∂t². Checked with
    // central finite differences at an interior point.
    let c = 343.0;
    let f_hz = 700.0;
    let medium = air();
    let rf = |r: f64, t: f64| -> f64 {
        r * spherical_wave_pressure(
            Pressure::new(1.0),
            Length::new(1.0),
            Length::new(r),
            medium,
            Frequency::new(f_hz),
            Time::new(t),
        )
        .value()
    };
    let (r0, t0) = (3.0, 0.004);
    let hr = 1e-3;
    let ht = 1e-7;
    let f_rr = (rf(r0 + hr, t0) - 2.0 * rf(r0, t0) + rf(r0 - hr, t0)) / (hr * hr);
    let f_tt = (rf(r0, t0 + ht) - 2.0 * rf(r0, t0) + rf(r0, t0 - ht)) / (ht * ht);
    let lhs = f_rr;
    let rhs = f_tt / (c * c);
    let scale = (2.0 * PI * f_hz / c).powi(2) * rf(r0, t0).abs().max(1e-30);
    assert!(
        (lhs - rhs).abs() < 1e-4 * scale,
        "residual {} vs scale {scale}",
        (lhs - rhs).abs()
    );
}

#[test]
fn two_sources_give_the_far_field_fringes() {
    // Sources at (±d/2, 0) with d = 2λ. The far-field intensity ratio is
    // cos²(π d sin θ / λ) = cos²(2π sin θ), with θ measured from the broadside.
    let lambda = 0.3432; // 1 kHz in air at 20 °C (c = 343.2 m/s)
    let d = 2.0 * lambda;
    let big = 1.0e4 * lambda;
    for s in [0.0, 0.1, 0.25, 0.4, 0.5, 0.75] {
        let theta_cos = (1.0f64 - s * s).sqrt();
        let x = big * s;
        let y = big * theta_cos;
        let exact = two_source_intensity_ratio(
            Length::new(d),
            Length::new(lambda),
            Length::new(x),
            Length::new(y),
        )
        .value();
        let far = (2.0 * PI * s).cos().powi(2);
        assert!(
            (exact - far).abs() < 2e-3,
            "sinθ={s}: exact {exact} far {far}"
        );
    }
}

#[test]
fn two_sources_have_their_first_minimum_at_quarter_fringe() {
    // With d = 2λ the first zero off-axis is at sin θ = λ/(2d) = 0.25.
    let lambda = 0.3432;
    let d = 2.0 * lambda;
    let big = 1.0e4 * lambda;
    let s = 0.25;
    let y = big * (1.0f64 - s * s).sqrt();
    let v = two_source_intensity_ratio(
        Length::new(d),
        Length::new(lambda),
        Length::new(big * s),
        Length::new(y),
    )
    .value();
    assert!(v < 1e-3, "minimum intensity {v}");
}

#[test]
fn single_slit_closed_form_matches_the_aperture_integral() {
    let a = Length::new(0.5);
    let lambda = Length::new(0.3432);
    for s in [0.05, 0.2, 0.4, 0.6, 0.8] {
        let closed = slit_intensity_ratio(a, lambda, Dimensionless::new(s)).value();
        let numeric = slit_intensity_numeric(a, lambda, Dimensionless::new(s), 4000).value();
        assert!(
            (closed - numeric).abs() < 1e-6,
            "sinθ={s}: sinc² {closed} integral {numeric}"
        );
    }
}

#[test]
fn single_slit_first_minimum_at_lambda_over_a() {
    // sin θ = λ/a = 0.6864 for a = 0.5 m at 1 kHz (λ = 0.3432 m).
    let a = Length::new(0.5);
    let lambda = Length::new(0.3432);
    let s = lambda.value() / a.value();
    let v = slit_intensity_ratio(a, lambda, Dimensionless::new(s)).value();
    assert!(v < 1e-6, "intensity at the first minimum {v}");
    let numeric = slit_intensity_numeric(a, lambda, Dimensionless::new(s), 4000).value();
    assert!(numeric < 1e-6, "numeric minimum {numeric}");
}

#[test]
fn small_slit_has_no_minimum() {
    // a/λ < 1 (a = 0.5 m, λ = 3.432 m at 100 Hz): the pattern never reaches zero.
    let a = Length::new(0.5);
    let lambda = Length::new(3.432);
    let mut min: f64 = 1.0;
    for k in 0..=1000 {
        let s = k as f64 / 1000.0;
        min = min.min(slit_intensity_ratio(a, lambda, Dimensionless::new(s)).value());
    }
    assert!(min > 0.8, "minimum over the visible range {min}");
}
