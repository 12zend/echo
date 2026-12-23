//! Tests for `echo_mech::tribology::flash` (moving heat source, card PH-25-009).
//!
//! Independent references:
//! - the stationary uniform disc, centre temperature `q a / k` (exact, from the point-source
//!   integral with no motion);
//! - the fast-limit one-dimensional conduction of a band, from the time convolution
//!   `T(t) = (√α/(k√π)) ∫ q(s)/√(t−s) ds` with the flux acting for `a/v` before the centre
//!   passes, giving `2 q √(α a/(π v)) / k`;
//! - the power-law exponent `T ∝ v^(−1/2)` in the fast limit;
//! - the sign of the advection term (wake hotter than the leading side).
//!
//! Note: the 1D convolution neglects conduction along the motion, so the band comparison is
//! an asymptotic check, not an exact identity. It is not a 3D finite-difference solution.
//!
//! Terms: PH-25-009

use echo_core::units::{Length, Velocity};
use echo_mech::tribology::flash::{
    MovingSource, ThermalDiffusivity, fast_band_centre_temperature, moving_band_temperature,
    moving_disc_temperature, partition_slow_into_first, peclet_number,
};
use echo_mech::tribology::heating::{HeatFlux, ThermalConductivity};

const K: f64 = 50.0;
const ALPHA: f64 = 1.0e-5;
const A: f64 = 1.0e-3;
const Q: f64 = 1.0e8;

fn source(speed: f64) -> MovingSource {
    MovingSource {
        flux: HeatFlux::new(Q),
        conductivity: ThermalConductivity::new(K),
        diffusivity: ThermalDiffusivity::new(ALPHA),
        speed: Velocity::new(speed),
    }
}

/// Speed for a given Peclet number `Pe = v a/α`.
fn speed_for_pe(pe: f64) -> f64 {
    pe * ALPHA / A
}

#[test]
fn stationary_disc_centre_is_q_a_over_k() {
    // v → 0: the point-source integral gives T(0) = q a / k exactly.
    let t = moving_disc_temperature(
        &source(1.0e-12),
        Length::new(A),
        Length::new(0.0),
        Length::new(0.0),
        400,
        400,
    );
    let expected = Q * A / K;
    assert!(
        (t.value() - expected).abs() / expected < 1e-3,
        "T = {}",
        t.value()
    );
}

#[test]
fn disc_centre_scales_as_inverse_square_root_of_speed_in_fast_limit() {
    // Pe = 100 and 400: the centre temperature should scale as v^(−1/2).
    let centre = |pe: f64| {
        moving_disc_temperature(
            &source(speed_for_pe(pe)),
            Length::new(A),
            Length::new(0.0),
            Length::new(0.0),
            1500,
            1500,
        )
        .value()
    };
    let ratio = centre(100.0) / centre(400.0);
    assert!(
        (ratio - 2.0).abs() / 2.0 < 0.05,
        "T(Pe=100)/T(Pe=400) = {ratio}"
    );
}

#[test]
fn trailing_side_is_hotter_than_leading_side() {
    // Off-centre points: the wake (x < 0, behind the moving source) is hotter than the
    // leading side at the same distance. The centre alone cannot detect a sign error.
    let at = |x: f64| {
        moving_disc_temperature(
            &source(speed_for_pe(100.0)),
            Length::new(A),
            Length::new(x),
            Length::new(0.0),
            1500,
            1500,
        )
        .value()
    };
    let trailing = at(-0.5 * A);
    let leading = at(0.5 * A);
    // Measured at Pe = 100: trailing/leading ≈ 1.73.
    assert!(
        trailing > 1.5 * leading,
        "trailing {trailing}, leading {leading}"
    );
}

#[test]
fn band_centre_is_close_to_one_dimensional_conduction() {
    // Grid-converged, measured: the relative difference is about 0.5 % at Pe = 50 and 200,
    // and it does not decrease monotonically with Pe. The bound records that size.
    let band = |pe: f64| {
        let src = source(speed_for_pe(pe));
        let y_cut = 40.0 * ALPHA / src.speed.value();
        moving_band_temperature(
            &src,
            Length::new(A),
            Length::new(0.0),
            Length::new(0.0),
            Length::new(y_cut),
            800,
            8000,
        )
        .value()
    };
    let reference =
        |pe: f64| fast_band_centre_temperature(&source(speed_for_pe(pe)), Length::new(A)).value();
    let e50 = (band(50.0) / reference(50.0) - 1.0).abs();
    let e200 = (band(200.0) / reference(200.0) - 1.0).abs();
    assert!(e50 < 0.02, "relative error at Pe=50: {e50}");
    assert!(e200 < 0.02, "relative error at Pe=200: {e200}");
}

#[test]
fn slow_partition_uses_conductivity() {
    let k1 = ThermalConductivity::new(50.0);
    let k2 = ThermalConductivity::new(80.0);
    assert!((partition_slow_into_first(k1, k2).value() - 50.0 / 130.0).abs() < 1e-12);
}

#[test]
fn peclet_number_definition() {
    let pe = peclet_number(
        Velocity::new(2.0),
        Length::new(1.0e-3),
        ThermalDiffusivity::new(1.0e-5),
    );
    assert!((pe.value() - 200.0).abs() < 1e-9);
}
