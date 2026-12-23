//! Capillary rise in a tube: Jurin's law (from the axisymmetric ODE) and Lucas–Washburn.
//!
//! Analytic references:
//! - Jurin: `h = 2 gamma cos theta / (rho g R)` in the limit `R << l_c`. The correction is
//!   of relative order `(R / l_c)^2`, so the relative error must fall by about 4 when `R` is halved.
//! - Washburn (no inertia, no gravity): `L^2 = gamma R cos(theta) t / (2 mu)` exactly.
//! - Lucas–Washburn with gravity and inertia: the rise settles at Jurin's height.
//!
//! Terms: PH-04-020, PH-04-022

use echo_core::units::{Acceleration, Density, Dimensionless, Length, Time};
use echo_fluid::capillary::washburn::DynamicViscosity;
use echo_fluid::capillary::{Liquid, SurfaceTension, tube, washburn};

fn water() -> Liquid {
    // Unverified reference values for water at 20 C (IAPWS, to be checked).
    Liquid::new(
        SurfaceTension::new(0.0728),
        Density::new(998.0),
        Acceleration::new(9.80665),
    )
}

#[test]
fn jurin_law_is_recovered_with_second_order_correction() {
    let liquid = water();
    let lc = liquid.capillary_length().value();
    for &deg in &[30.0_f64, 60.0] {
        let theta = deg.to_radians();
        let mut errors = Vec::new();
        for &ratio in &[0.2_f64, 0.1, 0.05] {
            let r = ratio * lc;
            let meniscus = tube::tube_meniscus(&liquid, Length::new(r), Dimensionless::new(theta))
                .expect("tube solve");
            let jurin = tube::jurin_height(&liquid, Length::new(r), Dimensionless::new(theta))
                .expect("jurin")
                .value();
            let rel = meniscus.wall_height.value() / jurin - 1.0;
            errors.push((ratio, rel));
        }
        // Relative error must shrink like (R/l_c)^2 (ratio of consecutive errors near 4).
        for pair in errors.windows(2) {
            let (r0, e0) = pair[0];
            let (r1, e1) = pair[1];
            let order = (e0 / e1).ln() / (r0 / r1).ln();
            assert!(
                (order - 2.0).abs() < 0.3,
                "theta {deg}: order {order} between R/l {r0} and {r1}, errors {e0}, {e1}"
            );
        }
        // Smallest tube: the correction is small.
        assert!(
            errors.last().map(|e| e.1.abs()).unwrap_or(1.0) < 1e-2,
            "theta {deg}: {errors:?}"
        );
    }
}

#[test]
fn tube_meniscus_profile_reaches_the_wall_at_the_contact_angle() {
    let liquid = water();
    let lc = liquid.capillary_length().value();
    let r = 0.1 * lc;
    let meniscus = tube::tube_meniscus(
        &liquid,
        Length::new(r),
        Dimensionless::new(60.0_f64.to_radians()),
    )
    .expect("tube solve");
    // The wall end of the profile is at r = R, and the apex (axis) is at z = apex height.
    let (rw, zw) = *meniscus.profile.last().expect("profile");
    assert!((rw.value() / r - 1.0).abs() < 1e-6);
    assert!((zw.value() - meniscus.wall_height.value()).abs() < 1e-9 * lc);
    let (r0, z0) = meniscus.profile[0];
    assert!(
        r0.value() <= 1e-5 * r,
        "profile starts at r = {} not on the axis",
        r0.value()
    );
    assert!((z0.value() - meniscus.apex_height.value()).abs() < 1e-6 * lc);
}

#[test]
fn washburn_law_is_t_to_the_one_half_without_inertia_or_gravity() {
    // No gravity. The inertial time rho R^2 / mu is 1/lambda with lambda = 8 mu / (rho R^2)
    // ~ 1e4 1/s, so the viscous law holds after a few 1e-2 s. Step 0.1 / lambda.
    let liquid = Liquid::new(
        SurfaceTension::new(0.0728),
        Density::new(1.0),
        Acceleration::new(0.0),
    );
    let r = 5e-4;
    let mu = 3.1e-4;
    let theta = 40.0_f64.to_radians();
    let history = washburn::rise_history(
        &liquid,
        Length::new(r),
        DynamicViscosity::new(mu),
        Dimensionless::new(theta),
        Time::new(1.0),
        Time::new(1e-5),
    )
    .expect("rise");
    let coeff = 0.0728 * r * theta.cos() / (2.0 * mu);
    for &(t, l) in history
        .iter()
        .filter(|(t, _)| t.value() >= 0.2)
        .step_by(5000)
    {
        let exact = (coeff * t.value()).sqrt();
        let rel = (l.value() / exact - 1.0).abs();
        assert!(
            rel < 2e-3,
            "t {}: L {} vs {exact}, rel {rel}",
            t.value(),
            l.value()
        );
    }
}

#[test]
fn rise_settles_at_jurin_height_with_gravity() {
    let liquid = water();
    let r = 5e-4;
    let theta = 30.0_f64.to_radians();
    let target = washburn::equilibrium_rise(&liquid, Length::new(r), Dimensionless::new(theta))
        .expect("jurin")
        .value();
    let history = washburn::rise_history(
        &liquid,
        Length::new(r),
        DynamicViscosity::new(1e-3),
        Dimensionless::new(theta),
        Time::new(3.0),
        Time::new(1e-5),
    )
    .expect("rise");
    let (_, last) = *history.last().expect("samples");
    let rel = (last.value() / target - 1.0).abs();
    assert!(
        rel < 1e-3,
        "final rise {} vs Jurin {target}, rel {rel}",
        last.value()
    );
}

/// Inertia included, gravity off: `d(L L')/dt = B - A L L'` with `A = 8 mu / (rho R^2)`,
/// `B = 2 gamma cos(theta) / (rho R)`, so `L^2 = (2 B / A) (t - (1 - exp(-A t)) / A)`
/// (Bosanquet's closed form). The times cover the inertial start (A t << 1) and the
/// viscous regime (A t >> 1), so the coefficient of the inertia term matters.
///
/// Terms: PH-04-020
#[test]
fn inertial_start_matches_the_closed_form() {
    let liquid = Liquid::new(
        SurfaceTension::new(0.0728),
        Density::new(998.0),
        Acceleration::new(0.0),
    );
    let (r, mu, theta) = (4e-4, 1.2e-3, 35.0_f64.to_radians());
    let a = 8.0 * mu / (998.0 * r * r);
    let b = 2.0 * 0.0728 * theta.cos() / (998.0 * r);
    let history = washburn::rise_history(
        &liquid,
        Length::new(r),
        DynamicViscosity::new(mu),
        Dimensionless::new(theta),
        Time::new(5.0 / a),
        Time::new(1e-5),
    )
    .expect("rise");
    let mut checked = 0;
    for at in [0.03, 0.3, 1.0, 4.0] {
        let (t, l) = *history
            .iter()
            .find(|(t, _)| t.value() * a >= at)
            .expect("time covered");
        let x = t.value() * a;
        let exact = (2.0 * b / (a * a) * (x - (1.0 - (-x).exp()))).sqrt();
        let rel = l.value() / exact - 1.0;
        println!(
            "A t = {x:.3}: L {:.6e}, exact {exact:.6e}, rel {rel:.1e}",
            l.value()
        );
        assert!(rel.abs() < 1e-3, "A t = {x}: rel {rel}");
        checked += 1;
    }
    assert_eq!(checked, 4);
}
