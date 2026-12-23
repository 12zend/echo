//! Tests for the collisionless planar sheath (PH-21-013).
//!
//! The first integral of the Bohm sheath is checked by quadrature. The Child law is checked
//! by a finite-difference Poisson solve against the self-similar profile `phi = -V (x/s)^{4/3}`.
//! The Bohm-consistent thickness is checked against the Child law with `J = e n u_B`.

use echo_core::units::ElectricCharge;
use echo_core::units::{Length, Temperature, Velocity};
use echo_em::plasma::NumberDensity;
use echo_em::plasma::constants::{BOLTZMANN, ELEMENTARY_CHARGE, PROTON_MASS};
use echo_em::plasma::sheath::{
    bohm_child_thickness, bohm_criterion_satisfied, bohm_speed, child_langmuir_current,
    child_langmuir_thickness, sheath_first_integral, solve_child_sheath,
};
use echo_em::plasma::waves::debye_length;

/// Bohm speed of hydrogen ions at 1 eV is 9.79 km/s (standard value; the square root of
/// `e / m_p` times 1 V, version unverified).
///
/// Terms: PH-21-013
#[test]
fn bohm_speed_of_hydrogen_at_one_ev() {
    let te = Temperature::new(ELEMENTARY_CHARGE / BOLTZMANN);
    let u = bohm_speed(te, PROTON_MASS).value();
    assert!((u - 9.79e3).abs() / 9.79e3 < 2e-3, "u_B {u}");
    let cs = bohm_criterion_satisfied(Velocity::new(1.0001 * u), Velocity::new(u));
    let not = bohm_criterion_satisfied(Velocity::new(0.9 * u), Velocity::new(u));
    assert!(cs && !not);
}

/// First integral `F(Psi) = int_0^Psi [ (1 + 2 s / a^2)^{-1/2} - e^{-s} ] ds`, by midpoint quadrature.
/// The closed form must match, and near the edge `F / (Psi^2/2) -> 1 - 1/a^2`.
///
/// Terms: PH-21-013
#[test]
fn sheath_first_integral_matches_quadrature_and_the_bohm_limit() {
    for a in [0.9f64, 1.0, 1.5] {
        for psi in [0.05f64, 0.5, 2.0] {
            let n = 200_000usize;
            let ds = psi / n as f64;
            let mut quad = 0.0;
            for i in 0..n {
                let s = (i as f64 + 0.5) * ds;
                quad += ((1.0 + 2.0 * s / (a * a)).powf(-0.5) - (-s).exp()) * ds;
            }
            let closed = sheath_first_integral(psi, a);
            assert!(
                (closed - quad).abs() < 1e-9,
                "a {a} psi {psi}: {closed} vs {quad}"
            );
        }
        let small = 1e-4;
        let lim = sheath_first_integral(small, a) / (0.5 * small * small);
        assert!(
            (lim - (1.0 - 1.0 / (a * a))).abs() < 2e-3,
            "a {a}: F/(Psi^2/2) = {lim}"
        );
    }
    // Bohm criterion: F < 0 near the edge for a < 1 (no real field), F > 0 for a > 1.
    assert!(sheath_first_integral(0.01, 0.9) < 0.0);
    assert!(sheath_first_integral(0.01, 1.1) > 0.0);
    // Marginal case a = 1: F ~ Psi^3 (the Psi^2 term vanishes). Check F / Psi^3 is constant.
    let r1 = sheath_first_integral(1e-2, 1.0) / 1e-6;
    let r2 = sheath_first_integral(5e-3, 1.0) / 1.25e-7;
    assert!((r1 - r2).abs() / r1.abs() < 2e-2, "a=1: {r1} vs {r2}");
}

/// Child-Langmuir: the current at the Bohm-consistent thickness equals `e n_0 u_B`.
/// `s = (sqrt(2)/3) lambda_D (2V/T_e)^{3/4}` (card PH-21-013) is the same as
/// `J_CL(V, s) = e n u_B`, so the two forms are checked against each other here.
///
/// Terms: PH-21-013
#[test]
fn bohm_consistent_thickness_satisfies_child_langmuir_with_bohm_current() {
    let te_ev = 2.0;
    let te = Temperature::new(te_ev * ELEMENTARY_CHARGE / BOLTZMANN);
    let n = NumberDensity::new(1.0e16);
    let v = 100.0;
    let lambda = debye_length(te, n, ElectricCharge::new(-ELEMENTARY_CHARGE));
    let s = bohm_child_thickness(lambda, v, te_ev);
    let j_cl = child_langmuir_current(v, s, PROTON_MASS).value();
    let j_bohm = ELEMENTARY_CHARGE * n.value() * bohm_speed(te, PROTON_MASS).value();
    assert!(
        (j_cl - j_bohm).abs() / j_bohm < 1e-10,
        "J_CL {j_cl} vs e n u_B {j_bohm}"
    );
    // Round trip of the thickness.
    let back = child_langmuir_thickness(v, child_langmuir_current(v, s, PROTON_MASS), PROTON_MASS);
    assert!((back.value() - s.value()).abs() / s.value() < 1e-12);
}

/// Numerical Child sheath: the Poisson solution with `J = J_CL(V, s)` must approach the
/// self-similar profile `phi = -V (x/s)^{4/3}`, with an error that falls as the grid is refined.
///
/// Terms: PH-21-013
#[test]
fn numerical_child_sheath_matches_the_self_similar_profile() {
    let v = 1000.0;
    let s = 1.0e-3;
    let j = child_langmuir_current(v, Length::new(s), PROTON_MASS);
    let mut errs = Vec::new();
    for n in [100usize, 200, 400] {
        let guess = move |x: f64| -v * (x / s);
        let sol = solve_child_sheath(v, Length::new(s), PROTON_MASS, j, n, &guess);
        let mut worst: f64 = 0.0;
        for (x, phi) in &sol {
            let exact = -v * (x.value() / s).powf(4.0 / 3.0);
            worst = worst.max((phi - exact).abs() / v);
        }
        errs.push(worst);
    }
    eprintln!("child sheath errors {errs:?}");
    assert!(errs[2] < 1e-2, "errors {errs:?}");
    let ratio = errs[1] / errs[2];
    assert!(ratio > 1.5, "errors do not fall: {errs:?}");
}

/// Sanity of the closed forms of the Child law: `J` scales as `V^{3/2}` and `s^{-2}`.
///
/// Terms: PH-21-013
#[test]
fn child_law_scalings() {
    let s = Length::new(1.0e-3);
    let j1 = child_langmuir_current(100.0, s, PROTON_MASS).value();
    let j2 = child_langmuir_current(400.0, s, PROTON_MASS).value();
    assert!((j2 / j1 - 8.0).abs() < 1e-12, "V^(3/2) scaling {}", j2 / j1);
    let j3 = child_langmuir_current(100.0, Length::new(2.0e-3), PROTON_MASS).value();
    assert!((j1 / j3 - 4.0).abs() < 1e-12, "s^-2 scaling {}", j1 / j3);
}
