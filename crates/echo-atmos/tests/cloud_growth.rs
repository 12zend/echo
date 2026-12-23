//! Diffusional growth checks for `echo_atmos::cloud::growth` and the droplet relaxation
//! toward its Köhler equilibrium.
//!
//! - With no curvature or solute term and constant supersaturation the radius obeys
//!   r² = r₀² + 2 (S − 1) t / F exactly; the numerical integral must reproduce it.
//! - F_k and F_d are compared with the magnitudes in the card (PH-09-015 §4, which
//!   itself is marked "要確認").
//! - A droplet in a fixed ambient S relaxes to the Köhler curve: the saturation ratio at
//!   its final radius equals S.
//!
//! The saturation vapour pressure is Bolton (1980) over water, written here directly.
//!
//! Terms: PH-09-015

use echo_atmos::cloud::growth::{radius_rate, resistance_terms, vapor_diffusivity};
use echo_atmos::cloud::{CloudConstants, KohlerCurve};
use echo_core::units::{Dimensionless, Length, Pressure, Temperature};

/// Bolton (1980) saturation vapour pressure over water, in Pa (T in K).
fn bolton_es(t: Temperature) -> Pressure {
    let tc = t.value() - 273.15;
    Pressure::new(611.2 * (17.67 * tc / (tc + 243.5)).exp())
}

#[test]
fn bolton_formula_gives_the_triple_point_value() {
    // Independent check of the test helper: e_s(0 °C) = 611.2 Pa.
    assert!((bolton_es(Temperature::new(273.15)).value() - 611.2).abs() < 1e-9);
}

#[test]
fn constant_supersaturation_gives_r_squared_linear_in_time() {
    let c = CloudConstants::reference();
    let t = Temperature::new(273.15);
    let p = Pressure::new(101_325.0);
    let es = bolton_es(t);
    let terms = resistance_terms(&c, t, p, es).expect("valid state");
    let f = terms.total().value();
    let s = 1.01;
    let r0: f64 = 1e-6;

    // RK4 on dr/dt = (S − 1)/(r F) with S_eq = 1 (pure diffusional law). The run is
    // 2000 s; the early stage is the stiff part (r doubles in about 2 s at 1 µm), so the
    // error is checked against the exact law for several steps and the order is measured.
    let run = |dt: f64| -> (f64, f64) {
        let mut r = r0;
        let mut time = 0.0;
        let rate = |r: f64| {
            radius_rate(
                terms.total(),
                Length::new(r),
                Dimensionless::new(s),
                Dimensionless::new(1.0),
            )
            .value()
        };
        let mut max_rel: f64 = 0.0;
        let steps = (2000.0 / dt).round() as usize;
        for _ in 0..steps {
            let k1 = rate(r);
            let k2 = rate(r + 0.5 * dt * k1);
            let k3 = rate(r + 0.5 * dt * k2);
            let k4 = rate(r + dt * k3);
            r += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            time += dt;
            let exact = (r0 * r0 + 2.0 * (s - 1.0) * time / f).sqrt();
            max_rel = max_rel.max((r - exact).abs() / exact);
        }
        (r, max_rel)
    };
    let (r_a, err_a) = run(0.2);
    let (_, err_b) = run(0.1);
    // Fourth-order method: halving the step reduces the error by about 16.
    assert!(
        err_b < err_a / 8.0,
        "errors {err_a} (dt 0.2) and {err_b} (dt 0.1)"
    );
    assert!(
        err_b < 1e-5,
        "max relative error of r(t) at dt = 0.1: {err_b}"
    );
    // At 1 % supersaturation the radius after 2000 s is about 50 µm (hand value
    // sqrt(2 · 0.01 · 2000 / 1.7e10) ≈ 4.9e-5 m).
    assert!(r_a > 3e-5 && r_a < 7e-5, "r(2000 s) = {r_a}");
}

#[test]
fn resistances_are_close_to_the_card_magnitudes() {
    // Card PH-09-015 §4 (values marked 要確認): F_k ≈ 7.1 × 10⁹, F_d ≈ 9.4 × 10⁹ s m⁻²
    // at 0 °C. The card's D (2.2 × 10⁻⁵) and K are slightly different from the
    // reference values here, so the tolerance is 10 %.
    let c = CloudConstants::reference();
    let t = Temperature::new(273.15);
    let terms = resistance_terms(&c, t, Pressure::new(101_325.0), bolton_es(t)).expect("valid");
    let fk = terms.kinetic.value();
    let fd = terms.diffusive.value();
    assert!((fk - 7.1e9).abs() / 7.1e9 < 0.10, "F_k = {fk}");
    assert!((fd - 9.4e9).abs() / 9.4e9 < 0.10, "F_d = {fd}");
}

#[test]
fn diffusivity_follows_the_hall_pruppacher_form() {
    // D(273.15 K, 101325 Pa) = 2.11 × 10⁻⁵ m² s⁻¹ and D ∝ 1/p.
    let d0 = vapor_diffusivity(Temperature::new(273.15), Pressure::new(101_325.0)).value();
    assert!((d0 - 2.11e-5).abs() < 1e-12);
    let d_half = vapor_diffusivity(Temperature::new(273.15), Pressure::new(50_662.5)).value();
    assert!((d_half / d0 - 2.0).abs() < 1e-12);
}

#[test]
fn droplet_relaxes_to_its_kohler_equilibrium() {
    // A 50 nm dry particle in an ambient S = 0.999 (subsaturated) settles on the lower
    // branch of its Köhler curve, where S_eq(r) = S (near 0.085 µm). Starts from 0.5 µm.
    // The relaxation time near the equilibrium is about 4 ms, so the explicit step is
    // 1 ms (stiff for this problem; the parcel model uses an implicit step instead).
    let c = CloudConstants::reference();
    let t = Temperature::new(273.15);
    let p = Pressure::new(101_325.0);
    let es = bolton_es(t);
    let terms = resistance_terms(&c, t, p, es).expect("valid");
    let curve =
        KohlerCurve::new(&c, t, Length::new(2.5e-8), Dimensionless::new(0.61)).expect("valid");
    let s = 0.999;
    let mut r = 5e-7;
    let dt = 0.001;
    let rate = |r: f64| {
        radius_rate(
            terms.total(),
            Length::new(r),
            Dimensionless::new(s),
            curve.saturation_ratio(Length::new(r)),
        )
        .value()
    };
    for _ in 0..60_000 {
        let k1 = rate(r);
        let k2 = rate(r + 0.5 * dt * k1);
        let k3 = rate(r + 0.5 * dt * k2);
        let k4 = rate(r + dt * k3);
        r += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let s_final = curve.saturation_ratio(Length::new(r)).value();
    assert!(
        (s_final - s).abs() < 1e-6,
        "S_eq(r_final) = {s_final}, ambient S = {s}"
    );
}
