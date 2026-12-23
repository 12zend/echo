//! 潜熱と基準状態の検査：蒸発、昇華、融解の潜熱、クラウジウス・クラペイロン、基準の一致。
//!
//! 独立な照合：(1) 飽和圧・昇華圧の式の微分と dp/dT = L / (T Δv) の一致、
//! (2) 三重点での Hess の関係 L_昇華 = L_蒸発 + L_融解（基準が 3 つの状態式で揃っているか）、
//! (3) 融解の潜熱 = h_水 - h_氷（同じ基準）。

use echo_core::units::{Pressure, Temperature};
use echo_thermo::water::{ice, liquid, meltsub, phase, saturation, vapor};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn vaporization_enthalpy_values() {
    let l273 = phase::vaporization_enthalpy(Temperature::new(273.15))
        .expect("sat")
        .value();
    let l373 = phase::vaporization_enthalpy(Temperature::new(373.15))
        .expect("sat")
        .value();
    eprintln!(
        "L_vap(273.15 K) = {:.3} kJ/kg (card: about 2500.9)",
        l273 / 1e3
    );
    eprintln!(
        "L_vap(373.15 K) = {:.3} kJ/kg (about 2257 kJ/kg in the literature; not checked here)",
        l373 / 1e3
    );
    assert!((l273 / 1e3 - 2500.9).abs() < 0.5, "L_vap(273.15) = {l273}");
    assert!((l373 / 1e3 - 2257.0).abs() < 2.0, "L_vap(373.15) = {l373}");
}

#[test]
fn sublimation_enthalpy_at_triple_point() {
    let ls = phase::sublimation_enthalpy(Temperature::new(273.16))
        .expect("subl")
        .value();
    eprintln!(
        "L_subl(273.16 K) = {:.3} kJ/kg (card: about 2834)",
        ls / 1e3
    );
    assert!((ls / 1e3 - 2834.0).abs() < 1.0, "L_subl = {ls}");
}

/// Clausius-Clapeyron for the vapour-liquid line: dp/dT = L / (T (v_v - v_l)).
/// The derivative of p_s is taken numerically from IF97 region 4.
#[test]
fn clausius_clapeyron_vaporization() {
    for &t in &[273.16, 373.15] {
        let h = 1e-3;
        let p_of = |x: f64| {
            saturation::saturation_pressure(Temperature::new(x))
                .expect("sat")
                .value()
        };
        let dp_dt = (p_of(t + h) - p_of(t - h)) / (2.0 * h);
        let p = Pressure::new(p_of(t));
        let tt = Temperature::new(t);
        let l = phase::vaporization_enthalpy(tt).expect("L").value();
        let v_v = 1.0 / vapor::properties(tt, p).expect("vapour").density.value();
        let v_l = 1.0 / liquid::properties(tt, p).expect("liquid").density.value();
        let cc = l / (t * (v_v - v_l));
        let e = rel(dp_dt, cc);
        eprintln!(
            "CC vaporization at {t} K: dp/dT = {dp_dt:.6e}, L/(T dv) = {cc:.6e}, rel {e:.3e}"
        );
        assert!(e < 1e-3, "CC mismatch at {t} K: rel {e:e}");
    }
}

/// Clausius-Clapeyron for the sublimation curve at the triple point.
#[test]
fn clausius_clapeyron_sublimation() {
    let t = 273.16;
    // Backward difference: the sublimation equation is only valid up to the triple point.
    let h = 1e-4;
    let p_of = |x: f64| {
        meltsub::sublimation_pressure(Temperature::new(x))
            .expect("subl")
            .value()
    };
    let dp_dt = (p_of(t) - p_of(t - h)) / h;
    let tt = Temperature::new(t);
    let p = Pressure::new(611.657);
    let l = phase::sublimation_enthalpy(tt).expect("L").value();
    let v_v = 1.0 / vapor::properties(tt, p).expect("vapour").density.value();
    let v_i = 1.0 / ice::properties(tt, p).expect("ice").density.value();
    let cc = l / (t * (v_v - v_i));
    let e = rel(dp_dt, cc);
    eprintln!("CC sublimation at tt: dp/dT = {dp_dt:.6e}, L/(T dv) = {cc:.6e}, rel {e:.3e}");
    assert!(e < 1e-3, "CC sublimation mismatch: rel {e:e}");
}

/// Hess relation at the triple point: L_sub = L_vap + L_fus when the three reference states agree.
#[test]
fn hess_relation_at_triple_point() {
    let t = Temperature::new(273.16);
    let l_sub = phase::sublimation_enthalpy(t).expect("subl").value();
    let l_vap = phase::vaporization_enthalpy(t).expect("vap").value();
    let l_fus = phase::latent_heat_of_fusion(Pressure::new(611.657))
        .expect("fus")
        .value();
    let residual = l_sub - (l_vap + l_fus);
    eprintln!(
        "Hess at triple point: L_sub = {l_sub:.3} J/kg, L_vap + L_fus = {:.3} J/kg, residual = {residual:.3e} J/kg",
        l_vap + l_fus
    );
    assert!(residual.abs() < 1.0, "Hess residual {residual} J/kg");
}

/// The fusion latent heat is `h_water - h_ice` on the same reference, with the aligned ice
/// enthalpy (the API contract for the enthalpy method, T-0103).
#[test]
fn latent_heat_of_fusion_is_enthalpy_difference() {
    for &p in &[611.657, 101_325.0] {
        let pa = Pressure::new(p);
        let tm = phase::melting_temperature(pa).expect("Tm");
        let h_w = liquid::properties(tm, pa).expect("liquid").enthalpy.value();
        let h_i = phase::aligned_ice_enthalpy(tm, pa)
            .expect("aligned ice")
            .value();
        let latent = phase::latent_heat_of_fusion(pa).expect("fusion").value();
        assert!(
            (h_w - h_i - latent).abs() < 1e-6,
            "p={p}: h_w - h_i = {} vs {latent}",
            h_w - h_i
        );
        eprintln!("fusion at p={p} Pa: {latent:.3} J/kg");
    }
}

/// The aligned ice enthalpy differs from the R10-06 value only by the triple-point offset.
#[test]
fn aligned_ice_enthalpy_is_offset_by_triple_point_constant() {
    let t = Temperature::new(273.152_519);
    let p = Pressure::new(101_325.0);
    let raw = ice::properties(t, p).expect("ice").enthalpy.value();
    let aligned = phase::aligned_ice_enthalpy(t, p).expect("aligned").value();
    let offset = phase::triple_point_gibbs_offset().expect("offset").value();
    assert!(
        (aligned - raw - offset).abs() < 1e-9,
        "shift {} vs offset {offset}",
        aligned - raw
    );
}
