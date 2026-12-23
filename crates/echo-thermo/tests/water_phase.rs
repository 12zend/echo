//! 水と氷の相平衡の検査：融点、融解の潜熱、密度の最大温度、氷の浮き。
//!
//! 比較対象は R10-06(2009) の Table 6 と文書の融点（273.152 519 K）、R7-97 の潜熱の概算
//! （約 333.4 kJ/kg）、および 3.98 °C（密度の最大）。

use echo_core::units::{Pressure, Temperature};
use echo_thermo::water::{NORMAL_PRESSURE_PA, TRIPLE_POINT_P_PA, WaterError, ice, liquid, phase};

/// Melting temperature at p0 from R10-06(2009) §5 (IAPWS-95 liquid), K.
const DOC_MELTING_T_K: f64 = 273.152_519;

/// The reference-state offset at the triple point is reported, not assumed to vanish. It is
/// 0.0168 J/kg here: the IF97 entropy at the triple point is -6.2e-5 J/(kg K) rather than 0 (the
/// IAPWS-95 reference gives g = 0.611 784 J/kg). Applying it is what brings the melting point
/// to the document value (see `melting_temperature_at_normal_pressure`).
#[test]
fn triple_point_offset_is_reported_and_small() {
    let off = phase::triple_point_gibbs_offset()
        .expect("triple point")
        .value();
    eprintln!("triple-point g offset (liquid - ice) = {off:e} J/kg");
    assert!(off.abs() < 0.05, "offset {off} J/kg");
}

#[test]
fn melting_temperature_at_normal_pressure() {
    let tm = phase::melting_temperature(Pressure::new(NORMAL_PRESSURE_PA))
        .expect("melting point")
        .value();
    eprintln!(
        "melting temperature at p0 = {tm:.9} K (document {DOC_MELTING_T_K} K, difference {:e} K)",
        tm - DOC_MELTING_T_K
    );
    assert!((tm - DOC_MELTING_T_K).abs() < 1e-4, "T_m = {tm}");
}

#[test]
fn melting_temperature_at_triple_point_pressure_is_triple_point() {
    let tm = phase::melting_temperature(Pressure::new(TRIPLE_POINT_P_PA))
        .expect("melting point at triple point pressure")
        .value();
    assert!((tm - 273.16).abs() < 1e-9, "T_m(pt) = {tm}");
}

#[test]
fn latent_heat_of_fusion_is_about_333_4_kj_per_kg() {
    let dh_p0 = phase::latent_heat_of_fusion(Pressure::new(NORMAL_PRESSURE_PA))
        .expect("latent heat")
        .value();
    eprintln!("latent heat of fusion at p0 = {dh_p0:.3} J/kg");
    assert!((dh_p0 - 333.4e3).abs() < 100.0, "dh = {dh_p0}");
}

#[test]
fn density_maximum_is_near_3_98_c() {
    let t = phase::density_maximum_temperature(Pressure::new(NORMAL_PRESSURE_PA))
        .expect("density maximum")
        .value();
    eprintln!(
        "temperature of maximum density at p0 = {t:.4} K ({:.4} C)",
        t - 273.15
    );
    assert!((t - 277.13).abs() < 0.02, "T_max = {t}");
}

/// Density at the maximum is larger than at 0 C and 4 C on both sides (the anomaly is real).
#[test]
fn density_anomaly_sign() {
    let p = Pressure::new(NORMAL_PRESSURE_PA);
    let rho = |t: f64| {
        liquid::properties(Temperature::new(t), p)
            .expect("liquid")
            .density
            .value()
    };
    assert!(rho(277.13) > rho(273.15));
    assert!(rho(277.13) > rho(283.15));
}

/// Floating ice: the ratio of the ice and water densities at the melting point gives the
/// fraction of ice above the water surface (about 8 %).
#[test]
fn floating_ice_is_about_8_percent_above_water() {
    let p = Pressure::new(NORMAL_PRESSURE_PA);
    let t = Temperature::new(273.15);
    let rho_w = liquid::properties(t, p).expect("liquid").density.value();
    let rho_i = ice::properties(t, p).expect("ice").density.value();
    let above = 1.0 - rho_i / rho_w;
    eprintln!(
        "ice above water: {:.3} % (rho_i = {rho_i:.3}, rho_w = {rho_w:.3})",
        100.0 * above
    );
    assert!(
        (0.075..=0.09).contains(&above),
        "above-water fraction {above}"
    );
}

#[test]
fn melting_pressure_outside_range_is_error() {
    let below = phase::melting_temperature(Pressure::new(100.0));
    let above = phase::melting_temperature(Pressure::new(2.0e5));
    assert!(matches!(below, Err(WaterError::OutOfRange { .. })));
    assert!(matches!(above, Err(WaterError::OutOfRange { .. })));
}
