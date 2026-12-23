//! 氷 Ih の熱伝導率（Yen 1981、CRREL Report 81-10、式 (33)）の検査。
//!
//! 比較対象は同報告の本文（式 (33)、0 ℃ で「約 2.2 W/(m K)」）。文献の別の値は未確認。

use echo_core::units::Temperature;
use echo_thermo::water::{WaterError, ice};

#[test]
fn yen_eq33_values() {
    let k273 = ice::thermal_conductivity(Temperature::new(273.15))
        .expect("range")
        .value();
    let k250 = ice::thermal_conductivity(Temperature::new(250.0))
        .expect("range")
        .value();
    eprintln!("Yen Eq. (33): lambda(273.15 K) = {k273:.4} W/(m K) (report text: about 2.2)");
    eprintln!("Yen Eq. (33): lambda(250 K) = {k250:.4} W/(m K)");
    // Eq. (33) evaluated directly: 9.828 exp(-0.0057 * 273.15).
    let direct = 9.828 * (-0.0057f64 * 273.15).exp();
    assert!((k273 - direct).abs() < 1e-12);
    // The report's own statement is 2.2 W/(m K) near 273 K; Eq. (33) is about 6 % lower.
    assert!((k273 - 2.2).abs() / 2.2 < 0.08, "lambda(273.15) = {k273}");
}

#[test]
fn ice_conductivity_range_is_enforced() {
    assert!(matches!(
        ice::thermal_conductivity(Temperature::new(273.5)),
        Err(WaterError::OutOfRange { .. })
    ));
    assert!(matches!(
        ice::thermal_conductivity(Temperature::new(100.0)),
        Err(WaterError::OutOfRange { .. })
    ));
}
