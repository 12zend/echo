//! 空気と水蒸気の輸送係数、自然対流の相関式の検査。
//!
//! 比較対象は源の式の係数（Marrero & Mason 1972 の表 13、Sutherland の定数）と、
//! 式の性質（べき乗の関係、単調性、範囲外のエラー）。
//!
//! Terms: PH-06-045, PH-05-001

use echo_core::units::{Pressure, Temperature};
use echo_thermo::humid::convection::churchill_chu_nusselt;
use echo_thermo::humid::transport::{
    air_dynamic_viscosity, air_thermal_conductivity, vapour_diffusivity,
};

#[test]
fn sutherland_viscosity_reproduces_its_reference_value() {
    // mu(T0 = 273.15 K) = mu0 exactly (1.716e-5 Pa s, CFD-Wiki Sutherland's law).
    let mu = air_dynamic_viscosity(Temperature::new(273.15))
        .expect("range")
        .value();
    assert!((mu - 1.716e-5).abs() < 1e-15, "mu = {mu}");
}

#[test]
fn sutherland_viscosity_at_20c_is_close_to_the_textbook_value() {
    // Textbook value of dry air at 293 K is about 1.81e-5 Pa s. Weak check, 0.5 % tolerance.
    let mu = air_dynamic_viscosity(Temperature::new(293.15))
        .expect("range")
        .value();
    assert!(((mu - 1.81e-5) / 1.81e-5).abs() < 5e-3, "mu = {mu}");
}

#[test]
fn air_viscosity_range_is_enforced() {
    assert!(air_dynamic_viscosity(Temperature::new(200.0)).is_err());
    assert!(air_dynamic_viscosity(Temperature::new(450.0)).is_err());
}

#[test]
fn air_conductivity_is_close_to_textbook_at_room_temperature() {
    // Dry air at 293 K: about 0.0257 W/(m K). Weak check, 3 % tolerance (要確認 の定数).
    let k = air_thermal_conductivity(Temperature::new(293.15))
        .expect("range")
        .value();
    assert!(((k - 0.0257) / 0.0257).abs() < 0.03, "k = {k}");
}

#[test]
fn vapour_diffusivity_follows_the_published_power_laws() {
    // D ∝ T^{2.072} at fixed p (exponent of the Marrero & Mason fit, air-H2O).
    let p = Pressure::new(101_325.0);
    let d1 = vapour_diffusivity(Temperature::new(300.0), p)
        .expect("range")
        .value();
    let d2 = vapour_diffusivity(Temperature::new(350.0), p)
        .expect("range")
        .value();
    let exponent = (d2 / d1).ln() / (350.0_f64 / 300.0).ln();
    assert!((exponent - 2.072).abs() < 1e-12, "exponent = {exponent}");

    // D ∝ 1/p at fixed T.
    let dp = vapour_diffusivity(Temperature::new(300.0), Pressure::new(50_662.5))
        .expect("range")
        .value();
    assert!(((dp / d1) - 2.0).abs() < 1e-12);
}

#[test]
fn vapour_diffusivity_at_room_conditions_is_about_0_25_cm2_per_s() {
    // Analytic evaluation of the fit at 298.15 K, 1 atm: 1.87e-6 * 298.15^2.072 cm^2/s = 0.2496.
    let d = vapour_diffusivity(Temperature::new(298.15), Pressure::new(101_325.0))
        .expect("range")
        .value();
    assert!(((d * 1e4) - 0.2496).abs() < 1e-3, "D = {} cm^2/s", d * 1e4);
}

#[test]
fn vapour_diffusivity_range_is_enforced() {
    let p = Pressure::new(101_325.0);
    assert!(vapour_diffusivity(Temperature::new(273.15), p).is_err());
    assert!(vapour_diffusivity(Temperature::new(300.0), Pressure::new(0.0)).is_err());
}

#[test]
fn churchill_chu_limit_at_zero_rayleigh_is_0_825_squared() {
    let nu = churchill_chu_nusselt(0.0, 0.707).expect("Ra = 0");
    assert!((nu - 0.825_f64.powi(2)).abs() < 1e-14, "Nu = {nu}");
}

#[test]
fn churchill_chu_increases_with_rayleigh_and_decreases_with_prandtl() {
    let mut last = 0.0;
    for ra in [1.0, 1e2, 1e4, 1e6, 1e8, 1e10] {
        let nu = churchill_chu_nusselt(ra, 0.707).expect("range");
        assert!(nu > last, "Nu not increasing at Ra {ra}");
        last = nu;
    }
    // At fixed Ra, Nu grows with Pr (the bracket shrinks as Pr grows, so the term increases).
    let a = churchill_chu_nusselt(1e6, 0.1).expect("range");
    let b = churchill_chu_nusselt(1e6, 0.707).expect("range");
    let c = churchill_chu_nusselt(1e6, 7.0).expect("range");
    assert!(a < b && b < c, "a={a} b={b} c={c}: should increase with Pr");
}

#[test]
fn churchill_chu_rejects_out_of_range_inputs() {
    assert!(churchill_chu_nusselt(2e12, 0.7).is_err());
    assert!(churchill_chu_nusselt(-1.0, 0.7).is_err());
    assert!(churchill_chu_nusselt(1e6, 0.0).is_err());
}
