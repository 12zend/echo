//! 湿り空気の状態（露点、分圧、密度）の検査。
//!
//! 比較対象は IF97 の飽和線（別の経路で検査済み）と、理想気体の法則による手計算の値。
//! 公表の湿り空気の表との比較は未実施（`data/thermo/humid_air/README.md`）。
//!
//! Terms: PH-06-045, PH-06-044

use echo_core::units::{Pressure, Temperature};
use echo_thermo::humid::air::{MoistAir, dry_air_density};
use echo_thermo::water::saturation;

fn moist(t_c: f64, rh: f64) -> MoistAir {
    MoistAir::new(Temperature::new(t_c + 273.15), Pressure::new(101_325.0), rh).expect("valid")
}

#[test]
fn vapour_pressure_is_relative_humidity_times_saturation() {
    let air = moist(20.0, 0.5);
    let ps = saturation::saturation_pressure(Temperature::new(293.15))
        .expect("in range")
        .value();
    let e = air.vapour_pressure().expect("e < p").value();
    assert!(
        (e - 0.5 * ps).abs() <= 1e-9 * ps,
        "e = {e}, 0.5 p_s = {}",
        0.5 * ps
    );
}

#[test]
fn dew_point_at_saturation_equals_air_temperature() {
    for t_c in [5.0, 20.0, 35.0] {
        let td = moist(t_c, 1.0).dew_point().expect("dew point").value();
        assert!(
            (td - (t_c + 273.15)).abs() < 1e-6,
            "T = {t_c} C at RH 100 %: dew point {td} K"
        );
    }
}

#[test]
fn dew_point_round_trips_through_saturation_pressure() {
    // p_s(T_d) must reproduce the vapour pressure e exactly (inverse-function check).
    for (t_c, rh) in [(20.0, 0.3), (25.0, 0.7), (12.0, 0.45), (30.0, 0.9)] {
        let air = moist(t_c, rh);
        let e = air.vapour_pressure().expect("e").value();
        let td = air.dew_point().expect("dew point");
        let ps_td = saturation::saturation_pressure(td).expect("range").value();
        assert!(
            ((ps_td - e) / e).abs() < 1e-9,
            "T={t_c} RH={rh}: {ps_td} vs {e}"
        );
        assert!(td.value() < Temperature::new(t_c + 273.15).value());
    }
}

#[test]
fn dew_point_of_20c_50_percent_is_near_9_3c() {
    // Card anchor: 20 C, 50 % gives a dew point of about 9.3 C. The published moist-air table
    // comparison is not done yet; this bound only checks the card anchor.
    let td_c = moist(20.0, 0.5).dew_point().expect("dew point").value() - 273.15;
    assert!((9.2..9.35).contains(&td_c), "dew point {td_c} C");
}

#[test]
fn vapour_mass_fraction_rises_with_relative_humidity_and_vanishes_when_dry() {
    assert_eq!(moist(20.0, 0.0).vapour_mass_fraction().expect("Y"), 0.0);
    let mut last = 0.0;
    for rh in [0.1, 0.3, 0.5, 0.7, 0.9] {
        let y = moist(20.0, rh).vapour_mass_fraction().expect("Y");
        assert!(y > last, "Y not increasing at RH {rh}");
        last = y;
    }
}

#[test]
fn dry_air_density_matches_ideal_gas_law_by_hand() {
    // rho = p M_a / (R T) = 101325 * 0.02896546 / (8.314462618 * 293.15) = 1.20413 kg/m^3.
    let rho = dry_air_density(Temperature::new(293.15), Pressure::new(101_325.0)).value();
    assert!((rho - 1.2041).abs() < 1e-4, "rho = {rho}");
}

#[test]
fn moist_air_is_lighter_than_dry_air_at_the_same_state() {
    let dry = moist(20.0, 0.0).density().expect("rho").value();
    let wet = moist(20.0, 1.0).density().expect("rho").value();
    assert!(wet < dry, "moist {wet} should be lighter than dry {dry}");
    // The relative change is about 1 % at 20 C and saturation (order check only).
    assert!(((dry - wet) / dry) > 0.001 && ((dry - wet) / dry) < 0.02);
}

#[test]
fn out_of_range_humidity_is_rejected() {
    let t = Temperature::new(293.15);
    let p = Pressure::new(101_325.0);
    assert!(MoistAir::new(t, p, -0.1).is_err());
    assert!(MoistAir::new(t, p, 1.1).is_err());
    assert!(MoistAir::new(t, Pressure::new(0.0), 0.5).is_err());
}
