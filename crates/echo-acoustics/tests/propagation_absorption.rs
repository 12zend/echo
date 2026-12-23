//! Tests for atmospheric absorption (PH-17-027).

use echo_acoustics::propagation::absorption::{
    AbsorptionError, Atmosphere, DynamicViscosity, SpecificHeat, ThermalConductivity,
    iso_9613_1_attenuation, iso_classical_attenuation, relaxation_frequencies,
    saturation_vapor_pressure_iso, stokes_kirchhoff_attenuation, to_db_per_km,
};
use echo_core::units::{Density, Dimensionless, Frequency, Pressure, Temperature, Velocity};

#[test]
fn saturation_pressure_and_molar_humidity_match_reference() {
    let t = Temperature::new(293.15);
    let p = Pressure::new(101_325.0);
    let p_sat = saturation_vapor_pressure_iso(t).value();
    // Card/steam-table value 2339 Pa; ISO 9613-1 fit gives 2336.63 Pa (0.1 %).
    assert!((p_sat - 2339.0).abs() / 2339.0 < 0.002, "p_sat = {p_sat}");
    assert!((p_sat - 2336.6305).abs() < 0.01, "p_sat = {p_sat}");
    let atm = Atmosphere::new(t, p, Dimensionless::new(0.5));
    let h = atm.molar_humidity_percent();
    // h = 0.5 * 2336.63 / 101325 * 100 = 1.1530 %.
    assert!((h - 1.1530375).abs() < 1.0e-5, "h = {h}");
    let (f_o, f_n) = relaxation_frequencies(t, p, h);
    assert!(
        (f_o.value() - 35_413.86).abs() / 35_413.86 < 1.0e-5,
        "frO = {}",
        f_o.value()
    );
    assert!(
        (f_n.value() - 331.85).abs() / 331.85 < 1.0e-5,
        "frN = {}",
        f_n.value()
    );
}

fn t0_plus_iso_values() {
    let eta = DynamicViscosity::new(1.81e-5);
    let kappa = ThermalConductivity::new(0.0257);
    let cp = SpecificHeat::new(1005.0);
    let cv = SpecificHeat::new(718.0);
    let rho = Density::new(1.204);
    let c = Velocity::new(343.2);
    let t = Temperature::new(293.15);
    let p = Pressure::new(101_325.0);

    let a1 = stokes_kirchhoff_attenuation(Frequency::new(1000.0), rho, c, eta, kappa, cp, cv);
    let a4 = stokes_kirchhoff_attenuation(Frequency::new(4000.0), rho, c, eta, kappa, cp, cv);
    // Card values: about 0.12 and 1.9 dB/km.
    assert!(
        (to_db_per_km(a1) - 0.1210).abs() < 0.002,
        "0.12 check: {}",
        to_db_per_km(a1)
    );
    assert!(
        (to_db_per_km(a4) - 1.9364).abs() < 0.02,
        "1.9 check: {}",
        to_db_per_km(a4)
    );
    // Classical attenuation scales as f²: ratio at 4 kHz / 1 kHz is exactly 16.
    assert!((to_db_per_km(a4) / to_db_per_km(a1) - 16.0).abs() < 1.0e-10);

    // ISO classical term at 1 kHz ≈ 0.160 dB/km (card: about 0.16).
    let iso1 = iso_classical_attenuation(Frequency::new(1000.0), t, p);
    assert!(
        (to_db_per_km(iso1) - 0.1598).abs() < 0.002,
        "iso classical {}",
        to_db_per_km(iso1)
    );
    // Stokes–Kirchhoff is smaller by the rotational-relaxation share ~ 1/4:
    // ratio T0 / ISO = 0.756 ≈ 3/4.
    let ratio = to_db_per_km(a1) / to_db_per_km(iso1);
    assert!((ratio - 0.756).abs() < 0.01, "ratio {ratio}");
    // ISO classical term also scales as f².
    let iso4 = iso_classical_attenuation(Frequency::new(4000.0), t, p);
    assert!((to_db_per_km(iso4) / to_db_per_km(iso1) - 16.0).abs() < 1.0e-10);
}

#[test]
fn stokes_kirchhoff_classical_term_matches_card_and_scaling() {
    t0_plus_iso_values();
}

#[test]
fn iso_9613_1_matches_card_values_for_20c_50pct() {
    let atm = Atmosphere::new(
        Temperature::new(293.15),
        Pressure::new(101_325.0),
        Dimensionless::new(0.5),
    );
    // Card table values (unverified against the original ISO table):
    // 1 kHz ≈ 4.7 dB/km, 4 kHz ≈ 30 dB/km, 10 kHz ≈ 159 dB/km.
    for (f, expected) in [(1000.0, 4.7), (4000.0, 30.0), (10_000.0, 159.0)] {
        let att = iso_9613_1_attenuation(Frequency::new(f), &atm).unwrap();
        let db = to_db_per_km(att);
        assert!(
            (db - expected).abs() / expected < 0.02,
            "f = {f} Hz: {db} dB/km vs expected {expected}"
        );
    }
    // Total attenuation is always above the classical term and the ratio
    // decreases as the frequency leaves the relaxation range.
    let mut prev_ratio = f64::INFINITY;
    for f in [1000.0, 4000.0, 10_000.0] {
        let total = iso_9613_1_attenuation(Frequency::new(f), &atm)
            .unwrap()
            .value();
        let classical =
            iso_classical_attenuation(Frequency::new(f), atm.temperature, atm.pressure).value();
        assert!(total > classical);
        let ratio = total / classical;
        assert!(ratio < prev_ratio);
        prev_ratio = ratio;
    }
    // Low-frequency trend: the total attenuation approaches the f² law as f
    // drops below the nitrogen relaxation frequency (~332 Hz). At 50–100 Hz
    // the remaining O(f²/f_rN²) correction is about 5–10 %.
    let atm50 = Atmosphere::new(
        Temperature::new(293.15),
        Pressure::new(101_325.0),
        Dimensionless::new(0.5),
    );
    let a50 = iso_9613_1_attenuation(Frequency::new(50.0), &atm50)
        .unwrap()
        .value();
    let a100 = iso_9613_1_attenuation(Frequency::new(100.0), &atm50)
        .unwrap()
        .value();
    let ratio_low = a100 / a50;
    assert!(
        ratio_low > 3.5 && ratio_low < 4.0,
        "low-f scaling ratio {ratio_low}"
    );
}

#[test]
fn humidity_and_temperature_change_the_spectrum() {
    let t20 = Temperature::new(293.15);
    let p = Pressure::new(101_325.0);
    let dry = Atmosphere::new(t20, p, Dimensionless::new(0.10));
    let humid = Atmosphere::new(t20, p, Dimensionless::new(0.90));
    // At 10 kHz dry air is much more attenuating than humid air.
    let a_dry = to_db_per_km(iso_9613_1_attenuation(Frequency::new(10_000.0), &dry).unwrap());
    let a_humid = to_db_per_km(iso_9613_1_attenuation(Frequency::new(10_000.0), &humid).unwrap());
    assert!(a_dry > 2.0 * a_humid, "dry {a_dry}, humid {a_humid}");
    // Temperature shifts the relaxation frequencies and the total attenuation.
    let cold = Atmosphere::new(Temperature::new(273.15), p, Dimensionless::new(0.5));
    let warm = Atmosphere::new(Temperature::new(313.15), p, Dimensionless::new(0.5));
    let a_cold = to_db_per_km(iso_9613_1_attenuation(Frequency::new(1000.0), &cold).unwrap());
    let a_20 = to_db_per_km(
        iso_9613_1_attenuation(
            Frequency::new(1000.0),
            &Atmosphere::new(t20, p, Dimensionless::new(0.5)),
        )
        .unwrap(),
    );
    let a_warm = to_db_per_km(iso_9613_1_attenuation(Frequency::new(1000.0), &warm).unwrap());
    assert!(
        a_cold > a_20 && a_warm > a_20,
        "cold {a_cold}, 20C {a_20}, warm {a_warm}"
    );
}

#[test]
fn out_of_range_requests_are_errors() {
    let atm = Atmosphere::new(
        Temperature::new(293.15),
        Pressure::new(101_325.0),
        Dimensionless::new(0.5),
    );
    assert_eq!(
        iso_9613_1_attenuation(Frequency::new(20.0), &atm),
        Err(AbsorptionError::OutOfIsoRange)
    );
    assert_eq!(
        iso_9613_1_attenuation(Frequency::new(20_000.0), &atm),
        Err(AbsorptionError::OutOfIsoRange)
    );
    let dry = Atmosphere::new(
        Temperature::new(293.15),
        Pressure::new(101_325.0),
        Dimensionless::new(0.05),
    );
    assert_eq!(
        iso_9613_1_attenuation(Frequency::new(1000.0), &dry),
        Err(AbsorptionError::OutOfIsoRange)
    );
    let hot = Atmosphere::new(
        Temperature::new(350.0),
        Pressure::new(101_325.0),
        Dimensionless::new(0.5),
    );
    assert_eq!(
        iso_9613_1_attenuation(Frequency::new(1000.0), &hot),
        Err(AbsorptionError::OutOfIsoRange)
    );
    let bad = Atmosphere::new(
        Temperature::new(293.15),
        Pressure::new(-1.0),
        Dimensionless::new(0.5),
    );
    assert_eq!(
        iso_9613_1_attenuation(Frequency::new(1000.0), &bad),
        Err(AbsorptionError::InvalidState)
    );
}
