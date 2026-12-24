//! Model checks for the global-circulation relations of T-0361.
//!
//! Terms: PH-09-008, PH-09-032, PH-09-033, PH-09-037, PH-09-040, PH-09-041,
//! PH-09-042, PH-09-061, PH-09-065

use core::f64::consts::PI;

use echo_atmos::global_circulation::{
    EnsoRates, EnsoState, aerosol_direct_forcing, beta_parameter, coriolis, enso_step,
    gravity_wave_omega, hadley_angular_momentum_wind, ice_albedo_sensitivity, ice_energy_imbalance,
    ice_equilibria, monsoon_seasonal_contrast, monsoon_wind, planetary_albedo, rossby_omega,
    rossby_phase_speed, stationary_wavenumber, thermal_wind_shear, tidal_critical_latitude,
    tidal_frequency, two_stream_layer, twomey_optical_depth,
};
use echo_core::units::{Acceleration, Dimensionless, Frequency, Length, Temperature, Time};

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1.0e-300)
}

#[test]
fn jet_thermal_wind_matches_the_card() {
    let omega = Frequency::new(7.292115e-5);
    let lat = Dimensionless::new(45.0_f64.to_radians());
    let f = coriolis(omega, lat);
    let shear = thermal_wind_shear(
        Acceleration::new(9.80665),
        f,
        Temperature::new(250.0),
        -1.0e-5,
    )
    .expect("shear");
    let du = shear.value() * 10_000.0;
    assert!((du - 38.0).abs() / 38.0 < 3.0e-3, "du = {du}");
    assert!(
        thermal_wind_shear(
            Acceleration::new(9.8),
            Frequency::new(0.0),
            Temperature::new(250.0),
            -1.0e-5
        )
        .is_err()
    );
}

#[test]
fn waves_have_the_expected_dispersion_and_limits() {
    let omega = Frequency::new(7.292115e-5);
    let a = Length::new(6.371e6);
    let lat = Dimensionless::new(45.0_f64.to_radians());
    let beta = beta_parameter(omega, a, lat).expect("beta");
    assert!((beta - 1.6186e-11).abs() / 1.6186e-11 < 1.0e-3);
    let lambda = 5.0e6;
    let k = 2.0 * PI / lambda;
    let om = rossby_omega(beta, k, 0.0, f64::INFINITY).expect("omega");
    assert!((om + 1.2881e-5).abs() / 1.2881e-5 < 2.0e-3, "omega = {om}");
    let c = rossby_phase_speed(beta, k, 0.0, f64::INFINITY).expect("c");
    assert!((c + 10.25).abs() / 10.25 < 2.0e-3, "c = {c}");
    let n = Frequency::new(0.01);
    assert!(gravity_wave_omega(n, 1.0e9, 1.0).expect("g").is_finite());
    let low = gravity_wave_omega(n, 1.0e-9, 1.0).expect("g");
    assert!((low - 1.0e-11).abs() / 1.0e-11 < 1.0e-6);
    let (kk, _) = stationary_wavenumber(beta, 20.0).expect("k");
    assert!((kk - 9.0e-7).abs() / 9.0e-7 < 1.0e-2);
}

#[test]
fn enso_oscillator_and_aerosol_two_stream() {
    let rates = EnsoRates {
        alpha: Frequency::new(1.426e-8),
        beta: 1.0e-8,
        gamma: 2.0e-9,
        rho: 2.48e-7,
        r: Frequency::new(1.2677e-8),
    };
    let mut s = EnsoState {
        temperature: 0.3,
        depth: 0.0,
    };
    let mut max_abs = 0.0_f64;
    for _ in 0..2000 {
        s = enso_step(s, &rates, 10.0 * 86400.0).expect("step");
        max_abs = max_abs.max(s.temperature.abs());
    }
    assert!(s.temperature.is_finite() && max_abs > 0.1);
    let layer = two_stream_layer(10.0, 0.85, 1.0).expect("layer");
    let r = planetary_albedo(&layer, 0.0).expect("r");
    assert!((r - 0.4286).abs() < 1.0e-3);
    assert!((layer.reflectance + layer.transmittance - 1.0).abs() < 1.0e-12);
    let abs_layer = two_stream_layer(0.15, 0.75, 0.9).expect("abs");
    let f_dark = aerosol_direct_forcing(340.25, &abs_layer, 0.05).expect("f");
    let f_bright = aerosol_direct_forcing(340.25, &abs_layer, 0.85).expect("f");
    assert!(f_dark < 0.0 && f_bright > 0.0);
    assert!(rel(twomey_optical_depth(1.0, 2.0).expect("tau"), 2.0_f64.cbrt()) < 1e-12);
}

#[test]
fn hadley_monsoon_rossby_and_tides() {
    let omega = Frequency::new(7.292115e-5);
    let a = Length::new(6.371e6);
    let u = hadley_angular_momentum_wind(omega, a, Dimensionless::new(30.0_f64.to_radians()))
        .expect("u");
    assert!((u.value() - 134.11).abs() / 134.11 < 2.0e-3);
    let modify = monsoon_seasonal_contrast(1.0, Dimensionless::new(0.0), 172.0, 1.0);
    assert_eq!(modify, 0.0);
    let f30 = coriolis(omega, Dimensionless::new(30.0_f64.to_radians()));
    let w = monsoon_wind(
        Acceleration::new(9.8),
        f30,
        Temperature::new(300.0),
        1.0e-6,
        1.0,
        Length::new(10_000.0),
    )
    .expect("w");
    assert!(w.value().abs() > 0.0);
    let beta = beta_parameter(omega, a, Dimensionless::new(45.0_f64.to_radians())).expect("b");
    assert!((beta - 1.6186e-11).abs() / 1.6186e-11 < 2.0e-3);
    let crit = tidal_critical_latitude(Time::new(86_400.0), omega)
        .expect("crit")
        .expect("some");
    assert!((crit.value().to_degrees() - 29.9).abs() < 0.1);
    assert!(
        rel(
            tidal_frequency(Time::new(43_200.0)).expect("f").value()
                / tidal_frequency(Time::new(86_400.0)).expect("f").value(),
            2.0
        ) < 1e-12
    );
}

#[test]
fn ice_albedo_card_example_and_bistability() {
    let sens =
        ice_albedo_sensitivity(263.15, 340.25, 2.09, 0.1, 0.5, 0.001, 263.15, 1.0).expect("sens");
    let alpha_mid = 0.3;
    let amp = sens / ((1.0 - alpha_mid) / 2.09);
    assert!((amp - 1.194).abs() < 1.0e-3, "amp = {amp}");
    let roots = ice_equilibria(
        180.0, 380.0, 340.25, 203.3, 2.09, 0.1, 0.6, 0.0015, 270.0, 9.0,
    );
    assert_eq!(roots.len(), 3, "roots = {roots:?}");
    for t in &roots {
        let f = ice_energy_imbalance(*t, 340.25, 203.3, 2.09, 0.1, 0.6, 0.0015, 270.0, 9.0);
        assert!(f.abs() < 1.0e-6, "root {t} residual {f}");
    }
}
