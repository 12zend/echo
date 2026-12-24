//! Model checks for the storm relations of T-0360.
//!
//! Terms: PH-09-028, PH-09-029, PH-09-030, PH-09-031, PH-09-043, PH-09-044,
//! PH-09-045, PH-09-049, PH-09-050, PH-09-051

use core::f64::consts::{E, PI};

use echo_atmos::storms::{
    HodographPoint, HollandCyclone, RankineVortex, blowing_snow_flux, buoyancy, downburst_outflow,
    dust_flux, eady_growth_rate, evaporative_cooling, friction_velocity, frontogenesis_rk4,
    gust_front_speed, koschmieder_visibility, reduced_gravity, snow_adhesion_efficiency,
    snow_mass_per_length, snow_mass_rate, snow_relative_speed, solid_body_vorticity,
    stokes_settling_speed, storm_relative_helicity, thermal_wind_shear,
    threshold_friction_velocity, updraft_limit,
};
use echo_core::units::{
    Acceleration, Density, Dimensionless, Frequency, Length, Pressure, Temperature, Time, Velocity,
};

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1.0e-300)
}

#[test]
fn rankine_vortex_balances_and_splits_the_pressure_drop() {
    let v = RankineVortex::new(Velocity::new(100.0), Length::new(100.0), Density::new(1.2))
        .expect("vortex");
    assert!(
        rel(
            v.tangential_speed(Length::new(100.0)).expect("v").value(),
            100.0
        ) < 1e-12
    );
    assert!(
        rel(
            v.tangential_speed(Length::new(200.0)).expect("v").value(),
            50.0
        ) < 1e-12
    );
    let total = v.centre_pressure_drop().value();
    assert!((total - 12_000.0).abs() < 1e-9);
    assert!((v.pressure_drop(Length::new(100.0)).expect("p").value() - 6000.0).abs() < 1e-9);
    assert!((v.pressure_drop(Length::new(1.0e9)).expect("p").value()).abs() < 1e-6);
}

#[test]
fn holland_cyclone_has_the_analytic_peak_at_zero_coriolis() {
    let c = HollandCyclone::new(
        Pressure::new(5000.0),
        Length::new(40_000.0),
        Dimensionless::new(1.5),
        Density::new(1.15),
        Frequency::new(0.0),
    )
    .expect("cyclone");
    let (v, r) = c.peak().expect("peak");
    let expected = (1.5 * 5000.0 / (1.15 * E)).sqrt();
    assert!(rel(v.value(), expected) < 1e-12);
    assert!(rel(r.value(), 40_000.0) < 1e-9);
    // Coriolis term lowers the peak a little.
    let cf = HollandCyclone::new(
        Pressure::new(5000.0),
        Length::new(40_000.0),
        Dimensionless::new(1.5),
        Density::new(1.15),
        Frequency::new(4.99e-5),
    )
    .expect("cyclone f");
    let (vf, rf) = cf.peak().expect("peak f");
    assert!((vf.value() - 48.0).abs() < 0.15, "peak {vf:?}");
    assert!((rf.value() - 39_000.0).abs() < 1600.0, "radius {rf:?}");
    assert_eq!(
        HollandCyclone::rotation_sign(Frequency::new(1e-4)).expect("sign"),
        1
    );
    assert_eq!(
        HollandCyclone::rotation_sign(Frequency::new(-1e-4)).expect("sign"),
        -1
    );
}

#[test]
fn eady_thermal_wind_and_frontogenesis() {
    let sigma = eady_growth_rate(
        Frequency::new(1.0e-4),
        Frequency::new(0.005),
        Frequency::new(0.01),
    )
    .expect("sigma");
    assert!(rel(sigma.value(), 1.55e-5) < 1e-9);
    let shear = thermal_wind_shear(
        Acceleration::new(9.80665),
        Frequency::new(1.0313e-4),
        Temperature::new(280.0),
        Temperature::new(-5.0e-6),
    )
    .expect("shear");
    assert!(shear.value() > 0.0);
    let g_end =
        frontogenesis_rk4(5.0e-6, Frequency::new(1.0e-5), Time::new(3600.0), 100).expect("rk4");
    let exact = 5.0e-6 * (1.0e-5_f64 * 3600.0).exp();
    assert!(rel(g_end, exact) < 1e-10);
}

#[test]
fn downburst_and_gust_front_match_the_card_numbers() {
    let b = buoyancy(
        Acceleration::new(9.8),
        Temperature::new(-3.0),
        Temperature::new(300.0),
    )
    .expect("b");
    assert!(rel(b.value(), -0.098) < 1e-12);
    let v = downburst_outflow(b, Length::new(3000.0)).expect("v");
    assert!(rel(v.value(), (2.0 * 0.098 * 3000.0_f64).sqrt()) < 1e-12);
    let cool = evaporative_cooling(2.501e6, Dimensionless::new(0.005), 1004.0).expect("cool");
    assert!((cool + 12.46).abs() < 0.02);
    let gp = reduced_gravity(
        Acceleration::new(9.8),
        Temperature::new(300.0),
        Temperature::new(297.0),
        Temperature::new(300.0),
    )
    .expect("gp");
    assert!(rel(gp.value(), 0.098) < 1e-12);
    let c = gust_front_speed(Dimensionless::new(0.7), gp, Length::new(500.0)).expect("c");
    assert!(rel(c.value(), 4.9) < 1e-12);
}

#[test]
fn supercell_srh_matches_the_semicircle_integral() {
    let u0 = 15.0;
    let v0 = 10.0;
    let points: Vec<HodographPoint> = (0..=400)
        .map(|i| {
            let t = PI * i as f64 / 400.0;
            HodographPoint {
                height: Length::new(12_000.0 * i as f64 / 400.0),
                east: Velocity::new(u0 * (1.0 - t.cos())),
                north: Velocity::new(v0 * t.sin()),
            }
        })
        .collect();
    let srh = storm_relative_helicity(&points, Velocity::new(u0), Velocity::new(0.0)).expect("srh");
    assert!(rel(srh, PI * u0 * v0) < 1e-4);
    let w = updraft_limit(2500.0).expect("w");
    assert!(rel(w.value(), (5000.0_f64).sqrt()) < 1e-12);
    let zeta = solid_body_vorticity(Velocity::new(30.0), Length::new(2000.0)).expect("z");
    assert!(rel(zeta.value(), 0.03) < 1e-12);
}

#[test]
fn blowing_snow_and_dust_fluxes_and_settling() {
    let us = friction_velocity(
        Velocity::new(10.0),
        Length::new(10.0),
        Length::new(1.0e-3),
        Dimensionless::new(0.4),
    )
    .expect("us");
    assert!((us.value() - 4.0 / (1.0e4_f64).ln()).abs() < 1.0e-12);
    assert!((koschmieder_visibility(39.0).expect("v") - 3.912 / 39.0).abs() < 1e-12);
    let q = blowing_snow_flux(
        us,
        Velocity::new(0.25),
        Density::new(1.2),
        Acceleration::new(9.8),
        Dimensionless::new(1.0),
    )
    .expect("q");
    assert!(q > 0.0);
    let q0 = blowing_snow_flux(
        Velocity::new(0.25),
        Velocity::new(0.25),
        Density::new(1.2),
        Acceleration::new(9.8),
        Dimensionless::new(1.0),
    )
    .expect("q0");
    assert_eq!(q0, 0.0);
    assert!(
        dust_flux(
            Velocity::new(0.5),
            Velocity::new(0.5),
            Density::new(1.225),
            Acceleration::new(9.8),
            Dimensionless::new(1.0)
        )
        .expect("d")
        .abs()
            < 1e-15
    );
    let ut = threshold_friction_velocity(
        Dimensionless::new(0.1),
        Density::new(2650.0),
        Acceleration::new(9.8),
        Length::new(1.0e-4),
        Density::new(1.225),
    )
    .expect("ut");
    assert!(rel(ut.value(), 0.1 * (2650.0 * 9.8 * 1.0e-4 / 1.225_f64).sqrt()) < 1e-12);
    let vs = stokes_settling_speed(
        Density::new(2650.0),
        Acceleration::new(9.8),
        Length::new(1.0e-5),
        1.8e-5,
    )
    .expect("vs");
    assert!(rel(vs.value(), 8.02e-3) < 1e-3);
}

#[test]
fn wet_snow_mass_and_rate() {
    let m =
        snow_mass_per_length(Density::new(200.0), Length::new(0.02), Length::new(0.1)).expect("m");
    assert!(rel(m, 1.508) < 1e-3);
    let rate = snow_mass_rate(
        Dimensionless::new(1.0),
        Dimensionless::new(0.5),
        Density::new(1.0e-3),
        Velocity::new(2.0),
        Length::new(0.02),
    )
    .expect("rate");
    assert!(rel(rate, 2.0e-5) < 1e-9);
    assert_eq!(
        snow_adhesion_efficiency(
            Dimensionless::new(0.02),
            Dimensionless::new(0.05),
            Dimensionless::new(1.0)
        )
        .expect("s")
        .value(),
        0.0
    );
    assert!(
        rel(
            snow_relative_speed(Velocity::new(2.0), Velocity::new(1.0))
                .expect("v")
                .value(),
            5.0_f64.sqrt()
        ) < 1e-12
    );
}
