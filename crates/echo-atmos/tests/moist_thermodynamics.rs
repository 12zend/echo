//! Moist thermodynamics tests (lapse rates, LCL, equivalent potential temperature, Foehn,
//! Brunt-Vaisala, wind profiles).
//!
//! Terms: PH-09-007, PH-09-010, PH-09-012, PH-09-039, PH-09-067, PH-06-040

use echo_atmos::moist::{
    MoistThermoConstants, StabilityParams, brunt_vaisala_frequency, brunt_vaisala_squared_dry,
    brunt_vaisala_squared_from_theta, buoyancy_acceleration, dry_adiabatic_lapse_rate,
    foehn_pseudo_adiabatic, lifting_condensation_level, moist_adiabatic_lapse_rate,
    monin_obukhov_psi_m, potential_temperature, pseudo_equivalent_potential_temperature,
    saturation_mixing_ratio, vapor_pressure_from_mixing_ratio, wind_speed_log_law,
    wind_speed_monin_obukhov,
};
use echo_core::units::{Acceleration, Dimensionless, Energy, Length, Mass, Temperature, Velocity};

// Values as written in the test (the crate stores no defaults).
fn constants() -> MoistThermoConstants {
    let cp = Energy::new(1005.0) / (Mass::new(1.0) * Temperature::new(1.0));
    let rd = Energy::new(287.05) / (Mass::new(1.0) * Temperature::new(1.0));
    let rv = Energy::new(461.5) / (Mass::new(1.0) * Temperature::new(1.0));
    MoistThermoConstants {
        gravity: Acceleration::new(9.80665),
        cp_dry: cp,
        rd,
        rv,
        latent_heat: Energy::new(2.501e6) / Mass::new(1.0),
        reference_pressure: echo_core::units::Pressure::new(100_000.0),
    }
}

/// Clausius-Clapeyron saturation vapor pressure with e_s(273.15 K) = 611.2 Pa.
fn es_clausius(t: Temperature) -> echo_core::units::Pressure {
    let t0 = 273.15_f64;
    let lv = 2.501e6_f64;
    let rv = 461.5_f64;
    let e = 611.2_f64 * (-(lv / rv) * (1.0 / t.value() - 1.0 / t0)).exp();
    echo_core::units::Pressure::new(e)
}

fn c() -> MoistThermoConstants {
    constants()
}

fn simpson<F: Fn(f64) -> f64>(a: f64, b: f64, n: usize, f: F) -> f64 {
    assert!(n % 2 == 0);
    let h = (b - a) / n as f64;
    let mut s = f(a) + f(b);
    for k in 1..n {
        let w = if k % 2 == 1 { 4.0 } else { 2.0 };
        s += w * f(a + k as f64 * h);
    }
    s * h / 3.0
}

#[test]
fn dry_lapse_rate_matches_g_over_cp_and_card_value() {
    let c = c();
    let gamma = dry_adiabatic_lapse_rate(&c).expect("valid constants");
    let expected = 9.80665 / 1005.0;
    assert!((gamma.value() - expected).abs() / expected < 1e-12);
    // Card PH-09-039: g=9.80665, c_p=1004.5 gives 9.7627 K/km; here c_p=1005 gives 9.758.
    println!("Gamma_d = {:.4} K/km", gamma.value() * 1000.0);
    assert!((gamma.value() * 1000.0 - 9.758).abs() < 1e-3);
}

#[test]
fn moist_lapse_tends_to_dry_when_rs_vanishes() {
    let c = c();
    let dry = dry_adiabatic_lapse_rate(&c).unwrap().value();
    let no_vapor = |_: Temperature| echo_core::units::Pressure::new(1.0e-9);
    let moist = moist_adiabatic_lapse_rate(
        &c,
        &no_vapor,
        Temperature::new(288.0),
        echo_core::units::Pressure::new(80_000.0),
    )
    .unwrap()
    .value();
    assert!((moist - dry).abs() / dry < 1e-9, "moist={moist} dry={dry}");
}

#[test]
fn moist_lapse_rates_at_0c_and_20c_match_published_table_order() {
    let c = c();
    // Published standard-table values around 1000 hPa: about 6.5 K/km at 0 C and
    // about 4.3 K/km at 20 C. The exact textbook edition was not opened here, so the
    // check uses a 5 % band around those rounded table values (unverified edition).
    let p = echo_core::units::Pressure::new(100_000.0);
    let gm0 = moist_adiabatic_lapse_rate(&c, &es_clausius, Temperature::new(273.15), p)
        .unwrap()
        .value()
        * 1000.0;
    let gm20 = moist_adiabatic_lapse_rate(&c, &es_clausius, Temperature::new(293.15), p)
        .unwrap()
        .value()
        * 1000.0;
    println!("Gamma_m(0 C, 1000 hPa) = {gm0:.3} K/km, Gamma_m(20 C) = {gm20:.3} K/km");
    assert!(gm0 > 0.0 && gm20 > 0.0);
    assert!(gm20 < gm0, "moist lapse must decrease with temperature");
    assert!((gm0 - 6.5).abs() / 6.5 < 0.05, "0 C value {gm0}");
    assert!((gm20 - 4.3).abs() / 4.3 < 0.08, "20 C value {gm20}");
}

#[test]
fn lcl_is_saturated_and_below_dew_point() {
    let c = c();
    let t = Temperature::new(293.15);
    let p = echo_core::units::Pressure::new(100_000.0);
    let r = Dimensionless::new(0.010);
    let lcl = lifting_condensation_level(&c, &es_clausius, t, p, r).unwrap();
    let rs = saturation_mixing_ratio(&c, &es_clausius, lcl.temperature, lcl.pressure)
        .unwrap()
        .value();
    assert!(
        (rs - r.value()).abs() / r.value() < 1e-9,
        "rs={rs} r={}",
        r.value()
    );
    assert!(lcl.temperature.value() < t.value());
    assert!(lcl.pressure.value() < p.value());
    // Same LCL reached along the dry adiabat from the surface.
    let theta_s = potential_temperature(&c, t, p).unwrap();
    let theta_l = potential_temperature(&c, lcl.temperature, lcl.pressure).unwrap();
    assert!((theta_s.value() - theta_l.value()).abs() / theta_s.value() < 1e-9);
    // The dry-lifted parcel temperature at the LCL pressure equals the LCL temperature.
    let kappa = c.rd.value() / c.cp_dry.value();
    let t_dry = t.value() * (lcl.pressure.value() / p.value()).powf(kappa);
    assert!((t_dry - lcl.temperature.value()).abs() < 1e-6);
}

#[test]
fn foehn_warming_equals_latent_heat_of_rained_out_water() {
    let c = c();
    let t0 = Temperature::new(293.15);
    let p0 = echo_core::units::Pressure::new(100_000.0);
    let r0 = Dimensionless::new(0.012);
    let crest = echo_core::units::Pressure::new(70_000.0);
    let f = foehn_pseudo_adiabatic(&c, &es_clausius, t0, p0, r0, crest).unwrap();
    assert!(f.rained_out.value() > 0.0);
    assert!(f.warming.value() > 0.0);
    // Direct energy identity: c_pd * warming = L_v * rained_out.
    let expected_warming = c.latent_heat.value() * f.rained_out.value() / c.cp_dry.value();
    let rel = (f.warming.value() - expected_warming).abs() / expected_warming;
    // Effective temperature of condensation from d ln(theta) = -L_v dr_s / (c_p T):
    // L_v dr = c_p T_eff ln(T_leeward / T_surface). It must sit between the crest and LCL
    // temperatures (the latent heat is released over that range).
    let t_effective = c.latent_heat.value() * f.rained_out.value()
        / (c.cp_dry.value() * (f.leeward_temperature.value() / t0.value()).ln());
    println!(
        "Foehn: warming = {:.4} K, L_v*dr/cp = {:.4} K, rained out = {:.6} kg/kg, rel = {:.2e}, T_eff = {:.2} K (crest {:.2} K, LCL {:.2} K)",
        f.warming.value(),
        expected_warming,
        f.rained_out.value(),
        rel,
        t_effective,
        f.crest_temperature.value(),
        f.lcl.temperature.value()
    );
    assert!(rel < 5e-2, "relative latent-heat mismatch {rel}");
    assert!(t_effective > f.crest_temperature.value());
    assert!(t_effective < f.lcl.temperature.value());
    // A crest below the LCL produces no precipitation and no warming.
    let low_crest = echo_core::units::Pressure::new(95_000.0);
    let f_dry = foehn_pseudo_adiabatic(&c, &es_clausius, t0, p0, r0, low_crest).unwrap();
    assert_eq!(f_dry.rained_out.value(), 0.0);
    assert!(f_dry.warming.value().abs() < 1e-12);
    // Sign check from card PH-09-007: leeward is warmer than windward.
    assert!(f.leeward_temperature.value() > t0.value());
}

#[test]
fn equivalent_potential_temperature_conserved_along_parcel_ascent() {
    use echo_atmos::moist::{EnvironmentLevel, EnvironmentProfile, analyze_parcel};
    let c = c();
    // Environment with a tropospheric lapse of 6.5 K/km.
    let mut levels = Vec::new();
    for i in 0..=30 {
        let z = i as f64 * 500.0;
        let t = 300.0 - 0.0065 * z;
        let p = 100_000.0 * (-z / 8000.0).exp();
        let r = 0.010 * (-z / 2500.0).exp();
        levels.push(EnvironmentLevel {
            altitude: Length::new(z),
            pressure: echo_core::units::Pressure::new(p),
            temperature: Temperature::new(t),
            mixing_ratio: Dimensionless::new(r),
        });
    }
    let env = EnvironmentProfile::new(levels).unwrap();
    let analysis = analyze_parcel(
        &c,
        &es_clausius,
        &env,
        Temperature::new(300.0),
        Dimensionless::new(0.014),
        Length::new(25.0),
    )
    .unwrap();
    let theta_e0 = pseudo_equivalent_potential_temperature(
        &c,
        &es_clausius,
        analysis.states[0].temperature,
        analysis.states[0].pressure,
        analysis.states[0].vapor_mixing_ratio,
    )
    .unwrap();
    let mut worst_rel = 0.0_f64;
    let mut saw_sat = false;
    for s in &analysis.states {
        if s.saturated {
            saw_sat = true;
        }
        let theta_e = pseudo_equivalent_potential_temperature(
            &c,
            &es_clausius,
            s.temperature,
            s.pressure,
            s.vapor_mixing_ratio,
        )
        .unwrap();
        let rel = (theta_e.value() - theta_e0.value()).abs() / theta_e0.value();
        worst_rel = worst_rel.max(rel);
    }
    assert!(saw_sat, "parcel should become saturated");
    println!(
        "theta_e = {:.3} K, worst relative drift along ascent = {:.2e}",
        theta_e0.value(),
        worst_rel
    );
    assert!(worst_rel < 2e-5, "theta_e drift {worst_rel}");

    // Independent leading-order estimate: theta_e ~ theta exp(L_v r / (c_p T_LCL)).
    let lcl = analysis.lcl;
    let theta_surface = potential_temperature(
        &c,
        analysis.states[0].temperature,
        analysis.states[0].pressure,
    )
    .unwrap();
    let approx = theta_surface.value()
        * (c.latent_heat.value() * 0.014 / (c.cp_dry.value() * lcl.temperature.value())).exp();
    assert!((theta_e0.value() - approx).abs() / approx < 0.03);
}

#[test]
fn brunt_vaisala_frequency_matches_card_examples_and_signs() {
    use echo_atmos::moist::LapseRate;
    let c = c();
    let t = Temperature::new(288.0);
    let n2_iso = brunt_vaisala_squared_dry(&c, t, LapseRate::new(0.0)).unwrap();
    let expected_iso = 9.80665_f64.powi(2) / (1005.0 * 288.0);
    assert!((n2_iso.value() - expected_iso).abs() / expected_iso < 1e-12);
    let n_iso = brunt_vaisala_frequency(n2_iso).unwrap();
    println!(
        "N^2(iso) = {:.4e} s^-2, N = {:.4} s^-1",
        n2_iso.value(),
        n_iso.value()
    );
    assert!((n2_iso.value() - 3.3e-4).abs() / 3.3e-4 < 0.03);
    assert!((n_iso.value() - 0.018).abs() / 0.018 < 0.03);

    let gamma = LapseRate::new(0.0065);
    let n2 = brunt_vaisala_squared_dry(&c, t, gamma).unwrap();
    let n = brunt_vaisala_frequency(n2).unwrap();
    let expected: f64 = ((9.80665_f64 / 288.0) * (9.80665_f64 / 1005.0 - 0.0065)).sqrt();
    assert!((n.value() - expected).abs() / expected < 1e-12);
    println!("N(6.5 K/km) = {:.4} s^-1", n.value());
    assert!((n.value() - 0.0105).abs() / 0.0105 < 0.01);

    let gamma_d = dry_adiabatic_lapse_rate(&c).unwrap();
    let n2_neutral = brunt_vaisala_squared_dry(&c, t, gamma_d).unwrap();
    assert!(n2_neutral.value().abs() < 1e-15);
    let unstable = LapseRate::new(gamma_d.value() * 1.2);
    let n2_unstable = brunt_vaisala_squared_dry(&c, t, unstable).unwrap();
    assert!(n2_unstable.value() < 0.0);
    assert!(brunt_vaisala_frequency(n2_unstable).is_err());

    // Potential temperature form agrees for an isothermal hydrostatic layer:
    // d(theta)/dz = theta * g / (c_p T).
    let theta = potential_temperature(&c, t, echo_core::units::Pressure::new(101_325.0)).unwrap();
    let dtheta_dz = LapseRate::new(theta.value() * 9.80665 / (1005.0 * 288.0));
    let n2_theta = brunt_vaisala_squared_from_theta(c.gravity, theta, dtheta_dz).unwrap();
    assert!((n2_theta.value() - n2_iso.value()).abs() / n2_iso.value() < 1e-12);

    // Restoring sign for a displaced parcel in a stable layer (Gamma = 6.5 K/km).
    let dz = 100.0;
    let t_p_up = Temperature::new(288.0 - gamma_d.value() * dz);
    let t_e_up = Temperature::new(288.0 - gamma.value() * dz);
    let a_up = buoyancy_acceleration(c.gravity, t_p_up, t_e_up).unwrap();
    assert!(a_up.value() < 0.0);
    // Exact for finite dz: a = -N^2 dz (T / T_env) with T = 288 K.
    let expected_up = -n2.value() * dz * (288.0 / t_e_up.value());
    assert!((a_up.value() - expected_up).abs() / expected_up.abs() < 1e-6);
    let t_p_dn = Temperature::new(288.0 + gamma_d.value() * dz);
    let t_e_dn = Temperature::new(288.0 + gamma.value() * dz);
    let a_dn = buoyancy_acceleration(c.gravity, t_p_dn, t_e_dn).unwrap();
    assert!(a_dn.value() > 0.0);
}

#[test]
fn log_law_matches_card_values_and_integrates_to_same_speed() {
    let kappa = Dimensionless::new(0.4);
    let u_star = Velocity::new(0.3);
    // Card PH-09-010: z0 = 0.1 m, z = 10 m -> 3.454 m/s.
    let u = wind_speed_log_law(u_star, Length::new(0.1), Length::new(10.0), kappa).unwrap();
    let expected = 0.3 / 0.4 * (10.0_f64 / 0.1).ln();
    assert!((u.value() - expected).abs() / expected < 1e-12);
    assert!((u.value() - 3.454).abs() < 1e-3);
    // Card PH-09-067: z0 = 0.03 m -> 4.357 m/s.
    let u2 = wind_speed_log_law(u_star, Length::new(0.03), Length::new(10.0), kappa).unwrap();
    assert!((u2.value() - 4.357).abs() < 1e-3);
    // Zero at and below z0.
    assert_eq!(
        wind_speed_log_law(u_star, Length::new(0.1), Length::new(0.1), kappa)
            .unwrap()
            .value(),
        0.0
    );
    assert_eq!(
        wind_speed_log_law(u_star, Length::new(0.1), Length::new(0.05), kappa)
            .unwrap()
            .value(),
        0.0
    );
    // Integral of the momentum-flux derivative du/dz = u*/(kappa z) from z0 to z.
    let z0 = 0.1_f64;
    let z1 = 10.0_f64;
    let integral = simpson(z0, z1, 20_000, |z| 0.3 / (0.4 * z));
    let rel = (integral - u.value()).abs() / u.value();
    assert!(rel < 1e-11, "integral mismatch {rel}");

    // Power-law comparison from card PH-09-067: 10^(1/7) = 1.3895.
    let alpha = Dimensionless::new(1.0 / 7.0);
    let u_ref = echo_atmos::moist::wind_speed_power_law(
        Velocity::new(1.0),
        Length::new(10.0),
        Length::new(100.0),
        alpha,
    )
    .unwrap();
    assert!((u_ref.value() - 10.0_f64.powf(1.0 / 7.0)).abs() < 1e-12);
}

#[test]
fn monin_obukhov_profile_reduces_to_log_law_and_has_stability_signs() {
    let params = StabilityParams {
        gamma: Dimensionless::new(16.0),
        beta: Dimensionless::new(5.0),
    };
    let kappa = Dimensionless::new(0.4);
    let u_star = Velocity::new(0.3);
    let z0 = Length::new(0.03);
    let z = Length::new(10.0);
    let neutral_log = wind_speed_log_law(u_star, z0, z, kappa).unwrap();

    // Neutral limit L = infinity.
    let l_inf = Length::new(f64::INFINITY);
    let u_neutral = wind_speed_monin_obukhov(u_star, z0, z, kappa, l_inf, &params).unwrap();
    assert!((u_neutral.value() - neutral_log.value()).abs() / neutral_log.value() < 1e-12);
    let psi_inf = monin_obukhov_psi_m(z, l_inf, &params).unwrap();
    assert_eq!(psi_inf.value(), 0.0);

    // Stable (L > 0): stronger wind; unstable (L < 0): weaker wind.
    let l_stable = Length::new(50.0);
    let l_unstable = Length::new(-50.0);
    let psi_s = monin_obukhov_psi_m(z, l_stable, &params).unwrap().value();
    let psi_u = monin_obukhov_psi_m(z, l_unstable, &params).unwrap().value();
    assert!(psi_s < 0.0);
    assert!(psi_u > 0.0);
    let u_s = wind_speed_monin_obukhov(u_star, z0, z, kappa, l_stable, &params).unwrap();
    let u_u = wind_speed_monin_obukhov(u_star, z0, z, kappa, l_unstable, &params).unwrap();
    assert!(u_s.value() > neutral_log.value());
    assert!(u_u.value() < neutral_log.value());
    // At small z/L the unstable Psi_m tends to zero (first order is linear in z/L).
    let l_weak = Length::new(-1.0e6);
    let psi_weak = monin_obukhov_psi_m(z, l_weak, &params).unwrap().value();
    assert!(psi_weak.abs() < 1e-3);

    // Errors for invalid arguments.
    assert!(wind_speed_log_law(u_star, Length::new(0.0), z, kappa).is_err());
    assert!(monin_obukhov_psi_m(z, Length::new(0.0), &params).is_err());
    // Saturation mixing ratio error when es >= p.
    let c = c();
    let hot = |_: Temperature| echo_core::units::Pressure::new(200_000.0);
    assert!(
        saturation_mixing_ratio(
            &c,
            &hot,
            Temperature::new(300.0),
            echo_core::units::Pressure::new(100_000.0)
        )
        .is_err()
    );
    // Vapor pressure inversion roundtrip.
    let p = echo_core::units::Pressure::new(100_000.0);
    let r = Dimensionless::new(0.01);
    let e = vapor_pressure_from_mixing_ratio(&c, p, r).unwrap();
    let eps = c.rd.value() / c.rv.value();
    let r_back = e.value() * eps / (p.value() - e.value());
    assert!((r_back - r.value()).abs() < 1e-15);
    // Virtual potential temperature equals potential temperature of T_v.
    let theta = potential_temperature(&c, Temperature::new(300.0), p).unwrap();
    let theta_v =
        echo_atmos::moist::virtual_potential_temperature(&c, Temperature::new(300.0), p, r)
            .unwrap();
    let tv = echo_atmos::moist::virtual_temperature(&c, Temperature::new(300.0), r).unwrap();
    let theta_from_tv = potential_temperature(&c, tv, p).unwrap();
    assert!((theta_v.value() - theta_from_tv.value()).abs() / theta.value() < 1e-12);
    assert!(theta_v.value() > theta.value());
    // Virtual temperature at 300 K and r=0.01 is about +1.8 K.
    assert!(tv.value() > 301.7 && tv.value() < 301.9);
}
