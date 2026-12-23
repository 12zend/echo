//! Tests for thunder acoustics: N-waves, spreading, refraction, absorption and
//! line-source synthesis.
//!
//! Terms: PH-09-027

use echo_atmos::thunderstorm::thunder::{
    AirState, ChannelPath, ThunderSynthesisConfig, cylindrical_energy_fluence,
    iso_9613_1_attenuation_db_per_m, linear_cylindrical_pressure, linear_spherical_pressure,
    n_wave_energy_fluence, n_wave_pressure, propagation_time, refractive_curvature_radius,
    shadow_zone_distance, sound_speed, spherical_energy_fluence, synthesize_thunder,
    weak_shock_cylindrical_pressure,
};
use echo_atmos::thunderstorm::{EnergyPerLength, ThunderstormError};
use echo_atmos::us1976::{GasConstant, MolarMass};
use echo_core::math::Vec3;
use echo_core::units::{
    AmountOfSubstance, Density, Energy, Frequency, Length, Mass, Pressure, Temperature, Time,
    Velocity,
};

fn molar_mass() -> MolarMass {
    Mass::new(0.02897) / AmountOfSubstance::new(1.0)
}

fn gas_constant() -> GasConstant {
    Energy::new(8.314_462_618_153_24) / (Temperature::new(1.0) * AmountOfSubstance::new(1.0))
}

#[test]
fn sound_speed_matches_standard_air_and_wind_is_asymmetric() {
    let c = sound_speed(1.4, molar_mass(), gas_constant(), Temperature::new(293.15)).unwrap();
    assert!(
        (c.value() - 343.2036).abs() < 0.01,
        "sound speed = {} m/s",
        c.value()
    );
    let d = Length::new(1000.0);
    let still = propagation_time(d, c, Velocity::new(0.0)).unwrap();
    let down = propagation_time(d, c, Velocity::new(20.0)).unwrap();
    let up = propagation_time(d, c, Velocity::new(-20.0)).unwrap();
    assert!(down.value() < still.value() && still.value() < up.value());
    assert!((down.value() - 1000.0 / (c.value() + 20.0)).abs() < 1e-12);
    assert!((up.value() - 1000.0 / (c.value() - 20.0)).abs() < 1e-12);
    assert!(matches!(
        propagation_time(d, c, Velocity::new(-400.0)),
        Err(ThunderstormError::OutOfRange { .. })
    ));
}

#[test]
fn n_wave_has_zero_mean_and_analytic_energy_fluence() {
    let peak = Pressure::new(100.0);
    let duration = Time::new(0.1);
    let arrival = Time::new(1.0);
    // Integral of p dt over the pulse is zero for the symmetric ramp.
    let n = 20_000;
    let dt = duration.value() / n as f64;
    let mut integral = 0.0_f64;
    for i in 0..n {
        let t = arrival.value() + (i as f64 + 0.5) * dt;
        integral += n_wave_pressure(Time::new(t), arrival, duration, peak)
            .unwrap()
            .value()
            * dt;
    }
    assert!(integral.abs() / (peak.value() * duration.value()) < 1e-9);
    // Outside the pulse the pressure is zero.
    assert_eq!(
        n_wave_pressure(Time::new(0.5), arrival, duration, peak)
            .unwrap()
            .value(),
        0.0
    );

    let rho = Density::new(1.2);
    let c = Velocity::new(343.0);
    let analytic = n_wave_energy_fluence(peak, duration, rho, c).unwrap();
    let mut numerical = 0.0_f64;
    for i in 0..n {
        let t = arrival.value() + (i as f64 + 0.5) * dt;
        let p = n_wave_pressure(Time::new(t), arrival, duration, peak)
            .unwrap()
            .value();
        numerical += p * p / (rho.value() * c.value()) * dt;
    }
    assert!((numerical - analytic.value()).abs() / analytic.value() < 1e-5);
}

#[test]
fn spreading_and_energy_decay_laws() {
    let p0 = Pressure::new(1.0);
    let r0 = Length::new(1000.0);
    // Linear cylindrical r^-1/2 inside the channel length; spherical r^-1 past it.
    let p1 = linear_cylindrical_pressure(p0, r0, Length::new(2000.0), Length::new(5000.0)).unwrap();
    let ratio = p1.value() / p0.value();
    assert!((ratio - 1.0 / 2.0_f64.sqrt()).abs() < 1e-12);
    let p_at_l =
        linear_cylindrical_pressure(p0, r0, Length::new(5000.0), Length::new(5000.0)).unwrap();
    let p_beyond =
        linear_cylindrical_pressure(p0, r0, Length::new(10_000.0), Length::new(5000.0)).unwrap();
    assert!((p_beyond.value() / p_at_l.value() - 0.5).abs() < 1e-12);

    let ps = linear_spherical_pressure(p0, r0, Length::new(4000.0)).unwrap();
    assert!((ps.value() / p0.value() - 0.25).abs() < 1e-12);

    // Weak-shock cylindrical N-wave decays as r^-3/4.
    let pw = weak_shock_cylindrical_pressure(p0, r0, Length::new(16_000.0)).unwrap();
    assert!((pw.value() / p0.value() - 16.0_f64.powf(-0.75)).abs() < 1e-12);
    assert!((pw.value() / p0.value() - 0.125).abs() < 1e-12);

    // Energy fluence: cylindrical 1/r, spherical 1/r^2.
    let e_len = EnergyPerLength::new(1.0e4);
    let e_c1 = cylindrical_energy_fluence(e_len, Length::new(1000.0)).unwrap();
    let e_c2 = cylindrical_energy_fluence(e_len, Length::new(2000.0)).unwrap();
    assert!((e_c1.value() / e_c2.value() - 2.0).abs() < 1e-12);
    let energy = Energy::new(1.0e6);
    let e_s1 = spherical_energy_fluence(energy, Length::new(1000.0)).unwrap();
    let e_s2 = spherical_energy_fluence(energy, Length::new(2000.0)).unwrap();
    assert!((e_s1.value() / e_s2.value() - 4.0).abs() < 1e-12);
}

#[test]
fn straight_channel_delay_spread_matches_far_minus_near_over_c() {
    let path =
        ChannelPath::new(vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 3000.0)]).unwrap();
    let observer = Vec3::new(1000.0, 0.0, 0.0);
    let c = Velocity::new(343.2);
    let near = 1000.0_f64;
    let far = (1000.0_f64.powi(2) + 3000.0_f64.powi(2)).sqrt();
    let spread = path.delay_spread(observer, c).unwrap();
    let expected = (far - near) / c.value();
    assert!(
        (spread.value() - expected).abs() / expected < 1e-12,
        "spread = {}, expected = {expected}",
        spread.value()
    );
    let (d_min, d_max) = path.nearest_farthest(observer).unwrap();
    assert!((d_min.value() - near).abs() < 1e-9);
    assert!((d_max.value() - far).abs() < 1e-9);
}

#[test]
fn curved_channel_delay_spread_matches_dense_sampling() {
    // Asymmetric zig-zag channel: no geometric symmetry.
    let path = ChannelPath::new(vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1200.0, 800.0, 1500.0),
        Vec3::new(300.0, 200.0, 3000.0),
        Vec3::new(-500.0, 900.0, 4200.0),
    ])
    .unwrap();
    let observer = Vec3::new(800.0, -400.0, 50.0);
    let c = Velocity::new(340.0);
    let (exact_near, exact_far) = path.nearest_farthest(observer).unwrap();
    // Independent dense sampling of the polyline.
    let mut sampled_near = f64::INFINITY;
    let mut sampled_far = 0.0_f64;
    let n = 20_000;
    for p in path.points().windows(2) {
        for k in 0..=n {
            let s = k as f64 / n as f64;
            let d = p[0] + (p[1] - p[0]) * s - observer;
            let dist = d.norm();
            sampled_near = sampled_near.min(dist);
            sampled_far = sampled_far.max(dist);
        }
    }
    assert!((exact_near.value() - sampled_near).abs() < 0.01);
    assert!((exact_far.value() - sampled_far).abs() < 0.01);
    let spread = path.delay_spread(observer, c).unwrap();
    assert!((spread.value() - (exact_far.value() - exact_near.value()) / c.value()).abs() < 1e-12);
    // It must differ from the straight-channel value (non-degenerate geometry).
    let straight =
        ChannelPath::new(vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 4200.0)]).unwrap();
    let spread_straight = straight.delay_spread(observer, c).unwrap();
    assert!((spread.value() - spread_straight.value()).abs() > 0.5);
}

#[test]
fn synthesize_thunder_on_straight_channel_has_expected_support() {
    let path =
        ChannelPath::new(vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 3000.0)]).unwrap();
    let observer = Vec3::new(1000.0, 0.0, 0.0);
    let c = 343.2_f64;
    let rho = 1.2_f64;
    let tau = 0.05_f64;
    let d_near = 1000.0_f64;
    let d_far = (1000.0_f64.powi(2) + 3000.0_f64.powi(2)).sqrt();
    let start = d_near / c - 0.01;
    let end = d_far / c + tau + 0.02;
    let dt = 0.01_f64;
    let n_times = ((end - start) / dt).ceil() as usize;
    let times: Vec<Time> = (0..n_times)
        .map(|i| Time::new(start + i as f64 * dt))
        .collect();
    let config = ThunderSynthesisConfig {
        energy_per_length: EnergyPerLength::new(1.0e4),
        n_wave_duration: Time::new(tau),
        sound_speed: Velocity::new(c),
        air_density: Density::new(rho),
        path_segments: 1000,
        air_state: None,
    };
    let p = synthesize_thunder(&path, observer, &times, &config).unwrap();
    let first = times
        .iter()
        .zip(&p)
        .find(|(_, pressure)| pressure.value().abs() > 1e-9)
        .map(|(t, _)| t.value())
        .expect("thunder must not be identically zero");
    let last = times
        .iter()
        .zip(&p)
        .rev()
        .find(|(_, pressure)| pressure.value().abs() > 1e-9)
        .map(|(t, _)| t.value())
        .expect("thunder must not be identically zero");
    assert!(
        (first - d_near / c).abs() < 2.0 * dt,
        "first nonzero {first}, expected near arrival {}",
        d_near / c
    );
    assert!(
        (last - (d_far / c + tau)).abs() < 3.0 * dt,
        "last nonzero {last}, expected {}",
        d_far / c + tau
    );
    let spread = path.delay_spread(observer, Velocity::new(c)).unwrap();
    assert!((spread.value() - (d_far - d_near) / c).abs() < 1e-12);
    // Positive and negative pressure lobes both appear.
    assert!(p.iter().any(|v| v.value() > 0.0));
    assert!(p.iter().any(|v| v.value() < 0.0));
}

#[test]
fn curved_channel_synthesis_converges_with_segments_and_time_step() {
    // Smooth curved channel (arc approximated by a polyline) off to one side.
    let n_pts = 60;
    let points: Vec<Vec3<f64>> = (0..=n_pts)
        .map(|i| {
            let s = i as f64 / n_pts as f64;
            Vec3::new(
                300.0 * (std::f64::consts::PI * s).sin(),
                200.0 * s * s,
                2500.0 * s,
            )
        })
        .collect();
    let path = ChannelPath::new(points).unwrap();
    let observer = Vec3::new(900.0, -300.0, 20.0);
    let c = 343.0_f64;
    let rho = 1.2_f64;
    let tau = 0.4_f64;
    let start = path.nearest_farthest(observer).unwrap().0.value() / c - 0.02;
    let end = path.nearest_farthest(observer).unwrap().1.value() / c + tau + 0.02;
    let dt_coarse = 0.02_f64;
    let n_coarse = ((end - start) / dt_coarse).ceil() as usize;
    let times_coarse: Vec<Time> = (0..n_coarse)
        .map(|i| Time::new(start + i as f64 * dt_coarse))
        .collect();
    let make_config = |segments| ThunderSynthesisConfig {
        energy_per_length: EnergyPerLength::new(2.0e4),
        n_wave_duration: Time::new(tau),
        sound_speed: Velocity::new(c),
        air_density: Density::new(rho),
        path_segments: segments,
        air_state: None,
    };
    let p_low = synthesize_thunder(&path, observer, &times_coarse, &make_config(80)).unwrap();
    let p_mid = synthesize_thunder(&path, observer, &times_coarse, &make_config(160)).unwrap();
    let p_high = synthesize_thunder(&path, observer, &times_coarse, &make_config(320)).unwrap();
    let diff = |a: &[Pressure], b: &[Pressure]| {
        let num: f64 = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x.value() - y.value()).powi(2))
            .sum::<f64>();
        let den: f64 = b.iter().map(|y| y.value().powi(2)).sum::<f64>();
        (num / den).sqrt()
    };
    let e1 = diff(&p_low, &p_mid);
    let e2 = diff(&p_mid, &p_high);
    println!("synthesis segment convergence: rel diff 80-160 = {e1:e}, 160-320 = {e2:e}");
    assert!(
        e2 < e1 && e2 < 0.15,
        "segment convergence: rel diff 80-160 = {e1:e}, 160-320 = {e2:e}"
    );

    // Time-step convergence of the integrated acoustic energy fluence.
    let config = make_config(240);
    let integrate = |dt: f64| -> f64 {
        let n = ((end - start) / dt).ceil() as usize;
        let times: Vec<Time> = (0..n).map(|i| Time::new(start + i as f64 * dt)).collect();
        let p = synthesize_thunder(&path, observer, &times, &config).unwrap();
        p.iter()
            .map(|v| v.value() * v.value() / (rho * c) * dt)
            .sum()
    };
    let e_c = integrate(0.01);
    let e_f = integrate(0.005);
    let e_x = integrate(0.0025);
    assert!(
        (e_f - e_c).abs() < (e_x - e_f).abs() * 3.0 + 1e-12 || (e_x - e_f).abs() < 1e-4 * e_x.abs(),
        "time-step convergence: {e_c}, {e_f}, {e_x}"
    );
    assert!((e_f - e_x).abs() / e_x < 2e-2);
}

#[test]
fn synthesized_long_line_energy_decays_as_cylindrical_one_over_distance() {
    // Free-space straight channel centered on the observer height; this checks
    // the coherent line-source normalization A and the 1/D fluence law.
    let h = 6000.0_f64;
    let template = ChannelPath::new(vec![
        Vec3::new(0.0, 0.0, -h / 2.0),
        Vec3::new(0.0, 0.0, h / 2.0),
    ])
    .unwrap();
    let c = 343.0_f64;
    let rho = 1.2_f64;
    let tau = 0.1_f64;
    let e_len = 1.0e4_f64;
    let energy_at = |d: f64| -> f64 {
        let observer = Vec3::new(d, 0.0, 0.0);
        let (near, far) = template.nearest_farthest(observer).unwrap();
        let start = near.value() / c - tau;
        let end = far.value() / c + tau;
        let dt = 0.01_f64;
        let n = ((end - start) / dt).ceil() as usize;
        let times: Vec<Time> = (0..n).map(|i| Time::new(start + i as f64 * dt)).collect();
        let config = ThunderSynthesisConfig {
            energy_per_length: EnergyPerLength::new(e_len),
            n_wave_duration: Time::new(tau),
            sound_speed: Velocity::new(c),
            air_density: Density::new(rho),
            path_segments: 2000,
            air_state: None,
        };
        let p = synthesize_thunder(&template, observer, &times, &config).unwrap();
        p.iter()
            .map(|v| v.value() * v.value() / (rho * c) * dt)
            .sum()
    };
    let e1 = energy_at(1000.0);
    let e2 = energy_at(2000.0);
    let expected1 = e_len / (2.0 * std::f64::consts::PI * 1000.0);
    println!(
        "synthesized long-line fluence: D=1 km {e1}, D=2 km {e2}, analytic D=1 km {expected1}, ratio {}",
        e2 / e1
    );
    assert!(
        (e1 - expected1).abs() / expected1 < 0.08,
        "synthesized fluence {e1} vs cylindrical analytic {expected1}"
    );
    assert!(
        ((e2 / e1) - 0.5).abs() < 0.08,
        "fluence ratio at 2x distance = {}",
        e2 / e1
    );
}

#[test]
fn atmospheric_absorption_monotonic_and_reduces_curved_thunder() {
    let air = AirState {
        temperature: Temperature::new(293.15),
        pressure: Pressure::new(101_325.0),
        relative_humidity: 0.5,
    };
    let a100 = iso_9613_1_attenuation_db_per_m(Frequency::new(100.0), &air).unwrap();
    let a1k = iso_9613_1_attenuation_db_per_m(Frequency::new(1000.0), &air).unwrap();
    let a10k = iso_9613_1_attenuation_db_per_m(Frequency::new(10_000.0), &air).unwrap();
    println!(
        "ISO-style absorption (unverified coefficients): 100 Hz {a100:e}, 1 kHz {a1k:e}, 10 kHz {a10k:e} dB/m"
    );
    assert!(a100 >= 0.0);
    assert!(a1k > a100 && a10k > a1k, "{a100}, {a1k}, {a10k}");
    // Broad sanity: 1 kHz air absorption at 20 C, 50% RH is a few milli-dB/m.
    assert!(
        (1e-5..0.1).contains(&a1k),
        "1 kHz attenuation {a1k} dB/m out of sanity range"
    );
    // Humid air absorbs more at 1 kHz than dry air in this formula.
    let dry = AirState {
        relative_humidity: 0.0,
        ..air
    };
    let a_dry = iso_9613_1_attenuation_db_per_m(Frequency::new(1000.0), &dry).unwrap();
    assert!(a1k > a_dry);
    // Bad humidity range errors instead of clamping.
    let bad = AirState {
        relative_humidity: 1.5,
        ..air
    };
    assert!(matches!(
        iso_9613_1_attenuation_db_per_m(Frequency::new(1000.0), &bad),
        Err(ThunderstormError::OutOfRange { .. })
    ));

    let path =
        ChannelPath::new(vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 2000.0)]).unwrap();
    let observer = Vec3::new(500.0, 0.0, 0.0);
    let times: Vec<Time> = (0..600).map(|i| Time::new(1.0 + i as f64 * 0.01)).collect();
    let base = ThunderSynthesisConfig {
        energy_per_length: EnergyPerLength::new(1.0e4),
        n_wave_duration: Time::new(0.05),
        sound_speed: Velocity::new(343.0),
        air_density: Density::new(1.2),
        path_segments: 200,
        air_state: None,
    };
    let with_air = ThunderSynthesisConfig {
        air_state: Some(air),
        ..base
    };
    let p0 = synthesize_thunder(&path, observer, &times, &base).unwrap();
    let p1 = synthesize_thunder(&path, observer, &times, &with_air).unwrap();
    let e0: f64 = p0.iter().map(|v| v.value().abs()).sum();
    let e1: f64 = p1.iter().map(|v| v.value().abs()).sum();
    assert!(e1 < e0, "absorption should reduce amplitude: {e1} vs {e0}");
}

#[test]
fn refraction_shadow_distance_is_about_25_km_and_inversion_has_none() {
    let temp = Temperature::new(288.15);
    let lapse = echo_core::units::Temperature::new(6.5e-3) / echo_core::units::Length::new(1.0);
    let radius = refractive_curvature_radius(temp, lapse).unwrap().unwrap();
    assert!((radius.value() - 2.0 * 288.15 / 6.5e-3).abs() < 1e-6);
    let h = Length::new(3500.0);
    let shadow = shadow_zone_distance(h, temp, lapse).unwrap().unwrap();
    println!(
        "refraction radius = {} m, shadow distance = {} m",
        radius.value(),
        shadow.value()
    );
    let expected = (2.0 * radius.value() * h.value() - h.value() * h.value()).sqrt();
    assert!((shadow.value() - expected).abs() < 1e-6);
    assert!(
        (shadow.value() - 25_000.0).abs() < 1000.0,
        "shadow distance = {} m, expected about 25 km",
        shadow.value()
    );
    let inversion = echo_core::units::Temperature::new(-0.005) / Length::new(1.0);
    assert!(shadow_zone_distance(h, temp, inversion).unwrap().is_none());
    let isothermal = echo_core::units::Temperature::new(0.0) / Length::new(1.0);
    assert!(shadow_zone_distance(h, temp, isothermal).unwrap().is_none());
    // Channel taller than the ray radius is outside the linear-lapse geometry.
    assert!(matches!(
        shadow_zone_distance(Length::new(100_000.0), temp, lapse),
        Err(ThunderstormError::OutOfRange { .. })
    ));
}

/// Octave-band attenuation in dB/km for three states of the air, against the table commonly quoted
/// from ISO 9613-2 (rounded to 0.1 dB/km). The table was written from memory, not from the
/// standard's text (unverified); the 24 values agree with the formula to about 1 %, which neither a
/// wrong coefficient nor a humidity given as a fraction instead of per cent would allow.
#[test]
fn absorption_matches_the_octave_band_table() {
    let table = [
        (10.0, 0.70, [0.1, 0.4, 1.0, 1.9, 3.7, 9.7, 32.8, 117.0]),
        (20.0, 0.70, [0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6]),
        (15.0, 0.20, [0.3, 0.6, 1.2, 2.7, 8.2, 28.2, 88.8, 202.0]),
    ];
    for (celsius, humidity, row) in table {
        let air = AirState {
            temperature: Temperature::new(273.15 + celsius),
            pressure: Pressure::new(101_325.0),
            relative_humidity: humidity,
        };
        for (k, expected) in row.into_iter().enumerate() {
            let f = 1000.0 * 2.0_f64.powi(k as i32 - 4);
            let got = 1000.0 * iso_9613_1_attenuation_db_per_m(Frequency::new(f), &air).unwrap();
            assert!(
                (got - expected).abs() < 0.06 + 0.015 * expected,
                "{celsius} C, {humidity}, {f} Hz: {got:.2} vs {expected} dB/km"
            );
        }
    }
}
