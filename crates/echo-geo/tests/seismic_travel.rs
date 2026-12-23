//! Verification of layered travel times, elastic wave speeds, the Rayleigh speed, plane-wave
//! reflection coefficients and the moment-magnitude relation (T-0284).
//!
//! Expected values are independent of the implementation:
//! - reflection in a uniform layer: image-source distance `sqrt(x^2 + (2H)^2) / v`;
//! - head wave: explicit critical-angle trigonometry (`sin theta_c = v1 / v2`);
//! - P and S speeds: direct evaluation of `sqrt((lambda + 2 mu)/rho)` and `sqrt(mu/rho)`;
//! - Rayleigh ratio `0.9194016867619661` for `nu = 0.25` from an independent Python bisection
//!   of the Rayleigh equation;
//! - normal-incidence coefficients from the acoustic impedance `Z = rho c` and flux balance;
//! - oblique SH flux balance `mu1 q1 (1 - R^2) = mu2 q2 T^2` and its normal-incidence limit;
//! - `M_0` for `M_w = 7` from an independent Python evaluation `10^(1.5 (7 + 6.07))`.
//!
//! Terms: PH-13-004, PH-13-005, PH-17-024

#![allow(clippy::excessive_precision)]

use echo_core::units::{Area, Density, Energy, Length, Pressure, Velocity};
use echo_geo::seismic::elastic::{
    ElasticMedium, normal_from_impedance, normal_incidence_p, normal_incidence_s, sh_interface,
};
use echo_geo::seismic::travel::{Layer, LayeredModel, WaveType};
use echo_geo::seismic::{moment_from_magnitude, moment_magnitude, seismic_moment};

fn rel_err(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs().max(1e-30)
}

fn layer(thickness: f64, vp: f64, vs: f64, rho: f64) -> Layer {
    Layer {
        thickness: Length::new(thickness),
        vp: Velocity::new(vp),
        vs: Velocity::new(vs),
        rho: Density::new(rho),
    }
}

#[test]
fn direct_and_reflected_times_in_a_uniform_layer_match_image_geometry() {
    let h = 3000.0_f64;
    let vp = 5800.0_f64;
    let vs = 3200.0_f64;
    let model = LayeredModel::new(vec![layer(h, vp, vs, 2600.0)]).unwrap();
    for &x in &[0.0, 500.0, 2500.0, 8000.0, 20000.0] {
        let td = model.direct_time(Length::new(x), WaveType::P).unwrap();
        assert!(rel_err(td.value(), x / vp) < 1e-14, "direct x={x}");
        let tr = model
            .reflected_time(1, Length::new(x), WaveType::P)
            .unwrap();
        let want = (x * x + (2.0 * h) * (2.0 * h)).sqrt() / vp;
        assert!(
            rel_err(tr.value(), want) < 1e-10,
            "reflected P x={x}: got {} want {want}",
            tr.value()
        );
    }
    // S wave: same geometry with Vs.
    let x = 4200.0;
    let tr_s = model
        .reflected_time(1, Length::new(x), WaveType::S)
        .unwrap();
    let want_s = (x * x + (2.0 * h) * (2.0 * h)).sqrt() / vs;
    assert!(rel_err(tr_s.value(), want_s) < 1e-10);
}

#[test]
fn two_layer_reflection_with_equal_velocities_matches_total_depth() {
    // Snell ray tracing through two layers of the same velocity must equal the image source
    // at the total depth.
    let model = LayeredModel::new(vec![
        layer(1200.0, 2500.0, 1400.0, 2100.0),
        layer(1800.0, 2500.0, 1400.0, 2100.0),
        layer(5000.0, 4000.0, 2300.0, 2600.0),
    ])
    .unwrap();
    let total = 3000.0;
    for &x in &[0.0, 900.0, 4000.0, 12000.0] {
        let t = model
            .reflected_time(2, Length::new(x), WaveType::P)
            .unwrap();
        let want = (x * x + (2.0 * total) * (2.0 * total)).sqrt() / 2500.0;
        assert!(
            rel_err(t.value(), want) < 1e-9,
            "x={x}: {} vs {want}",
            t.value()
        );
    }
}

#[test]
fn head_wave_matches_critical_angle_geometry() {
    let h = 2000.0_f64;
    let v1 = 3000.0_f64;
    let v2 = 6000.0_f64;
    let model = LayeredModel::new(vec![
        layer(h, v1, v1 / 2.0, 2200.0),
        layer(1000.0, v2, v2 / 2.0, 2600.0),
    ])
    .unwrap();
    let theta_c = (v1 / v2).asin(); // 30 degrees
    let xc = 2.0 * h * theta_c.tan();
    let got_xc = model
        .head_wave_critical_distance(1, WaveType::P)
        .unwrap()
        .value();
    assert!(rel_err(got_xc, xc) < 1e-12, "{got_xc} vs {xc}");

    // Below the critical distance there is no head wave.
    assert!(
        model
            .head_wave_time(1, Length::new(xc * 0.99), WaveType::P)
            .is_err()
    );

    for &x in &[xc, 5000.0, 12000.0, 40000.0] {
        let t = model
            .head_wave_time(1, Length::new(x), WaveType::P)
            .unwrap();
        let want = x / v2 + 2.0 * h * theta_c.cos() / v1;
        assert!(
            rel_err(t.value(), want) < 1e-12,
            "x={x}: {} vs {want}",
            t.value()
        );
    }
    // At the critical distance the head wave joins the critical reflection (same ray).
    let tref = model
        .reflected_time(1, Length::new(xc), WaveType::P)
        .unwrap();
    let thead = model
        .head_wave_time(1, Length::new(xc), WaveType::P)
        .unwrap();
    assert!(rel_err(thead.value(), tref.value()) < 1e-9);

    // An S-wave refractor uses the S velocities (same ratios here).
    let thead_s = model
        .head_wave_time(1, Length::new(8000.0), WaveType::S)
        .unwrap();
    let want_s = 8000.0 / (v2 / 2.0) + 2.0 * h * theta_c.cos() / (v1 / 2.0);
    assert!(rel_err(thead_s.value(), want_s) < 1e-12);
}

#[test]
fn p_and_s_speeds_from_lame_constants_and_prem_values() {
    // PREM upper crust values (card PH-13-005): rho = 2600, Vp = 5.8 km/s, Vs = 3.2 km/s.
    let rho = 2600.0;
    let vp = 5800.0;
    let vs = 3200.0;
    let mu = rho * vs * vs;
    let lambda = rho * (vp * vp - 2.0 * vs * vs);
    let m =
        ElasticMedium::new(Pressure::new(lambda), Pressure::new(mu), Density::new(rho)).unwrap();
    assert!(rel_err(m.vp().value(), vp) < 1e-13);
    assert!(rel_err(m.vs().value(), vs) < 1e-13);
    assert!(rel_err(m.vp().value() / m.vs().value(), vp / vs) < 1e-13);

    // Round trip through from_vp_vs_rho recovers lambda and mu.
    let m2 = ElasticMedium::from_vp_vs_rho(Velocity::new(vp), Velocity::new(vs), Density::new(rho))
        .unwrap();
    assert!(rel_err(m2.lambda.value(), lambda) < 1e-13);
    assert!(rel_err(m2.mu.value(), mu) < 1e-13);

    // lambda = mu gives nu = 1/4 and Vp / Vs = sqrt(3).
    let nu_quarter = ElasticMedium::new(
        Pressure::new(30.0e9),
        Pressure::new(30.0e9),
        Density::new(2600.0),
    )
    .unwrap();
    assert!(rel_err(nu_quarter.poisson_ratio().unwrap(), 0.25) < 1e-14);
    assert!(
        rel_err(
            nu_quarter.vp().value() / nu_quarter.vs().value(),
            3.0_f64.sqrt()
        ) < 1e-13
    );
    // Numerical example of card PH-17-024: d = 10 km, Vp = 6 km/s, Vs = 3.5 km/s.
    let m_hom = ElasticMedium::new(
        Pressure::new(2600.0 * (6000.0 * 6000.0 - 2.0 * 3500.0 * 3500.0)),
        Pressure::new(2600.0 * 3500.0 * 3500.0),
        Density::new(2600.0),
    )
    .unwrap();
    let tp10 = 10_000.0 / m_hom.vp().value();
    let ts10 = 10_000.0 / m_hom.vs().value();
    assert!((tp10 - 1.6667).abs() < 1e-3);
    assert!((ts10 - 2.8571).abs() < 1e-3);
    assert!((ts10 - tp10 - 1.190).abs() < 1e-3);
    // PREM upper-crust 100 km example of card PH-13-005: tP = 17.2 s, tS = 31.3 s.
    let tp = 100_000.0 / m.vp().value();
    let ts = 100_000.0 / m.vs().value();
    assert!(rel_err(tp, 100_000.0 / 5800.0) < 1e-13);
    assert!(rel_err(ts, 100_000.0 / 3200.0) < 1e-13);
    assert!((tp - 17.24).abs() < 0.05);
    assert!((ts - 31.25).abs() < 0.05);
}

#[test]
fn rayleigh_speed_at_poisson_quarter_is_0_9194016868_vs() {
    let m = ElasticMedium::new(
        Pressure::new(30.0e9),
        Pressure::new(30.0e9),
        Density::new(2600.0),
    )
    .unwrap();
    let cr = m.rayleigh_speed().unwrap();
    let ratio = cr.value() / m.vs().value();
    let expected = 0.9194016867619661_f64;
    assert!(
        (ratio - expected).abs() < 1e-12,
        "cR/Vs = {ratio} expected {expected}"
    );
    assert!(cr.value() < m.vs().value() && cr.value() > 0.9 * m.vs().value());

    // nu = 0.25 case (lambda = mu) with an independent verification: the Rayleigh function
    // changes sign across the root and vanishes there.
    let k = ratio;
    let f = (2.0 - k * k).powi(2) - 4.0 * (1.0 - k * k).sqrt() * (1.0 - k * k / 3.0).sqrt();
    assert!(f.abs() < 1e-12);

    // Poisson outside [0, 0.5) is rejected.
    let auxetic = ElasticMedium::new(
        Pressure::new(-5.0e9),
        Pressure::new(30.0e9),
        Density::new(2600.0),
    )
    .unwrap();
    assert!(auxetic.poisson_ratio().unwrap() < 0.0);
    assert!(auxetic.rayleigh_speed().is_err());
}

#[test]
fn normal_incidence_reflection_matches_impedance_and_flux() {
    let m1 = ElasticMedium::new(
        Pressure::new(18.0e9),
        Pressure::new(8.0e9),
        Density::new(2000.0),
    )
    .unwrap();
    let m2 = ElasticMedium::new(
        Pressure::new(16.0e9),
        Pressure::new(20.0e9),
        Density::new(2500.0),
    )
    .unwrap();
    // P: Z1 = 2000 * sqrt((18+16)e9/2000) = 2000*sqrt(17e6), Z2 = 2500*sqrt((16+40)e9/2500).
    let z1p: f64 = 2000.0 * ((18.0e9_f64 + 2.0 * 8.0e9) / 2000.0).sqrt();
    let z2p: f64 = 2500.0 * ((16.0e9_f64 + 2.0 * 20.0e9) / 2500.0).sqrt();
    let cp = normal_incidence_p(&m1, &m2);
    assert!(rel_err(cp.r, (z1p - z2p) / (z1p + z2p)) < 1e-12);
    assert!(rel_err(cp.t, 2.0 * z1p / (z1p + z2p)) < 1e-12);
    assert!(rel_err(z1p * (1.0 - cp.r * cp.r), z2p * cp.t * cp.t) < 1e-12);

    // S uses Vs: Z = rho Vs.
    let z1s = 2000.0 * (8.0e9 / 2000.0_f64).sqrt();
    let z2s = 2500.0 * (20.0e9 / 2500.0_f64).sqrt();
    let cs = normal_incidence_s(&m1, &m2);
    assert!(rel_err(cs.r, (z1s - z2s) / (z1s + z2s)) < 1e-12);
    assert!(rel_err(cs.t, 2.0 * z1s / (z1s + z2s)) < 1e-12);
    assert!(rel_err(z1s * (1.0 - cs.r * cs.r), z2s * cs.t * cs.t) < 1e-12);

    // Concrete free-surface limit: R = 1, T = 2.
    let free = normal_from_impedance(6.0e6, 0.0);
    assert_eq!(free.r, 1.0);
    assert_eq!(free.t, 2.0);
}

#[test]
fn oblique_sh_reflection_matches_flux_and_normal_limit() {
    // mu1 = 8 GPa, rho1 = 2000 -> c1 = 2000 m/s; mu2 = 27 GPa, rho2 = 3000 -> c2 = 3000 m/s.
    let m1 = ElasticMedium::new(
        Pressure::new(8.0e9),
        Pressure::new(8.0e9),
        Density::new(2000.0),
    )
    .unwrap();
    let m2 = ElasticMedium::new(
        Pressure::new(27.0e9),
        Pressure::new(27.0e9),
        Density::new(3000.0),
    )
    .unwrap();
    assert!(rel_err(m1.vs().value(), 2000.0) < 1e-12);
    assert!(rel_err(m2.vs().value(), 3000.0) < 1e-12);

    // Normal incidence agrees with the impedance formula.
    let normal = sh_interface(&m1, &m2, 0.0).unwrap();
    let reference = normal_incidence_s(&m1, &m2);
    assert!(rel_err(normal.r, reference.r) < 1e-12);
    assert!(rel_err(normal.t, reference.t) < 1e-12);

    // Oblique incidence below the critical angle (sin theta_c = c1/c2 = 2/3).
    for &deg in &[10.0_f64, 30.0, 40.0] {
        let theta = deg.to_radians();
        let c = sh_interface(&m1, &m2, theta).unwrap();
        let c1 = 2000.0_f64;
        let c2 = 3000.0_f64;
        let mu1 = 8.0e9_f64;
        let mu2 = 27.0e9_f64;
        let theta2 = (c2 / c1 * theta.sin()).asin();
        let q1 = theta.cos() / c1;
        let q2 = theta2.cos() / c2;
        let r_want = (mu1 * q1 - mu2 * q2) / (mu1 * q1 + mu2 * q2);
        let t_want = 2.0 * mu1 * q1 / (mu1 * q1 + mu2 * q2);
        assert!(
            (c.r - r_want).abs() < 1e-12,
            "deg={deg}: {} vs {r_want}",
            c.r
        );
        assert!(
            (c.t - t_want).abs() < 1e-12,
            "deg={deg}: {} vs {t_want}",
            c.t
        );
        // Energy flux conservation across the interface.
        let flux = mu1 * q1 * (1.0 - c.r * c.r) - mu2 * q2 * c.t * c.t;
        assert!(flux.abs() < 1e-12 * mu1 * q1, "deg={deg}: flux {flux}");
    }

    // Beyond the critical angle the transmitted wave is evanescent: flagged as an error.
    assert!(sh_interface(&m1, &m2, 60.0_f64.to_radians()).is_err());
}

#[test]
fn moment_and_magnitude_round_trip_and_card_example() {
    let m0 = moment_from_magnitude(7.0).unwrap();
    let expected = 4.027170343254595e19_f64;
    assert!(rel_err(m0.value(), expected) < 1e-12);
    let mw = moment_magnitude(m0).unwrap();
    assert!((mw - 7.0).abs() < 1e-12);

    // Card numerical example: mu = 30 GPa, D = 1 m -> A = M0 / (mu D) ~ 1.3e9 m^2 (36 km box).
    let moment = seismic_moment(Pressure::new(30.0e9), Length::new(1.0), Area::new(1.3e9)).unwrap();
    assert!(rel_err(moment.value(), 3.9e19) < 1e-14);
    assert!((moment.value() - 4.027170343254595e19).abs() / 4.027e19 < 0.04);
    let area = m0.value() / (30.0e9);
    assert!((area.sqrt() / 1000.0 - 36.0).abs() < 1.0);

    // Zero and negative moments are rejected.
    assert!(moment_magnitude(Energy::new(0.0)).is_err());
    assert!(moment_magnitude(Energy::new(-1.0)).is_err());
    assert!(seismic_moment(Pressure::new(-1.0), Length::new(1.0), Area::new(1.0)).is_err());
}
