//! Model tests for the T-0348 transition module.
//!
//! Terms: PH-06-027, PH-06-028, PH-06-029, PH-06-030, PH-06-031, PH-06-032,
//! PH-06-046, PH-06-047, PH-06-050, PH-06-053

use echo_core::units::{
    Dimensionless, ElectricCharge, Energy, Length, Mass, Pressure, Temperature, Time,
};
use echo_thermo::transitions::{
    adsorption, bec, diffusion, eutectic, glass, liquid_crystal, magnetic, superconducting,
    superfluid,
};

const PI: f64 = std::f64::consts::PI;
const KB: f64 = 1.380_649e-23;

fn close(a: f64, b: f64, rel: f64) -> bool {
    ((a - b) / b).abs() <= rel
}

#[test]
fn glass_vft_and_fictive_temperature() {
    let (a, b, t0) = (-2.6, Temperature::new(4200.0), Temperature::new(500.0));
    let t = Temperature::new(900.0);
    let log_eta = glass::vft_log10_viscosity(a, b, t0, t).unwrap();
    assert!(close(log_eta, -2.6 + 4200.0 / 400.0, 1e-12));
    let t_back = glass::vft_temperature_for_log10_viscosity(a, b, t0, log_eta).unwrap();
    assert!(close(t_back.value(), 900.0, 1e-12));
    let eta = glass::vft_viscosity(a, b, t0, t).unwrap();
    assert!(close(eta.value(), 10.0_f64.powf(log_eta), 1e-12));
    assert!(glass::vft_log10_viscosity(a, b, t0, Temperature::new(500.0)).is_err());

    let tau = glass::relaxation_time(Time::new(1e-13), b, t0, Temperature::new(800.0)).unwrap();
    let expected = 1e-13 * 10.0_f64.powf(4200.0 / 300.0);
    assert!(close(tau.value(), expected, 1e-12));

    let path = glass::cool_with_relaxation(
        Temperature::new(1400.0),
        Temperature::new(650.0),
        1.0,
        Time::new(1e-13),
        b,
        t0,
        Time::new(0.2),
    )
    .unwrap();
    let (t_end, tf_end) = path.last().unwrap();
    assert!(t_end.value() < 700.0);
    assert!(tf_end.value() > t_end.value() + 10.0);
    // Lowering the bath initially lowers the fictive temperature and never heats it.
    for w in path.windows(2) {
        assert!(w[1].1.value() <= w[0].1.value() + 1e-9);
    }
}

#[test]
fn diffusion_jmak_and_lsw() {
    let k = 1e-3;
    let n = 3.0;
    let t_half = diffusion::jmak_time(k, n, 0.5).unwrap();
    let x_half = diffusion::jmak_fraction(k, n, t_half).unwrap();
    assert!(close(x_half, 0.5, 1e-12));
    assert!(diffusion::jmak_time(k, n, 1.0).is_err());
    assert!(diffusion::jmak_fraction(0.0, n, Time::new(1.0)).is_err());

    let r0 = 1e-8;
    let rate = 1e-26;
    let r = diffusion::lsw_mean_radius(Length::new(r0), rate, Time::new(1e4)).unwrap();
    let r3 = r.value().powi(3);
    let expected = r0.powi(3) + rate * 1e4;
    assert!(close(r3, expected, 1e-12));
    let r_double = diffusion::lsw_mean_radius(Length::new(r0), rate, Time::new(2e4)).unwrap();
    assert!(r_double.value() > r.value());
}

#[test]
fn magnetic_mean_field() {
    let tc = magnetic::curie_temperature(8.0, Energy::new(1.8e-21), KB).unwrap();
    assert!(close(tc.value(), 8.0 * 1.8e-21 / KB, 1e-12));
    assert_eq!(
        magnetic::mean_field_magnetization(Temperature::new(tc.value()), tc).unwrap(),
        0.0
    );
    let m_low = magnetic::mean_field_magnetization(Temperature::new(0.8 * tc.value()), tc).unwrap();
    let ratio = 1.0 / 0.8;
    assert!((m_low - (ratio * m_low).tanh()).abs() < 1e-10);
    let m_half =
        magnetic::mean_field_magnetization(Temperature::new(0.5 * tc.value()), tc).unwrap();
    assert!(m_half > 0.9);
    let m_high =
        magnetic::mean_field_magnetization(Temperature::new(1.1 * tc.value()), tc).unwrap();
    assert_eq!(m_high, 0.0);

    // Field reversal antisymmetry.
    let up =
        magnetic::magnetization_in_field(Temperature::new(300.0), Temperature::new(1043.0), 0.1)
            .unwrap();
    let down =
        magnetic::magnetization_in_field(Temperature::new(300.0), Temperature::new(1043.0), -0.1)
            .unwrap();
    assert!((up + down).abs() < 1e-10);
}

#[test]
fn superconducting_london_and_two_fluid() {
    let me = 9.109_383_701_5e-31;
    let e = 1.602_176_634e-19;
    let mu0 = 1.256_637_062_12e-6;
    let lambda = superconducting::london_penetration_depth(
        Mass::new(2.0 * me),
        1.0e28,
        ElectricCharge::new(2.0 * e),
        mu0,
    )
    .unwrap();
    let expected = (2.0 * me / (mu0 * 1.0e28 * (2.0 * e).powi(2))).sqrt();
    assert!(close(lambda.value(), expected, 1e-12));

    let tc = Temperature::new(9.2);
    let lam = superconducting::two_fluid_penetration_depth(
        Temperature::new(0.5 * tc.value()),
        tc,
        Length::new(39e-9),
    )
    .unwrap();
    assert!(close(lam.value(), 39e-9 * (16.0_f64 / 15.0).sqrt(), 1e-12));
    assert!(superconducting::two_fluid_penetration_depth(tc, tc, Length::new(39e-9)).is_err());
    let bc = superconducting::critical_field(tc, tc, 0.2).unwrap();
    assert_eq!(bc, 0.0);
    let b =
        superconducting::london_field_profile(Length::new(39e-9), 1.0, Length::new(39e-9)).unwrap();
    assert!(close(b, (-1.0_f64).exp(), 1e-12));
    let p = superconducting::magnetic_pressure(1.0, mu0).unwrap();
    assert!(close(p, 1.0 / (2.0 * mu0), 1e-12));
}

#[test]
fn superfluid_he4_quantum_and_two_fluid() {
    let m = Mass::new(4.002_602e-3 / 6.022_140_76e23);
    let kappa = superfluid::circulation_quantum(6.626_070_15e-34, m).unwrap();
    assert!(close(kappa, 9.97e-8, 2e-3), "kappa={kappa}");
    let tl = Temperature::new(2.17);
    assert_eq!(
        superfluid::superfluid_fraction(Temperature::new(3.0), tl, 4.0).unwrap(),
        0.0
    );
    let s = superfluid::superfluid_fraction(Temperature::new(1.0), tl, 4.0).unwrap();
    let n = superfluid::normal_fraction(Temperature::new(1.0), tl, 4.0).unwrap();
    assert!((s + n - 1.0).abs() < 1e-12);
    assert!(s > 0.9);
    let v = superfluid::quantized_vortex_speed(kappa, Length::new(1e-6)).unwrap();
    assert!(close(v * 2.0 * PI * 1e-6, kappa, 1e-12));
    let p = superfluid::fountain_pressure(
        echo_core::units::Density::new(145.0),
        0.1,
        Temperature::new(0.01),
    )
    .unwrap();
    assert!(close(p.value(), 145.0 * 0.1 * 0.01, 1e-12));
}

#[test]
fn bec_critical_temperature_and_density() {
    let mass = Mass::new(86.909e-3 / 6.022_140_76e23);
    let hbar = 1.054_571_817_646_156e-34;
    let n = 1e20;
    let tc = bec::critical_temperature(n, mass, hbar, KB).unwrap();
    let expected = (2.0 * PI * hbar * hbar / (mass.value() * KB))
        * (n / 2.612_375_348_685_328).powf(2.0 / 3.0);
    assert!(close(tc.value(), expected, 1e-12));
    assert_eq!(bec::condensate_fraction(tc, tc).unwrap(), 0.0);
    let f = bec::condensate_fraction(Temperature::new(0.5 * tc.value()), tc).unwrap();
    assert!(close(f, 1.0 - 0.5_f64.powf(1.5), 1e-12));
    let r =
        bec::thomas_fermi_radius(1e5, Length::new(5.3e-9), mass, 2.0 * PI * 100.0, hbar).unwrap();
    assert!(r.value() > 0.0 && r.value().is_finite());
    assert_eq!(bec::thomas_fermi_density(r, r, 1.0).unwrap(), 0.0);
    assert!(close(
        bec::thomas_fermi_density(Length::new(0.0), r, 2.0).unwrap(),
        2.0,
        1e-12
    ));
}

#[test]
fn adsorption_langmuir_bet_desorption() {
    let k = 1e-3;
    assert!(close(
        adsorption::langmuir_coverage(k, Pressure::new(1.0 / k)).unwrap(),
        0.5,
        1e-12
    ));
    assert!(adsorption::langmuir_coverage(k, Pressure::new(1e9)).unwrap() > 0.999_999);
    assert!(adsorption::langmuir_coverage(-1.0, Pressure::new(1.0)).is_err());

    let v1 = adsorption::bet_amount(1.0, 100.0, 0.1).unwrap();
    let v2 = adsorption::bet_amount(1.0, 100.0, 0.2).unwrap();
    assert!(v2 > v1 && v1 > 0.0);
    assert!(adsorption::bet_amount(1.0, 100.0, 1.0).is_err());

    let t = Temperature::new(300.0);
    let ed = 6.0e4;
    let nu = 1e13;
    let k_des = adsorption::desorption_rate(1.0, nu, 1.0, ed, t).unwrap();
    let after = adsorption::desorb_rk4(0.8, nu, 1.0, ed, t, Time::new(1.0 / k_des), 200).unwrap();
    assert!(close(after, 0.8 * (-1.0_f64).exp(), 1e-6), "after={after}");
    let after2 =
        adsorption::desorb_rk4(0.8, nu, 1.0, ed, t, Time::new(50.0 / k_des), 2000).unwrap();
    assert!(after2.abs() < 1e-6);
}

#[test]
fn eutectic_lever_rule_and_spacing() {
    let (ca, ce, cb) = (0.0165, 0.126, 1.0);
    let (fa, fb) = eutectic::lever_rule_fractions(ce, ca, cb).unwrap();
    assert!(close(fa, (cb - ce) / (cb - ca), 1e-12));
    assert!(close(fa * ca + fb * cb, ce, 1e-12));
    assert_eq!(fa + fb, 1.0);

    let (fp, fl) = eutectic::primary_eutectic_fractions(0.08, ce, ca).unwrap();
    assert!(close(fp, (ce - 0.08) / (ce - ca), 1e-12));
    assert!(close(fp * ca + fl * ce, 0.08, 1e-12));
    assert!(eutectic::primary_eutectic_fractions(0.2, ce, ca).is_err());

    let v = 1e-5;
    let k = 1e-15;
    let lam = eutectic::lamellar_spacing(v, k).unwrap();
    assert!(close(lam.value() * lam.value() * v, k, 1e-12));
    let c = eutectic::lamellar_composition(0.0, lam, 0.5, 0.1).unwrap();
    assert!(close(c, 0.6, 1e-12));
}

#[test]
fn liquid_crystal_maier_saupe() {
    let s_iso = liquid_crystal::order_parameter_from_u(4.0).unwrap();
    assert_eq!(s_iso, 0.0);
    let s_half = liquid_crystal::order_parameter_from_u(5.0).unwrap();
    assert!(s_half > 0.4, "s={s_half}");
    let tc = Temperature::new(308.0);
    let below = liquid_crystal::maier_saupe_order(Temperature::new(307.0), tc).unwrap();
    let above = liquid_crystal::maier_saupe_order(Temperature::new(309.0), tc).unwrap();
    assert_eq!(above, 0.0);
    assert!(below > 0.3);
    assert!(close(
        liquid_crystal::birefringence(0.18, 0.5).unwrap(),
        0.09,
        1e-12
    ));
    assert!(liquid_crystal::birefringence(0.18, 1.5).is_err());
    let _ = Dimensionless::new(0.0);
}
