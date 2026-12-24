//! Model tests of T-0382 (echo-body / musculoskeletal).
//!
//! Terms: PH-15-001, PH-15-002, PH-15-003, PH-15-004, PH-15-005, PH-15-006,
//! PH-15-007, PH-15-008, PH-15-009, PH-15-029, PH-15-030, PH-15-031, PH-15-032

use core::f64::consts::PI;

use echo_body::musculoskeletal as ms;
use echo_core::units::{Force, Length, Pressure, Time, Velocity};

const DAY: f64 = 86_400.0;
const G: f64 = 9.806_65;

#[test]
fn bone_bending_and_remodelling_limits() {
    let ro = Length::new(0.012);
    let ri = Length::new(0.008);
    let i = ms::second_moment_annulus(ro, ri).unwrap();
    assert!((i - 1.307e-8).abs() / 1.307e-8 < 1e-3);
    assert!(ms::second_moment_annulus(ri, ro).is_err());
    let sigma = ms::bending_stress(100.0, ro, i).unwrap();
    assert!((sigma.value() / 1e6 - 91.8).abs() < 0.2);
    let e = Pressure::new(17e9);
    let strain = ms::elastic_strain(sigma, e).unwrap();
    assert!(strain < 0.007 && strain > 0.005);
    assert_eq!(ms::plastic_strain(0.005, 0.007).unwrap(), 0.0);
    assert!((ms::plastic_strain(0.012, 0.007).unwrap() - 0.005).abs() < 1e-12);

    // Dead band stays put, load above the threshold forms bone.
    assert_eq!(ms::mechanostat_rate(0.001, 0.0005, 0.0015, 1.0), 0.0);
    assert!(ms::mechanostat_rate(0.003, 0.0005, 0.0015, 1.0) > 0.0);
    assert!(ms::mechanostat_rate(0.0001, 0.0005, 0.0015, 1.0) < 0.0);
    let rk = ms::remodel_rk4(1000.0, 0.003, 0.0005, 0.0015, 1.0, Time::new(1.0), 100).unwrap();
    let an = ms::remodel_analytic(1000.0, 0.003, 0.0005, 0.0015, 1.0, Time::new(100.0)).unwrap();
    assert!((rk - an).abs() / an < 1e-9);

    // Hollow beam example of the fracture-healing card.
    let i_h = ms::second_moment_annulus(Length::new(0.008), Length::new(0.005)).unwrap();
    assert!((17e9 * i_h / 46.34 - 1.0).abs() < 1e-3);
    let tau = Time::new(42.0 * DAY);
    assert!((ms::healing_fraction(tau, tau).unwrap() - (1.0 - (-1.0_f64).exp())).abs() < 1e-12);
    let d = ms::cantilever_deflection(Force::new(100.0), Length::new(0.2), 46.34).unwrap();
    let dn =
        ms::cantilever_deflection_numeric(Force::new(100.0), Length::new(0.2), 46.34, 200).unwrap();
    assert!((d.value() - dn).abs() / d.value() < 1e-9);
}

#[test]
fn muscle_force_velocity_and_adaptation() {
    let f0 = Force::new(300.0);
    let vmax = Velocity::new(0.3);
    assert!(
        (ms::hill_force(f0, Velocity::new(0.0), vmax, 0.25)
            .unwrap()
            .value()
            - 300.0)
            .abs()
            < 1e-9
    );
    let fh = ms::hill_force(f0, Velocity::new(0.15), vmax, 0.25).unwrap();
    assert!((fh.value() - 50.0).abs() < 1e-9);
    assert!(ms::hill_force(f0, Velocity::new(0.4), vmax, 0.25).is_err());
    assert!(
        ms::hill_force(f0, Velocity::new(0.3), vmax, 0.25)
            .unwrap()
            .value()
            .abs()
            < 1e-9
    );
    assert!(
        ms::passive_stress(Pressure::new(10e3), 10.0, 1.0)
            .unwrap()
            .value()
            == 0.0
    );
    let p12 = ms::passive_stress(Pressure::new(10e3), 10.0, 1.2).unwrap();
    assert!((p12.value() - 10e3 * (2.0_f64.exp() - 1.0)).abs() < 1e-6);
    assert!((ms::fatigue_factor(Time::new(200.0), 0.002).unwrap() - 0.6).abs() < 1e-12);
    assert_eq!(ms::fatigue_factor(Time::new(1000.0), 0.002).unwrap(), 0.0);
}

#[test]
fn tendon_joint_gait_and_posture() {
    let e = Pressure::new(1e9);
    let s_c = ms::tendon_stress(e, 0.02, 0.02).unwrap();
    assert!((s_c.value() - 10e6).abs() < 1e-3);
    let eps = 0.04;
    let an = ms::tendon_energy_density(e, 0.02, eps).unwrap();
    let num = ms::tendon_energy_numeric(e, 0.02, eps, 100).unwrap();
    assert!((an - num).abs() / an < 1e-6);

    let (x, y) = ms::two_link_fk(Length::new(0.30), Length::new(0.25), 0.0, PI / 2.0).unwrap();
    assert!((x.value() - 0.30).abs() < 1e-12 && (y.value() - 0.25).abs() < 1e-12);
    let r = ms::rotation_2d(0.7);
    let det = r[0][0] * r[1][1] - r[0][1] * r[1][0];
    assert!((det - 1.0).abs() < 1e-12);

    // Inverted pendulum: growth rate sqrt(g/L) and energy conservation.
    let l = Length::new(0.9);
    let path = ms::inverted_pendulum_rk4(0.05, G, l, Time::new(0.0005), 400).unwrap();
    let last = path[path.len() - 1];
    let exact = 0.05 * ((G / l.value()).sqrt() * last.0).cosh();
    assert!((last.1 - exact).abs() / exact < 1e-4);

    // Spring-mass: gravity-free contact time π/ω.
    let omega = (15e3_f64 / 70.0).sqrt();
    let run =
        ms::spring_mass_rk4_initial(0.0, omega * 0.02, 15e3, 70.0, 0.0, Time::new(1e-4), 3000)
            .unwrap();
    let exit = run
        .windows(2)
        .find(|w| w[0].1 > 0.0 && w[1].1 <= 0.0)
        .unwrap();
    let frac = exit[0].1 / (exit[0].1 - exit[1].1);
    let t_c = exit[0].0 + frac * 1e-4;
    assert!((t_c - PI / omega).abs() / (PI / omega) < 1e-3);

    // Delayed posture: stable with the default gains, unstable without feedback.
    let params = ms::PostureParams {
        gravity: G,
        height: 1.0,
        mass: 70.0,
        kp: 1400.0,
        kd: 350.0,
        delay: 0.1,
    };
    let root = ms::posture_dominant_root(&params).unwrap();
    assert!(root < 0.0 && root > -3.0, "{root}");
    let free_params = ms::PostureParams {
        kp: 0.0,
        kd: 0.0,
        ..params
    };
    let free = ms::posture_rk4(0.05, &free_params, Time::new(0.01), 50).unwrap();
    assert!(free.last().unwrap().1 > 0.05);
}

#[test]
fn pupil_reflex_values_and_limits() {
    let d1 = ms::pupil_steady_diameter_mm(1.0, 1.0).unwrap();
    let d100 = ms::pupil_steady_diameter_mm(100.0, 1.0).unwrap();
    assert!((d1 - 3.760).abs() < 1e-3);
    assert!((d100 - 2.399).abs() < 1e-3);
    assert!(ms::pupil_steady_diameter_mm(0.001, 1.0).is_err());
    let lum = |t: f64| if t < 0.5 { 1.0 } else { 100.0 };
    let before = ms::pupil_delayed_mm(lum, 0.5 + 0.1, Time::new(0.25), 1.0).unwrap();
    let after = ms::pupil_delayed_mm(lum, 0.5 + 0.3, Time::new(0.25), 1.0).unwrap();
    assert!((before - d1).abs() < 1e-12);
    assert!((after - d100).abs() < 1e-12);
}
