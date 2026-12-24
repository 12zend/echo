//! Model tests for T-0346 (Bernoulli, Magnus, water hammer, free vortex,
//! secondary flow, VIV, flutter and falling plate).

use std::f64::consts::PI;

use echo_fluid::flow_structures as fs;

fn rel(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol * expected.abs().max(1e-300)
}

#[test]
fn bernoulli_and_magnus_card_values() {
    assert!(rel(
        fs::torricelli_speed(9.80665, 1.0).unwrap(),
        4.429,
        2e-3
    ));
    assert!(rel(
        fs::venturi_pressure_drop(998.0, 1.0, 2.0).unwrap(),
        1497.0,
        2e-3
    ));
    let q = fs::bernoulli_total_pressure(0.0, 1.204, 10.0, 0.0, 1.0).unwrap();
    assert!(rel(q, 60.2, 1e-3));
    assert!(rel(
        fs::compressible_stagnation_ratio(1.4, 0.3).unwrap(),
        1.06443,
        5e-4
    ));

    let gamma = fs::magnus_circulation(0.05, 20.0).unwrap();
    assert!(rel(gamma, 0.31416, 1e-4));
    let lift = fs::kutta_joukowski_lift(1.225, 10.0, gamma).unwrap();
    assert!(rel(lift.abs(), 3.8485, 1e-4));
    let lift_p = fs::lift_from_surface_pressure(1.225, 10.0, 0.05, gamma, 720).unwrap();
    assert!(rel(lift_p, lift, 1e-6), "lift_p={lift_p} lift={lift}");
    let s = 0.05 * 20.0 / 10.0;
    assert!(rel(2.0 * PI * s, 0.6283, 1e-4));
    assert_eq!(
        fs::kutta_joukowski_lift(1.225, 10.0, fs::magnus_circulation(0.05, 0.0).unwrap()).unwrap(),
        0.0
    );
}

#[test]
fn water_hammer_card_values_and_limits() {
    let c = fs::pressure_wave_speed(2.2e9, 998.0, 2.0e11, 0.05, 0.001, 1.0).unwrap();
    assert!(rel(c, 1193.0, 2e-3), "c={c}");
    let dp = fs::joukowsky_pressure_rise(998.0, c, 1.0).unwrap();
    assert!(rel(dp, 1.19e6, 1e-2), "dp={dp}");
    let hist = fs::water_hammer_history(1000.0, c, 998.0, 1.0, 80, 170).unwrap();
    let pmax = hist.iter().map(|(_, p)| *p).fold(0.0_f64, f64::max);
    assert!(rel(pmax, dp, 1e-6), "pmax={pmax} dp={dp}");
    let c_inf_e = fs::pressure_wave_speed(2.2e9, 998.0, 1e30, 0.05, 0.001, 1.0).unwrap();
    assert!(rel(c_inf_e, (2.2e9_f64 / 998.0).sqrt(), 1e-6));
    let c_inf_k = fs::pressure_wave_speed(1e18, 998.0, 2e11, 0.05, 0.001, 1.0).unwrap();
    assert!(rel(
        c_inf_k,
        (2e11_f64 * 0.001 / (998.0 * 0.05)).sqrt(),
        1e-6
    ));
}

#[test]
fn free_vortex_and_secondary_flow_checks() {
    let drop = fs::free_surface_drop(0.1, 9.81, 0.05).unwrap();
    assert!(rel(drop, 5.16e-3, 2e-3), "drop={drop}");
    let drop2 = fs::free_surface_drop(0.2, 9.81, 0.05).unwrap();
    assert!(rel(drop2 / drop, 4.0, 1e-12));
    let rc = 0.02;
    let v_in = fs::rankine_tangential_velocity(0.1, rc, rc).unwrap();
    assert!(rel(v_in, 0.1 / (2.0 * PI * rc), 1e-12));
    let z1 = fs::rankine_surface_height(0.0, 0.1, 9.81, rc, rc - 1e-11).unwrap();
    let z2 = fs::rankine_surface_height(0.0, 0.1, 9.81, rc, rc).unwrap();
    assert!((z1 - z2).abs() < 1e-9);
    assert_eq!(
        fs::rankine_surface_height(0.0, 0.0, 9.81, rc, 0.01).unwrap(),
        0.0
    );

    let de = fs::dean_number(1000.0, 0.02, 0.2).unwrap();
    assert!(rel(de, 223.6, 1e-4), "De={de}");
    let a = 0.01;
    for i in 0..=20 {
        let th = PI * i as f64 / 20.0;
        let (ur, ut) = fs::secondary_velocity(0.05, 0.02, 0.2, a, th, 1.0).unwrap();
        assert!(ur.abs() < 1e-15 && ut.abs() < 1e-15);
    }
    let (ur_far, ut_far) = fs::secondary_velocity(0.05, 0.02, 1e12, 0.004, 0.7, 1.0).unwrap();
    assert!(ur_far.abs().max(ut_far.abs()) < 1e-15);
    let (ur1, ut1) = fs::secondary_velocity(0.05, 0.02, 0.2, 0.004, 0.7, 1.0).unwrap();
    let (ur2, ut2) = fs::secondary_velocity(0.05, 0.02, 0.2, 0.004, 0.7, 2.0).unwrap();
    let s1 = (ur1 * ur1 + ut1 * ut1).sqrt();
    let s2 = (ur2 * ur2 + ut2 * ut2).sqrt();
    assert!(rel(s2 / s1, 2.0, 1e-12));
}

#[test]
fn viv_flutter_and_leaf_card_values() {
    assert!(rel(
        fs::vortex_shedding_frequency(0.2, 1.0, 0.1).unwrap(),
        2.0,
        1e-12
    ));
    assert!(rel(
        fs::reduced_velocity(1.0, 2.0, 0.1).unwrap(),
        5.0,
        1e-12
    ));
    assert!(rel(
        fs::forced_amplitude(1.0, 1.0, 0.01, 1.0).unwrap(),
        50.0,
        1e-9
    ));
    assert!(rel(
        fs::forced_amplitude(1.0, 1.0, 0.01, 0.0).unwrap(),
        1.0,
        1e-12
    ));
    let q = fs::forced_amplitude(1.0, 1.0, 0.02, 1.0).unwrap()
        / fs::forced_amplitude(1.0, 1.0, 0.01, 1.0).unwrap();
    assert!(rel(q, 0.5, 1e-12));

    let ce = fs::effective_damping(0.1, -0.3).unwrap();
    assert!(rel(ce, -0.2, 1e-12));
    assert!(rel(fs::flutter_growth_rate(1.0, ce).unwrap(), 0.1, 1e-12));
    assert!(rel(fs::damping_ratio(ce, 1.0, 1.0).unwrap(), -0.1, 1e-12));
    let crit = fs::flutter_critical_speed(10.0, 1.0).unwrap();
    let ca_c = fs::aero_dynamic_damping(0.1, crit, 10.0, 1.0).unwrap();
    let ce_c = fs::effective_damping(0.1, ca_c).unwrap();
    assert!(ce_c.abs() < 1e-14);
    assert!(rel(
        fs::flutter_critical_speed(10.0, 2.0).unwrap() / crit,
        0.5,
        1e-12
    ));

    let u = fs::leaf_terminal_velocity(0.08, 9.798286553478626, 1.2, 1.2).unwrap();
    assert!(rel(u, 1.0440, 2e-3), "U={u}");
    let re = fs::leaf_reynolds(u, 0.1, 1.5e-5).unwrap();
    assert!(rel(re, 6.96e3, 5e-3), "Re={re}");
    let mstar = fs::leaf_mass_ratio(0.08, 1.2, 0.1).unwrap();
    assert!(rel(mstar, 0.667, 1e-3), "m*={mstar}");
    let u4 = fs::leaf_terminal_velocity(0.32, 9.81, 1.2, 1.2).unwrap();
    let u1 = fs::leaf_terminal_velocity(0.08, 9.81, 1.2, 1.2).unwrap();
    assert!(rel(u4 / u1, 2.0, 1e-12));
    let u_cd2 = fs::leaf_terminal_velocity(0.08, 9.81, 1.2, 2.4).unwrap();
    assert!(rel(u_cd2 / u1, 1.0 / 2.0_f64.sqrt(), 1e-12));
}
