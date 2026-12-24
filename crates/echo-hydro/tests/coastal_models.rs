//! Model tests for the coastal phenomena of T-0363 (PH-10-008..032).
//!
//! References are independent of the model code: card numerical examples, analytic
//! solutions, conservation laws and a different numerical method.

use std::f64::consts::PI;

use echo_core::units::{Acceleration, Density, Frequency, Length, Pressure, Velocity};
use echo_hydro::circulation::coriolis_parameter;
use echo_hydro::coastal::acidification::{
    carbonate_equilibrium, concentration_from_ph, gas_transfer_velocity,
};
use echo_hydro::coastal::bore::{BoreSolver, conjugate_depth, conjugate_velocity};
use echo_hydro::coastal::currents::{
    ray_trace_breaker_angle, rip_current_estimate, rip_current_grid, snell_breaker_angle,
};
use echo_hydro::coastal::drift::{integrate_drift, rk4_step, steady_drift};
use echo_hydro::coastal::eddy::{
    circulation, diffuse_vortex, lamb_oseen_velocity, lamb_oseen_vorticity, shedding_frequency,
};
use echo_hydro::coastal::freak::{NlsState, growth_rate, rayleigh_exceedance};
use echo_hydro::coastal::ice_jam::{
    depth_for_discharge, effective_area, manning_discharge_ice, transport_step,
};
use echo_hydro::coastal::surge::{inverse_barometer, wind_setup};
use echo_hydro::waves::dispersion::{
    FluidProperties, SurfaceTension, WaterDepth, angular_frequency, group_velocity,
    wavenumber_from_frequency,
};
use echo_hydro::waves::field::SeaState;
use echo_hydro::waves::spectrum::{CosPowerSpread, JonswapSpectrum};

#[test]
fn storm_surge_matches_the_card_examples() {
    let ib = inverse_barometer(
        Pressure::new(101325.0 - 1000.0),
        Pressure::new(101325.0),
        Density::new(1025.0),
        Acceleration::new(9.798),
    )
    .value();
    assert!((ib - 0.09957).abs() < 2e-4, "ib = {ib}");
    let set = wind_setup(
        Pressure::new(1.0),
        Length::new(1.0e5),
        Density::new(1025.0),
        Acceleration::new(9.798),
        Length::new(20.0),
    )
    .value();
    assert!((set - 0.4978).abs() < 1e-3, "set = {set}");
}

#[test]
fn sea_ice_drift_reaches_the_analytic_steady_state_and_turns_right() {
    let omega = Frequency::new(7.292_115_024_135_738e-5);
    let f = coriolis_parameter(omega, 75.0_f64.to_radians()).value();
    let r = 2.4e-4;
    let force = 3.4e-4;
    let (u_exact, v_exact) = steady_drift(
        Acceleration::new(force),
        Acceleration::new(0.0),
        Frequency::new(r),
        Frequency::new(f),
    );
    let path = integrate_drift((force, 0.0), r, f, 60.0, 24 * 60);
    let last = path[path.len() - 1];
    assert!((last.1 - u_exact.value()).abs() / u_exact.value() < 1e-4);
    assert!((last.2 - v_exact.value()).abs() / v_exact.value().abs() < 1e-4);
    assert!(last.2 < 0.0, "NH eastward forcing turns right");
    // Pure inertial circle: period 2 pi / f.
    let mut s = (1.0, 0.0);
    let mut crossings = Vec::new();
    let mut prev = 0.0;
    let dt = 5.0;
    for i in 0..20_000 {
        let next = rk4_step(s, (0.0, 0.0), 0.0, f, dt);
        if prev > 0.0 && next.1 <= 0.0 {
            crossings.push((i + 1) as f64 * dt);
        }
        prev = next.1;
        s = next;
    }
    let period = crossings[1] - crossings[0];
    let expected = 2.0 * PI / f;
    assert!(
        (period - expected).abs() / expected < 1e-3,
        "period={period} expected={expected}"
    );
}

#[test]
fn rip_and_longshore_currents_follow_analytic_relations() {
    let g = 9.80665;
    let u = rip_current_estimate(Length::new(0.05), Acceleration::new(g)).value();
    assert!((u - 0.9903).abs() < 2e-4);
    let (u0, v0) = rip_current_grid(
        32,
        32,
        Length::new(200.0),
        Length::new(600.0),
        Length::new(0.0),
        Acceleration::new(g),
        0.02,
    );
    assert!(u0.iter().chain(v0.iter()).all(|v| v.value() == 0.0));

    // Snell and card numbers: T=8, hb=1.5, alpha0=30 deg, g=9.81.
    let c0 = 9.81 * 8.0 / (2.0 * PI);
    let cb = (9.81 * 1.5_f64).sqrt();
    let a_snell = snell_breaker_angle(30.0_f64.to_radians(), c0, cb).unwrap();
    assert!(
        (a_snell.to_degrees() - 8.83).abs() < 0.05,
        "alpha_b = {}",
        a_snell.to_degrees()
    );
    let a_ray = ray_trace_breaker_angle(
        30.0_f64.to_radians(),
        Length::new(40.0),
        Length::new(1.5),
        0.02,
        8.0,
        Acceleration::new(9.81),
    );
    assert!(
        (a_snell - a_ray).abs() < 3e-3,
        "snell={a_snell} ray={a_ray}"
    );
}

#[test]
fn tidal_bore_matches_the_hydraulic_jump_and_conserves_mass() {
    let g = 9.81;
    let d1 = 2.0;
    let fr = 1.5;
    let d2 = conjugate_depth(Length::new(d1), fr).value();
    assert!((d2 - 3.36).abs() < 0.01, "d2 = {d2}");
    let u1 = fr * (g * d1).sqrt();
    let u2 = conjugate_velocity(Velocity::new(u1), Length::new(d1), Length::new(d2)).value();
    assert!((u2 - 3.96).abs() < 0.01, "u2 = {u2}");
    let q = u1 * d1;
    let mom = |d: f64| 0.5 * d * d + q * q / (g * d);
    assert!((mom(d1) - mom(d2)).abs() < 1e-9);

    // Numerical HLL run must keep mass (closed walls).
    let nc = 100;
    let dx = 2.0;
    let h = vec![Length::new(d2); nc / 2]
        .into_iter()
        .chain(vec![Length::new(d1); nc / 2])
        .collect::<Vec<_>>();
    let post = u1 - u2;
    let vel = vec![Velocity::new(post); nc / 2]
        .into_iter()
        .chain(vec![Velocity::new(0.0); nc / 2])
        .collect::<Vec<_>>();
    let mut solver = BoreSolver::new(&h, &vel, Length::new(dx), Acceleration::new(g));
    let mass0 = solver.mass();
    let mut t = 0.0;
    while t < 5.0 {
        let dt = solver.stable_dt(0.4).min(5.0 - t);
        solver.step(dt);
        t += dt;
    }
    assert!((solver.mass() - mass0).abs() / mass0 < 1e-9);
    let d = solver.depths();
    assert!(
        (d[60].value() - d2).abs() < 0.15,
        "post-bore depth = {}",
        d[60].value()
    );
    assert!(
        (d[95].value() - d1).abs() < 0.05,
        "pre-bore depth = {}",
        d[95].value()
    );
}

#[test]
fn tidal_eddy_diffuses_like_lamb_oseen_and_keeps_circulation() {
    let nu = 2.0;
    let gamma = 5000.0;
    let duration = 1000.0;
    let r_max = 400.0;
    let nr = 64;
    let dr = r_max / nr as f64;
    let dt = dr * dr / (4.0 * nu);
    let steps = (duration / dt).ceil() as usize;
    let (r, omega) = diffuse_vortex(gamma, nu, r_max, nr, duration / steps as f64, steps);
    let c = circulation(&r, &omega, dr);
    assert!((c - gamma).abs() / gamma < 1e-6, "circulation = {c}");
    let centre = omega[0];
    let expected = lamb_oseen_vorticity(gamma, nu, 0.5 * dr, duration);
    assert!((centre - expected).abs() / expected < 0.05);
    let idx = nr / 2;
    let mut enclosed = 0.0;
    for (i, w) in omega.iter().enumerate().take(idx + 1) {
        enclosed += w * PI * ((i as f64 + 1.0).powi(2) - i as f64 * i as f64) * dr * dr;
    }
    let v_model = enclosed / (2.0 * PI * r[idx]);
    let v_exact = lamb_oseen_velocity(gamma, nu, r[idx], duration);
    assert!((v_model - v_exact).abs() / v_exact < 0.05);
    assert!((shedding_frequency(0.2, 3.0, 500.0) - 1.2e-3).abs() < 1e-6);
}

#[test]
fn freak_wave_nls_has_benjamin_feir_growth_and_conserves_norm() {
    let g = 9.798286553478626;
    let period = 8.0;
    let omega = 2.0 * PI / period;
    let k = omega * omega / g;
    let amplitude = 0.1 / k;
    let gamma_max = omega * (k * amplitude).powi(2) / 2.0;
    let k_max = 2.0 * k * k * amplitude;
    assert!((growth_rate(omega, k, amplitude, k_max) - gamma_max).abs() / gamma_max < 1e-12);
    assert_eq!(growth_rate(omega, k, amplitude, 3.0 * k_max), 0.0);

    let n = 128;
    let length = PI / (k * k * amplitude);
    let modulation_k = 2.0 * PI / length;
    let dt = 0.5;
    let mut state =
        NlsState::modulated_plane_wave(n, length, k, omega, amplitude, modulation_k, 1.0e-4, 1.0);
    let norm0 = state.norm();
    let mut early = 0.0;
    let mut late = 0.0;
    let t1 = 1000;
    let t2 = 2000;
    for i in 0..=t2 {
        if i == t1 {
            let m = state.magnitude();
            early = m.iter().cloned().fold(0.0_f64, f64::max) - amplitude;
        }
        if i == t2 {
            let m = state.magnitude();
            late = m.iter().cloned().fold(0.0_f64, f64::max) - amplitude;
        }
        if i < t2 {
            state.step(dt);
        }
    }
    let measured = (late / early).ln() / (t2 as f64 * dt - t1 as f64 * dt);
    let expected = growth_rate(omega, k, amplitude, modulation_k);
    assert!(
        (measured - expected).abs() / expected < 0.10,
        "measured={measured} expected={expected}"
    );
    assert!((state.norm() - norm0).abs() / norm0 < 1e-10);
    assert!((rayleigh_exceedance(2.0, 1.0) - (-8.0_f64).exp()).abs() < 1e-15);
}

#[test]
fn acidification_satisfies_carbonate_checks_and_t0_ratio() {
    let (k1, k2, kw) = (1.0e-3, 8.0e-7, 6.0e-8);
    let st = carbonate_equilibrium(2.1, 2.35, k1, k2, kw).unwrap();
    let ratio = concentration_from_ph(st.ph - 0.1) / st.h;
    assert!((ratio - 10.0_f64.powf(0.1)).abs() < 1e-12);
    let ta = st.hco3 + 2.0 * st.co3 + kw / st.h - st.h;
    assert!((ta - 2.35).abs() / 2.35 < 1e-8);
    let k = gas_transfer_velocity(6.0, 660.0);
    assert!(k > 1e-5 && k < 1e-4, "k = {k}");
}

#[test]
fn ice_jam_manning_and_floe_transport_conserve_mass() {
    let width = 30.0;
    let depth = 3.0;
    let ice = 0.5;
    assert!(
        (effective_area(Length::new(width), Length::new(depth), Length::new(ice)) - 75.0).abs()
            < 1e-12
    );
    let q = 50.0;
    let d = depth_for_discharge(q, Length::new(width), Length::new(ice), 0.001, 0.035).unwrap();
    let q_calc = manning_discharge_ice(Length::new(width), d, Length::new(ice), 0.001, 0.035);
    assert!((q_calc - q).abs() / q < 1e-9);
    let n = 10;
    let mass = vec![0.1; n];
    let vel: Vec<Velocity<f64>> = (0..n)
        .map(|i| Velocity::new(if i < 5 { 1.0 } else { 0.1 }))
        .collect();
    let mut cur = mass.clone();
    let mut dep_total = 0.0;
    for _ in 0..5 {
        let (next, dep) = transport_step(&cur, &vel, Length::new(1.0), 0.1, Velocity::new(0.5));
        dep_total += dep.iter().sum::<f64>();
        cur = next;
    }
    let total: f64 = cur.iter().sum::<f64>() + dep_total;
    assert!((total - 1.0).abs() < 1e-12);
}

#[test]
fn wave_spectrum_and_group_velocity_match_analytic_limits() {
    let g = 9.798286553478626;
    let fluid = FluidProperties {
        gravity: Acceleration::new(g),
        density: Density::new(1025.0),
        surface_tension: SurfaceTension::new(0.0),
    };
    let period = 14.0;
    let k = (2.0 * PI / period).powi(2) / g;
    let cg = group_velocity(
        echo_core::units::InverseLength::new(k),
        &fluid,
        WaterDepth::Infinite,
    )
    .value();
    assert!((cg - g * period / (4.0 * PI)).abs() < 1e-12);
    let omega = 2.0 * PI / 10.0;
    let k_inv = wavenumber_from_frequency(Frequency::new(omega), &fluid, WaterDepth::Infinite)
        .unwrap()
        .value();
    assert!((k_inv - omega * omega / g).abs() < 1e-12);
    let _ = angular_frequency(
        echo_core::units::InverseLength::new(k_inv),
        &fluid,
        WaterDepth::Infinite,
    );
    // PM analytic m0 for gamma=1.
    let wp = 2.0 * PI / 10.0;
    let alpha = 0.0081;
    let pm = JonswapSpectrum::new(
        Frequency::new(wp),
        Acceleration::new(g),
        echo_core::units::Dimensionless::new(alpha),
        echo_core::units::Dimensionless::new(1.0),
        echo_core::units::Dimensionless::new(0.07),
        echo_core::units::Dimensionless::new(0.09),
    )
    .unwrap();
    let expected = alpha * g * g / (5.0 * wp.powi(4));
    assert!((pm.zeroth_moment().value() - expected).abs() / expected < 1e-4);
    let spread = CosPowerSpread::new(4.0, 0.0).unwrap();
    let sea = SeaState::from_spectrum(
        &pm,
        &spread,
        &fluid,
        WaterDepth::Infinite,
        (Frequency::new(0.35 * wp), Frequency::new(3.5 * wp)),
        (24, 8),
        1,
    )
    .unwrap();
    assert!(
        (sea.variance().value() - pm.zeroth_moment().value()).abs() / pm.zeroth_moment().value()
            < 0.02
    );
}
