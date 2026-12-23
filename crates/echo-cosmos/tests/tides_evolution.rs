//! 潮汐進化（PH-18-034）：一定の時間の遅れモデルのトルク、同期、角運動量保存、収束。
//!
//! 比較対象：解析式（トルク ∝ k₂ Δt ω−n, M_c², R⁵, a⁻⁶）、全角運動量 Cω + L_orb、
//! 円軌道の同期条件 ω = sqrt((GM_p+GM_c)/a³)、機械エネルギーと散逸パワーの収支、
//! 時間刻みを半分にしたときの 4 次収束。

use echo_core::units::{Length, Time};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::tides::TideError;
use echo_cosmos::tides::evolution::{
    CircularTideState, CircularTideSystem, angular_momenta, dissipated_power, integrate,
    integrate_until_synchronous, orbital_mean_motion, rk4_step, synchronous_spin, tidal_torque,
    total_angular_momentum,
};

const G: f64 = 6.674_30e-11;
const GM_EARTH: f64 = 3.986_004_418e14;
const GM_MOON: f64 = 4.902_800_1e12;
const EARTH_RADIUS: f64 = 6.371e6;
const MOON_DISTANCE: f64 = 3.844e8;
const EARTH_SPIN: f64 = 7.292_115e-5;

fn gm(value: f64) -> GravitationalParameter {
    GravitationalParameter::from_m3_per_s2(value)
}

fn earth_moon_system() -> CircularTideSystem {
    CircularTideSystem {
        planet_gm: gm(GM_EARTH),
        companion_gm: gm(GM_MOON),
        planet_radius: Length::new(EARTH_RADIUS),
        inertia_factor: 0.33,
        love_k2: 0.3,
        // 現実の地球–月の遅れは約 600 s（Q ≈ 12）。時間を短くするため検査では 10⁵ 倍にする。
        time_lag: Time::new(6.0e7),
    }
}

fn initial_state() -> CircularTideState {
    CircularTideState {
        spin_rad_s: EARTH_SPIN,
        semi_major_axis: Length::new(MOON_DISTANCE),
    }
}

#[test]
fn torque_sign_zero_and_sync_rotation() {
    let system = earth_moon_system();
    let state = initial_state();
    let n = orbital_mean_motion(&system, state.semi_major_axis).expect("n");
    let torque = tidal_torque(&system, &state).expect("torque");
    assert!(
        torque.value() < 0.0,
        "spin faster than orbit: torque {}",
        torque.value()
    );
    let sync = synchronous_spin(&system, state.semi_major_axis).expect("sync");
    assert!((sync - n).abs() < 1e-18);

    // 同期（ω = n）でトルク 0、その状態は積分しても変わらない。
    let synced = CircularTideState {
        spin_rad_s: n,
        semi_major_axis: state.semi_major_axis,
    };
    assert!(
        tidal_torque(&system, &synced)
            .expect("tau sync")
            .value()
            .abs()
            < 1e-18
    );
    let after = integrate(&system, &synced, Time::new(1.0e10), 10).expect("integrate sync");
    assert!((after.spin_rad_s - n).abs() < 1e-18);
    assert!((after.semi_major_axis.value() - state.semi_major_axis.value()).abs() < 1e-3);

    // ω < n では正（加速）。
    let slow = CircularTideState {
        spin_rad_s: 0.5 * n,
        semi_major_axis: state.semi_major_axis,
    };
    assert!(tidal_torque(&system, &slow).expect("slow torque").value() > 0.0);
}

#[test]
fn torque_matches_analytic_dependence_on_parameters() {
    let base = earth_moon_system();
    let state = initial_state();
    let n = orbital_mean_motion(&base, state.semi_major_axis).expect("n");
    let tau_base = tidal_torque(&base, &state).expect("tau").value();
    let expected = -3.0
        * base.love_k2
        * base.time_lag.value()
        * (GM_MOON * GM_MOON / G)
        * EARTH_RADIUS.powi(5)
        / MOON_DISTANCE.powi(6)
        * (EARTH_SPIN - n);
    assert!((tau_base - expected).abs() < 1e-13 * expected.abs());

    // 伴天体質量 2 倍 → トルク 4 倍（M_c²）。
    let mut double_mass = base;
    double_mass.companion_gm = gm(2.0 * GM_MOON);
    let state2 = CircularTideState {
        spin_rad_s: EARTH_SPIN,
        semi_major_axis: state.semi_major_axis,
    };
    // 平均運動も変わるので、ω−n の比で補正する。
    let n2 = orbital_mean_motion(&double_mass, state2.semi_major_axis).expect("n2");
    let tau2 = tidal_torque(&double_mass, &state2).expect("tau2").value();
    let expected_ratio = 4.0 * (EARTH_SPIN - n2) / (EARTH_SPIN - n);
    assert!((tau2 / tau_base - expected_ratio).abs() < 1e-12 * expected_ratio.abs());

    // 半径 1.1 倍 → R⁵ で 1.1⁵ 倍、k₂ 2 倍で 2 倍、遅れ 3 倍で 3 倍。
    let mut scaled = base;
    scaled.planet_radius = Length::new(1.1 * EARTH_RADIUS);
    scaled.love_k2 *= 2.0;
    scaled.time_lag = Time::new(3.0 * base.time_lag.value());
    let tau_scaled = tidal_torque(&scaled, &state).expect("scaled").value();
    let expected_scaled = tau_base * 1.1_f64.powi(5) * 2.0 * 3.0;
    assert!((tau_scaled - expected_scaled).abs() < 1e-12 * expected_scaled.abs());
}

#[test]
fn angular_momenta_match_analytic_and_total_is_conserved_until_synchrony() {
    let system = earth_moon_system();
    let state = initial_state();
    let (spin, orbital) = angular_momenta(&system, &state).expect("momenta");
    let c = 0.33 * (GM_EARTH / G) * EARTH_RADIUS * EARTH_RADIUS;
    let mu = (GM_EARTH / G) * (GM_MOON / G) / ((GM_EARTH + GM_MOON) / G);
    let expected_spin = c * EARTH_SPIN;
    let expected_orbital = mu * ((GM_EARTH + GM_MOON) * MOON_DISTANCE).sqrt();
    assert!((spin.value() - expected_spin).abs() < 1e-12 * expected_spin);
    assert!((orbital.value() - expected_orbital).abs() < 1e-12 * expected_orbital);

    let total0 = total_angular_momentum(&system, &state)
        .expect("total0")
        .value();
    let dt = Time::new(1.0e11);
    let (final_state, steps) =
        integrate_until_synchronous(&system, &state, dt, 5000, 1.0e-5).expect("sync");
    assert!(steps < 5000 && steps > 10, "steps {steps}");
    let total1 = total_angular_momentum(&system, &final_state)
        .expect("total1")
        .value();
    let drift = ((total1 - total0) / total0).abs();
    // 角運動量は自転と軌道の間で移るだけで保存される。
    assert!(drift < 1e-6, "relative angular momentum drift {drift}");
    let n_final = orbital_mean_motion(&system, final_state.semi_major_axis).expect("n final");
    assert!(
        ((final_state.spin_rad_s - n_final) / n_final).abs() < 1e-5,
        "not synchronous: omega {}, n {}",
        final_state.spin_rad_s,
        n_final
    );
    assert!(final_state.spin_rad_s < EARTH_SPIN);
    assert!(final_state.semi_major_axis.value() > MOON_DISTANCE);
    assert!(final_state.spin_rad_s.abs() > 0.0);
    // 同期付近でトルクが初期に比べて十分小さい。
    let tau0 = tidal_torque(&system, &state).expect("tau0").value().abs();
    let tau1 = tidal_torque(&system, &final_state)
        .expect("tau1")
        .value()
        .abs();
    assert!(tau1 < 1e-4 * tau0, "torque ratio {}", tau1 / tau0);
}

#[test]
fn slow_spin_accelerates_and_orbit_shrinks_preserving_angular_momentum() {
    let system = earth_moon_system();
    let n = orbital_mean_motion(&system, Length::new(MOON_DISTANCE)).expect("n");
    let slow = CircularTideState {
        spin_rad_s: 0.5 * n,
        semi_major_axis: Length::new(MOON_DISTANCE),
    };
    let total0 = total_angular_momentum(&system, &slow).expect("L0").value();
    let after = integrate(&system, &slow, Time::new(1.0e11), 50).expect("integrate");
    assert!(after.spin_rad_s > slow.spin_rad_s);
    assert!(after.semi_major_axis.value() < slow.semi_major_axis.value());
    let total1 = total_angular_momentum(&system, &after).expect("L1").value();
    assert!(((total1 - total0) / total0).abs() < 1e-6);
    assert!(tidal_torque(&system, &slow).expect("tau").value() > 0.0);
}

#[test]
fn mechanical_energy_loss_equals_dissipated_power() {
    let system = earth_moon_system();
    let state = initial_state();
    let c = 0.33 * (GM_EARTH / G) * EARTH_RADIUS * EARTH_RADIUS;
    let mu = (GM_EARTH / G) * (GM_MOON / G) / ((GM_EARTH + GM_MOON) / G);
    let mechanical_energy = |s: &CircularTideState| {
        0.5 * c * s.spin_rad_s * s.spin_rad_s
            - 0.5 * mu * (GM_EARTH + GM_MOON) / s.semi_major_axis.value()
    };
    let power = dissipated_power(&system, &state).expect("power").value();
    assert!(power > 0.0);
    let h = Time::new(1.0e5);
    let next = rk4_step(&system, &state, h).expect("step");
    let rate = -(mechanical_energy(&next) - mechanical_energy(&state)) / h.value();
    assert!(
        (rate / power - 1.0).abs() < 1e-6,
        "energy balance rate {rate} vs power {power}"
    );
    let n = orbital_mean_motion(&system, state.semi_major_axis).expect("n");
    let synced = CircularTideState {
        spin_rad_s: n,
        semi_major_axis: state.semi_major_axis,
    };
    assert!(
        dissipated_power(&system, &synced)
            .expect("sync power")
            .value()
            .abs()
            < 1e-18
    );
}

#[test]
fn integration_is_fourth_order_in_time_step() {
    let system = earth_moon_system();
    let initial = initial_state();
    // 短い時間 T = 2×10¹³ s を共通の終時刻として、刻みを半分にした差の比を調べる。
    let total_time = 2.0e13_f64;
    let run = |dt: f64| -> CircularTideState {
        let steps = (total_time / dt).round() as usize;
        assert!((steps as f64 * dt - total_time).abs() < 1e-6);
        integrate(&system, &initial, Time::new(dt), steps).expect("integrate")
    };
    let dt = 5.0e10_f64;
    let s1 = run(dt);
    let s2 = run(dt / 2.0);
    let s3 = run(dt / 4.0);
    // 相対差（ω と a をそれぞれのスケールで正規化）。
    let diff = |a: &CircularTideState, b: &CircularTideState| {
        let dw = (a.spin_rad_s - b.spin_rad_s) / initial.spin_rad_s;
        let da = (a.semi_major_axis.value() - b.semi_major_axis.value()) / MOON_DISTANCE;
        (dw * dw + da * da).sqrt()
    };
    let e12 = diff(&s1, &s2);
    let e23 = diff(&s2, &s3);
    let ratio = e12 / e23;
    assert!(
        (12.0..20.0).contains(&ratio),
        "expected ratio ≈ 16 for RK4, got {ratio} (e12 {e12}, e23 {e23})"
    );
    // 誤差の大きさ自体も小さい（4 次の方法で T を通した差）。
    assert!(e23 < 1e-8, "fine-grid error scale {e23}");
}

#[test]
fn invalid_parameters_are_rejected() {
    let system = earth_moon_system();
    let state = initial_state();
    let mut bad_love = system;
    bad_love.love_k2 = -0.1;
    assert!(matches!(
        tidal_torque(&bad_love, &state),
        Err(TideError::InvalidParameter(_))
    ));
    let mut bad_lag = system;
    bad_lag.time_lag = Time::new(-1.0);
    assert!(matches!(
        tidal_torque(&bad_lag, &state),
        Err(TideError::InvalidParameter(_))
    ));
    let bad_state = CircularTideState {
        spin_rad_s: EARTH_SPIN,
        semi_major_axis: Length::new(0.0),
    };
    assert!(matches!(
        orbital_mean_motion(&system, bad_state.semi_major_axis),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        integrate_until_synchronous(&system, &state, Time::new(1.0e11), 5, 1e-5),
        Err(TideError::NoConvergence)
    ));
}
