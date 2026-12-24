//! Kinematic-wave runoff tests (T-0288): analytic rising limb and steady state,
//! convergence of the upwind scheme near the time of concentration, water balance,
//! and scaling of the time of concentration.
//!
//! Inputs: slope S = 0.01, Manning n = 0.03 s m^-1/3 (test value), rain r = 1e-5 m s^-1
//! (36 mm/h), plane length L = 100 m. These are test values, not registered parameters.
//!
//! The analytic rising limb is `q(t) = alpha (r t)^(5/3)` for `t <= t_c`, which equals
//! `r L (t / t_c)^(5/3)`. It is derived from the Manning closure `q = alpha h^(5/3)` and
//! the characteristic solution, and it is not computed by the solver.
//!
//! Terms: PH-10-030

use echo_core::units::{Length, Time, Velocity};
use echo_hydro::river::kinematic::KinematicPlane;
use echo_hydro::shallow_water::ManningRoughness;

const RAIN: f64 = 1.0e-5;
const LENGTH: f64 = 100.0;

fn plane(slope: f64) -> KinematicPlane {
    KinematicPlane::new(
        Length::new(LENGTH),
        slope,
        ManningRoughness::new(0.03),
        Velocity::new(RAIN),
    )
    .expect("valid plane")
}

#[test]
fn time_of_concentration_matches_closed_form() {
    // t_c = (n L / (S^(1/2) r^(2/3)))^(3/5), written here without alpha. Hand value
    // about 770 s.
    let p = plane(0.01);
    let expected = (0.03 * LENGTH / (0.01_f64.sqrt() * RAIN.powf(2.0 / 3.0))).powf(0.6);
    let tc = p.time_of_concentration().value();
    assert!(
        (tc - expected).abs() / expected < 1e-12,
        "tc {tc} vs {expected}"
    );
    assert!((tc - 770.0).abs() < 2.0, "tc {tc} should be about 770 s");
}

#[test]
fn time_of_concentration_scales_with_slope() {
    // t_c is proportional to S^(-3/10); quadrupling the slope divides t_c by 4^(3/10).
    let a = plane(0.01).time_of_concentration().value();
    let b = plane(0.04).time_of_concentration().value();
    let expected_ratio = 4.0_f64.powf(-0.3);
    assert!((b / a - expected_ratio).abs() < 1e-12, "ratio {}", b / a);
}

#[test]
fn steady_depth_satisfies_the_steady_flux_balance() {
    let p = plane(0.01);
    let h_end = p.analytic_steady_depth(Length::new(LENGTH)).value();
    let q = p.alpha() * h_end.powf(5.0 / 3.0);
    let steady = RAIN * LENGTH;
    assert!((q - steady).abs() / steady < 1e-12, "q {q}");
}

#[test]
fn rising_limb_is_reproduced_before_concentration() {
    // Before the front reaches the outlet the scheme reproduces the analytic
    // q = alpha (r t)^(5/3) to round-off (checked at 0.3 and 0.5 t_c).
    let p = plane(0.01);
    let tc = p.time_of_concentration().value();
    for frac in [0.3, 0.5] {
        let t = frac * tc;
        let exact = p.analytic_outlet_discharge(Time::new(t)).value();
        let run = p.simulate(100, 0.9, Time::new(t)).expect("run");
        let numeric = run.outlet.last().expect("history").1.value();
        let rel = (numeric - exact).abs() / (RAIN * LENGTH);
        assert!(rel < 1e-10, "frac {frac}: relative error {rel}");
    }
}

#[test]
fn outlet_error_before_arrival_converges_fast() {
    // At 0.9 t_c the front has not yet reached the outlet in the discrete scheme, but
    // it is close. The error must fall quickly with the grid, unlike at t_c itself.
    let p = plane(0.01);
    let tc = p.time_of_concentration().value();
    let t = 0.9 * tc;
    let exact = p.analytic_outlet_discharge(Time::new(t)).value();
    let err: Vec<f64> = [100_usize, 200, 400]
        .iter()
        .map(|&c| {
            let run = p.simulate(c, 0.9, Time::new(t)).expect("run");
            (run.outlet.last().expect("history").1.value() - exact).abs() / (RAIN * LENGTH)
        })
        .collect();
    assert!(err[2] < 1e-8, "relative error at 400 cells: {:?}", err);
    assert!(
        err[0] > err[1] && err[1] > err[2],
        "errors must decrease: {err:?}"
    );
}

#[test]
fn outlet_at_concentration_converges_with_grid() {
    // At t = t_c the outlet is the arrival of the front, where the depth changes
    // steeply. The first-order upwind scheme converges more slowly there. The observed
    // ratio of successive errors is about sqrt(2) (order about 0.5), not 2. The test
    // checks monotone decrease and a bound on the error at the finest grid.
    let p = plane(0.01);
    let tc = p.time_of_concentration().value();
    let exact = p.analytic_outlet_discharge(Time::new(tc)).value();
    let err: Vec<f64> = [100_usize, 200, 400, 800]
        .iter()
        .map(|&c| {
            let run = p.simulate(c, 0.9, Time::new(tc)).expect("run");
            (run.outlet.last().expect("history").1.value() - exact).abs() / (RAIN * LENGTH)
        })
        .collect();
    assert!(
        err.windows(2).all(|w| w[1] < w[0]),
        "errors must decrease: {err:?}"
    );
    assert!(err[3] < 0.02, "relative error at 800 cells: {err:?}");
}

#[test]
fn outlet_reaches_steady_discharge_after_concentration() {
    let p = plane(0.01);
    let tc = p.time_of_concentration().value();
    let run = p.simulate(400, 0.9, Time::new(3.0 * tc)).expect("run");
    let steady = RAIN * LENGTH;
    let last = run.outlet.last().expect("history").1.value();
    let rel = (last - steady).abs() / steady;
    assert!(rel < 0.02, "steady outlet relative error {rel}");
}

#[test]
fn water_balance_closes_to_round_off() {
    let p = plane(0.01);
    let tc = p.time_of_concentration().value();
    let run = p.simulate(200, 0.9, Time::new(1.5 * tc)).expect("run");
    let lhs = run.stored.value() + run.outflow.value();
    let rhs = run.rained.value();
    assert!(
        (lhs - rhs).abs() / rhs < 1e-12,
        "stored {} + outflow {} != rained {}",
        run.stored.value(),
        run.outflow.value(),
        rhs
    );
}

#[test]
fn zero_rain_gives_no_flow() {
    let p = KinematicPlane::new(
        Length::new(LENGTH),
        0.01,
        ManningRoughness::new(0.03),
        Velocity::new(0.0),
    )
    .expect("valid");
    let run = p.simulate(50, 0.9, Time::new(100.0)).expect("run");
    assert_eq!(run.stored.value(), 0.0);
    assert_eq!(run.outflow.value(), 0.0);
    assert!(p.time_of_concentration().value().is_infinite());
}

#[test]
fn unit_hydrograph_has_unit_volume() {
    // The integral of U(t) = (S(t) - S(t - D)) / D over all time is 1, because the
    // S-curve tends to 1 and the difference telescopes. Trapezoid rule on a fine grid.
    let p = plane(0.01);
    let tc = p.time_of_concentration().value();
    let d = 0.3 * tc;
    let t_max = 6.0 * tc;
    let n = 60_000;
    let dt = t_max / n as f64;
    let mut sum = 0.0;
    for k in 0..n {
        let t0 = k as f64 * dt;
        let t1 = t0 + dt;
        let u0 = p
            .unit_hydrograph(Time::new(d), Time::new(t0))
            .expect("uh")
            .value();
        let u1 = p
            .unit_hydrograph(Time::new(d), Time::new(t1))
            .expect("uh")
            .value();
        sum += 0.5 * (u0 + u1) * dt;
    }
    assert!((sum - 1.0).abs() < 1e-4, "volume {sum}");
}

#[test]
fn short_unit_hydrograph_tends_to_the_s_curve_slope() {
    // For D much shorter than t_c, U(t) -> dS/dt = (5/3) t^(2/3) / t_c^(5/3).
    let p = plane(0.01);
    let tc = p.time_of_concentration().value();
    let t = 0.5 * tc;
    let d = 1e-4 * tc;
    let u = p
        .unit_hydrograph(Time::new(d), Time::new(t))
        .expect("uh")
        .value();
    let slope = (5.0 / 3.0) * (t / tc).powf(2.0 / 3.0) / tc;
    assert!((u / slope - 1.0).abs() < 1e-3, "U {u} vs slope {slope}");
}
