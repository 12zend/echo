//! Ice-albedo tests of the energy balance model (T-0237): the no-ice limit, and the multiple
//! steady states of the ice-albedo feedback under one forcing.
//!
//! The forcing is the circular-orbit, zero-tilt insolation `s S₀ cos φ / π` with the solar
//! constant `S₀ = 1361 W m⁻²` and a scale `s` (the faint-sun cases use `s < 1`). Its global mean
//! is `s S₀ / 4`, which is an analytic check of the forcing itself. The initial states are recorded
//! in each test: a warm state (300 K, ice-free) and a cold state (240 K, possibly ice-covered).
//!
//! Terms: PH-09-035

use echo_geo::surface_climate::Irradiance;
use echo_geo::surface_climate::ebm::{Ebm, EbmParams};
use echo_geo::surface_climate::orbit::Orbit;

const S0: f64 = 1361.0;
const CELLS: usize = 32;
const YEAR_S: f64 = 365.2422 * 86_400.0;

/// Steady state of the model under the scaled zero-tilt forcing, from one initial state.
/// Returns the final temperature (K) per cell.
fn steady_state(params: EbmParams, scale: f64, initial_k: f64, years: u32) -> Vec<f64> {
    let land = vec![0.0; CELLS];
    let ebm = Ebm::new(params, &land).expect("valid");
    let lat = ebm.latitudes_rad();
    let forcing = move |_t: f64, i: usize| scale * S0 * lat[i].cos() / std::f64::consts::PI;
    let steps = years as usize * 400;
    ebm.integrate(
        &vec![initial_k; CELLS],
        0.0,
        years as f64 * YEAR_S,
        steps,
        forcing,
        |_, _| {},
    )
    .expect("integrates")
}

fn global_mean(t: &[f64]) -> f64 {
    t.iter().sum::<f64>() / t.len() as f64
}

#[test]
fn forcing_has_the_analytic_global_mean() {
    // The global mean of s S₀ cos φ / π over the sphere is s S₀ / 4.
    let orbit = Orbit::new(Irradiance::new(S0), 0.0, 0.0, 0.0).expect("valid");
    let n = 4000;
    let mut sum = 0.0;
    for i in 0..n {
        let x = -1.0 + (i as f64 + 0.5) * 2.0 / n as f64;
        sum += orbit.daily_mean_insolation_si(x.asin(), orbit.state_at_year_fraction(0.0));
    }
    let mean = sum / n as f64;
    assert!((mean - S0 / 4.0).abs() < 1e-6 * S0, "mean {mean}");
}

#[test]
fn without_ice_feedback_the_steady_state_is_unique() {
    let mut params = EbmParams::north_1975();
    params.albedo_ice = params.albedo_ice_free;
    let warm = steady_state(params, 1.0, 300.0, 60);
    let cold = steady_state(params, 1.0, 240.0, 60);
    let max_diff = warm
        .iter()
        .zip(&cold)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "no ice: global mean warm {:.3} °C, cold {:.3} °C",
        global_mean(&warm) - 273.15,
        global_mean(&cold) - 273.15
    );
    assert!(max_diff < 1e-3, "max difference {max_diff} K");
}

#[test]
fn ice_feedback_has_two_steady_states_at_the_present_sun() {
    // Warm start (300 K): the ice-free state. Cold start (240 K): an ice-covered state.
    // The ice-free global mean (about 15 °C) is a check of the model against the Earth's
    // global mean of about 288 K (commonly quoted, unverified text); it is not tuned.
    let params = EbmParams::north_1975();
    let warm = steady_state(params, 1.0, 300.0, 60);
    let cold = steady_state(params, 1.0, 240.0, 60);
    let gw = global_mean(&warm) - 273.15;
    let gc = global_mean(&cold) - 273.15;
    println!("scale 1.00: warm start → {gw:+.2} °C; cold start → {gc:+.2} °C");
    assert!((gw - 15.0).abs() < 2.0, "ice-free global mean {gw} °C");
    assert!(gc < -20.0, "cold start should stay ice-covered: {gc} °C");
}

#[test]
fn ice_feedback_is_frozen_from_both_starts_under_a_faint_sun() {
    // At 90 % of the present sun the ice-free state is gone: both starts end in the same
    // ice-covered state (hysteresis: the edge is between 0.9 and 1.0 for these coefficients).
    let params = EbmParams::north_1975();
    let warm = steady_state(params, 0.9, 300.0, 60);
    let cold = steady_state(params, 0.9, 240.0, 60);
    let max_diff = warm
        .iter()
        .zip(&cold)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let gw = global_mean(&warm) - 273.15;
    println!("scale 0.90: both starts → {gw:+.2} °C, max difference {max_diff:e} K");
    assert!(max_diff < 1e-3, "max difference {max_diff} K");
    assert!(gw < -20.0, "frozen global mean {gw} °C");
}
