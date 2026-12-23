//! Tests of the one-dimensional energy balance model (T-0237).
//!
//! Reference values are analytic and do not reuse the model's code:
//! - a forced linear response with a sinusoidal forcing and no diffusion has the periodic
//!   solution `T = m + a cos(ωt − φ)` with `m = (Q̄(1−α) − A)/B`,
//!   `a = Q₁(1−α)/√(B² + (Cω)²)` and `φ = atan(Cω/B)`;
//! - a steady forcing `Q₀ + Q₂ P₂(x)` with constant albedo has the response
//!   `T = T₀ + T₂ P₂(x)` with `T₀ = (Q₀(1−α) − A)/B` and
//!   `T₂ = Q₂(1−α)/(B + 6D)`, because `P₂` is an eigenfunction of the diffusion operator with
//!   eigenvalue `−6`. The discrete model must converge to it at second order in the grid spacing.
//!
//! Terms: PH-09-035

use std::f64::consts::TAU;

use echo_geo::surface_climate::ebm::{Ebm, EbmParams};

/// Length of the year used in the tests (s).
const YEAR_S: f64 = 365.2422 * 86_400.0;

fn constant_albedo_params(d: f64, heat_capacity: f64) -> EbmParams {
    EbmParams {
        outgoing_a_w_m2: 202.0,
        outgoing_b_w_m2_k: 1.9,
        diffusion_w_m2_k: d,
        albedo_ice_free: 0.3,
        albedo_ice: 0.3,
        ice_temperature_c: -10.0,
        ice_ramp_width_k: 10.0,
        heat_capacity_land_j_m2_k: heat_capacity,
        heat_capacity_ocean_j_m2_k: heat_capacity,
    }
}

fn p2(x: f64) -> f64 {
    0.5 * (3.0 * x * x - 1.0)
}

#[test]
fn sinusoidal_forcing_without_diffusion_matches_the_analytic_periodic_response() {
    let c = 1.0e7;
    let alpha = 0.3;
    let params = constant_albedo_params(0.0, c);
    let ebm = Ebm::new(params, &[1.0; 8]).expect("valid model");
    let (qbar, q1) = (340.0, 100.0);
    let omega = TAU / YEAR_S;
    let b = params.outgoing_b_w_m2_k;
    let a_out = params.outgoing_a_w_m2;
    let m = (qbar * (1.0 - alpha) - a_out) / b;
    let amp = q1 * (1.0 - alpha) / (b * b + (c * omega).powi(2)).sqrt();
    let phase = (c * omega / b).atan();

    let years = 30usize;
    let steps_per_year = 2000usize;
    let forcing = move |t: f64, _i: usize| qbar + q1 * (omega * t).cos();
    let initial = vec![273.15; 8];
    let spin_end = years as f64 * YEAR_S;
    let t_final = ebm
        .integrate(
            &initial,
            0.0,
            spin_end,
            years * steps_per_year,
            forcing,
            |_, _| {},
        )
        .expect("integrates");
    // One more year, comparing every step with the analytic periodic solution.
    let mut max_err: f64 = 0.0;
    let mut max_amp_seen: f64 = f64::NEG_INFINITY;
    let mut min_amp_seen: f64 = f64::INFINITY;
    let _ = ebm
        .integrate(
            &t_final,
            spin_end,
            spin_end + YEAR_S,
            steps_per_year,
            move |t: f64, _i: usize| qbar + q1 * (omega * t).cos(),
            |t, temp| {
                let t_c = temp[3] - 273.15;
                let exact = m + amp * (omega * (t - spin_end) - phase).cos();
                max_err = max_err.max((t_c - exact).abs());
                max_amp_seen = max_amp_seen.max(t_c);
                min_amp_seen = min_amp_seen.min(t_c);
            },
        )
        .expect("integrates");
    assert!(max_err < 1e-3, "max error {max_err} K");
    let seen_amp = 0.5 * (max_amp_seen - min_amp_seen);
    assert!(
        (seen_amp - amp).abs() < 1e-3 * amp,
        "amplitude {seen_amp} vs {amp}"
    );
}

/// Solves the steady state of the constant-albedo model on `n` cells with the forcing
/// `Q₀ + Q₂ P₂(x)`, by integrating until the relaxation is complete.
fn steady_error(n: usize) -> (f64, f64) {
    let c = 1.0e6;
    let d = 0.649;
    let alpha = 0.3;
    let params = constant_albedo_params(d, c);
    let x: Vec<f64> = (0..n)
        .map(|i| -1.0 + (i as f64 + 0.5) * 2.0 / n as f64)
        .collect();
    let ebm = Ebm::new(params, &vec![1.0; n]).expect("valid model");
    let (q0, q2) = (340.0, 60.0);
    let forcing_x = x.clone();
    let forcing = move |_t: f64, i: usize| q0 + q2 * p2(forcing_x[i]);
    // Largest rate of the discrete operator: (B + D n²)/C; RK4 is stable up to 2.7.
    let max_rate = (params.outgoing_b_w_m2_k + d * (n * n) as f64) / c;
    let span = 3.0e8; // about 300 years, enough for the slowest mode (rate ≥ B/C).
    let steps = (span * max_rate / 2.0).ceil() as usize;
    let t_end = ebm
        .integrate(&vec![273.15; n], 0.0, span, steps, forcing, |_, _| {})
        .expect("integrates");
    let t0 = (q0 * (1.0 - alpha) - params.outgoing_a_w_m2) / params.outgoing_b_w_m2_k;
    let t2 = q2 * (1.0 - alpha) / (params.outgoing_b_w_m2_k + 6.0 * d);
    let mut max_err: f64 = 0.0;
    for i in 0..n {
        let exact = t0 + t2 * p2(x[i]);
        max_err = max_err.max((t_end[i] - 273.15 - exact).abs());
    }
    (max_err, t2)
}

#[test]
fn steady_legendre_response_converges_at_second_order() {
    let (e16, t2) = steady_error(16);
    let (e32, _) = steady_error(32);
    let (e64, _) = steady_error(64);
    assert!(
        t2.abs() > 1.0,
        "the P2 mode must be large enough to test: {t2}"
    );
    let order_a = (e16 / e32).log2();
    let order_b = (e32 / e64).log2();
    assert!(
        order_b > 1.8,
        "errors {e16} {e32} {e64}, orders {order_a} {order_b}"
    );
    assert!(
        e64 < 0.05 * t2.abs(),
        "error {e64} K against amplitude {t2} K"
    );
}

#[test]
fn zero_forcing_relaxes_to_the_outgoing_balance() {
    // With Q = 0 and no diffusion, the temperature falls until the outgoing flux is zero:
    // A + B T_C = 0, i.e. T_C = −A/B.
    let params = constant_albedo_params(0.0, 1.0e6);
    let ebm = Ebm::new(params, &[0.0; 4]).expect("valid model");
    let span = 1.0e8;
    let steps = 200_000;
    let t_end = ebm
        .integrate(&[300.0; 4], 0.0, span, steps, |_, _| 0.0, |_, _| {})
        .expect("integrates");
    let exact = -params.outgoing_a_w_m2 / params.outgoing_b_w_m2_k + 273.15;
    for t in t_end {
        assert!((t - exact).abs() < 1e-6, "{t} vs {exact}");
    }
}

#[test]
fn invalid_setups_are_rejected() {
    let p = constant_albedo_params(0.5, 1.0e7);
    assert!(Ebm::new(p, &[0.5; 3]).is_err(), "fewer than 4 cells");
    assert!(Ebm::new(p, &[1.5; 8]).is_err(), "land fraction above 1");
    let bad = EbmParams {
        outgoing_b_w_m2_k: 0.0,
        ..p
    };
    assert!(Ebm::new(bad, &[0.5; 8]).is_err(), "B must be positive");
    let ebm = Ebm::new(p, &[0.5; 8]).expect("valid");
    assert!(
        ebm.integrate(&[273.0; 7], 0.0, 1.0, 10, |_, _| 0.0, |_, _| {})
            .is_err(),
        "wrong length"
    );
    assert!(
        ebm.integrate(&[273.0; 8], 0.0, 1.0e9, 1, |_, _| 0.0, |_, _| {})
            .is_err(),
        "step above the stability limit"
    );
}

#[test]
fn ice_albedo_ramp_is_continuous_and_bounded() {
    let p = EbmParams::north_1975();
    let ebm = Ebm::new(p, &[0.3; 8]).expect("valid");
    let mut last = ebm.albedo(200.0);
    assert!((last - p.albedo_ice).abs() < 1e-12);
    for k in 0..=800 {
        let t = 200.0 + 0.1 * k as f64;
        let a = ebm.albedo(t);
        assert!((p.albedo_ice_free..=p.albedo_ice).contains(&a));
        assert!((a - last).abs() < 0.01 * (p.albedo_ice - p.albedo_ice_free) + 1e-12);
        last = a;
    }
    assert!((ebm.albedo(300.0) - p.albedo_ice_free).abs() < 1e-12);
}
