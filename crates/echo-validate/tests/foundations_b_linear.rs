//! Model tests for linearity, superposition and the cubic nonlinear contrast.
//!
//! Terms: PH-01-042

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_validate::foundations_b::linear::{diffusion_step, nonlinear_step};

#[test]
fn diffusion_step_matches_fourier_decay_and_conserves_mean() {
    let n = 64usize;
    let dx = 0.02;
    let diffusivity = 1.43e-7;
    let dt = 10.0;
    let r = diffusivity * dt / (dx * dx);
    let k = 3usize;
    let field: Vec<f64> = (0..n)
        .map(|i| (2.0 * PI * k as f64 * i as f64 / n as f64).cos())
        .collect();
    let out = diffusion_step(&field, diffusivity, dt, dx).unwrap();
    let decay = 1.0 - 4.0 * r * (PI * k as f64 / n as f64).sin().powi(2);
    for i in 0..n {
        let expected = decay * field[i];
        assert!(
            (out[i] - expected).abs() < 1e-13,
            "mode {k} point {i}: {} vs {expected}",
            out[i]
        );
    }
    let sum_in: f64 = field.iter().sum();
    let sum_out: f64 = out.iter().sum();
    assert!((sum_out - sum_in).abs() < 1e-12 * n as f64);
    assert!(diffusion_step(&field, diffusivity, dt, dx).is_ok());
    assert!(diffusion_step(&field, diffusivity, 2.0e6, dx).is_err());
}

#[test]
fn superposition_holds_for_linear_step_and_fails_with_analytic_cubic_residual() {
    let n = 48usize;
    let dx = 0.05;
    let dt = 0.05;
    let diffusivity = 0.01;
    let cubic = 0.3;
    let rng = Rng::new(1234, 5);
    let u: Vec<f64> = (0..n)
        .map(|i| 0.2 * (2.0 * rng.uniform_f64(i as u32, 0, 0) - 1.0))
        .collect();
    let v: Vec<f64> = (0..n)
        .map(|i| 0.2 * (2.0 * rng.uniform_f64(i as u32, 0, 1) - 1.0))
        .collect();
    let alpha = 0.8;
    let beta = -0.35;
    let w: Vec<f64> = u
        .iter()
        .zip(&v)
        .map(|(a, b)| alpha * a + beta * b)
        .collect();

    let lu = diffusion_step(&u, diffusivity, dt, dx).unwrap();
    let lv = diffusion_step(&v, diffusivity, dt, dx).unwrap();
    let lw = diffusion_step(&w, diffusivity, dt, dx).unwrap();
    let lin_res: f64 = (0..n)
        .map(|i| (lw[i] - alpha * lu[i] - beta * lv[i]).abs())
        .fold(0.0, f64::max);
    assert!(lin_res < 1e-14, "linear residual {lin_res}");

    let nu = nonlinear_step(&u, diffusivity, dt, dx, cubic).unwrap();
    let nv = nonlinear_step(&v, diffusivity, dt, dx, cubic).unwrap();
    let nw = nonlinear_step(&w, diffusivity, dt, dx, cubic).unwrap();
    for i in 0..n {
        let got = nw[i] - alpha * nu[i] - beta * nv[i];
        let expected = dt
            * cubic
            * ((alpha * u[i] + beta * v[i]).powi(3) - alpha * u[i].powi(3) - beta * v[i].powi(3));
        assert!(
            (got - expected).abs() < 1e-13,
            "nonlinear residual at {i}: {got} vs {expected}"
        );
        assert!(got.abs() > 1e-8, "cubic residual should be visible at {i}");
    }
}
