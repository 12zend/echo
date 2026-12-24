//! Tests for the implicit (ADI) diffusion step on a periodic grid.
//!
//! Terms: PH-19-006, PH-11-030

use echo_complex::reaction_diffusion::{Field, Grid, diffuse};
use echo_core::units::{Length, Quantity, Time};
use std::f64::consts::PI;

/// Terms: PH-19-006
fn grid(nx: usize, ny: usize, h: f64) -> Grid {
    Grid::new(nx, ny, Length::new(h)).expect("valid grid")
}

/// Terms: PH-19-006
fn diffusivity(d: f64) -> echo_complex::reaction_diffusion::Diffusivity {
    Quantity::new(d)
}

/// Discrete Laplacian eigenvalue of mode `m` along a periodic direction with `n` points.
/// Terms: PH-19-006
fn discrete_eigen(m: usize, n: usize, h: f64) -> f64 {
    (4.0 / (h * h)) * (PI * m as f64 / n as f64).sin().powi(2)
}

/// Field u(x, y) = cos(2 pi m i / nx), constant in y.
/// Terms: PH-19-006
fn cosine_mode(g: Grid, m: usize) -> Field {
    Field::from_fn(g, |i, _j| {
        (2.0 * PI * m as f64 * i as f64 / g.nx() as f64).cos()
    })
}

/// Maximum deviation from `expected(i)` over the grid, for a field that depends only on i.
/// Terms: PH-19-006
fn max_error_vs(field: &Field, expected: impl Fn(usize) -> f64) -> f64 {
    let g = field.grid();
    let mut err = 0.0_f64;
    for j in 0..g.ny() {
        for i in 0..g.nx() {
            err = err.max((field.get(i, j) - expected(i)).abs());
        }
    }
    err
}

/// A single Fourier mode decays with the discrete Laplacian eigenvalue. Over a time T with
/// dt -> 0 the error is O(dt^2) and vanishes in the continuum limit.
/// Terms: PH-19-006, PH-11-030
#[test]
fn single_mode_decays_at_discrete_eigenvalue_rate() {
    let (nx, ny, h, d, m) = (32, 4, 0.1, 1.0, 2);
    let g = grid(nx, ny, h);
    let mu = discrete_eigen(m, nx, h);
    // T is chosen so the mode decays to O(1) (exp(-mu T) ~ 0.4); otherwise the test is vacuous.
    let t_end = 0.05;
    let mut f = cosine_mode(g, m);
    let steps = 40;
    let dt = t_end / steps as f64;
    for _ in 0..steps {
        diffuse(&mut f, diffusivity(d), Time::new(dt));
    }
    // Exact amplification of one Peaceman–Rachford step for a mode with s*lambda = z:
    // rho = (1 + z) / (1 - z) with z = -D dt mu / 2 (the y-sweep is trivial for a y-constant mode).
    // The continuum exp(-D mu T) is only approximated to O(z^3) per step; see time_error test.
    let z = -d * mu * dt / 2.0;
    let rho = ((1.0 + z) / (1.0 - z)).powi(steps);
    let amp = (-(d * mu) * t_end).exp();
    assert!(
        amp > 0.3 && amp < 0.9,
        "test is degenerate: amplitude {amp}"
    );
    let exact = |i: usize| rho * (2.0 * PI * m as f64 * i as f64 / nx as f64).cos();
    let err = max_error_vs(&f, exact);
    assert!(
        err < 1e-10,
        "scheme amplification error {err} (rho {rho}, exp {amp})"
    );
}

/// The time error is second order: halving dt reduces the error by about 4.
/// Terms: PH-19-006
#[test]
fn time_error_is_second_order() {
    let (nx, ny, h, d, m) = (32, 4, 0.1, 1.0, 2);
    let g = grid(nx, ny, h);
    let mu = discrete_eigen(m, nx, h);
    let t_end = 0.05;
    let mut errors = Vec::new();
    for steps in [4usize, 8, 16] {
        let mut f = cosine_mode(g, m);
        let dt = t_end / steps as f64;
        for _ in 0..steps {
            diffuse(&mut f, diffusivity(d), Time::new(dt));
        }
        let exact = |i: usize| {
            (-(d * mu) * t_end).exp() * (2.0 * PI * m as f64 * i as f64 / nx as f64).cos()
        };
        errors.push(max_error_vs(&f, exact));
    }
    let r1 = errors[0] / errors[1];
    assert!(
        errors[0] > 1e-6,
        "errors are at the round-off floor: {errors:?}"
    );
    let r2 = errors[1] / errors[2];
    assert!(r1 > 3.0 && r1 < 5.0, "ratio {r1} (errors {errors:?})");
    assert!(r2 > 3.0 && r2 < 5.0, "ratio {r2} (errors {errors:?})");
}

/// Continuum limit: the discrete eigenvalue tends to k^2 when h -> 0.
/// Terms: PH-19-006
#[test]
fn discrete_eigenvalue_tends_to_continuum_wavenumber_squared() {
    let (nx, m, length) = (256usize, 2usize, 6.4);
    let h = length / nx as f64;
    let k = 2.0 * PI * m as f64 / length;
    let mu = discrete_eigen(m, nx, h);
    // Leading error of the second-difference symbol: mu = k^2 (1 - (kh)^2 / 12 + ...).
    let rel = (mu - k * k).abs() / (k * k);
    let expected = (k * h).powi(2) / 12.0;
    assert!(
        (rel / expected - 1.0).abs() < 1e-2,
        "relative difference {rel} vs leading term {expected}"
    );
}

/// Diffusion conserves the total amount of each species on a periodic grid.
/// Terms: PH-11-030
#[test]
fn total_amount_is_conserved() {
    let g = grid(16, 8, 0.2);
    let mut f = Field::from_fn(g, |i, j| 1.0 + ((i * 7 + j * 3) % 5) as f64 * 0.1);
    let before = f.total();
    for _ in 0..20 {
        diffuse(&mut f, diffusivity(0.7), Time::new(0.05));
    }
    let after = f.total();
    assert!(
        (after - before).abs() <= 1e-10 * before.abs(),
        "{before} -> {after}"
    );
}

/// With zero diffusivity the field must not change. This guards against a sweep that
/// silently mixes values.
/// Terms: PH-19-006
#[test]
fn zero_diffusivity_leaves_field_unchanged() {
    let g = grid(12, 6, 0.3);
    let mut f = Field::from_fn(g, |i, j| (i as f64 * 0.37 + j as f64).sin());
    let snapshot = f.clone();
    diffuse(&mut f, diffusivity(0.0), Time::new(0.5));
    assert!(f.max_abs_difference(&snapshot) < 1e-14);
}

/// Invalid grids are rejected rather than producing a broken periodic stencil.
/// Terms: PH-19-006
#[test]
fn grid_rejects_too_small_periods() {
    assert!(Grid::new(2, 8, Length::new(0.1)).is_err());
    assert!(Grid::new(8, 2, Length::new(0.1)).is_err());
    assert!(Grid::new(8, 8, Length::new(0.0)).is_err());
}
