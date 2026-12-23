//! Cahn–Hilliard tests: linear growth rate, fastest mode, conservation, energy.
//!
//! Reference values are the continuum linear theory `β(k) = −M k² (f''(0) + κ k²)`
//! (Cahn & Hilliard 1958), discretized to the grid's Laplacian eigenvalue in the
//! convergence test. Mass and energy checks use the exact identities of the scheme.

use echo_core::units::{Dimensionless, Length, Time};
use echo_thermo::phase_field::cahn_hilliard::{
    CahnHilliard, CahnHilliardParams, continuum_growth_rate,
};

const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

fn params(dx: f64, mobility: f64, kappa: f64, h: f64) -> CahnHilliardParams {
    CahnHilliardParams {
        dx: Length::new(dx),
        mobility: Dimensionless::new(mobility),
        kappa: Dimensionless::new(kappa),
        barrier_height: Dimensionless::new(h),
    }
}

/// Amplitude of the `cos(k x)` component on a 1D periodic grid of `n` cells over `[0, 2π)`.
fn cos_amplitude(c: &[f64], k: f64) -> f64 {
    let n = c.len();
    let dx = TWO_PI / n as f64;
    2.0 / n as f64
        * c.iter()
            .enumerate()
            .map(|(i, &v)| v * (k * i as f64 * dx).cos())
            .sum::<f64>()
}

/// Growth rate of the discrete explicit-Euler amplification for the cos mode:
/// the discrete Laplacian eigenvalue `λ = (4/Δx²) sin²(kΔx/2)` replaces `k²`.
fn discrete_growth_rate(mobility: f64, kappa: f64, h: f64, dx: f64, k: f64) -> f64 {
    let lam = 4.0 / (dx * dx) * (0.5 * k * dx).sin().powi(2);
    -mobility * lam * (-h + kappa * lam)
}

/// Runs a 1D linear growth experiment of the mode `k` and returns the measured rate.
fn measured_rate_1d(n: usize, k: f64, mobility: f64, kappa: f64, h: f64) -> f64 {
    let dx = TWO_PI / n as f64;
    let amp0 = 1.0e-7;
    let initial: Vec<f64> = (0..n).map(|i| amp0 * (k * i as f64 * dx).cos()).collect();
    let mut cahn = CahnHilliard::new(n, 1, params(dx, mobility, kappa, h), initial).unwrap();
    // Explicit stability: Δt ≤ Δx⁴ / (8 M κ). Use one tenth of that, with t = 0.2 an exact step.
    let dt_max = 0.1 * dx.powi(4) / (8.0 * mobility * kappa);
    let half = (0.2 / dt_max).ceil() as usize;
    let dt = 0.2 / half as f64;
    let (t1, t2) = (0.2, 0.4);
    for _ in 0..half {
        cahn.step_explicit(Time::new(dt)).unwrap();
    }
    let a1 = cos_amplitude(cahn.composition(), k);
    for _ in 0..half {
        cahn.step_explicit(Time::new(dt)).unwrap();
    }
    let a2 = cos_amplitude(cahn.composition(), k);
    (a2 / a1).ln() / (t2 - t1)
}

#[test]
fn growth_rate_converges_to_continuum_at_second_order() {
    // h = 1, κ = 0.1, M = 1, mode k = 2 (unstable since κk² = 0.4 < h).
    let (mobility, kappa, h, k) = (1.0, 0.1, 1.0, 2.0);
    let beta = continuum_growth_rate(
        Dimensionless::new(mobility),
        Dimensionless::new(kappa),
        Dimensionless::new(h),
        0.0,
        k,
    );
    assert!((beta - 2.4).abs() < 1e-12, "analytic β(2) = {beta}");
    let mut errors = Vec::new();
    for n in [32_usize, 64, 128] {
        let dx = TWO_PI / n as f64;
        let measured = measured_rate_1d(n, k, mobility, kappa, h);
        let discrete = discrete_growth_rate(mobility, kappa, h, dx, k);
        // The scheme itself must reproduce its discrete eigenvalue to the time-step error.
        assert!(
            (measured - discrete).abs() / discrete.abs() < 2e-3,
            "N = {n}: measured {measured} vs discrete {discrete}"
        );
        errors.push((measured - beta).abs() / beta.abs());
    }
    // Errors must fall roughly as Δx² (ratio 4 per halving), not stay constant.
    for w in errors.windows(2) {
        let ratio = w[0] / w[1];
        assert!(
            ratio > 3.0 && ratio < 5.0,
            "error ratio {ratio} not second order: {errors:?}"
        );
    }
    assert!(errors[2] < 1.0e-3, "finest grid error {}", errors[2]);
}

#[test]
fn fastest_mode_is_the_continuum_maximum() {
    // κ = 0.02, h = 1: k_max² = h/(2κ) = 25 (k_max = 5), β_max = M h²/(4κ) = 12.5.
    let (mobility, kappa, h) = (1.0, 0.02, 1.0);
    let n = 64;
    let dx = TWO_PI / n as f64;
    let mut rates = Vec::new();
    for m in 1..=8 {
        rates.push(measured_rate_1d(n, m as f64, mobility, kappa, h));
    }
    let (argmax, _) =
        rates.iter().enumerate().fold(
            (0, f64::NEG_INFINITY),
            |acc, (i, &r)| if r > acc.1 { (i, r) } else { acc },
        );
    assert_eq!(
        argmax + 1,
        5,
        "fastest measured mode {} (rates {rates:?})",
        argmax + 1
    );
    let beta_max = mobility * h * h / (4.0 * kappa);
    let discrete = discrete_growth_rate(mobility, kappa, h, dx, 5.0);
    let rel = (rates[4] - discrete).abs() / discrete;
    assert!(
        (rates[4] - beta_max).abs() / beta_max < 0.03,
        "β(5) = {} vs {beta_max}",
        rates[4]
    );
    assert!(rel < 2e-3, "β(5) vs discrete {discrete}: {rel}");
}

/// Deterministic pseudo-random initial composition in `[−0.1, 0.1]` (no shared RNG state).
fn initial_field(nx: usize, ny: usize) -> Vec<f64> {
    let mut v = Vec::with_capacity(nx * ny);
    for i in 0..nx {
        for j in 0..ny {
            let s = ((i * 7919 + j * 104_729) as f64 * 0.618_033_988_7).fract();
            v.push(0.1 * (2.0 * s - 1.0));
        }
    }
    v
}

#[test]
fn explicit_step_conserves_mass_to_roundoff() {
    let (nx, ny) = (32, 32);
    let dx = TWO_PI / nx as f64;
    let mut cahn =
        CahnHilliard::new(nx, ny, params(dx, 1.0, 0.1, 1.0), initial_field(nx, ny)).unwrap();
    let m0 = cahn.total_mass();
    for _ in 0..2000 {
        cahn.step_explicit(Time::new(1.0e-4)).unwrap();
    }
    let drift = (cahn.total_mass() - m0).abs() / (nx * ny) as f64;
    assert!(drift < 1.0e-12, "mass drift per cell {drift}");
}

#[test]
fn semi_implicit_step_conserves_mass_and_stays_bounded_at_large_step() {
    let (nx, ny) = (32, 32);
    let dx = TWO_PI / nx as f64;
    let h = 1.0;
    let mut cahn =
        CahnHilliard::new(nx, ny, params(dx, 1.0, 0.1, h), initial_field(nx, ny)).unwrap();
    let m0 = cahn.total_mass();
    // Step far above the explicit limit (Δx⁴/(8Mκ) ≈ 1.8e-3): stable with the convex-split term.
    for _ in 0..200 {
        cahn.step_semi_implicit(Time::new(0.05), 2.0 * h).unwrap();
    }
    let drift = (cahn.total_mass() - m0).abs() / (nx * ny) as f64;
    assert!(drift < 1.0e-12, "mass drift per cell {drift}");
    let max_c = cahn
        .composition()
        .iter()
        .fold(0.0_f64, |a, &b| a.max(b.abs()));
    assert!(max_c < 1.5, "composition blew up: max |c| = {max_c}");
}

#[test]
fn free_energy_decreases_and_follows_the_dissipation_identity() {
    let (nx, ny) = (32, 32);
    let dx = TWO_PI / nx as f64;
    let (mobility, kappa, h) = (1.0, 0.1, 1.0);
    let mut cahn = CahnHilliard::new(
        nx,
        ny,
        params(dx, mobility, kappa, h),
        initial_field(nx, ny),
    )
    .unwrap();
    // The identity holds to O(Δt λ_max) per step. λ_max = 8/Δx² is about 2e2 here, so Δt = 1e-6
    // keeps the relative error near 1e-3 while the explicit step stays stable.
    let dt = 1.0e-6;
    let mut f_prev = cahn.free_energy();
    for step in 0..200 {
        // Dissipation identity: dF/dt = −M Σ |∇μ|² Δx², evaluated before the step.
        let mu = chemical_potential_2d(cahn.composition(), nx, ny, dx, kappa, h);
        let grad2: f64 = grad_squared_sum(&mu, nx, ny, dx) * dx * dx;
        cahn.step_explicit(Time::new(dt)).unwrap();
        let f_now = cahn.free_energy();
        assert!(
            f_now <= f_prev + 1.0e-12 * f_prev.abs(),
            "F increased at step {step}"
        );
        let predicted = -mobility * grad2;
        let measured = (f_now - f_prev) / dt;
        if predicted.abs() > 1.0e-8 {
            let rel = (measured - predicted).abs() / predicted.abs();
            assert!(
                rel < 2.0e-2,
                "step {step}: dF/dt {measured} vs −M Σ|∇μ|² {predicted}"
            );
        }
        f_prev = f_now;
    }
}

/// Reference chemical potential on the 2D grid, written here independently of the solver.
fn chemical_potential_2d(c: &[f64], nx: usize, ny: usize, dx: f64, kappa: f64, h: f64) -> Vec<f64> {
    let at = |i: usize, j: usize| c[(i % nx) * ny + (j % ny)];
    let mut mu = vec![0.0; nx * ny];
    for i in 0..nx {
        for j in 0..ny {
            let lap = (at(i + 1, j) + at(i + nx - 1, j) + at(i, j + 1) + at(i, j + ny - 1)
                - 4.0 * at(i, j))
                / (dx * dx);
            let cc = at(i, j);
            mu[i * ny + j] = h * cc * (cc * cc - 1.0) - kappa * lap;
        }
    }
    mu
}

/// `Σ (∂₊μ/∂x)² + (∂₊μ/∂y)²` with forward differences (unit-less, before multiplying by Δx²).
fn grad_squared_sum(mu: &[f64], nx: usize, ny: usize, dx: f64) -> f64 {
    let at = |i: usize, j: usize| mu[(i % nx) * ny + (j % ny)];
    let mut s = 0.0;
    for i in 0..nx {
        for j in 0..ny {
            let gx = (at(i + 1, j) - at(i, j)) / dx;
            let gy = (at(i, j + 1) - at(i, j)) / dx;
            s += gx * gx + gy * gy;
        }
    }
    s
}
