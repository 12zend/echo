//! Passive scalar transport: advection–diffusion of a Gaussian against the exact solution, and
//! conservation of the total amount in a closed cavity flow.
//!
//! Analytic reference: uniform velocity U along x and constant diffusivity D on a periodic domain.
//! A Gaussian φ0 = exp(−(x − x0)²/(2σ²)) stays Gaussian with σ(t)² = σ² + 2Dt and moves at U:
//!   φ(x, t) = (σ / s) exp(−(x − x0 − U t)² / (2 s²)),  s = σ(t).
//!
//! Terms: PH-05-025, PH-05-026

use echo_core::units::{Density, Dimensionless, Length, Time, Velocity};
use echo_fluid::incompressible::{
    Grid, KinematicViscosity, Limiter, ScalarTransport, Side, Solver, Walls,
};

const U: f64 = 1.0;
const D: f64 = 1e-3;
const SIGMA: f64 = 0.05;
const X0: f64 = 0.5;

fn exact(x: f64, t: f64) -> f64 {
    let s2 = SIGMA * SIGMA + 2.0 * D * t;
    (SIGMA / s2.sqrt()) * (-(x - X0 - U * t).powi(2) / (2.0 * s2)).exp()
}

/// Advect and diffuse the Gaussian on `nx` cells to t = 0.2; return (max error, L2 error) over cells.
fn advection_error(nx: usize, limiter: Limiter) -> (f64, f64) {
    let h = 1.0 / nx as f64;
    let grid = Grid::new(
        [nx, 4, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [true, true, true],
    )
    .expect("valid grid");
    let mut sc = ScalarTransport::new(grid, limiter);
    sc.set_field(|x| {
        Dimensionless::new((-(x[0].value() - X0).powi(2) / (2.0 * SIGMA * SIGMA)).exp())
    });
    sc.set_diffusivity(|_| KinematicViscosity::new(D));
    let dt = 0.4 * h / U;
    let steps = (0.2 / dt).round() as usize;
    let vel = |axis: usize, _p: [usize; 3]| Velocity::new(if axis == 0 { U } else { 0.0 });
    for _ in 0..steps {
        sc.step(Time::new(dt), vel);
    }
    let t = steps as f64 * dt;
    let mut worst = 0.0_f64;
    let mut l2 = 0.0_f64;
    for i in 0..nx {
        let x = (i as f64 + 0.5) * h;
        let e = (sc.value([i, 0, 0]).value() - exact(x, t)).abs();
        worst = worst.max(e);
        l2 += e * e * h;
    }
    (worst, l2.sqrt())
}

#[test]
fn gaussian_advection_diffusion_matches_exact_solution() {
    let (e128, l2_128) = advection_error(128, Limiter::VanLeer);
    let (e256, l2_256) = advection_error(256, Limiter::VanLeer);
    let order = (l2_128 / l2_256).log2();
    eprintln!(
        "scalar (van Leer): L∞ error nx=128 {e128:.3e}, nx=256 {e256:.3e}; L2 nx=128 {l2_128:.3e}, nx=256 {l2_256:.3e}; order {order:.3}"
    );
    assert!(order > 1.5, "scalar order {order}");
    assert!(e256 < 5e-3, "scalar error {e256}");
}

#[test]
fn scalar_total_is_conserved_in_a_closed_cavity_flow() {
    // Velocity field from a lid-driven cavity (divergence-free, impermeable walls).
    let n = 32;
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .expect("valid grid");
    let mut flow = Solver::new(
        grid.clone(),
        Density::new(1.0),
        KinematicViscosity::new(0.01),
    );
    let mut walls = Walls::stationary();
    walls.set(
        1,
        Side::High,
        [Velocity::new(1.0), Velocity::new(0.0), Velocity::new(0.0)],
    );
    flow.set_walls(walls);
    for _ in 0..500 {
        flow.step(Time::new(0.002)).expect("converges");
    }
    let mut sc = ScalarTransport::new(grid, Limiter::MinMod);
    sc.set_field(|x| {
        Dimensionless::new(
            (-((x[0].value() - 0.3).powi(2) + (x[1].value() - 0.6).powi(2)) / (2.0 * 0.1 * 0.1))
                .exp(),
        )
    });
    sc.set_diffusivity(|_| KinematicViscosity::new(1e-3));
    let before = sc.total().value();
    for _ in 0..400 {
        sc.step(Time::new(0.002), |a, p| flow.face_velocity(a, p));
    }
    let after = sc.total().value();
    let rel = (after - before).abs() / before.abs();
    eprintln!(
        "scalar conservation in a closed cavity: total {before:.12e} -> {after:.12e}, relative change {rel:.3e}"
    );
    assert!(rel < 1e-12, "total not conserved: relative change {rel}");
}

/// Top-hat advected on a periodic line; returns (min, max) of phi after 200 steps.
fn tophat_extremes(limiter: Limiter) -> (f64, f64) {
    let nx = 200;
    let h = 1.0 / nx as f64;
    let grid = Grid::new(
        [nx, 4, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [true, true, true],
    )
    .expect("valid grid");
    let mut sc = ScalarTransport::new(grid, limiter);
    sc.set_field(|x| {
        let xv = x[0].value();
        Dimensionless::new(if (0.3..0.45).contains(&xv) { 1.0 } else { 0.0 })
    });
    sc.set_diffusivity(|_| KinematicViscosity::new(0.0));
    let vel = |axis: usize, _p: [usize; 3]| Velocity::new(if axis == 0 { U } else { 0.0 });
    let dt = 0.4 * h / U;
    for _ in 0..200 {
        sc.step(Time::new(dt), vel);
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for i in 0..nx {
        let v = sc.value([i, 0, 0]).value();
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

#[test]
fn limiters_keep_the_top_hat_bounded_and_the_unlimited_scheme_overshoots() {
    for limiter in [Limiter::MinMod, Limiter::VanLeer] {
        let (lo, hi) = tophat_extremes(limiter);
        eprintln!("top-hat with {limiter:?}: min {lo:.6}, max {hi:.6}");
        assert!(
            lo > -1e-6 && hi < 1.0 + 1e-6,
            "{limiter:?} overshoots: {lo} {hi}"
        );
    }
    let (lo, hi) = tophat_extremes(Limiter::None);
    eprintln!("top-hat unlimited: min {lo:.6}, max {hi:.6}");
    assert!(
        hi > 1.0 + 1e-3 || lo < -1e-3,
        "the unlimited scheme should overshoot a top-hat"
    );
}
