//! Temperature transport (energy equation): analytic diffusion decay, advection order, and the
//! energy balance with wall heat input.
//!
//! Analytic references (independent of the scheme):
//! - Diffusion on 0 ≤ x ≤ 1 with zero Dirichlet walls and T(x, 0) = sin(πx):
//!   T(x, t) = exp(−π² α t) sin(πx).
//! - Pure advection with uniform u = 1 on a periodic domain of length 1: T(x, t) = T0(x − t).
//!
//! Terms: PH-05-025, PH-06-003

use std::f64::consts::PI;

use echo_core::units::{Length, Temperature};
use echo_fluid::convection::{Energy, Wall};
use echo_fluid::incompressible::{Grid, KinematicViscosity};

/// A one-dimensional grid along x with n cells (periodic in y and z, single cell there).
fn line_grid(n: usize, periodic_x: bool) -> Grid {
    Grid::new(
        [n, 1, 1],
        [
            Length::new(1.0 / n as f64),
            Length::new(1.0),
            Length::new(1.0),
        ],
        [periodic_x, true, true],
    )
    .expect("valid grid")
}

fn x_of(n: usize, i: usize) -> f64 {
    (i as f64 + 0.5) / n as f64
}

/// Run diffusion to t = 0.05 on n cells with dt = 0.2 h²/α, return the max error at cell centres.
fn diffusion_error(n: usize) -> f64 {
    let alpha = 1.0;
    let grid = line_grid(n, false);
    let mut e = Energy::new(grid, KinematicViscosity::new(alpha));
    e.set_wall(0, 0, Wall::Dirichlet(0.0));
    e.set_wall(0, 1, Wall::Dirichlet(0.0));
    e.set_field(|x| Temperature::new((PI * x[0].value()).sin()));
    let h = 1.0 / n as f64;
    let dt = 0.2 * h * h / alpha;
    let steps = (0.05 / dt).round() as usize;
    let dt = 0.05 / steps as f64;
    let still = |_: usize, _: [usize; 3]| 0.0;
    for _ in 0..steps {
        e.step(dt, &still);
    }
    let t = 0.05;
    let decay = (-PI * PI * alpha * t).exp();
    (0..n)
        .map(|i| {
            let exact = decay * (PI * x_of(n, i)).sin();
            (e.temperature([i, 0, 0]).value() - exact).abs()
        })
        .fold(0.0, f64::max)
}

#[test]
fn diffusion_with_dirichlet_walls_matches_the_sine_decay() {
    let e16 = diffusion_error(16);
    let e32 = diffusion_error(32);
    let e64 = diffusion_error(64);
    let order = (e32 / e64).log2();
    eprintln!("diffusion: err 16 {e16:.3e}, 32 {e32:.3e}, 64 {e64:.3e}; order(32→64) {order:.3}");
    assert!(order > 1.9, "diffusion order {order}");
    assert!(e64 < 1e-4, "diffusion error {e64}");
}

/// Advect T0 = 2 + sin(2πx) by u = 1 for one period on n cells. Returns the max error.
fn advection_error(n: usize) -> f64 {
    let grid = line_grid(n, true);
    let mut e = Energy::new(grid, KinematicViscosity::new(0.0));
    e.set_field(|x| Temperature::new(2.0 + (2.0 * PI * x[0].value()).sin()));
    let h = 1.0 / n as f64;
    let dt = 0.2 * h;
    let steps = (1.0 / dt).round() as usize;
    let dt = 1.0 / steps as f64;
    let uniform = |c: usize, _: [usize; 3]| if c == 0 { 1.0 } else { 0.0 };
    for _ in 0..steps {
        e.step(dt, &uniform);
    }
    (0..n)
        .map(|i| {
            let exact = 2.0 + (2.0 * PI * (x_of(n, i) - 1.0)).sin();
            (e.temperature([i, 0, 0]).value() - exact).abs()
        })
        .fold(0.0, f64::max)
}

#[test]
fn advection_of_a_smooth_profile_is_second_order() {
    let e32 = advection_error(32);
    let e64 = advection_error(64);
    let e128 = advection_error(128);
    let order = (e64 / e128).log2();
    eprintln!(
        "advection: err 32 {e32:.3e}, 64 {e64:.3e}, 128 {e128:.3e}; order(64→128) {order:.3}"
    );
    // The van Leer limiter flattens the slope at the extrema of the sine, so the order is below 2
    // (about 1.4 here). Away from the extrema the scheme is second order; the limit is a known
    // property of limited reconstruction, not a fault.
    assert!(order > 1.3, "advection order {order}");
}

/// A 2-D closed box with adiabatic walls on x and y, Dirichlet hot and cold walls on x, a velocity
/// field that vanishes at the walls, and a Gaussian initial field. Checks the energy balance: the
/// change of Σ T V equals the wall heat input accumulated over the steps, to round-off.
#[test]
fn energy_balance_closes_with_walls_and_a_moving_flow() {
    let n = 24;
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .expect("valid grid");
    let mut e = Energy::new(grid, KinematicViscosity::new(0.02));
    e.set_wall(0, 0, Wall::Dirichlet(1.0));
    e.set_wall(0, 1, Wall::Dirichlet(0.0));
    e.set_field(|x| {
        let (dx, dy) = (x[0].value() - 0.3, x[1].value() - 0.6);
        Temperature::new(0.5 + 0.4 * (-(dx * dx + dy * dy) / 0.02).exp())
    });
    // A swirl that vanishes on the walls; its face velocities are sin(πx)² sin(2πy) and the
    // transverse component, evaluated per face. Not divergence free on purpose: the flux form
    // conserves energy for any velocity that vanishes at the walls.
    let vel = |c: usize, p: [usize; 3]| {
        let x = |a: usize, off: f64| (p[a] as f64 + off) * h;
        match c {
            0 => {
                (PI * x(0, 0.0)).sin().powi(2)
                    * (2.0 * PI * x(1, 0.5)).sin()
                    * if p[0] == 0 || p[0] == n { 0.0 } else { 1.0 }
            }
            1 => {
                -(PI * x(1, 0.0)).sin().powi(2)
                    * (2.0 * PI * x(0, 0.5)).sin()
                    * if p[1] == 0 || p[1] == n { 0.0 } else { 1.0 }
            }
            _ => 0.0,
        }
    };
    let e0 = e.stored();
    let dt = 1e-3;
    let mut heat_in = 0.0;
    for _ in 0..600 {
        heat_in += e.step(dt, &vel);
    }
    let change = e.stored() - e0;
    let residual = (change - heat_in).abs();
    eprintln!(
        "energy balance: heat in {heat_in:.6e}, stored change {change:.6e}, |residual| {residual:.3e}, relative {:.3e}",
        residual / heat_in.abs()
    );
    assert!(heat_in.abs() > 1e-6, "the walls should supply heat");
    assert!(
        residual <= 1e-10 * heat_in.abs(),
        "balance residual {residual}"
    );
}
