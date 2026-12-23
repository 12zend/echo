//! Porous media and body forces: Brinkman channel (Darcy resistance with no-slip walls) and a
//! body-force field with an analytic profile.
//!
//! Analytic references (independent of the solver):
//! - Brinkman channel, walls at y = 0 and H, uniform body acceleration G and Darcy resistance K:
//!   ν u'' − K u + G = 0, no slip at both walls, so with δ = sqrt(ν/K)
//!     u(y) = (G/K) [1 − cosh((y − H/2)/δ) / cosh(H/(2δ))]        (Brinkman 1947; Nield & Bejan).
//!   The Darcy limit is u = G/K away from the walls.
//! - Channel with body acceleration g(y) = G cos(πy/H) and no pressure gradient, ν u'' = −g:
//!   u(y) = A (cos(πy) − 1 + 2y), A = G/(ν π²), with H = 1 (zero net force, so u(0) = u(1) = 0).
//!
//! Terms: PH-05-028, PH-05-027, PH-05-029

use std::f64::consts::PI;

use echo_core::units::{Acceleration, Density, Frequency, Length, Time};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Solver};

fn channel(ny: usize, nu: f64) -> Solver {
    let h = 1.0 / ny as f64;
    let grid = Grid::new(
        [4, ny, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [true, false, true],
    )
    .expect("valid grid");
    Solver::new(grid, Density::new(1.0), KinematicViscosity::new(nu))
}

/// Steady Brinkman channel on `ny` cells: (max |u − exact|, max |∇·u|).
fn brinkman_error(ny: usize) -> (f64, f64) {
    let nu = 0.01;
    let k = 1.0;
    let g = 1.0;
    let h = 1.0 / ny as f64;
    let mut s = channel(ny, nu);
    s.set_darcy_resistance(|_| Frequency::new(k));
    s.set_body_acceleration([
        Acceleration::new(g),
        Acceleration::new(0.0),
        Acceleration::new(0.0),
    ]);
    let dt = Time::new(0.002);
    let mut worst_div = 0.0_f64;
    for _ in 0..10000 {
        // t = 20 s; the slowest mode decays on the time 1/K, so this is the steady state.
        let rep = s.step(dt).expect("converges");
        worst_div = worst_div.max(rep.max_divergence.value());
    }
    let delta = (nu / k).sqrt();
    let mut err = 0.0_f64;
    for j in 0..ny {
        let y = (j as f64 + 0.5) * h;
        let exact = g / k * (1.0 - ((y - 0.5) / delta).cosh() / (0.5 / delta).cosh());
        let num = s.face_velocity(0, [0, j, 0]).value();
        err = err.max((num - exact).abs());
    }
    (err, worst_div)
}

#[test]
fn brinkman_channel_matches_analytic_profile() {
    // The boundary layer is δ = 0.1; at 32 cells it spans about three cells, so the coarsest pair is
    // pre-asymptotic. The order is taken between 64 and 128 cells.
    let (e32, _) = brinkman_error(32);
    let (e64, d64) = brinkman_error(64);
    let (e128, d128) = brinkman_error(128);
    let order = (e64 / e128).log2();
    eprintln!(
        "Brinkman: max|u-exact| ny=32 {e32:.3e}, ny=64 {e64:.3e}, ny=128 {e128:.3e}; order(64→128) {order:.3}, order(32→64) {:.3}, max div {:.1e}",
        (e32 / e64).log2(),
        d64.max(d128)
    );
    assert!(order > 1.9, "Brinkman profile order {order}");
    assert!(e128 < 1e-3, "Brinkman error {e128}");
    assert!(d64.max(d128) < 1e-10);
}

/// Body-force channel on `ny` cells: max |u − exact|.
fn body_field_error(ny: usize) -> f64 {
    let nu = 0.1;
    let g = 0.1;
    let h = 1.0 / ny as f64;
    let mut s = channel(ny, nu);
    s.set_body_field(0, |x| Acceleration::new(g * (PI * x[1].value()).cos()));
    let dt = Time::new(0.002);
    for _ in 0..10000 {
        s.step(dt).expect("converges");
    }
    let a = g / (nu * PI * PI);
    let mut err = 0.0_f64;
    for j in 0..ny {
        let y = (j as f64 + 0.5) * h;
        let exact = a * ((PI * y).cos() - 1.0 + 2.0 * y);
        let num = s.face_velocity(0, [0, j, 0]).value();
        err = err.max((num - exact).abs());
    }
    err
}

#[test]
fn body_force_field_gives_analytic_profile() {
    let e16 = body_field_error(16);
    let e32 = body_field_error(32);
    let order = (e16 / e32).log2();
    eprintln!("body-force field: max|u-exact| ny=16 {e16:.3e}, ny=32 {e32:.3e}, order {order:.3}");
    assert!(order > 1.9, "body-force profile order {order}");
}
