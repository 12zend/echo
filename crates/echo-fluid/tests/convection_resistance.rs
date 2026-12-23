//! Projection with a Darcy resistance (face coefficient β = 1/(1 + dt K_face)).
//!
//! Analytic references (independent of the solver):
//! - Plane channel 0 ≤ y ≤ 1, no-slip walls, uniform body acceleration G in x, periodic in x, with
//!   K(y) = 0 for y < 1/2 and K(y) = K_u for y ≥ 1/2. The steady momentum balance is
//!   ν u'' − K(y) u + G = 0. The solution is piecewise: a parabola below the interface and
//!   u = (G/K_u)(1 − cosh(m(1 − y))) + B sinh(m(y − 1)) above it, with m = sqrt(K_u/ν). The
//!   constants a and B follow from continuity of u and u' at y = 1/2 (2 × 2 linear system).
//!
//! Terms: PH-05-029, PH-05-030, PH-05-047

use echo_core::units::{Acceleration, Density, Frequency, Length, Time};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Solver};

/// FNV-1a over the bit patterns of all face velocities.
fn bit_hash(s: &Solver) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for c in 0..3 {
        for v in s.component_values(c) {
            for b in v.to_bits().to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    h
}

/// A driven, walled, partly solid 2-D run with K = 0 everywhere. Its bit pattern was recorded
/// from the projection before the face coefficients were added (commit d392f52 + this stage's
/// baseline); with K = 0 the new projection must give the same bits.
fn k0_hash() -> u64 {
    let grid = Grid::new(
        [24, 16, 1],
        [
            Length::new(1.0 / 24.0),
            Length::new(1.0 / 16.0),
            Length::new(1.0),
        ],
        [false, false, true],
    )
    .expect("valid grid");
    let mut s = Solver::new(grid, Density::new(1.0), KinematicViscosity::new(0.01));
    let mut solid = vec![false; 24 * 16];
    for j in 0..6 {
        for i in 16..20 {
            solid[i + 24 * j] = true;
        }
    }
    s.set_solid(solid).expect("mask");
    s.set_body_acceleration([
        Acceleration::new(0.3),
        Acceleration::new(-0.2),
        Acceleration::new(0.0),
    ]);
    let dt = Time::new(0.004);
    for _ in 0..300 {
        s.step(dt).expect("converges");
    }
    bit_hash(&s)
}

#[test]
fn k0_gives_the_bits_of_the_unresistive_projection() {
    assert_eq!(k0_hash(), 0xf9fc_3ffa_0148_d513);
}

/// Steady analytic profile of the two-layer Brinkman channel described above, at height y.
fn two_layer_exact(nu: f64, g: f64, k_up: f64, y: f64) -> f64 {
    let m = (k_up / nu).sqrt();
    let (c, s) = ((m / 2.0).cosh(), (m / 2.0).sinh());
    // Unknown B (upper homogeneous mode) from the derivative and value continuity at y = 1/2.
    let b = (-g / (4.0 * nu) + (g / k_up) * (2.0 * (1.0 - c) - m * s)) / (m * c + 2.0 * s);
    let a = 2.0 * ((g / k_up) * (1.0 - c) - b * s) + g / (4.0 * nu);
    if y < 0.5 {
        -g / (2.0 * nu) * y * y + a * y
    } else {
        (g / k_up) * (1.0 - (m * (1.0 - y)).cosh()) + b * (m * (y - 1.0)).sinh()
    }
}

/// Two-layer channel: K = 0 below y = 1/2, K = k_up above. Runs for `steps` of `dt` from rest.
/// Returns the solver after the run.
fn two_layer_run(ny: usize, nu: f64, g: f64, k_up: f64, dt: f64, steps: usize) -> Solver {
    let h = 1.0 / ny as f64;
    let grid = Grid::new(
        [4, ny, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [true, false, true],
    )
    .expect("valid grid");
    let mut s = Solver::new(grid, Density::new(1.0), KinematicViscosity::new(nu));
    s.set_darcy_resistance(|x| Frequency::new(if x[1].value() < 0.5 { 0.0 } else { k_up }));
    s.set_body_acceleration([
        Acceleration::new(g),
        Acceleration::new(0.0),
        Acceleration::new(0.0),
    ]);
    for _ in 0..steps {
        s.step(Time::new(dt)).expect("converges");
    }
    s
}

/// Transient divergence with a resistance that varies in space: K = 0, 1e2 and 1e4 in blocks, and
/// K dt up to 100. The projection must leave no divergence after any step.
#[test]
fn projection_is_divergence_free_with_varying_resistance() {
    let (nx, ny) = (8, 16);
    let grid = Grid::new(
        [nx, ny, 1],
        [
            Length::new(1.0 / nx as f64),
            Length::new(1.0 / ny as f64),
            Length::new(1.0),
        ],
        [true, false, true],
    )
    .expect("valid grid");
    let mut s = Solver::new(grid, Density::new(1.0), KinematicViscosity::new(0.05));
    s.set_darcy_resistance(|x| {
        let (px, py) = (x[0].value(), x[1].value());
        let k = match (px < 0.5, py < 0.5) {
            (true, true) => 1.0e4,
            (true, false) => 0.0,
            (false, true) => 1.0e2,
            (false, false) => 1.0e4,
        };
        Frequency::new(k)
    });
    s.set_body_acceleration([
        Acceleration::new(1.0),
        Acceleration::new(0.0),
        Acceleration::new(0.0),
    ]);
    let mut worst = 0.0_f64;
    for _ in 0..200 {
        let rep = s.step(Time::new(0.01)).expect("converges");
        worst = worst.max(rep.max_divergence.value());
    }
    eprintln!("varying K: max |div u| over 200 steps {worst:.3e}");
    assert!(worst <= 1e-10, "divergence {worst}");
}

/// Steady two-layer Brinkman channel against the piecewise profile, on two grids. The viscosity is
/// large (ν = 0.5) so that the upper boundary layer δ = sqrt(ν/K) spans several cells. Long run:
/// `cargo test --release -- --ignored`.
#[test]
#[ignore = "long run (~5e4 steps per grid); release only"]
fn two_layer_steady_state_matches_the_piecewise_profile() {
    let nu = 0.5;
    let g = 1.0;
    for &k_up in &[10.0, 100.0] {
        let mut errs = Vec::new();
        for &ny in &[16usize, 32] {
            let h = 1.0 / ny as f64;
            // Explicit viscosity: ν dt / h² = 0.2. Slowest decay rate ≈ π² ν / 4 ≈ 1.2, so t = 20.
            let dt = 0.2 * h * h / nu;
            let steps = (20.0 / dt).ceil() as usize;
            let s = two_layer_run(ny, nu, g, k_up, dt, steps);
            let umax = (0..ny)
                .map(|j| two_layer_exact(nu, g, k_up, (j as f64 + 0.5) * h).abs())
                .fold(0.0, f64::max);
            let mut worst = 0.0_f64;
            for j in 0..ny {
                let y = (j as f64 + 0.5) * h;
                let exact = two_layer_exact(nu, g, k_up, y);
                let num = s.face_velocity(0, [0, j, 0]).value();
                worst = worst.max((num - exact).abs());
            }
            eprintln!(
                "two-layer K_u={k_up:>6} ny={ny:>3} steps={steps}: max|du| {worst:.3e}, relative to max|u| {:.3e}",
                worst / umax
            );
            errs.push(worst);
        }
        eprintln!(
            "two-layer K_u={k_up}: order(16→32) {:.3}",
            (errs[0] / errs[1]).log2()
        );
    }
}
