//! Excitable front (Barkley model): the speed of a propagating front converges under grid
//! refinement (spatial step h halved repeatedly, time step fixed).
//!
//! Terms: PH-19-031, PH-19-006

use echo_complex::reaction_diffusion::{Barkley, Grid, ReactionDiffusion};
use echo_core::units::{Length, Quantity, Time};

/// Barkley constants (a = 0.75, b = 0.01, eps = 0.02). Not checked against Barkley (1991) in this
/// test: used only to check the numerical convergence of the front speed.
/// Terms: PH-19-031
const BARKLEY: Barkley = Barkley {
    a: 0.75,
    b: 0.01,
    eps: 0.02,
};

/// Front speed of the rightward front (u crosses 0.5), measured from crossing times at two probe
/// positions after the initial transient, on a periodic domain of length `length`.
/// Terms: PH-19-031
fn front_speed(h: f64, length: f64) -> f64 {
    let nx = (length / h).round() as usize;
    let grid = Grid::new(nx, 4, Length::new(h)).expect("grid");
    let mut sys = ReactionDiffusion::new(grid, Quantity::new(1.0), Quantity::new(0.0), BARKLEY);
    // Excited band [0, length/4): two fronts; the right-moving one starts at x = length/4.
    let x_start = length / 4.0;
    for j in 0..grid.ny() {
        for i in 0..nx {
            let x = i as f64 * h;
            let u = if x < x_start { 1.0 } else { 0.0 };
            sys.set(i, j, [u, 0.0]);
        }
    }
    let probe_a = ((x_start + 5.0) / h).round() as usize;
    let probe_b = ((x_start + 15.0) / h).round() as usize;
    let dt = 0.01;
    let t_end = 40.0;
    let steps = (t_end / dt) as usize;
    let mut cross = [None::<f64>; 2];
    let mut prev = [sys.field(0).get(probe_a, 0), sys.field(0).get(probe_b, 0)];
    for k in 0..steps {
        sys.step(Time::new(dt));
        let t = (k + 1) as f64 * dt;
        let now = [sys.field(0).get(probe_a, 0), sys.field(0).get(probe_b, 0)];
        for p in 0..2 {
            if cross[p].is_none() && prev[p] < 0.5 && now[p] >= 0.5 {
                let frac = (0.5 - prev[p]) / (now[p] - prev[p]);
                cross[p] = Some(t - dt + frac * dt);
            }
        }
        prev = now;
    }
    let (ta, tb) = match (cross[0], cross[1]) {
        (Some(a), Some(b)) => (a, b),
        _ => panic!("front did not reach both probes: {cross:?}"),
    };
    assert!(tb > ta, "front arrives out of order");
    10.0 / (tb - ta)
}

/// The rightward front moves right with a positive speed (non-vacuous: the front crosses both probes).
/// Terms: PH-19-031
#[test]
fn front_moves_right_and_is_resolved() {
    let c = front_speed(0.25, 40.0);
    assert!(c > 0.0 && c.is_finite(), "speed {c}");
}

/// The speed converges with spatial refinement: the successive differences shrink.
/// Terms: PH-19-031, PH-19-006
#[test]
fn front_speed_converges_under_refinement() {
    let length = 40.0;
    let c1 = front_speed(0.5, length);
    let c2 = front_speed(0.25, length);
    let c3 = front_speed(0.125, length);
    let d1 = (c2 - c1).abs();
    let d2 = (c3 - c2).abs();
    eprintln!(
        "speed h=0.5: {c1:.6}, h=0.25: {c2:.6}, h=0.125: {c3:.6}; differences {d1:.3e}, {d2:.3e}"
    );
    assert!(d2 < d1, "differences did not shrink: {d1} then {d2}");
    assert!(d2 / c3 < 1e-2, "relative change at h=0.125 is {}", d2 / c3);
}
