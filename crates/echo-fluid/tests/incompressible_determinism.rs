//! Thread-count independence: the same run on 1, 3 and 8 threads gives bit-identical fields.
//!
//! The sizes are above the parallel threshold, so the parallel code paths (colour sweeps,
//! chunked reductions, element-wise updates) are the ones being compared.
//!
//! Terms: PH-05-013

use echo_core::units::{Acceleration, Density, Length, Time, Velocity};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Side, Solver, Walls};

/// Final state of a run: all velocity components and the pressure, as raw bit patterns.
type Snapshot = Vec<u64>;

fn lid_cavity_2d(steps: usize) -> Snapshot {
    let n = 128;
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .expect("valid grid");
    let mut s = Solver::new(grid, Density::new(1.0), KinematicViscosity::new(0.01));
    let mut walls = Walls::stationary();
    walls.set(
        1,
        Side::High,
        [Velocity::new(1.0), Velocity::new(0.0), Velocity::new(0.0)],
    );
    s.set_walls(walls);
    s.set_face_velocity(0, |x| {
        Velocity::new((3.0 * x[0].value()).sin() * x[1].value())
    });
    run_and_capture(&mut s, n, 1, steps)
}

fn pipe_3d(steps: usize) -> Snapshot {
    let n = 32;
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, n],
        [Length::new(h), Length::new(h), Length::new(h)],
        [true, true, true],
    )
    .expect("valid grid");
    let mut s = Solver::new(grid, Density::new(1.0), KinematicViscosity::new(0.1));
    let mut mask = Vec::with_capacity(n * n * n);
    for _k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let x = (i as f64 + 0.5) * h - 0.5;
                let y = (j as f64 + 0.5) * h - 0.5;
                mask.push(x * x + y * y > 0.16);
            }
        }
    }
    s.set_solid(mask).expect("mask");
    s.set_body_acceleration([
        Acceleration::new(0.0),
        Acceleration::new(0.0),
        Acceleration::new(0.1),
    ]);
    run_and_capture(&mut s, n, 3, steps)
}

fn run_and_capture(s: &mut Solver, n: usize, dims: usize, steps: usize) -> Snapshot {
    for _ in 0..steps {
        s.step(Time::new(0.0005)).expect("converges");
    }
    let mut out = Vec::new();
    for c in 0..3 {
        out.extend(s.component_values(c).iter().map(|v| v.to_bits()));
    }
    let cells = if dims == 1 { [n, n, 1] } else { [n, n, n] };
    for k in 0..cells[2] {
        for j in 0..cells[1] {
            for i in 0..cells[0] {
                out.push(s.pressure([i, j, k]).value().to_bits());
            }
        }
    }
    out
}

fn on_threads<F: FnOnce() -> Snapshot + Send>(threads: usize, f: F) -> Snapshot {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool")
        .install(f)
}

#[test]
fn cavity_2d_is_bit_identical_on_1_3_and_8_threads() {
    let reference = on_threads(1, || lid_cavity_2d(10));
    for threads in [3, 8] {
        let other = on_threads(threads, || lid_cavity_2d(10));
        let differing = reference.iter().zip(&other).filter(|(a, b)| a != b).count();
        eprintln!("2-D cavity, {threads} threads: {differing} differing bit patterns");
        assert_eq!(reference, other, "2-D run depends on the thread count");
    }
}

#[test]
fn pipe_3d_is_bit_identical_on_1_3_and_8_threads() {
    let reference = on_threads(1, || pipe_3d(4));
    for threads in [3, 8] {
        let other = on_threads(threads, || pipe_3d(4));
        let differing = reference.iter().zip(&other).filter(|(a, b)| a != b).count();
        eprintln!("3-D pipe, {threads} threads: {differing} differing bit patterns");
        assert_eq!(reference, other, "3-D run depends on the thread count");
    }
}
