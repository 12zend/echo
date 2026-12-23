//! Axis permutation in three dimensions: a lid-driven cube and the same problem with the axes
//! cyclically relabelled (x → y → z → x) must give the same flow under the relabelling.
//!
//! A: lid on the upper y wall moving in +x.  B: lid on the upper z wall moving in +y.
//! Under the relabelling σ(0) = 1, σ(1) = 2, σ(2) = 0, component c of A at index p equals
//! component σ(c) of B at index q with q[σ(a)] = p[a].
//!
//! Terms: PH-05-013, PH-05-027

use echo_core::units::{Density, Length, Time, Velocity};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Side, Solver, Walls};

const SIGMA: [usize; 3] = [1, 2, 0];

fn cube(n: usize, lid_axis: usize, lid_dir: usize) -> Solver {
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, n],
        [Length::new(h), Length::new(h), Length::new(h)],
        [false, false, false],
    )
    .expect("valid grid");
    let mut s = Solver::new(grid, Density::new(1.0), KinematicViscosity::new(0.01));
    let mut walls = Walls::stationary();
    let mut v = [Velocity::new(0.0); 3];
    v[lid_dir] = Velocity::new(1.0);
    walls.set(lid_axis, Side::High, v);
    s.set_walls(walls);
    s
}

#[test]
fn cube_lid_flow_is_invariant_under_cyclic_relabelling_of_the_axes() {
    let n = 12;
    let mut a = cube(n, 1, 0);
    let mut b = cube(n, SIGMA[1], SIGMA[0]);
    for _ in 0..100 {
        a.step(Time::new(0.002)).expect("converges");
        b.step(Time::new(0.002)).expect("converges");
    }
    let mut worst = 0.0_f64;
    let mut compared = 0usize;
    let na = a.grid().cells_per_axis();
    for c in 0..3 {
        let mut dims = na;
        dims[c] += 1; // non-periodic: n + 1 faces normal to c
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let p = [i, j, k];
                    // q[σ(a)] = p[a]
                    let mut q = [0usize; 3];
                    for (axis, &pa) in p.iter().enumerate() {
                        q[SIGMA[axis]] = pa;
                    }
                    let va = a.face_velocity(c, p).value();
                    let vb = b.face_velocity(SIGMA[c], q).value();
                    worst = worst.max((va - vb).abs());
                    compared += 1;
                }
            }
        }
    }
    eprintln!("cube axis relabelling: {compared} faces compared, worst difference {worst:.3e}");
    assert!(worst < 1e-10, "axis relabelling changes the flow: {worst}");
}
