//! Verification of the infinite strike-slip fault (screw dislocation) surface displacement and
//! its finite-difference half-space solution (T-0284).
//!
//! Expected values:
//! - `u(x) = (b / pi) atan(x / d)`; at `x = d` this is exactly `b / 4` and at
//!   `x = sqrt(3) d` exactly `b / 3` (independent exact trigonometric values);
//! - far-field offset `b/2 - (-b/2) = b`;
//! - the finite-difference rule is compared with the analytic `atan` profile (not with itself);
//!   the residual of Laplace's equation and convergence under grid refinement are measured.
//!
//! Terms: PH-13-004, PH-13-005

use echo_core::units::Length;
use echo_geo::seismic::fault::{
    StaticFaultGrid, StrikeSlipFault, strike_slip_surface_displacement,
};

fn rel_err(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs().max(1e-30)
}

#[test]
fn screw_dislocation_surface_is_arctan_with_exact_special_values() {
    let d = 1000.0;
    let b = 2.0;
    let fault = StrikeSlipFault::new(Length::new(d), Length::new(b)).unwrap();

    // x = d: atan(1) = pi/4 -> b/4.
    let u_d = fault.surface_displacement(Length::new(d)).unwrap().value();
    assert!(rel_err(u_d, b / 4.0) < 1e-14);
    // x = sqrt(3) d: atan(sqrt(3)) = pi/3 -> b/3.
    let u_s3 = fault
        .surface_displacement(Length::new(d * 3.0_f64.sqrt()))
        .unwrap()
        .value();
    assert!(rel_err(u_s3, b / 3.0) < 1e-14);
    // Odd symmetry and free-function agreement.
    for &x in &[-2500.0, -1000.0, -300.0, 300.0, 1000.0, 2500.0] {
        let want = b / std::f64::consts::PI * (x / d).atan();
        let got = strike_slip_surface_displacement(Length::new(x), Length::new(d), Length::new(b))
            .unwrap()
            .value();
        assert!(rel_err(got, want) < 1e-14, "x={x}");
        let got2 = fault.surface_displacement(Length::new(x)).unwrap().value();
        assert!(rel_err(got2, want) < 1e-14);
        let got3 = fault
            .displacement(Length::new(x), Length::new(0.0))
            .unwrap()
            .value();
        assert!(rel_err(got3, want) < 1e-14);
    }
    let ul = fault
        .surface_displacement(Length::new(-1.0e12))
        .unwrap()
        .value();
    let ur = fault
        .surface_displacement(Length::new(1.0e12))
        .unwrap()
        .value();
    assert!((ur - ul - b).abs() < 1e-6);
    assert!((ur - b / 2.0).abs() < 1e-6);

    // Infinite-medium screw dislocation: the surface value is half the half-space value
    // because the image dislocation doubles it.
    let x = 0.7 * d;
    let inf = fault
        .infinite_medium_displacement(Length::new(x), Length::new(0.0))
        .unwrap()
        .value();
    let half = fault.surface_displacement(Length::new(x)).unwrap().value();
    assert!(rel_err(2.0 * inf, half) < 1e-14);

    // Slip jump across the fault below its top: u(0+, z>d) - u(0-, z>d) = b.
    let z = 2.0 * d;
    let eps = 1.0e-9;
    let up = fault
        .displacement(Length::new(eps), Length::new(z))
        .unwrap()
        .value();
    let um = fault
        .displacement(Length::new(-eps), Length::new(z))
        .unwrap()
        .value();
    assert!((up - um - b).abs() < 1e-6, "jump {} vs {b}", up - um);

    // Above the fault top there is no jump (continuity through x = 0).
    let z_above = 0.5 * d;
    let up_a = fault
        .displacement(Length::new(eps), Length::new(z_above))
        .unwrap()
        .value();
    let um_a = fault
        .displacement(Length::new(-eps), Length::new(z_above))
        .unwrap()
        .value();
    assert!((up_a - um_a).abs() < 1e-6);

    // Free-surface condition du/dz = 0 at z = 0 (finite difference of the analytic field).
    let h = 1.0e-3 * d;
    let du_dz = (fault
        .displacement(Length::new(x), Length::new(h))
        .unwrap()
        .value()
        - fault
            .displacement(Length::new(x), Length::new(0.0))
            .unwrap()
            .value())
        / h;
    assert!(du_dz.abs() < 1e-6, "du/dz at surface = {du_dz}");

    assert!(
        fault
            .displacement(Length::new(x), Length::new(-1.0))
            .is_err()
    );
    assert!(StrikeSlipFault::new(Length::new(0.0), Length::new(1.0)).is_err());
}

fn surface_error(grid: &StaticFaultGrid, depth: f64, slip: f64) -> (f64, f64) {
    let xs = grid.x_coordinates();
    let us = grid.surface_displacement();
    let mut max_abs = 0.0_f64;
    let mut l2 = 0.0_f64;
    let mut count = 0usize;
    for (x, u) in xs.iter().zip(us.iter()) {
        let xv = x.value();
        // Skip the fault tip at x = 0 (x = 0 is the fixed discontinuity boundary).
        if xv < 1e-9 {
            continue;
        }
        let want = slip / std::f64::consts::PI * (xv / depth).atan();
        let e = u.value() - want;
        max_abs = max_abs.max(e.abs());
        l2 += e * e;
        count += 1;
    }
    (max_abs, (l2 / count as f64).sqrt())
}

#[test]
fn finite_difference_half_space_matches_the_arctan_profile_and_converges() {
    let depth = 1000.0;
    let slip = 1.0;
    let extent_x = 5000.0;
    let extent_z = 4000.0;
    let mut errors = Vec::new();
    for &n in &[61usize, 121] {
        let mut grid = StaticFaultGrid::new(
            n,
            n,
            Length::new(extent_x),
            Length::new(extent_z),
            Length::new(depth),
            Length::new(slip),
        )
        .unwrap();
        let iters = grid.solve(1.9, 1e-10, 200_000).unwrap();
        let (max_abs, rms) = surface_error(&grid, depth, slip);
        println!(
            "n={n} h={:.2} iters={iters} max_abs={max_abs:e} rms={rms:e}",
            grid.dx().value()
        );
        errors.push((max_abs, rms));
        // At the fault location x = d the surface displacement is b/4 = 0.25.
        // Find the column nearest x = depth.
        let xs = grid.x_coordinates();
        let best = xs
            .iter()
            .enumerate()
            .min_by(|a, b| {
                (a.1.value() - depth)
                    .abs()
                    .partial_cmp(&(b.1.value() - depth).abs())
                    .unwrap()
            })
            .unwrap()
            .0;
        let u_near = grid.displacement(best, 0).value();
        let want_near = slip / std::f64::consts::PI * (xs[best].value() / depth).atan();
        assert!(
            (u_near - want_near).abs() < 0.02,
            "u near d: {u_near} vs {want_near}"
        );
    }
    let (m1, r1) = errors[0];
    let (m2, r2) = errors[1];
    // Refinement must reduce the error substantially and the RMS error should be small
    // compared with the far-field slip.
    assert!(m2 < m1, "max error did not decrease: {m1} -> {m2}");
    assert!(r2 < r1);
    assert!(m2 < 0.02 * slip, "max surface error {m2}");
    assert!(r2 < 0.005 * slip, "rms surface error {r2}");
    let order = (m1 / m2).log2();
    println!(
        "refinement order max={order:.3} rms={:.3}",
        (r1 / r2).log2()
    );
    assert!(order > 0.8, "order {order}");
}

// The fault struct is also usable through its public fields.
#[test]
fn strike_slip_fault_struct_fields_match_free_function() {
    let f = StrikeSlipFault {
        depth: Length::new(800.0),
        slip: Length::new(-0.5),
    };
    let x = 400.0;
    let surface = f.surface_displacement(Length::new(x)).unwrap().value();
    let want = -0.5 / std::f64::consts::PI * (x / 800.0).atan();
    assert!(rel_err(surface, want) < 1e-14);
    assert!(
        rel_err(
            f.displacement(Length::new(x), Length::new(0.0))
                .unwrap()
                .value(),
            want
        ) < 1e-14
    );
}
