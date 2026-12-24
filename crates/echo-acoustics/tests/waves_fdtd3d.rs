//! 3-D staggered FDTD in a rigid rectangular box (`waves::fdtd3d`).
//!
//! The initial pressure `cos(πx/Lx) cos(πy/Ly)` is an exact eigenmode of a
//! rigid box (mode (1,1,0)), with frequency `f = (c/2) √(1/Lx² + 1/Ly²)`. That
//! frequency is the independent reference. The period is measured from zero
//! crossings of the pressure at a probe, and the error must fall as `h²`.
//!
//! Box: Lx = 1 m, Ly = 0.625 m, Lz = 0.5 m (not a cube, so no degeneracy).
//!
//! Terms: PH-17-001, PH-17-004

use core::f64::consts::PI;

use echo_acoustics::waves::Medium;
use echo_acoustics::waves::fdtd3d::Grid3d;
use echo_core::units::{Density, Length, Pressure, Velocity};

const C: f64 = 343.0;

/// Relative error of the measured period of mode (1,1,0) on an `n`-cell grid.
fn period_error(n: usize) -> f64 {
    let lx = 1.0;
    let h = lx / n as f64;
    let (nx, ny, nz) = (
        n,
        (0.625 * n as f64).round() as usize,
        (0.5 * n as f64).round() as usize,
    );
    let ly = ny as f64 * h;
    let medium = Medium::new(Density::new(1.204), Velocity::new(C));
    let mut g = Grid3d::new((nx, ny, nz), Length::new(h), medium, 0.5).unwrap();
    g.set_initial_pressure(|x, y, _z| {
        Pressure::new((PI * x.value() / lx).cos() * (PI * y.value() / ly).cos())
    });
    let f_exact = 0.5 * C * (1.0 / (lx * lx) + 1.0 / (ly * ly)).sqrt();
    let t_exact = 1.0 / f_exact;

    let probe = (nx / 4, ny / 4, nz / 2);
    let mut prev = g.pressure(probe.0, probe.1, probe.2).value();
    let mut t_prev = 0.0;
    let mut crossings = Vec::new();
    let max_half_periods = 20;
    let mut steps = 0u64;
    while crossings.len() < max_half_periods + 1 {
        g.step();
        steps += 1;
        assert!(steps < 2_000_000, "too few zero crossings");
        let now = g.pressure(probe.0, probe.1, probe.2).value();
        let t_now = g.time().value();
        if prev * now < 0.0 {
            let frac = prev / (prev - now);
            crossings.push(t_prev + frac * (t_now - t_prev));
        }
        prev = now;
        t_prev = t_now;
    }
    let m = crossings.len() - 1;
    let t_num = 2.0 * (crossings[m] - crossings[0]) / m as f64;
    (t_num - t_exact).abs() / t_exact
}

#[test]
fn box_mode_frequency_converges_second_order() {
    let mut errors = Vec::new();
    for n in [16usize, 32, 64] {
        errors.push(period_error(n));
    }
    eprintln!("3-D mode (1,1,0) relative period errors for n=16,32,64: {errors:?}");
    for w in errors.windows(2) {
        let ratio = w[0] / w[1];
        assert!(
            (3.5..4.5).contains(&ratio),
            "error ratio {ratio} is not second order; errors {errors:?}"
        );
    }
    assert!(errors[2] < 1e-3, "finest error {}", errors[2]);
}
