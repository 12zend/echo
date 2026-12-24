//! Impedance walls in the 2-D staggered FDTD (`waves::fdtd`), normal incidence.
//!
//! A harmonic plane wave is driven through an absorbing left wall (`Z = ρc`)
//! and reflected by a right wall of impedance `Z`. The steady complex amplitude
//! `p̂(x) = F e^{ikx} + B e^{−ikx}` is fitted by least squares. The reflection
//! coefficient at the wall is `R = B e^{−ikx_w} / (F e^{ikx_w})`. Its closed form
//! is `R = (Z − ρc)/(Z + ρc)`, which does not use the solver.
//!
//! The steady state is exact by construction: the grid is chosen so that one
//! period is exactly `N = 100` steps, and the projection runs over whole periods.
//!
//! Terms: PH-17-001, PH-17-003, PH-17-007

use core::f64::consts::PI;

use echo_acoustics::waves::Impedance;
use echo_acoustics::waves::Medium;
use echo_acoustics::waves::fdtd::{Grid2d, Side};
use echo_acoustics::waves::transfer::Complex;
use echo_core::units::{Density, Length, Pressure, Velocity};

const C: f64 = 343.0;
const RHO: f64 = 1.204;

fn air() -> Medium {
    Medium::new(Density::new(RHO), Velocity::new(C))
}

/// Measured complex reflection coefficient of a wall with impedance `z`.
fn measured_reflection(z: f64, steps_per_period: f64) -> Complex {
    let f = 500.0;
    let h = 2.0 * C / (f * steps_per_period);
    let nx = 160usize;
    let omega = 2.0 * PI * f;
    let k = omega / C;
    let mut g = Grid2d::new(nx, 4, Length::new(h), air(), 0.5).unwrap();
    g.set_wall_impedance(Side::Left, Impedance::new(RHO * C));
    g.set_wall_impedance(Side::Right, Impedance::new(z));

    let amp = 1.0;
    // Transient of 20 periods, then 10 whole periods of projection.
    let transient = (20.0 * steps_per_period) as u64;
    let window = (10.0 * steps_per_period) as u64;
    let mut phasor = vec![Complex::new(0.0, 0.0); nx];
    for n in 0..(transient + window) {
        let t = g.time().value();
        g.set_drive(Side::Left, Pressure::new(amp * (omega * t).sin()));
        g.step();
        if n >= transient {
            let t_now = g.time().value();
            let e = Complex::new((omega * t_now).cos(), (omega * t_now).sin());
            for (i, ph) in phasor.iter_mut().enumerate() {
                *ph = *ph + Complex::new(g.pressure(i, 1).value(), 0.0) * e;
            }
        }
    }
    let scale = 2.0 / window as f64;
    let phasor: Vec<Complex> = phasor
        .into_iter()
        .map(|p| p * Complex::new(scale, 0.0))
        .collect();

    // Least-squares fit of p̂ = F e^{ikx} + B e^{−ikx} over all cells.
    let mut m11 = Complex::new(0.0, 0.0);
    let mut m12 = Complex::new(0.0, 0.0);
    let mut m22 = Complex::new(0.0, 0.0);
    let mut r1 = Complex::new(0.0, 0.0);
    let mut r2 = Complex::new(0.0, 0.0);
    for (i, p) in phasor.iter().enumerate() {
        let x = (i as f64 + 0.5) * h;
        let a = Complex::new((k * x).cos(), (k * x).sin());
        let b = Complex::new((k * x).cos(), -(k * x).sin());
        let ac = Complex::new(a.re, -a.im);
        let bc = Complex::new(b.re, -b.im);
        m11 = m11 + ac * a;
        m12 = m12 + ac * b;
        m22 = m22 + bc * b;
        r1 = r1 + ac * *p;
        r2 = r2 + bc * *p;
    }
    // Solve the 2×2 normal equations (m21 = conj(m12) by construction).
    let m21 = Complex::new(m12.re, -m12.im);
    let det = m11 * m22 - m12 * m21;
    let f_amp = (r1 * m22 - m12 * r2) / det;
    let b_amp = (m11 * r2 - m21 * r1) / det;

    let x_w = nx as f64 * h;
    let back = Complex::new((k * x_w).cos(), -(k * x_w).sin());
    let fwd = Complex::new((k * x_w).cos(), (k * x_w).sin());
    (b_amp * back) / (f_amp * fwd)
}

#[test]
fn reflection_matches_the_normal_impedance_formula() {
    let rho_c = RHO * C;
    for ratio in [1.0, 3.0, 0.25] {
        let z = ratio * rho_c;
        let r = measured_reflection(z, 200.0);
        let expected = (z - rho_c) / (z + rho_c);
        eprintln!(
            "Z/ρc = {ratio}: measured R = {:.4} {:+.4}i, expected {expected:.4}",
            r.re, r.im
        );
        // First-order wall error (half-cell offset): the real part is within
        // 0.002, and the imaginary part (a phase error) is about 0.04 at N = 200.
        assert!(
            (r.re - expected).abs() < 0.01,
            "Z/ρc={ratio}: measured {r:?}, expected {expected}"
        );
        assert!(r.im.abs() < 0.05, "Z/ρc={ratio}: imaginary part {}", r.im);
    }
}

#[test]
fn absorbing_wall_reflects_nothing() {
    let r = measured_reflection(RHO * C, 200.0);
    assert!(r.abs() < 0.025, "|R| for Z = ρc is {}", r.abs());
}

#[test]
fn absorbing_wall_error_converges_with_refinement() {
    // The residual reflection of Z = ρc must shrink with the grid, not stay fixed.
    let r50 = measured_reflection(RHO * C, 50.0).abs();
    let r100 = measured_reflection(RHO * C, 100.0).abs();
    let r200 = measured_reflection(RHO * C, 200.0).abs();
    eprintln!("|R| for Z=ρc: N=50 {r50:.5}, N=100 {r100:.5}, N=200 {r200:.5}");
    // Measured order: each halving of h halves the error (first order).
    let order1 = (r100 / r200).log2();
    let order0 = (r50 / r100).log2();
    eprintln!("observed orders: {order0:.2}, {order1:.2}");
    assert!(
        (0.8..1.2).contains(&order1) && (0.8..1.2).contains(&order0),
        "order {order0} {order1}"
    );
}
