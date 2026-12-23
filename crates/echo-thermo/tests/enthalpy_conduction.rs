//! Single-phase conduction of the enthalpy solver against independent analytic solutions.
//!
//! Terms: PH-06-002, PH-06-005
//!
//! Each case has no latent heat (L = 0), so the enthalpy solver reduces to plain
//! implicit conduction. The analytic solutions are:
//! - semi-infinite bar with a fixed surface temperature (complementary error function),
//! - sphere and cylinder with a fixed surface temperature (Fourier series in r),
//! - steady two-material slab with a 100:1 conductivity contrast (piecewise linear).

mod common;

use std::f64::consts::PI;

use common::material::material;
use common::{bessel_j0, bessel_j1, erfc, j0_zeros};
use echo_core::units::{Length, Temperature, Time};
use echo_thermo::enthalpy::{Boundary, EnthalpySolver, Mesh};

/// Constant single-phase material: ρ = 1000, cp = 1000, k = 1 (α = 1e-6 m²/s). Melting at 0 K.
fn conductor() -> echo_thermo::enthalpy::ConstantMaterial {
    material(1000.0, 1000.0, 1000.0, 1.0, 1.0, 0.0, 0.0)
}

fn run_steps(solver: &mut EnthalpySolver, dt: f64, steps: usize) {
    for _ in 0..steps {
        solver.step(Time::new(dt)).expect("step converges");
    }
}

fn kelvin(t: Vec<Temperature>) -> Vec<f64> {
    t.into_iter().map(|x| x.value()).collect()
}

const SIDE_INSULATED: [Boundary; 6] = [Boundary::Insulated; 6];

/// Semi-infinite bar: T(x,t) = T0 + (Tb − T0) erfc(x / (2√(αt))).
#[test]
fn semi_infinite_bar_matches_erfc_solution() {
    let (t0, tb) = (300.0, 350.0);
    let alpha = 1.0 * 1.0 / (1000.0 * 1000.0); // k / (ρ cp)
    let t_end = 200.0;
    let length = 0.2;
    let mut errors = Vec::new();
    for &n in &[100usize, 200, 400] {
        let h = length / n as f64;
        let mut sides = SIDE_INSULATED;
        sides[0] = Boundary::Temperature(Temperature::new(tb));
        let mesh = Mesh::cartesian([n, 1, 1], Length::new(h), sides);
        let initial = vec![Temperature::new(t0); n];
        let mut solver = EnthalpySolver::new(mesh, &[conductor()], &vec![0; n], &initial).unwrap();
        // Backward Euler is first order in time, so use fine steps to isolate the spatial error.
        let steps = 8000;
        run_steps(&mut solver, t_end / steps as f64, steps);
        let numeric = kelvin(solver.temperatures());
        let max_err = (0..n)
            .map(|i| {
                let x = (i as f64 + 0.5) * h;
                let exact = t0 + (tb - t0) * erfc(x / (2.0 * (alpha * t_end).sqrt()));
                (numeric[i] - exact).abs()
            })
            .fold(0.0, f64::max);
        eprintln!("erfc bar: N = {n:4}, max |T − T_exact| = {max_err:.3e} K");
        errors.push(max_err);
    }
    // Spatial convergence is second order at most. Check the errors shrink as the grid is refined.
    assert!(
        errors[2] < errors[1] && errors[1] < errors[0],
        "errors must shrink: {errors:?}"
    );
    assert!(errors[2] < 5e-3, "finest grid error {:e} K", errors[2]);
}

/// Sphere with fixed surface temperature: T(r,t) = Tb + (T0 − Tb) Σ (−1)^(n+1)·(2R/(π r n)) sin(nπr/R) exp(−n²π²αt/R²).
#[test]
fn sphere_matches_fourier_series() {
    let (t0, tb) = (300.0, 350.0);
    let radius = 0.05;
    let alpha = 1e-6;
    let t_end = 0.05 * radius * radius / alpha; // κt/R² = 0.05
    let series = |r: f64| {
        let mut s = 0.0;
        for n in 1..=60 {
            let nf = n as f64;
            let sign = if n % 2 == 1 { 1.0 } else { -1.0 };
            s += sign / nf
                * (2.0 * radius / (PI * r))
                * (nf * PI * r / radius).sin()
                * (-nf * nf * PI * PI * alpha * t_end / (radius * radius)).exp();
        }
        tb + (t0 - tb) * s
    };
    // Sanity check of the series itself at t = 0: the sum must be 1 for any 0 < r < R.
    let at_zero: f64 = (1..=20_000)
        .map(|n| {
            let nf = n as f64;
            let sign = if n % 2 == 1 { 1.0 } else { -1.0 };
            sign / nf * (2.0 * radius / (PI * 0.3 * radius)) * (nf * PI * 0.3).sin()
        })
        .sum();
    assert!(
        (at_zero - 1.0).abs() < 1e-4,
        "series at t = 0 gives {at_zero}, expected 1"
    );

    let mut errors = Vec::new();
    for &n in &[50usize, 100, 200] {
        let mesh = Mesh::sphere(
            n,
            Length::new(radius),
            Boundary::Temperature(Temperature::new(tb)),
        );
        let initial = vec![Temperature::new(t0); n];
        let mut solver = EnthalpySolver::new(mesh, &[conductor()], &vec![0; n], &initial).unwrap();
        // Time error is first order and dominates the centre cell, so use many steps.
        let steps = 32_000;
        run_steps(&mut solver, t_end / steps as f64, steps);
        let numeric = kelvin(solver.temperatures());
        let max_err = (0..n)
            .map(|i| {
                let r = (i as f64 + 0.5) * radius / n as f64;
                (numeric[i] - series(r)).abs()
            })
            .fold(0.0, f64::max);
        eprintln!("sphere: N = {n:4}, max |T − T_exact| = {max_err:.3e} K");
        errors.push(max_err);
    }
    assert!(
        errors[2] < errors[1] && errors[1] < errors[0],
        "errors must shrink: {errors:?}"
    );
    assert!(errors[2] < 2e-3, "finest grid error {:e} K", errors[2]);
}

/// Cylinder with fixed surface temperature: T = Tb + (T0 − Tb) Σ 2/(α_n J1(α_n)) J0(α_n r/R) exp(−α_n² κt/R²),
/// where α_n are the zeros of J0.
#[test]
fn cylinder_matches_bessel_series() {
    let (t0, tb) = (300.0, 350.0);
    let radius = 0.05;
    let alpha = 1e-6;
    let t_end = 0.05 * radius * radius / alpha;
    let zeros = j0_zeros(8);
    assert!(
        (zeros[0] - 2.404_825_557_695_773).abs() < 1e-8,
        "first zero of J0 is {}",
        zeros[0]
    );
    let series = |r: f64| {
        let mut s = 0.0;
        for &a in &zeros {
            s += 2.0 / (a * bessel_j1(a))
                * bessel_j0(a * r / radius)
                * (-a * a * alpha * t_end / (radius * radius)).exp();
        }
        tb + (t0 - tb) * s
    };

    let mut errors = Vec::new();
    for &n in &[50usize, 100, 200] {
        let mesh = Mesh::cylinder(
            n,
            Length::new(radius),
            Length::new(1.0),
            Boundary::Temperature(Temperature::new(tb)),
        );
        let initial = vec![Temperature::new(t0); n];
        let mut solver = EnthalpySolver::new(mesh, &[conductor()], &vec![0; n], &initial).unwrap();
        let steps = 32_000;
        run_steps(&mut solver, t_end / steps as f64, steps);
        let numeric = kelvin(solver.temperatures());
        let max_err = (0..n)
            .map(|i| {
                let r = (i as f64 + 0.5) * radius / n as f64;
                (numeric[i] - series(r)).abs()
            })
            .fold(0.0, f64::max);
        eprintln!("cylinder: N = {n:4}, max |T − T_exact| = {max_err:.3e} K");
        errors.push(max_err);
    }
    assert!(
        errors[2] < errors[1] && errors[1] < errors[0],
        "errors must shrink: {errors:?}"
    );
    assert!(errors[2] < 2e-3, "finest grid error {:e} K", errors[2]);
}

/// Steady slab with two materials (k ratio 100), Dirichlet ends. The exact profile is piecewise linear
/// with flux continuity, and the interface temperature is set by the series resistance.
///
/// Terms: PH-06-002
#[test]
fn steady_interface_with_100_to_1_conductivity() {
    let (t_left, t_right) = (300.0, 400.0);
    let n = 40;
    let h = 0.2 / n as f64;
    let (k_a, k_b) = (100.0, 1.0);
    let split = n / 2; // cells 0..split are material A (k = 100), the rest are material B (k = 1)
    let l_a = split as f64 * h;
    let l_b = (n - split) as f64 * h;
    let flux = (t_right - t_left) / (l_a / k_a + l_b / k_b);
    let t_interface = t_left + flux * l_a / k_a;

    let mut sides = SIDE_INSULATED;
    sides[0] = Boundary::Temperature(Temperature::new(t_left));
    sides[1] = Boundary::Temperature(Temperature::new(t_right));
    let mesh = Mesh::cartesian([n, 1, 1], Length::new(h), sides);
    let mats = [
        material(1000.0, 1000.0, 1000.0, k_a, k_a, 0.0, 0.0),
        material(1000.0, 1000.0, 1000.0, k_b, k_b, 0.0, 0.0),
    ];
    let cell_material: Vec<usize> = (0..n).map(|i| if i < split { 0 } else { 1 }).collect();
    let initial = vec![Temperature::new(t_left); n];
    let mut solver = EnthalpySolver::new(mesh, &mats, &cell_material, &initial).unwrap();
    // A large step drives the transient out in a few implicit steps.
    run_steps(&mut solver, 1e9, 12);
    let numeric = kelvin(solver.temperatures());
    let max_err = (0..n)
        .map(|i| {
            let x = (i as f64 + 0.5) * h;
            let exact = if i < split {
                t_left + flux * x / k_a
            } else {
                t_interface + flux * (x - l_a) / k_b
            };
            (numeric[i] - exact).abs()
        })
        .fold(0.0, f64::max);
    let relative = max_err / (t_right - t_left);
    eprintln!(
        "steady interface (k ratio 100): max |T − T_exact| = {max_err:.3e} K, relative {relative:.3e}"
    );
    assert!(relative < 1e-9, "relative error {relative:e} exceeds 1e-9");
}
