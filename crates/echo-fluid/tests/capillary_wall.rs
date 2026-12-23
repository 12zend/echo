//! Wall meniscus: analytic height checked against a direct integration of the 2-D Laplace ODE.
//!
//! Reference (independent of the library's closed form): in units of the capillary
//! length, the profile from the wall obeys `x' = cos psi`, `z' = sin psi`,
//! `psi' = z`, with the wall condition `sin psi_0 = -cos theta`. The decaying
//! solution must reach the bath (`z -> 0`, `psi -> 0`), and only one wall height does.
//!
//! Terms: PH-04-019, PH-04-020

use echo_core::units::{Acceleration, Density, Dimensionless};
use echo_fluid::capillary::{Liquid, SurfaceTension, wall};

/// Classical RK4 for the state `[x, z, psi]`.
fn rk4(f: &dyn Fn(&[f64; 3]) -> [f64; 3], y: [f64; 3], h: f64) -> [f64; 3] {
    let add =
        |a: [f64; 3], b: [f64; 3], c: f64| [a[0] + c * b[0], a[1] + c * b[1], a[2] + c * b[2]];
    let k1 = f(&y);
    let k2 = f(&add(y, k1, 0.5 * h));
    let k3 = f(&add(y, k2, 0.5 * h));
    let k4 = f(&add(y, k3, h));
    [
        y[0] + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        y[1] + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        y[2] + h / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
    ]
}

/// Integrates the unit-capillary-length wall profile to arc length `s_end` from wall height `z0`.
fn integrate_from_wall(z0: f64, theta: f64, s_end: f64) -> [f64; 3] {
    let rhs = |y: &[f64; 3]| [y[2].cos(), y[2].sin(), y[1]];
    // Wall condition: cos psi_0 = sin theta, sin psi_0 = -cos theta.
    let mut y = [0.0, z0, (-theta.cos()).asin()];
    let n = 200_000;
    let h = s_end / n as f64;
    for _ in 0..n {
        y = rk4(&rhs, y, h);
    }
    y
}

#[test]
fn wall_height_is_the_one_selected_by_the_decaying_profile() {
    for &theta_deg in &[20.0_f64, 45.0, 70.0, 100.0, 150.0] {
        let theta = theta_deg.to_radians();
        let h0 = theta.cos().signum() * (2.0 * (1.0 - theta.sin())).sqrt();
        let y = integrate_from_wall(h0, theta, 12.0);
        assert!(
            y[1].abs() < 1e-5,
            "theta {theta_deg}: z far from wall = {}",
            y[1]
        );
        assert!(
            y[2].abs() < 1e-5,
            "theta {theta_deg}: psi far from wall = {}",
            y[2]
        );
        // A 1 % change of the wall height must not decay (the height is selected, not free).
        let y_off = integrate_from_wall(h0 * 1.01, theta, 12.0);
        assert!(
            y_off[1].abs() > 1e-3 || y_off[2].abs() > 1e-3,
            "theta {theta_deg}: a 1 % change of h0 still decays"
        );
    }
}

#[test]
fn wall_height_library_matches_the_analytic_formula() {
    let liquid = Liquid::new(
        SurfaceTension::new(0.0728),
        Density::new(998.0),
        Acceleration::new(9.80665),
    );
    let lc = liquid.capillary_length().value();
    // Water, 20 C: 72.8 mN/m, 998 kg/m^3 (values unverified against the primary source).
    assert!((lc - 2.7e-3).abs() < 0.1e-3, "capillary length {lc}");
    // theta -> 0: h = sqrt(2) l_c.
    let h0 = wall::wall_height(&liquid, Dimensionless::new(1e-9))
        .expect("valid")
        .value();
    assert!((h0 / (2.0_f64.sqrt() * lc) - 1.0).abs() < 1e-6);
    // theta = 90 degrees: flat surface.
    let h90 = wall::wall_height(&liquid, Dimensionless::new(std::f64::consts::FRAC_PI_2))
        .expect("valid")
        .value();
    assert!(h90.abs() < 1e-12 * lc);
    // theta = 120 degrees: depressed meniscus, same magnitude formula.
    let t120 = 120.0_f64.to_radians();
    let h120 = wall::wall_height(&liquid, Dimensionless::new(t120))
        .expect("valid")
        .value();
    assert!(h120 < 0.0);
    assert!((h120 / lc + (2.0 * (1.0 - t120.sin())).sqrt()).abs() < 1e-12);
}
