//! Tests of the rust-layer growth with oxygen transport limiting the corrosion current
//! (PH-27-017, PH-11-028).
//!
//! The independent 1D reference solves the oxygen diffusion across the rust layer on a
//! grid (finite differences, tridiagonal solve) and integrates the thickness ODE in time
//! on a log-spaced grid with RK4. It does not use the closed forms under test.

use echo_core::units::{Density, Dimensionless, Length, Time};
use echo_everyday::ageing::rust_layer::{
    corrosion_current, reaction_limited_growth_rate, rust_thickness, transport_coefficient,
};
use echo_everyday::ageing::units::{Concentration, CurrentDensity, Diffusivity, MolarMass};

const FARADAY: f64 = 96_485.332_12;
const M_FE: f64 = 0.055_845;
const RHO_FE: f64 = 7874.0;
/// PBR of iron used only as a test input (about 2, unverified value of the card).
const PBR: f64 = 2.0;
const Z: u32 = 4;
const D_O2: f64 = 2.0e-9;
const C_B: f64 = 0.26;
const I_R: f64 = 0.01;

fn params() -> (CurrentDensity, Diffusivity, Concentration) {
    (
        CurrentDensity::new(I_R),
        Diffusivity::new(D_O2),
        Concentration::new(C_B),
    )
}

/// Corrosion current through a layer of thickness `x` from a finite-difference solve of
/// the steady oxygen diffusion. Grid: `n` cells over the layer, c = c_b at the outer
/// surface (node 0), and at the metal (node n) the flux balance
/// `D (c_{n−1} − c_n) / h = g c_n` with `g = i_r / (z F c_b)`, reaction rate `i = i_r c_n / c_b`.
/// Interior nodes satisfy `c_{j−1} − 2 c_j + c_{j+1} = 0`. Solved by the Thomas algorithm.
fn fd_current(x: f64) -> f64 {
    if x <= 0.0 {
        return I_R;
    }
    let n = 60;
    let h = x / n as f64;
    let g = I_R / (f64::from(Z) * FARADAY * C_B);
    let a_coef = D_O2 / h;
    // Unknowns c_1..c_n (index k = j − 1).
    let mut sub = vec![0.0; n];
    let mut diag = vec![0.0; n];
    let mut sup = vec![0.0; n];
    let mut rhs = vec![0.0; n];
    for k in 0..n {
        if k == 0 {
            diag[k] = -2.0;
            sup[k] = 1.0;
            rhs[k] = -C_B; // c_0 = c_b moves to the right-hand side
        } else if k < n - 1 {
            sub[k] = 1.0;
            diag[k] = -2.0;
            sup[k] = 1.0;
        } else {
            sub[k] = a_coef;
            diag[k] = -(a_coef + g);
        }
    }
    // Thomas algorithm.
    for k in 1..n {
        let m = sub[k] / diag[k - 1];
        diag[k] -= m * sup[k - 1];
        rhs[k] -= m * rhs[k - 1];
    }
    let mut c = vec![0.0; n];
    c[n - 1] = rhs[n - 1] / diag[n - 1];
    for k in (0..n - 1).rev() {
        c[k] = (rhs[k] - sup[k] * c[k + 1]) / diag[k];
    }
    I_R * c[n - 1] / C_B
}

/// Time integration of `dx/dt = k_r · i(x) / i_r` with RK4, on a time grid that starts
/// near zero and grows geometrically (factor 1.1), with 10 substeps per interval.
fn numerical_thickness(kr: f64, t_end: f64, char_time: f64) -> f64 {
    let f = |x: f64| kr * fd_current(x) / I_R;
    let mut x = 0.0;
    let mut a = 0.0;
    let mut b = char_time * 1.0e-3;
    loop {
        let end = b.min(t_end);
        let steps = 10;
        let h = (end - a) / steps as f64;
        for _ in 0..steps {
            let k1 = f(x);
            let k2 = f(x + 0.5 * h * k1);
            let k3 = f(x + 0.5 * h * k2);
            let k4 = f(x + h * k3);
            x += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
        a = end;
        if end >= t_end {
            break;
        }
        b *= 1.1;
    }
    x
}

/// The series closed form of the layer current agrees with the finite-difference solve.
#[test]
fn layer_current_matches_finite_difference_solve() {
    let (ir, d, c) = params();
    for x in [1.0e-7, 1.0e-6, 1.0e-5, 5.0e-5] {
        let closed = corrosion_current(ir, Length::new(x), d, c, Z)
            .unwrap()
            .value();
        let fd = fd_current(x);
        assert!(
            ((closed - fd) / fd).abs() < 1e-9,
            "x {x}: closed {closed} fd {fd}"
        );
    }
}

/// Limits of the current: thin layer gives i_r, and thick layers give the diffusion
/// limit `z F D c_b / x`, which falls as 1/x.
#[test]
fn current_limits_are_reaction_and_diffusion_limited() {
    let (ir, d, c) = params();
    let thin = corrosion_current(ir, Length::new(1.0e-15), d, c, Z)
        .unwrap()
        .value();
    assert!(((thin - I_R) / I_R).abs() < 1e-9);
    // The limit needs β x ≫ 1. With bulk-water D, β = 49.8 m⁻¹, so x = 1000 m gives
    // β x = 5e4 and a relative correction of 1/(β x) = 2e-5.
    let x = 1.0e3;
    let thick = corrosion_current(ir, Length::new(x), d, c, Z)
        .unwrap()
        .value();
    let diffusion = f64::from(Z) * FARADAY * D_O2 * C_B / x;
    assert!(
        ((thick - diffusion) / diffusion).abs() < 1e-4,
        "{thick} vs {diffusion}"
    );
}

/// Early-time limit: x ≈ k_r t (reaction-limited). With y = β k_r t = 1e-6 the relative
/// correction of the closed form is −y/2.
#[test]
fn early_limit_is_reaction_limited_linear_growth() {
    let (ir, d, c) = params();
    let kr = reaction_limited_growth_rate(
        ir,
        Dimensionless::new(PBR),
        MolarMass::new(M_FE),
        Density::new(RHO_FE),
        Z,
    )
    .unwrap()
    .value();
    let beta = transport_coefficient(ir, d, c, Z).unwrap();
    let t = 1.0e-6 / (beta * kr);
    let x = rust_thickness(
        ir,
        Dimensionless::new(PBR),
        MolarMass::new(M_FE),
        Density::new(RHO_FE),
        d,
        c,
        Z,
        Time::new(t),
    )
    .unwrap()
    .value();
    assert!(
        ((x / (kr * t)) - (1.0 - 0.5e-6)).abs() < 1e-9,
        "ratio {}",
        x / (kr * t)
    );
}

/// Late-time limit: x ≈ sqrt(2 k_r t / β), so x ∝ √t. With y = 1e8 the ratio of the
/// closed form to the √t law is 1 + 1/(4y) − 1/sqrt(2y), within 1e-4 of 1.
#[test]
fn late_limit_is_square_root_growth() {
    let (ir, d, c) = params();
    let kr = reaction_limited_growth_rate(
        ir,
        Dimensionless::new(PBR),
        MolarMass::new(M_FE),
        Density::new(RHO_FE),
        Z,
    )
    .unwrap()
    .value();
    let beta = transport_coefficient(ir, d, c, Z).unwrap();
    let y = 1.0e8;
    let t = y / (beta * kr);
    let x = rust_thickness(
        ir,
        Dimensionless::new(PBR),
        MolarMass::new(M_FE),
        Density::new(RHO_FE),
        d,
        c,
        Z,
        Time::new(t),
    )
    .unwrap()
    .value();
    let sqrt_law = (2.0 * kr * t / beta).sqrt();
    let ratio = x / sqrt_law;
    assert!((ratio - 1.0).abs() < 1e-4, "ratio {ratio}");
}

/// The closed form agrees with the independent time integration over intermediate and late
/// times (y = β k_r t from 1e-3 to 1e4).
#[test]
fn closed_form_matches_numerical_time_integration() {
    let (ir, d, c) = params();
    let kr = reaction_limited_growth_rate(
        ir,
        Dimensionless::new(PBR),
        MolarMass::new(M_FE),
        Density::new(RHO_FE),
        Z,
    )
    .unwrap()
    .value();
    let beta = transport_coefficient(ir, d, c, Z).unwrap();
    let char_time = 1.0 / (beta * kr);
    for y in [1.0e-3, 1.0, 1.0e2, 1.0e4] {
        let t = y * char_time;
        let closed = rust_thickness(
            ir,
            Dimensionless::new(PBR),
            MolarMass::new(M_FE),
            Density::new(RHO_FE),
            d,
            c,
            Z,
            Time::new(t),
        )
        .unwrap()
        .value();
        let numerical = numerical_thickness(kr, t, char_time);
        assert!(
            ((closed - numerical) / closed).abs() < 1e-6,
            "y {y}: closed {closed} numerical {numerical}"
        );
    }
}

/// Invalid inputs are reported.
#[test]
fn invalid_inputs_return_errors() {
    let (ir, d, c) = params();
    assert!(corrosion_current(ir, Length::new(-1.0), d, c, Z).is_err());
    assert!(transport_coefficient(ir, d, c, 0).is_err());
    assert!(
        rust_thickness(
            ir,
            Dimensionless::new(0.0),
            MolarMass::new(M_FE),
            Density::new(RHO_FE),
            d,
            c,
            Z,
            Time::new(1.0),
        )
        .is_err()
    );
}
