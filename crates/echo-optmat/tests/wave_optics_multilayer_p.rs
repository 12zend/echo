//! Volume absorption for p polarization (`echo_optmat::wave_optics::multilayer`).
//!
//! The local intensity is `|E|² = |E_x|² + |E_z|²` with `E_x = B` and, from the
//! transversality condition, `E_z = −N₀ sin θ₀ C / N_j²`. The absorptance
//! `k0 ε'' cos θ0 ∫|E|² dz` (incident `E_x = 1`) is compared with `1 − R − T`, where
//! `R` and `T` come from the matrix code. The `E_z` term must be present for the
//! balance to hold at oblique incidence.

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::units::Length;
use echo_optmat::thinfilm::Polarization;
use echo_optmat::wave_optics::multilayer::{
    Film, Stack, local_intensity_p, respond, tangential_pair,
};

fn len(x: f64) -> Length {
    Length::new(x)
}

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn film(re: f64, im: f64, d: f64) -> Film {
    Film {
        index: c(re, im),
        thickness: len(d),
    }
}

/// Volume absorptance for `pol` (`include_ez` only affects `p`).
fn volume_absorptance(
    stack: &Stack,
    theta: f64,
    lambda: f64,
    pol: Polarization,
    include_ez: bool,
) -> f64 {
    let k0 = 2.0 * PI / lambda;
    let mut total = 0.0;
    for (j, f) in stack.films.iter().enumerate() {
        let d = f.thickness.value();
        let eps_im = -(f.index * f.index).im; // ε'' = −Im(N²) > 0 for absorbing films
        let nodes = 400;
        let h = d / nodes as f64;
        let integrand = |z: f64| {
            let (b, c) = tangential_pair(stack, theta, len(lambda), pol, j, len(z)).unwrap();
            match pol {
                Polarization::S => b.norm_sqr(),
                Polarization::P if include_ez => {
                    local_intensity_p(stack.incident, theta, f.index, b, c)
                }
                Polarization::P => b.norm_sqr(),
            }
        };
        let mut s = integrand(0.0) + integrand(d);
        for i in 1..nodes {
            let w = if i % 2 == 1 { 4.0 } else { 2.0 };
            s += w * integrand(i as f64 * h);
        }
        let int = s * h / 3.0;
        // s: A = k0 ε'' ∫|E|² / cos θ0 with incident |E| = 1.
        // p: A = k0 ε'' cos θ0 ∫|E|² with incident E_x = 1, |E_inc|² = 1/cos²θ0.
        total += match pol {
            Polarization::S => k0 * eps_im * int / theta.cos(),
            Polarization::P => k0 * eps_im * theta.cos() * int,
        };
    }
    total
}

#[test]
fn volume_absorption_equals_one_minus_r_minus_t_for_p_polarization_oblique() {
    let lambda = 600e-9;
    let stack = Stack {
        incident: c(1.0, 0.0),
        films: vec![
            film(2.1, -0.03, 90e-9),
            film(1.45, -0.004, 120e-9),
            film(1.8, -0.02, 60e-9),
        ],
        substrate: c(1.52, -0.005),
    };
    let theta = 0.7;
    let resp = respond(&stack, theta, len(lambda), Polarization::P).unwrap();
    let one_minus = 1.0 - resp.reflectance - resp.transmittance;
    let with_ez = volume_absorptance(&stack, theta, lambda, Polarization::P, true);
    assert!(
        (with_ez - one_minus).abs() < 1e-4,
        "p volume {with_ez} vs 1−R−T {one_minus}"
    );
    // The E_z term is needed at oblique incidence: without it the balance fails.
    let without_ez = volume_absorptance(&stack, theta, lambda, Polarization::P, false);
    assert!(
        (without_ez - one_minus).abs() > 1e-3,
        "E_z term not visible: {without_ez} vs {one_minus}"
    );
}

#[test]
fn p_and_s_volume_absorption_agree_at_normal_incidence() {
    let lambda = 600e-9;
    let stack = Stack {
        incident: c(1.0, 0.0),
        films: vec![film(2.1, -0.03, 90e-9), film(1.45, -0.004, 120e-9)],
        substrate: c(1.52, -0.005),
    };
    let s = volume_absorptance(&stack, 0.0, lambda, Polarization::S, true);
    let p = volume_absorptance(&stack, 0.0, lambda, Polarization::P, true);
    assert!((s - p).abs() < 1e-12, "s {s} vs p {p}");
}

#[test]
fn p_volume_absorption_converges_with_the_number_of_nodes() {
    // Simpson's rule on a smooth integrand: 200 and 800 nodes agree to better than 1e-6.
    let lambda = 600e-9;
    let stack = Stack {
        incident: c(1.0, 0.0),
        films: vec![film(2.0, -0.05, 150e-9)],
        substrate: c(1.5, -0.001),
    };
    let theta = 0.5;
    let d = 150e-9;
    let integrate = |nodes: usize| {
        let h = d / nodes as f64;
        let f = |z: f64| {
            let (b, c) =
                tangential_pair(&stack, theta, len(lambda), Polarization::P, 0, len(z)).unwrap();
            local_intensity_p(stack.incident, theta, stack.films[0].index, b, c)
        };
        let mut s = f(0.0) + f(d);
        for i in 1..nodes {
            let w = if i % 2 == 1 { 4.0 } else { 2.0 };
            s += w * f(i as f64 * h);
        }
        s * h / 3.0
    };
    let coarse = integrate(200);
    let fine = integrate(800);
    assert!(
        ((coarse - fine) / fine).abs() < 1e-6,
        "coarse {coarse} fine {fine}"
    );
}
