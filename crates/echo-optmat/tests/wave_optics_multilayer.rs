//! Tests for the characteristic-matrix multilayer code
//! (`echo_optmat::wave_optics::multilayer`).
//!
//! Independent references:
//! - the Rouard multiple-reflection recursion (a different algorithm from the matrix product),
//! - the closed-form Brewster angle and the bare-interface reflectance at Brewster,
//! - the closed-form quarter-wave single-film reflectance,
//! - the volume absorption `∫ k0 ε'' |E|² dz / cos θ0` (s polarization), which uses the
//!   field inside each film and not the flux difference,
//! - the decay of a frustrated-TIR gap, `T ∝ exp(−2 d / d_p)`.

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::units::Length;
use echo_optmat::thinfilm::{Layer, Polarization, Stack as ThinStack, response as thin_response};
use echo_optmat::wave_optics::WaveError;
use echo_optmat::wave_optics::multilayer::{
    Film, Stack, penetration_depth, periodic_stack, quarter_wave_thickness, respond,
    tangential_field, with_thickness_variation,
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

/// Stack with one film, all indices real except the ones given.
fn one_film(incident: f64, nf: Complex64, d: f64, substrate: f64) -> Stack {
    Stack {
        incident: c(incident, 0.0),
        films: vec![Film {
            index: nf,
            thickness: len(d),
        }],
        substrate: c(substrate, 0.0),
    }
}

/// Independent reference: Rouard's recursion for the reflectance, built from the
/// interface coefficients and the film phases `e^{2iδ}`.
fn rouard_reflectance(stack: &Stack, theta: f64, lambda: f64, pol: Polarization) -> f64 {
    let n_films = stack.films.len();
    let invariant = stack.incident * Complex64::real(theta.sin());
    // Snell-branch cosine, same convention as the matrix code.
    let cos_of = |index: Complex64| {
        let ratio = invariant / index;
        let cand = (Complex64::ONE - ratio * ratio).sqrt();
        if (index * cand).im <= 0.0 {
            cand
        } else {
            -cand
        }
    };
    let admit = |index: Complex64, cos: Complex64| match pol {
        Polarization::S => index * cos,
        Polarization::P => index / cos,
    };
    let k0 = 2.0 * PI / lambda;
    // Y[0] incident, Y[m] film m (1-based), Y[n+1] substrate.
    let mut y = vec![admit(stack.incident, cos_of(stack.incident))];
    for f in &stack.films {
        y.push(admit(f.index, cos_of(f.index)));
    }
    y.push(admit(stack.substrate, cos_of(stack.substrate)));
    let refl = |a: Complex64, b: Complex64| (a - b) / (a + b);

    let mut g = refl(y[n_films], y[n_films + 1]);
    for m in (1..=n_films).rev() {
        let f = stack.films[m - 1];
        let cos = cos_of(f.index);
        let delta = f.index * cos * Complex64::real(k0 * f.thickness.value());
        // Round trip e^{−2iδ}: time convention exp(+iωt) with N = n − ik (see the module docs of
        // `multilayer`). Using e^{+2iδ} here would pair it with exp(−iωt) and the wrong loss sign.
        let phase = Complex64::new(2.0 * delta.im, -2.0 * delta.re).exp();
        let gp = g * phase;
        let r = refl(y[m - 1], y[m]);
        g = (r + gp) / (Complex64::ONE + r * gp);
    }
    g.norm_sqr()
}

#[test]
fn one_film_matches_the_existing_thin_film_code_for_s_and_p() {
    // The new matrix code and `thinfilm::response` must agree for a single film,
    // absorbing or not, at several angles, for both polarizations.
    let lambda = 550e-9;
    let cases = [
        (c(1.0, 0.0), c(1.38, 0.0), 100e-9, c(1.52, 0.0)),
        (c(1.0, 0.0), c(2.1, -0.05), 80e-9, c(1.52, 0.0)),
        (c(1.2, 0.0), c(1.8, -0.2), 140e-9, c(2.4, -0.3)),
    ];
    for (n0, nf, d, ns) in cases {
        for &pol in &[Polarization::S, Polarization::P] {
            for &theta in &[0.0, 0.4, 0.9] {
                let mine = Stack {
                    incident: n0,
                    films: vec![Film {
                        index: nf,
                        thickness: len(d),
                    }],
                    substrate: ns,
                };
                let theirs = ThinStack {
                    incident: n0,
                    layers: vec![Layer {
                        index: nf,
                        thickness: len(d),
                    }],
                    substrate: ns,
                };
                let a = respond(&mine, theta, len(lambda), pol).unwrap();
                let b = thin_response(&theirs, theta, len(lambda), pol).unwrap();
                assert!(
                    (a.reflectance - b.reflectance).abs() < 1e-12,
                    "R {pol:?} {theta}"
                );
                assert!(
                    (a.transmittance - b.transmittance).abs() < 1e-12,
                    "T {pol:?} {theta}"
                );
                assert!(
                    (a.absorptance - b.absorptance).abs() < 1e-12,
                    "A {pol:?} {theta}"
                );
            }
        }
    }
}

#[test]
fn multilayer_reflectance_matches_rouard_recursion_for_s_and_p_oblique_absorbing() {
    let lambda = 600e-9;
    let stack = Stack {
        incident: c(1.0, 0.0),
        films: vec![
            film(2.3, -0.01, 70e-9),
            film(1.38, -0.002, 110e-9),
            film(1.9, -0.05, 45e-9),
            film(1.46, 0.0, 300e-9),
        ],
        substrate: c(1.52, -0.001),
    };
    for &pol in &[Polarization::S, Polarization::P] {
        for &theta in &[0.0, 0.3, 0.8, 1.1] {
            let mine = respond(&stack, theta, len(lambda), pol)
                .unwrap()
                .reflectance;
            let reference = rouard_reflectance(&stack, theta, lambda, pol);
            assert!(
                (mine - reference).abs() < 1e-10,
                "{pol:?} θ={theta}: matrix {mine} vs Rouard {reference}"
            );
        }
    }
}

#[test]
fn volume_absorption_equals_one_minus_r_minus_t_for_s_polarization_oblique() {
    // A_vol = Σ_j ∫ k0 ε'' |E(z)|² dz / cos θ0, with ε'' = −Im(N²) and |E| = |B| for s polarization.
    let lambda = 600e-9;
    let k0 = 2.0 * PI / lambda;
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
    let resp = respond(&stack, theta, len(lambda), Polarization::S).unwrap();
    let mut total = 0.0;
    for (j, f) in stack.films.iter().enumerate() {
        let d = f.thickness.value();
        let eps_im = -(f.index * f.index).im; // ε'' = −Im(N²)
        // Simpson rule with `nodes` intervals.
        let nodes = 400;
        let h = d / nodes as f64;
        let integrand = |z: f64| {
            let e =
                tangential_field(&stack, theta, len(lambda), Polarization::S, j, len(z)).unwrap();
            e.norm_sqr()
        };
        let mut s = integrand(0.0) + integrand(d);
        for i in 1..nodes {
            let w = if i % 2 == 1 { 4.0 } else { 2.0 };
            s += w * integrand(i as f64 * h);
        }
        let int = s * h / 3.0;
        total += k0 * eps_im * int / theta.cos();
    }
    let one_minus = 1.0 - resp.reflectance - resp.transmittance;
    assert!(total > 0.0);
    assert!(
        (total - one_minus).abs() < 1e-4,
        "volume {total} vs 1−R−T {one_minus}"
    );
    // And the flux-difference absorptance agrees with the same balance.
    assert!((resp.absorptance - one_minus).abs() < 1e-12);
}

#[test]
fn volume_integral_converges_with_the_number_of_nodes() {
    // The same integral with 100 and 800 nodes must agree closely (Simpson is O(h⁴)).
    let lambda = 600e-9;
    let stack = one_film(1.0, c(2.0, -0.05), 150e-9, 1.5);
    let theta = 0.5;
    let d = 150e-9;
    let integrate = |nodes: usize| {
        let h = d / nodes as f64;
        let f = |z: f64| {
            tangential_field(&stack, theta, len(lambda), Polarization::S, 0, len(z))
                .unwrap()
                .norm_sqr()
        };
        let mut s = f(0.0) + f(d);
        for i in 1..nodes {
            let w = if i % 2 == 1 { 4.0 } else { 2.0 };
            s += w * f(i as f64 * h);
        }
        s * h / 3.0
    };
    let coarse = integrate(100);
    let fine = integrate(800);
    assert!(
        ((coarse - fine) / fine).abs() < 1e-6,
        "coarse {coarse} fine {fine}"
    );
}

#[test]
fn lossless_stack_has_no_absorption_in_any_film() {
    let stack = Stack {
        incident: c(1.0, 0.0),
        films: vec![
            film(2.3, 0.0, 60e-9),
            film(1.38, 0.0, 95e-9),
            film(2.3, 0.0, 60e-9),
        ],
        substrate: c(1.52, 0.0),
    };
    for &pol in &[Polarization::S, Polarization::P] {
        let r = respond(&stack, 0.6, len(500e-9), pol).unwrap();
        for a in &r.film_absorptance {
            assert!(a.abs() < 1e-12, "lossless film absorbs {a}");
        }
        assert!(r.absorptance.abs() < 1e-12);
        assert!((r.reflectance + r.transmittance - 1.0).abs() < 1e-12);
    }
}

#[test]
fn absorbing_films_have_nonnegative_absorptance() {
    let stack = Stack {
        incident: c(1.0, 0.0),
        films: vec![film(1.9, -0.2, 80e-9), film(1.4, -0.001, 80e-9)],
        substrate: c(1.52, -0.01),
    };
    for &pol in &[Polarization::S, Polarization::P] {
        let r = respond(&stack, 0.9, len(520e-9), pol).unwrap();
        for a in &r.film_absorptance {
            assert!(*a >= -1e-12, "negative absorptance {a}");
        }
        assert!(
            r.film_absorptance[0] > 1e-3,
            "strongly absorbing film must absorb"
        );
    }
}

#[test]
fn brewster_angle_gives_zero_p_reflectance_and_closed_form_s_reflectance() {
    let n1 = 1.0;
    let n2 = 1.5;
    let theta_b = (n2 / n1f(n1)).atan();
    let stack = Stack {
        incident: c(n1, 0.0),
        films: vec![],
        substrate: c(n2, 0.0),
    };
    let p = respond(&stack, theta_b, len(550e-9), Polarization::P).unwrap();
    assert!(p.reflectance < 1e-24, "R_p at Brewster {}", p.reflectance);
    // Closed form R_s = cos²(2θ_B) at the Brewster angle of a glass with n = 1.5.
    let s = respond(&stack, theta_b, len(550e-9), Polarization::S).unwrap();
    let expected = (2.0 * theta_b).cos().powi(2);
    assert!(
        (s.reflectance - expected).abs() < 1e-12,
        "R_s {}",
        s.reflectance
    );
    assert!((s.reflectance - 0.147_929).abs() < 1e-5);
}

fn n1f(x: f64) -> f64 {
    x
}

#[test]
fn quarter_wave_single_film_matches_closed_form() {
    // Quarter-wave film at λ0, normal incidence: R = ((n0 ns − nf²) / (n0 ns + nf²))².
    let lambda0 = 550e-9;
    let (n0, nf, ns) = (1.0, 1.38, 1.52);
    let d = quarter_wave_thickness(nf, len(lambda0)).unwrap();
    let stack = Stack {
        incident: c(n0, 0.0),
        films: vec![Film {
            index: c(nf, 0.0),
            thickness: d,
        }],
        substrate: c(ns, 0.0),
    };
    let r = respond(&stack, 0.0, len(lambda0), Polarization::S).unwrap();
    let expected = ((n0 * ns - nf * nf) / (n0 * ns + nf * nf)).powi(2);
    assert!(
        (r.reflectance - expected).abs() < 1e-12,
        "{} vs {}",
        r.reflectance,
        expected
    );
}

/// Reflectance of a quarter-wave stack of `pairs` high/low pairs, normal incidence.
fn bragg_reflectance(lambda_nm: f64, pairs: usize) -> f64 {
    let (nh, nl) = (2.3, 1.38);
    let lambda0 = 550e-9;
    let high = Film {
        index: c(nh, 0.0),
        thickness: quarter_wave_thickness(nh, len(lambda0)).unwrap(),
    };
    let low = Film {
        index: c(nl, 0.0),
        thickness: quarter_wave_thickness(nl, len(lambda0)).unwrap(),
    };
    let stack = periodic_stack(c(1.0, 0.0), c(1.52, 0.0), high, low, pairs);
    respond(&stack, 0.0, len(lambda_nm * 1e-9), Polarization::S)
        .unwrap()
        .reflectance
}

#[test]
fn quarter_wave_stack_stop_band_matches_the_analytic_width() {
    // Gap width Δλ/λ0 = (4/π) arcsin((nH − nL)/(nH + nL)) (Yeh, Optical Waves in Layered Media).
    // Source text not opened in this session: marked unverified in the report.
    let (nh, nl): (f64, f64) = (2.3, 1.38);
    let expected_ratio = 4.0 / PI * ((nh - nl) / (nh + nl)).asin();
    let pairs = 40;
    assert!(bragg_reflectance(550.0, pairs) > 0.999);
    // The gap is symmetric in frequency ν = 1/λ, not in λ. Walk outward from λ0 in
    // 0.5 nm steps and take the first wavelength where R falls below 0.9 (the
    // sidelobes outside the gap stay below the plateau, so the first crossing is the edge).
    let lambda0 = 550.0;
    let edge = |sign: f64| {
        let mut lam = lambda0;
        while bragg_reflectance(lam, pairs) > 0.9 {
            lam += sign * 0.5;
            assert!(lam > 300.0 && lam < 800.0, "no edge found");
        }
        lam
    };
    let upper = edge(1.0);
    let lower = edge(-1.0);
    // Δν / ν0 = (λ0 / λ_low − λ0 / λ_up)
    let ratio = lambda0 / lower - lambda0 / upper;
    let rel = (ratio - expected_ratio).abs() / expected_ratio;
    assert!(
        rel < 0.03,
        "measured {ratio} vs analytic {expected_ratio} (rel {rel})"
    );
}

#[test]
fn stack_reflectance_grows_with_the_number_of_pairs() {
    let r4 = bragg_reflectance(550.0, 4);
    let r8 = bragg_reflectance(550.0, 8);
    let r16 = bragg_reflectance(550.0, 16);
    assert!(r4 < r8 && r8 < r16, "{r4} {r8} {r16}");
    assert!(r16 > 0.99);
}

#[test]
fn thickness_variation_shifts_the_reflection_peak() {
    // Scaling every film thickness by 1.1 moves the stop band toward longer wavelengths.
    let (nh, nl) = (2.3, 1.38);
    let lambda0 = 550e-9;
    let high = Film {
        index: c(nh, 0.0),
        thickness: quarter_wave_thickness(nh, len(lambda0)).unwrap(),
    };
    let low = Film {
        index: c(nl, 0.0),
        thickness: quarter_wave_thickness(nl, len(lambda0)).unwrap(),
    };
    let base = periodic_stack(c(1.0, 0.0), c(1.52, 0.0), high, low, 20);
    let rel: Vec<f64> = vec![0.1; base.films.len()];
    let varied = with_thickness_variation(&base, &rel).unwrap();
    let peak = |stack: &Stack| {
        let mut best = (0.0, 0.0);
        for k in 0..=200 {
            let lam = 400.0 + k as f64 * 2.0; // nm
            let r = respond(stack, 0.0, len(lam * 1e-9), Polarization::S)
                .unwrap()
                .reflectance;
            if r > best.1 {
                best = (lam, r);
            }
        }
        best.0
    };
    let p0 = peak(&base);
    let p1 = peak(&varied);
    assert!((p0 - 550.0).abs() < 4.0, "design peak {p0}");
    assert!((p1 / p0 - 1.1).abs() < 0.02, "peak ratio {}", p1 / p0);
}

#[test]
fn total_internal_reflection_has_unit_reflectance_for_a_lossless_substrate() {
    // n1 = 1.5, θ = 60°: n1 sin θ = 1.30 > 1 = n2 → total internal reflection.
    let stack = one_film(1.5, c(1.0, 0.0), 0.0, 1.0);
    let r = respond(&stack, 60f64.to_radians(), len(600e-9), Polarization::S).unwrap();
    assert!((r.reflectance - 1.0).abs() < 1e-12, "R {}", r.reflectance);
    assert!(r.transmittance.abs() < 1e-12);
}

#[test]
fn zero_gap_in_frustrated_tir_transmits_completely() {
    // Two identical prisms (n = 1.5) with a gap of index 1 and zero thickness: T = 1.
    let stack = one_film(1.5, c(1.0, 0.0), 0.0, 1.5);
    let r = respond(&stack, 50f64.to_radians(), len(600e-9), Polarization::S).unwrap();
    assert!(
        (r.transmittance - 1.0).abs() < 1e-12,
        "T {}",
        r.transmittance
    );
}

#[test]
fn frustrated_tir_transmission_decays_with_the_penetration_depth() {
    // T ∝ exp(−2 d / d_p) for large gaps, with d_p = λ / (2π √(n1² sin²θ − n2²)).
    let lambda = 600e-9;
    let theta = 50f64.to_radians();
    let dp = penetration_depth(1.5, 1.0, theta, len(lambda))
        .unwrap()
        .value();
    let t_at = |d: f64| {
        let stack = one_film(1.5, c(1.0, 0.0), d, 1.5);
        respond(&stack, theta, len(lambda), Polarization::S)
            .unwrap()
            .transmittance
    };
    let d1 = 3.0 * lambda;
    let d2 = 4.0 * lambda;
    let slope = (t_at(d2).ln() - t_at(d1).ln()) / (d2 - d1);
    let expected = -2.0 / dp;
    assert!(
        ((slope - expected) / expected).abs() < 5e-3,
        "slope {slope} vs {expected}"
    );
}

#[test]
fn penetration_depth_formula_and_outside_validity() {
    let lambda = 600e-9;
    let theta = 50f64.to_radians();
    let dp = penetration_depth(1.5, 1.0, theta, len(lambda))
        .unwrap()
        .value();
    let expected = lambda / (2.0 * PI * ((1.5f64 * theta.sin()).powi(2) - 1.0).sqrt());
    assert!((dp - expected).abs() < 1e-15);
    // Below the critical angle there is no evanescent wave.
    assert_eq!(
        penetration_depth(1.5, 1.0, 30f64.to_radians(), len(lambda)),
        Err(WaveError::OutsideValidity)
    );
}

#[test]
fn invalid_inputs_are_reported() {
    let stack = one_film(1.0, c(1.5, 0.0), -1e-9, 1.5);
    assert_eq!(
        respond(&stack, 0.1, len(500e-9), Polarization::S),
        Err(WaveError::InvalidSize)
    );
    let ok = one_film(1.0, c(1.5, 0.0), 10e-9, 1.5);
    assert_eq!(
        respond(&ok, 0.1, len(0.0), Polarization::S),
        Err(WaveError::InvalidWavelength)
    );
}
