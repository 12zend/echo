//! Tests for the thin-film coated BSDF (`echo_optmat::bsdf::Bsdf::ThinFilmCoated`).
//!
//! Reference values do not come from the code under test:
//! - an empty stack is compared with `Bsdf::SmoothDielectric` and
//!   `Bsdf::SmoothConductor`, which are independent implementations;
//! - the quarter-wave single-layer normal-incidence reflectance uses the closed form
//!   `R = ((n0 n2 - n1^2) / (n0 n2 + n1^2))^2` (Macleod, *Thin-Film Optical Filters*,
//!   quarter-wave stack);
//! - the Monte Carlo selection frequency is compared with that closed form at 5 sigma.
//!
//! Terms: PH-08-052, PH-08-008

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_optmat::bsdf::{Bsdf, BsdfSample};
use echo_optmat::fresnel::ComplexIor;
use echo_optmat::thinfilm::{Complex, Layer};

const TOL: f64 = 1e-12;

fn nm(x: f64) -> Length {
    Length::new(x * 1e-9)
}

/// Unit direction with the given cosine to the normal (`z`), `x` carries the sine.
/// `below` selects `z < 0`.
fn dir(cos: f64, below: bool) -> Vec3<f64> {
    let z = if below { -cos } else { cos };
    Vec3::new((1.0 - cos * cos).sqrt(), 0.0, z)
}

/// Uniform random triple from the counter-based generator.
fn uniforms(rng: &Rng, index: u32) -> [f64; 3] {
    [
        rng.uniform_f64(0, index, 0),
        rng.uniform_f64(0, index, 1),
        rng.uniform_f64(0, index, 2),
    ]
}

fn assert_same_sample(a: Option<BsdfSample>, b: Option<BsdfSample>, ctx: &str) {
    match (a, b) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            assert_eq!(a.is_delta, b.is_delta, "{ctx}: is_delta");
            assert!((a.wi.x - b.wi.x).abs() < TOL, "{ctx}: wi.x {a:?} {b:?}");
            assert!((a.wi.y - b.wi.y).abs() < TOL, "{ctx}: wi.y {a:?} {b:?}");
            assert!((a.wi.z - b.wi.z).abs() < TOL, "{ctx}: wi.z {a:?} {b:?}");
            assert!((a.value - b.value).abs() < TOL, "{ctx}: value {a:?} {b:?}");
            assert!((a.pdf - b.pdf).abs() < TOL, "{ctx}: pdf {a:?} {b:?}");
        }
        (a, b) => panic!("{ctx}: one sample absent: {a:?} vs {b:?}"),
    }
}

#[test]
fn empty_stack_matches_smooth_dielectric_on_both_sides() {
    let (n_a, n_s) = (1.0, 1.5);
    let film = Bsdf::ThinFilmCoated {
        ambient: n_a,
        layers: vec![],
        substrate: Complex::real(n_s),
        wavelength: nm(550.0),
    };
    let glass = Bsdf::SmoothDielectric {
        eta_i: n_a,
        eta_t: n_s,
    };
    for &cos in &[0.95, 0.6, 0.2] {
        for &below in &[false, true] {
            let wo = dir(cos, below);
            // Branch selection: u[2] = 0 is reflection, 0.3 and 0.7 fall on either side
            // of R for these angles, 0.999 is the TIR or grazing edge.
            for &u2 in &[0.0, 0.3, 0.7, 0.999] {
                let u = [0.5, 0.25, u2];
                let ctx = format!("cos={cos} below={below} u2={u2}");
                assert_same_sample(film.sample(wo, u), glass.sample(wo, u), &ctx);
            }
            assert_eq!(film.eval(dir(cos, !below), wo), 0.0);
            assert_eq!(film.pdf(dir(cos, !below), wo), 0.0);
        }
    }
}

#[test]
fn empty_stack_matches_smooth_conductor_reflectance() {
    let (n, k) = (0.2, 3.0);
    // Conductor index in the ComplexIor convention (n + i k); the thin-film substrate
    // uses N = n - i k.
    let conductor = Bsdf::SmoothConductor {
        ior: ComplexIor::new(n, k),
    };
    let film = Bsdf::ThinFilmCoated {
        ambient: 1.0,
        layers: vec![],
        substrate: Complex::new(n, -k),
        wavelength: nm(550.0),
    };
    for &cos in &[0.95, 0.7, 0.3] {
        let wo = dir(cos, false);
        let c = conductor
            .sample(wo, [0.5, 0.5, 0.5])
            .expect("conductor reflects");
        // u[2] = 0 always selects reflection. The conductor gives value R and pdf 1,
        // the dielectric convention gives value 1 and pdf R; the expected weight
        // value * pdf must agree.
        let f = film.sample(wo, [0.5, 0.5, 0.0]).expect("film reflects");
        assert!(f.is_delta);
        assert!(
            (f.value * f.pdf - c.value * c.pdf).abs() < TOL,
            "cos={cos}: film R = {}, conductor R = {}",
            f.value * f.pdf,
            c.value * c.pdf
        );
        assert!((f.wi.z - wo.z).abs() < TOL, "specular reflection mirrors z");
    }
}

#[test]
fn absorbing_substrate_has_no_transmission_and_no_viewer_below() {
    let film = Bsdf::ThinFilmCoated {
        ambient: 1.0,
        layers: vec![],
        substrate: Complex::new(0.2, -3.0),
        wavelength: nm(550.0),
    };
    // Above the conductor: reflection with pdf R (< 1), absorbed otherwise.
    let wo = dir(0.9, false);
    let r0 = film.sample(wo, [0.5, 0.5, 0.0]).expect("reflects").pdf;
    assert!(r0 > 0.0 && r0 < 1.0, "R = {r0}");
    assert!(
        film.sample(wo, [0.5, 0.5, 0.9999]).is_none(),
        "absorbed branch must return None"
    );
    // Below the conductor there is no sample.
    for &u2 in &[0.0, 0.5, 0.9999] {
        assert!(film.sample(dir(0.9, true), [0.5, 0.5, u2]).is_none());
    }
}

#[test]
fn quarter_wave_mgf2_selection_frequency_matches_closed_form() {
    // Single quarter-wave MgF2 layer at 550 nm on a glass substrate, normal incidence.
    let (n0, n1, n2) = (1.0, 1.38, 1.52);
    let lambda = nm(550.0);
    let thickness = Length::new(550e-9 / (4.0 * n1));
    let film = Bsdf::ThinFilmCoated {
        ambient: n0,
        layers: vec![Layer {
            index: Complex::real(n1),
            thickness,
        }],
        substrate: Complex::real(n2),
        wavelength: lambda,
    };
    let r_closed = ((n0 * n2 - n1 * n1) / (n0 * n2 + n1 * n1)).powi(2);

    let wo = Vec3::new(0.0, 0.0, 1.0);
    let rng = Rng::new(7, 0);
    let n = 100_000u32;
    let mut reflected = 0u32;
    for i in 0..n {
        let s = film
            .sample(wo, uniforms(&rng, i))
            .expect("lossless stack always samples");
        if s.wi.z > 0.0 {
            reflected += 1;
            assert!(
                (s.pdf - r_closed).abs() < 1e-9,
                "reflection pdf {} vs closed form {r_closed}",
                s.pdf
            );
        }
    }
    let freq = reflected as f64 / n as f64;
    let sigma = (r_closed * (1.0 - r_closed) / n as f64).sqrt();
    assert!(
        (freq - r_closed).abs() < 5.0 * sigma,
        "selection frequency {freq}, closed form {r_closed}, 5 sigma = {}",
        5.0 * sigma
    );
}

#[test]
fn lossless_stack_reflection_and_transmission_probabilities_sum_to_one() {
    let film = Bsdf::ThinFilmCoated {
        ambient: 1.0,
        layers: vec![
            Layer {
                index: Complex::real(1.38),
                thickness: nm(100.0),
            },
            Layer {
                index: Complex::real(2.3),
                thickness: nm(60.0),
            },
        ],
        substrate: Complex::real(1.52),
        wavelength: nm(550.0),
    };
    // Viewer above, and below where the substrate (1.52) is not beyond the critical
    // angle for cos >= 0.9 (sin_t = 1.52 sin < 1 needs cos > 0.75).
    for &(cos, below) in &[(0.9, false), (0.5, false), (0.9, true), (0.8, true)] {
        let wo = dir(cos, below);
        let refl = film.sample(wo, [0.5, 0.5, 0.0]).expect("reflection");
        let trans = film
            .sample(wo, [0.5, 0.5, 1.0 - 1e-12])
            .expect("transmission branch");
        assert!(refl.wi.z * wo.z > 0.0, "u=0 must reflect");
        assert!(trans.wi.z * wo.z < 0.0, "u=1-eps must transmit");
        assert!(
            (refl.pdf + trans.pdf - 1.0).abs() < TOL,
            "cos={cos} below={below}: R + T = {}",
            refl.pdf + trans.pdf
        );
    }
}
