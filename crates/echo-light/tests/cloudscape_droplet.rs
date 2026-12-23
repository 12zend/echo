//! Droplet optics and the procedural cumulus field (T-0223).
//!
//! Reference values do not come from the code under test:
//! - the Rayleigh limit of a small sphere: `Q_sca = (8/3) x⁴ |(m²−1)/(m²+2)|²` and the
//!   unpolarised phase function `p(μ) = 3(1+μ²)/(16π)` (Rayleigh 1871; Bohren & Huffman 1983);
//! - extinction from the liquid water content, by counting droplets directly
//!   (`N = 3 LWC / (4π r³ ρ_w)` droplets per unit volume, each with cross section `Q_ext π r²`).
//!
//! Terms: PH-08-014, PH-08-022, PH-09-036

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{InverseLength, Length};
use echo_light::cloudscape::cumulus::{CumulusShape, cumulus_density};
use echo_light::cloudscape::droplet::{WATER_DENSITY, droplet_optics, extinction_from_water};
use echo_light::volume::HomogeneousMedium;
use echo_light::volume::heterogeneous::{Aabb, HeterogeneousMedium, PhaseSampler};
use echo_optmat::fresnel::ComplexIor;

/// Rayleigh regime: `x = 0.01` (radius 1e-7 m at wavelength 6.283e-5 m), water `n = 1.33`.
#[test]
fn rayleigh_limit_of_a_small_droplet() {
    let x = 0.01;
    let radius = Length::new(1e-7);
    let wavelength = Length::new(2.0 * std::f64::consts::PI * 1e-7 / x);
    let n = 1.33;
    let optics = droplet_optics(radius, wavelength, ComplexIor::new(n, 0.0), 721)
        .expect("Mie optics of a small sphere");

    // Q_sca and Q_ext of a dielectric sphere in the Rayleigh limit (no absorption, Q_ext = Q_sca).
    let m2 = n * n;
    let lorentz = ((m2 - 1.0) / (m2 + 2.0)).powi(2);
    let q_sca_ref = 8.0 / 3.0 * x.powi(4) * lorentz;
    assert!(
        (optics.q_sca - q_sca_ref).abs() <= 1e-3 * q_sca_ref,
        "Q_sca {} vs Rayleigh {}",
        optics.q_sca,
        q_sca_ref
    );
    assert!((optics.q_ext - optics.q_sca).abs() <= 1e-9 * optics.q_sca);

    // Phase function: the table is normalised per steradian and matches 3(1 + μ²)/(16π).
    for mu in [-0.99, -0.5, 0.0, 0.3, 0.8, 0.999] {
        let reference = 3.0 * (1.0 + mu * mu) / (16.0 * std::f64::consts::PI);
        let v = optics.phase.value(mu);
        assert!(
            (v - reference).abs() <= 2e-3 * reference,
            "phase at μ = {mu}: {v} vs Rayleigh {reference}"
        );
    }
    // The sampler draws from the same distribution: ⟨μ²⟩ = ∫ μ²(1 + μ²) dμ / ∫ (1 + μ²) dμ
    // = (2/3 + 2/5) / (2 + 2/3) = 2/5 for the Rayleigh phase function.
    let rng = Rng::new(0x0223, 0);
    let samples = 40_000u32;
    let mut m2_sum = 0.0;
    for k in 0..samples {
        let mu = optics.phase.sample_cos_theta(rng.uniform_f64(k, 0, 1));
        m2_sum += mu * mu;
    }
    let mean_mu2 = m2_sum / samples as f64;
    assert!(
        (mean_mu2 - 0.4).abs() <= 0.01,
        "⟨μ²⟩ = {mean_mu2}, Rayleigh 0.4"
    );
}

/// Extinction of a monodisperse population from the water content, by direct counting.
#[test]
fn extinction_matches_droplet_counting() {
    let lwc = 1.0e-4; // 0.1 g m⁻³ in kg m⁻³
    let r = 10.0e-6;
    let q_ext = 2.0;
    let sigma = extinction_from_water(lwc, Length::new(r), q_ext).expect("valid");
    // Number density from the water mass, then cross section × number density.
    let n_density = 3.0 * lwc / (4.0 * std::f64::consts::PI * r.powi(3) * WATER_DENSITY);
    let reference = n_density * q_ext * std::f64::consts::PI * r * r;
    assert!(
        (sigma.value() - reference).abs() <= 1e-12 * reference,
        "σ_ext {} vs counted {}",
        sigma.value(),
        reference
    );
    assert!(extinction_from_water(-1.0, Length::new(r), q_ext).is_err());
}

/// The forward peak of a droplet of 10 µm radius at 550 nm is narrow (width of order 1/x in θ).
/// Its table is built on uniform θ nodes, so the peak is resolved; the value is printed for the
/// report, not asserted against an approximation.
#[test]
fn large_droplet_forward_peak_is_resolved() {
    let radius = Length::new(10.0e-6);
    let wavelength = Length::new(550.0e-9);
    let optics =
        droplet_optics(radius, wavelength, ComplexIor::new(1.33, 0.0), 4001).expect("Mie optics");
    let forward = optics.phase.value(1.0);
    let side = optics.phase.value(0.0);
    // Normalisation: ∫ p dω = 2π ∫ p(μ) dμ = 2π ∫₀^π p(cos θ) sin θ dθ = 1. The θ grid resolves
    // the forward peak (its width is of order 1/x ≈ 0.009 rad); a μ grid would not.
    let n_theta = 400_000usize;
    let pi = std::f64::consts::PI;
    let f = |theta: f64| optics.phase.value(theta.cos()) * theta.sin();
    let h = pi / n_theta as f64;
    let mut integral = 0.5 * (f(0.0) + f(pi));
    for k in 1..n_theta {
        integral += f(k as f64 * h);
    }
    let total = 2.0 * pi * integral * h;
    assert!((total - 1.0).abs() < 1e-3, "normalisation {total}");
    eprintln!(
        "droplet r = 10 µm, λ = 550 nm: Q_ext {:.4}, Q_sca {:.4}, p(1) {:.3e}, p(0) {:.3e}",
        optics.q_ext, optics.q_sca, forward, side
    );
}

/// The procedural cumulus is zero at the ground and at the top, is non-negative, is not empty,
/// and is the same for the same seed.
#[test]
fn cumulus_field_is_zero_at_the_faces_and_deterministic() {
    let domain =
        Aabb::new(Vec3::new(-50.0, -50.0, 0.0), Vec3::new(50.0, 50.0, 40.0)).expect("domain");
    let shape = CumulusShape {
        seed: 0xC0FFEE,
        base_cell: Length::new(20.0),
        octaves: 3,
        threshold: 0.5,
        softness: 0.2,
        body_center: Vec3::new(0.0, 0.0, 20.0),
        body_radii: Vec3::new(45.0, 45.0, 20.0),
        rim: 0.3,
        billow: 0.0,
        base_height: f64::MIN,
    };
    let density = cumulus_density(&domain, Length::new(2.0), &shape).expect("density");
    let reference = HomogeneousMedium::new([InverseLength::new(0.0)], [InverseLength::new(0.0)])
        .expect("medium");
    let medium = HeterogeneousMedium::new(&reference, density.clone(), domain, Length::new(5.0))
        .expect("heterogeneous medium");
    let mut positive = 0usize;
    for i in 0..40 {
        for j in 0..40 {
            let x = -49.0 + 2.45 * i as f64;
            let y = -49.0 + 2.45 * j as f64;
            let bottom = medium.density_at(Vec3::new(x, y, 0.0));
            let top = medium.density_at(Vec3::new(x, y, 40.0));
            assert!(
                bottom.abs() <= 1e-12 && top.abs() <= 1e-12,
                "faces: {bottom} {top}"
            );
            for k in 0..8 {
                let z = 2.0 + 4.0 * k as f64;
                let rho = medium.density_at(Vec3::new(x, y, z));
                assert!(rho >= 0.0 && rho.is_finite());
                if rho > 0.0 {
                    positive += 1;
                }
            }
        }
    }
    assert!(
        positive > 100,
        "the cloud is not empty ({positive} positive samples)"
    );
    let again = cumulus_density(&domain, Length::new(2.0), &shape).expect("density");
    assert_eq!(density, again, "same seed, same field");
}
