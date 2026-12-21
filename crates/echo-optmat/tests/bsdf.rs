//! Tests for the single-wavelength BSDFs (`echo_optmat::bsdf`).
//!
//! Reference values do not depend on the sampler under test:
//! - the unpolarized dielectric Fresnel reflectance is evaluated from the closed
//!   Fresnel formulas written out here (not through `echo_optmat::fresnel`);
//! - the conductor normal-incidence reflectance uses the closed form
//!   `((n-1)^2 + k^2) / ((n+1)^2 + k^2)`;
//! - integrals over the sphere are midpoint quadratures in `(theta, phi)`;
//! - Monte Carlo estimates from `Bsdf::sample` are compared with the quadratures
//!   at 5 standard errors.
//!
//! Terms: PH-08-005, PH-08-008, PH-08-011, PH-08-083

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_optmat::bsdf::Bsdf;
use echo_optmat::fresnel::ComplexIor;

/// Unit vector from spherical angles (theta from +z, phi from +x).
fn dir(theta: f64, phi: f64) -> Vec3<f64> {
    Vec3::new(
        theta.sin() * phi.cos(),
        theta.sin() * phi.sin(),
        theta.cos(),
    )
}

/// Direction with the given polar angle measured from the upper normal (`z > 0`)
/// when `from_above`, otherwise from the lower normal (`z < 0`).
fn direction(theta: f64, phi: f64, from_above: bool) -> Vec3<f64> {
    let d = dir(theta, phi);
    if from_above {
        d
    } else {
        Vec3::new(d.x, d.y, -d.z)
    }
}

/// Midpoint quadrature of `∫ g(wi) dω` over the whole sphere.
fn integrate_sphere<G: Fn(Vec3<f64>) -> f64>(n_theta: usize, n_phi: usize, g: G) -> f64 {
    let dt = PI / n_theta as f64;
    let dp = 2.0 * PI / n_phi as f64;
    let mut sum = 0.0;
    for i in 0..n_theta {
        let t = (i as f64 + 0.5) * dt;
        let st = t.sin();
        for j in 0..n_phi {
            let p = (j as f64 + 0.5) * dp;
            sum += g(dir(t, p)) * st;
        }
    }
    sum * dt * dp
}

/// Uniform random triple from the counter-based generator.
fn uniforms(rng: &Rng, index: u32) -> [f64; 3] {
    [
        rng.uniform_f64(0, index, 0),
        rng.uniform_f64(0, index, 1),
        rng.uniform_f64(0, index, 2),
    ]
}

/// Unpolarized Fresnel reflectance for a dielectric interface, written out from the
/// Born & Wolf amplitude formulas. `n1` is the index of the incident medium.
fn fresnel_unpolarized(n1: f64, n2: f64, cos_i: f64) -> f64 {
    let sin_i2 = 1.0 - cos_i * cos_i;
    let sin_t2 = (n1 / n2).powi(2) * sin_i2;
    if sin_t2 >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin_t2).sqrt();
    let rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t);
    let rp = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t);
    0.5 * (rs * rs + rp * rp)
}

/// Index of the `wo` side and of the other side for the interface `(eta_i, eta_t)`.
fn sides(eta_i: f64, eta_t: f64, wo: Vec3<f64>) -> (f64, f64) {
    if wo.z > 0.0 {
        (eta_i, eta_t)
    } else {
        (eta_t, eta_i)
    }
}

#[test]
fn lambert_weight_is_albedo_and_cosine_sampling_is_correct() {
    let albedo = 0.8;
    let bsdf = Bsdf::Lambert { albedo };
    let wo = dir(0.6, 0.3);
    let rng = Rng::new(11, 0);
    let n = 100_000u32;
    let mut mean_cos = 0.0;
    for i in 0..n {
        let s = bsdf.sample(wo, uniforms(&rng, i)).expect("lambert sample");
        assert!((s.value - albedo).abs() < 1e-12, "weight must equal albedo");
        assert!((s.pdf - bsdf.pdf(s.wi, wo)).abs() < 1e-12);
        assert!((bsdf.eval(s.wi, wo) * s.wi.z / s.pdf - albedo).abs() < 1e-12);
        mean_cos += s.wi.z;
    }
    mean_cos /= n as f64;
    // Cosine-weighted density: E[cos] = 2/3, Var[cos] = 1/18.
    let sigma = (1.0 / 18.0 / n as f64).sqrt();
    assert!(
        (mean_cos - 2.0 / 3.0).abs() < 5.0 * sigma,
        "E[cos] = {mean_cos}, expected 2/3 within 5 sigma"
    );
}

#[test]
fn smooth_conductor_reflects_with_closed_form_fresnel() {
    let ior = ComplexIor::new(0.2, 3.0);
    let bsdf = Bsdf::SmoothConductor { ior };
    let r_closed = ((0.2_f64 - 1.0).powi(2) + 9.0) / ((0.2_f64 + 1.0).powi(2) + 9.0);
    let s = bsdf
        .sample(Vec3::new(0.0, 0.0, 1.0), [0.5, 0.5, 0.5])
        .expect("normal incidence sample");
    assert!(s.is_delta);
    assert!(
        (s.value - r_closed).abs() < 1e-12,
        "R = {}, expected {r_closed}",
        s.value
    );
    assert!((s.wi.z - 1.0).abs() < 1e-12 && s.wi.x.abs() < 1e-12);

    // Oblique: the reflected direction is the mirror image of wo.
    let wo = dir(0.7, 1.1);
    let s = bsdf.sample(wo, [0.5, 0.5, 0.5]).expect("oblique sample");
    let expected = Vec3::new(-wo.x, -wo.y, wo.z);
    assert!((s.wi.x - expected.x).abs() < 1e-12);
    assert!((s.wi.y - expected.y).abs() < 1e-12);
    assert!((s.wi.z - expected.z).abs() < 1e-12);
    assert_eq!(bsdf.eval(s.wi, wo), 0.0, "delta lobe has zero eval");
    assert_eq!(
        bsdf.pdf(s.wi, wo),
        0.0,
        "delta lobe has zero continuous pdf"
    );
}

#[test]
fn smooth_dielectric_selection_frequencies_match_fresnel() {
    let (eta_i, eta_t) = (1.0, 1.5);
    let bsdf = Bsdf::SmoothDielectric { eta_i, eta_t };
    let rng = Rng::new(23, 1);
    let n = 100_000u32;
    for &(theta, from_above) in &[(0.3, true), (1.0, true), (0.3, false), (0.5, false)] {
        let wo = direction(theta, 0.7, from_above);
        let (n1, n2) = sides(eta_i, eta_t, wo);
        let r_closed = fresnel_unpolarized(n1, n2, wo.z.abs());
        let mut reflected = 0u32;
        for i in 0..n {
            let s = bsdf.sample(wo, uniforms(&rng, i)).expect("smooth sample");
            assert!(s.is_delta);
            if s.wi.z * wo.z > 0.0 {
                reflected += 1;
                assert!((s.value - 1.0).abs() < 1e-12);
                assert!((s.pdf - r_closed).abs() < 1e-12);
            } else {
                // Transmission weight carries the radiance factor (n_o / n_w)^2.
                assert!((s.value - (n1 / n2).powi(2)).abs() < 1e-12);
            }
        }
        let frac = reflected as f64 / n as f64;
        let sigma = (r_closed * (1.0 - r_closed) / n as f64).sqrt();
        assert!(
            (frac - r_closed).abs() < 5.0 * sigma,
            "theta {theta} above {from_above}: R sampled {frac}, Fresnel {r_closed}"
        );
    }
}

#[test]
fn rough_dielectric_sample_pdf_matches_pdf_function() {
    let rng = Rng::new(31, 2);
    for &alpha in &[0.1, 0.5] {
        let bsdf = Bsdf::RoughDielectric {
            eta_i: 1.0,
            eta_t: 1.5,
            alpha,
        };
        for &from_above in &[true, false] {
            let wo = direction(0.6, 2.0, from_above);
            let mut checked = 0;
            for i in 0..2000u32 {
                let Some(s) = bsdf.sample(wo, uniforms(&rng, i)) else {
                    continue;
                };
                checked += 1;
                let p = bsdf.pdf(s.wi, wo);
                assert!(
                    (s.pdf - p).abs() <= 1e-9 * p.max(1.0),
                    "alpha {alpha}: sample pdf {} vs pdf() {p}",
                    s.pdf
                );
                let f = bsdf.eval(s.wi, wo);
                let expected_value = f * s.wi.z.abs() / s.pdf;
                assert!(
                    (s.value - expected_value).abs() <= 1e-9 * expected_value.abs().max(1.0),
                    "alpha {alpha}: sample value {} vs f cos / pdf {expected_value}",
                    s.value
                );
            }
            assert!(checked > 1500, "too few valid samples: {checked}");
        }
    }
}

/// The density integrates to the probability that a sample succeeds. Missing mass is
/// energy lost to microfacet configurations with no valid reflection or refraction
/// (Walter et al. 2007), so the reference is the success fraction, not one.
#[test]
fn rough_dielectric_pdf_integrates_to_sample_success_probability() {
    let bsdf = Bsdf::RoughDielectric {
        eta_i: 1.0,
        eta_t: 1.5,
        alpha: 0.5,
    };
    let rng = Rng::new(29, 7);
    let n = 200_000u32;
    for &from_above in &[true, false] {
        let wo = direction(0.5, 0.4, from_above);
        let total = integrate_sphere(800, 1600, |wi| bsdf.pdf(wi, wo));
        let successes = (0..n)
            .filter(|&i| bsdf.sample(wo, uniforms(&rng, i)).is_some())
            .count();
        let p = successes as f64 / n as f64;
        let sigma = (p * (1.0 - p) / n as f64).sqrt();
        assert!(
            (total - p).abs() < 5.0 * sigma + 1e-3,
            "from_above {from_above}: ∫ pdf dω = {total}, sample success {p}"
        );
    }
}

#[test]
fn rough_dielectric_sample_mean_matches_quadrature_of_eval() {
    let alpha = 0.5;
    let bsdf = Bsdf::RoughDielectric {
        eta_i: 1.0,
        eta_t: 1.5,
        alpha,
    };
    let rng = Rng::new(41, 3);
    let n = 200_000u32;
    for &from_above in &[true, false] {
        let wo = direction(0.5, 0.4, from_above);
        // Quadrature of the radiance-weighted albedo ∫ f |cos θ_i| dω_i.
        let quad = integrate_sphere(800, 1600, |wi| bsdf.eval(wi, wo) * wi.z.abs());
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for i in 0..n {
            let v = bsdf.sample(wo, uniforms(&rng, i)).map_or(0.0, |s| s.value);
            sum += v;
            sum_sq += v * v;
        }
        let mean = sum / n as f64;
        let var = (sum_sq / n as f64 - mean * mean).max(0.0);
        let sigma = (var / n as f64).sqrt();
        assert!(
            (mean - quad).abs() < 5.0 * sigma + 1e-3,
            "from_above {from_above}: MC {mean} vs quadrature {quad}, sigma {sigma}"
        );
    }
}

#[test]
fn rough_dielectric_white_furnace_is_lossless_in_the_smooth_limit() {
    let (eta_i, eta_t) = (1.0, 1.5);
    let rng = Rng::new(53, 4);
    let n = 100_000u32;
    for &from_above in &[true, false] {
        let wo = direction(0.5, 0.9, from_above);
        let (eta_o, eta_w) = sides(eta_i, eta_t, wo);
        // Flux-normalized albedo: transmitted weights are multiplied by (eta_w/eta_o)^2
        // to remove the radiance factor.
        let albedo = |alpha: f64| {
            let bsdf = Bsdf::RoughDielectric {
                eta_i,
                eta_t,
                alpha,
            };
            let mut sum = 0.0;
            for i in 0..n {
                if let Some(s) = bsdf.sample(wo, uniforms(&rng, i)) {
                    let flux = if s.wi.z * wo.z > 0.0 {
                        1.0
                    } else {
                        (eta_w / eta_o).powi(2)
                    };
                    sum += s.value * flux;
                }
            }
            sum / n as f64
        };
        let smooth = albedo(1e-3);
        assert!(
            (smooth - 1.0).abs() < 1e-3,
            "alpha -> 0 albedo {smooth} (from_above {from_above}), expected 1"
        );
        // Single-scattering loss at alpha = 0.5 is larger from inside the denser medium
        // (more invalid microfacets near the critical angle), so the bound is loose.
        let rough = albedo(0.5);
        assert!(
            rough < 1.0 && rough > 0.5,
            "alpha 0.5 albedo {rough} (from_above {from_above}), expected in (0.5, 1)"
        );
    }
}

/// Reciprocity holds to a relative 1e-10 where the BSDF is not tiny. Close to total
/// internal reflection the transmitted `cos_t` is a difference of nearly equal numbers,
/// so the two evaluations round differently by about `1e-16 / cos_t^2`. Values below
/// `1e-3` are therefore checked with an absolute floor of `1e-14` instead.
#[test]
fn rough_dielectric_reciprocity() {
    let (eta_i, eta_t) = (1.0, 1.5);
    let bsdf = Bsdf::RoughDielectric {
        eta_i,
        eta_t,
        alpha: 0.3,
    };
    let rng = Rng::new(67, 5);
    let mut checked_reflect = 0;
    let mut checked_transmit = 0;
    let mut worst_rel = 0.0_f64;
    for i in 0..5000u32 {
        let u = uniforms(&rng, i);
        // Uniform directions on the whole sphere.
        let wi = dir((1.0 - 2.0 * u[0]).acos(), 2.0 * PI * u[1]);
        let wo = dir(
            (1.0 - 2.0 * u[2]).acos(),
            2.0 * PI * rng.uniform_f64(0, i, 3),
        );
        if wi.z.abs() < 1e-6 || wo.z.abs() < 1e-6 {
            continue;
        }
        let f1 = bsdf.eval(wi, wo);
        let f2 = bsdf.eval(wo, wi);
        if f1 == 0.0 && f2 == 0.0 {
            continue;
        }
        let (lhs, rhs) = if wi.z * wo.z > 0.0 {
            checked_reflect += 1;
            (f1, f2)
        } else {
            checked_transmit += 1;
            // f(wi,wo) / eta_o^2 = f(wo,wi) / eta_w^2 with eta_o on the wo side.
            let (eta_wo, _) = sides(eta_i, eta_t, wo);
            let (eta_wi, _) = sides(eta_i, eta_t, wi);
            (f1 / (eta_wo * eta_wo), f2 / (eta_wi * eta_wi))
        };
        let scale = lhs.abs().max(rhs.abs());
        assert!(
            (lhs - rhs).abs() <= 1e-10 * scale + 1e-14,
            "reciprocity (wi.z {:.3}, wo.z {:.3}): {lhs} vs {rhs}",
            wi.z,
            wo.z
        );
        if scale > 1e-3 {
            worst_rel = worst_rel.max((lhs - rhs).abs() / scale);
        }
    }
    assert!(
        checked_reflect > 500,
        "too few reflection pairs: {checked_reflect}"
    );
    assert!(
        checked_transmit > 100,
        "too few transmission pairs: {checked_transmit}"
    );
    assert!(
        worst_rel <= 1e-10,
        "worst relative reciprocity error {worst_rel}"
    );
}

#[test]
fn rough_conductor_sample_mean_matches_quadrature_of_eval() {
    let ior = ComplexIor::new(0.2, 3.0);
    let bsdf = Bsdf::RoughConductor { ior, alpha: 0.4 };
    let wo = dir(0.4, 1.2);
    let rng = Rng::new(79, 6);
    let n = 100_000u32;
    let quad = integrate_sphere(800, 1600, |wi| bsdf.eval(wi, wo) * wi.z.max(0.0));
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for i in 0..n {
        let v = bsdf.sample(wo, uniforms(&rng, i)).map_or(0.0, |s| s.value);
        sum += v;
        sum_sq += v * v;
    }
    let mean = sum / n as f64;
    let var = (sum_sq / n as f64 - mean * mean).max(0.0);
    let sigma = (var / n as f64).sqrt();
    assert!(
        (mean - quad).abs() < 5.0 * sigma + 1e-3,
        "MC {mean} vs quadrature {quad}, sigma {sigma}"
    );
    // Reflections below the horizon are lost, so the integral is below one.
    let total = integrate_sphere(800, 1600, |wi| bsdf.pdf(wi, wo));
    assert!(total > 0.5 && total <= 1.0 + 2e-3, "∫ pdf dω = {total}");
}
