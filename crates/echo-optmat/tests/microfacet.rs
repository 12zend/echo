//! Tests for the isotropic GGX microfacet BSDF (`echo_optmat::microfacet`).
//!
//! Reference values are computed independently of the implementation's sampler:
//! - normalization integrals use midpoint quadrature over the sphere of
//!   microfacet normals `m` (spherical coordinates, `dω_m = sinθ dθ dφ`);
//! - the single-scattering albedo `∫ f cosθ_i dω_i` is evaluated by quadrature in
//!   `m` space, using the change of variables `dω_i = 4 |wo·m| dω_m` for reflection.
//!
//! Monte Carlo estimates from the visible-normal sampler are compared against these
//! at 5 standard errors.
//!
//! Sources for the formulas: Walter et al. 2007 (GGX), Heitz 2014 (Smith height-correlated
//! masking), Heitz 2018 (visible-normal sampling).

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_optmat::microfacet::Ggx;

/// Unit vector from spherical angles (θ from +z, φ from +x).
fn dir(theta: f64, phi: f64) -> Vec3<f64> {
    Vec3::new(
        theta.sin() * phi.cos(),
        theta.sin() * phi.sin(),
        theta.cos(),
    )
}

/// Unit vector from a cosine in `[0, 1]` and an azimuth in `[0, 1)`.
fn dir_from_uniform(cos_theta: f64, u_phi: f64) -> Vec3<f64> {
    let s = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = 2.0 * PI * u_phi;
    Vec3::new(s * phi.cos(), s * phi.sin(), cos_theta)
}

/// Midpoint quadrature of `∫ g(m) dω_m` over the upper hemisphere `m.z >= 0`.
fn integrate_hemisphere<G: Fn(Vec3<f64>) -> f64>(n_theta: usize, n_phi: usize, g: G) -> f64 {
    let dt = 0.5 * PI / n_theta as f64;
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

/// Specular reflection of `wo` about the microfacet normal `m`.
fn reflect(wo: Vec3<f64>, m: Vec3<f64>) -> Vec3<f64> {
    m * (2.0 * wo.dot(m)) - wo
}

/// Schlick approximation of the Fresnel reflectance, used as a non-constant test F.
fn schlick(cos_theta: f64) -> f64 {
    let x = (1.0 - cos_theta).clamp(0.0, 1.0);
    0.04 + 0.96 * x.powi(5)
}

/// Mean and standard error of the mean.
fn mean_and_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Terms: PH-08-084
#[test]
fn projected_area_normalization_is_one() {
    for alpha in [0.05, 0.3, 1.0] {
        let g = Ggx::new(alpha);
        // The integrand is independent of φ, so a few φ cells are enough.
        let v = integrate_hemisphere(400_000, 4, |m| g.d(m) * m.z);
        assert!(
            (v - 1.0).abs() < 1e-4,
            "alpha={alpha}: projected-area normalization = {v}"
        );
    }
}

/// Terms: PH-08-084
#[test]
fn visible_normal_normalization_equals_cos_o() {
    // ∫ G1(wo) max(0, wo·m) D(m) dω_m = wo·n (Heitz 2014 Eq. 2 and the projected-area identity).
    let cases = [
        (0.3, 0.0_f64.to_radians(), 4000, 512),
        (0.3, 30.0_f64.to_radians(), 4000, 512),
        (0.3, 60.0_f64.to_radians(), 4000, 512),
        (0.3, 80.0_f64.to_radians(), 4000, 512),
        (1.0, 30.0_f64.to_radians(), 4000, 512),
        (1.0, 60.0_f64.to_radians(), 4000, 512),
        (1.0, 80.0_f64.to_radians(), 4000, 512),
        // Narrow lobe: only needs the normal direction, so φ can be coarse.
        (0.05, 0.0_f64.to_radians(), 40_000, 4),
    ];
    for (alpha, theta_o, nt, np) in cases {
        let g = Ggx::new(alpha);
        let wo = dir(theta_o, 0.0);
        let g1 = g.g1(wo);
        let v = integrate_hemisphere(nt, np, |m| g1 * wo.dot(m).max(0.0) * g.d(m));
        assert!(
            (v - wo.z).abs() < 1e-3,
            "alpha={alpha}, theta_o={theta_o}: visible-normal normalization = {v}, expected {}",
            wo.z
        );
    }
}

/// Terms: PH-08-084
#[test]
fn white_furnace_albedo_approaches_one_for_small_alpha() {
    let wo = dir(45.0_f64.to_radians(), 0.0);
    let n: u32 = 200_000;
    let rng = Rng::new(1, 0);

    // With F = 1, each importance-sampled contribution f cosθ_i / pdf equals G2/G1 <= 1.
    let mut mean_for_small_alpha = 0.0;
    for alpha in [0.01, 0.3, 1.0] {
        let g = Ggx::new(alpha);
        let contributions: Vec<f64> = (0..n)
            .map(|i| match g.sample_reflection(wo, &rng, i, 0, 0) {
                Some(s) => g.brdf(s.wi, wo, |_| 1.0) * s.wi.z / s.pdf,
                None => 0.0,
            })
            .collect();
        for &c in &contributions {
            assert!(
                c <= 1.0 + 1e-12,
                "alpha={alpha}: contribution {c} exceeds 1"
            );
        }
        let (mean, se) = mean_and_se(&contributions);
        if alpha < 0.1 {
            mean_for_small_alpha = mean;
        }
        assert!(mean <= 1.0 + 5.0 * se, "alpha={alpha}: albedo {mean} > 1");
    }
    assert!(
        mean_for_small_alpha >= 0.99,
        "alpha=0.01: white-furnace albedo {mean_for_small_alpha} < 0.99"
    );
}

/// Terms: PH-08-006
#[test]
fn brdf_is_reciprocal() {
    let g = Ggx::new(0.3);
    let rng = Rng::new(7, 1);
    for k in 0..10_000u32 {
        let wi = dir_from_uniform(rng.uniform_f64(k, 0, 0).max(1e-9), rng.uniform_f64(k, 0, 1));
        let wo = dir_from_uniform(rng.uniform_f64(k, 0, 2).max(1e-9), rng.uniform_f64(k, 0, 3));
        let a = g.brdf(wi, wo, schlick);
        let b = g.brdf(wo, wi, schlick);
        assert!(
            (a - b).abs() <= 1e-12 * a.abs().max(1.0),
            "k={k}: f(wi,wo)={a} != f(wo,wi)={b}"
        );
    }
}

/// Terms: PH-08-006, PH-08-084
#[test]
fn sampling_pdf_is_consistent_normalized_and_unbiased() {
    let n: u32 = 200_000;
    let wo = dir(40.0_f64.to_radians(), 0.3);

    for alpha in [0.3, 1.0] {
        let g = Ggx::new(alpha);

        // (a) The pdf of wi integrates to one over all reflected directions, i.e.
        //     ∫ D_wo(m) dω_m = 1 over the whole hemisphere of m.
        let total = integrate_hemisphere(4000, 512, |m| {
            if wo.dot(m) > 0.0 {
                g.visible_normal_pdf(wo, m)
            } else {
                0.0
            }
        });
        assert!(
            (total - 1.0).abs() < 1e-3,
            "alpha={alpha}: pdf total = {total}"
        );

        // The part that reflects above the horizon, P_valid = ∫_{wi.z>0} p(wi) dωi.
        // Samples with wi below the horizon are rejected (return None), so the
        // sampler's valid fraction must equal P_valid.
        let p_valid_num = integrate_hemisphere(4000, 512, |m| {
            if wo.dot(m) > 0.0 && reflect(wo, m).z > 0.0 {
                g.visible_normal_pdf(wo, m)
            } else {
                0.0
            }
        });

        let rng = Rng::new(11, 2);
        let mut valid = 0u32;
        let mut contributions = Vec::with_capacity(n as usize);
        for i in 0..n {
            match g.sample_reflection(wo, &rng, i, 0, 0) {
                Some(s) => {
                    valid += 1;
                    // (b) Pdf returned by the sampler matches the stand-alone pdf.
                    let p_ref = g.reflection_pdf(wo, s.wi);
                    assert!(
                        (s.pdf - p_ref).abs() <= 1e-9 * s.pdf.max(1.0),
                        "alpha={alpha}, pixel={i}: sampler pdf {} != reflection_pdf {p_ref}",
                        s.pdf
                    );
                    contributions.push(g.brdf(s.wi, wo, schlick) * s.wi.z / s.pdf);
                }
                None => contributions.push(0.0),
            }
        }
        let p_hat = valid as f64 / n as f64;
        let se_p = (p_hat * (1.0 - p_hat) / n as f64).sqrt();
        assert!(
            (p_hat - p_valid_num).abs() <= 5.0 * se_p.max(1e-9),
            "alpha={alpha}: valid fraction MC {p_hat} vs quadrature {p_valid_num} (se {se_p})"
        );

        // (c) MC estimate of ∫_{wi.z>0} f cosθ_i dω_i vs quadrature in m space
        //     (dω_i = 4 |wo·m| dω_m).
        let numeric = integrate_hemisphere(4000, 512, |m| {
            let cos_om = wo.dot(m);
            if cos_om <= 0.0 {
                return 0.0;
            }
            let wi = reflect(wo, m);
            if wi.z <= 0.0 {
                return 0.0;
            }
            g.brdf(wi, wo, schlick) * wi.z * 4.0 * cos_om
        });
        let (mc, se) = mean_and_se(&contributions);
        assert!(
            (mc - numeric).abs() <= 5.0 * se,
            "alpha={alpha}: MC {mc} vs quadrature {numeric} (se {se})"
        );
    }
}
