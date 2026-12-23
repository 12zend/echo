//! Tests for the wind-roughened sea surface (`echo_optmat::ocean`).
//!
//! Independent references used here (none of them is the implementation's own formula):
//! - erf / erfc: composite Simpson quadrature of the defining integral.
//! - Smith masking Lambda: quadrature of the 1-D slope integral
//!   `Lambda(c) = (1/c) ∫_c^∞ (s − c) p(s) ds` (ray-masking form, derived in the test).
//! - Slope density and its variance: quadrature on a grid.
//! - Facet reflection geometry and normal-distribution normalisation: direct Monte Carlo of
//!   Gaussian facets (`echo_core::rng`).
//! - Brewster angle: `echo_optmat::fresnel::brewster_angle`.
//! - Wind dependence: the Cox & Munk (1954) fit quoted in arXiv:2210.05456, Eq. (12).
//!
//! Terms: (none in coverage yet; see data/optics/ocean/README.md)

use core::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Density, Length, Temperature, Velocity};
use echo_optmat::fresnel::{ComplexIor, amplitudes, brewster_angle};
use echo_optmat::ocean::{
    CoxMunkFit, GaussianSlopes, SeaSurface, ShadowingMode, SlopeVariance, erf, erfc, smith_lambda,
    water_ior,
};

/// Composite Simpson rule on `[a, b]` with `n` (even) intervals.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut s = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        s += w * f(a + h * i as f64);
    }
    s * h / 3.0
}

fn wind(u: f64) -> Velocity<f64> {
    Velocity::new(u)
}

/// Water at 0 °C (273.15 K) and 999.84 kg m^-3 (the R9-97 density in `data/optics/liquid/README.md`), 550 nm.
fn water_550nm() -> ComplexIor {
    water_ior(
        Length::new(550.0e-9),
        Temperature::new(273.15),
        Density::new(999.84),
    )
    .expect("water optical constants at 550 nm")
}

fn surface(u: f64, shadow: ShadowingMode) -> SeaSurface {
    let fit = CoxMunkFit::load().expect("cox_munk_1954.toml");
    SeaSurface::new(fit.variance(wind(u)), water_550nm(), shadow)
}

fn unit(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z).normalized()
}

/// Mirror reflection of the direction `wi` (towards the source) about the facet normal `h`.
fn reflect(wi: Vec3<f64>, h: Vec3<f64>) -> Vec3<f64> {
    h * (2.0 * wi.dot(h)) - wi
}

#[test]
fn fit_matches_cox_munk_equation_12_as_quoted() {
    // Cox & Munk (1956) p. 431 (checked on the page image): sigma_u² = 3.16e-3 W, sigma_c² =
    // 3.0e-3 + 1.92e-3 W, and the total 3.0e-3 + 5.12e-3 W as a separate regression.
    let fit = CoxMunkFit::load().expect("cox_munk_1954.toml");
    let v = fit.variance(wind(10.0));
    assert!((v.upwind - 0.0316).abs() < 1e-12, "upwind {}", v.upwind);
    assert!(
        (v.crosswind - 0.0222).abs() < 1e-12,
        "crosswind {}",
        v.crosswind
    );
    assert!((fit.total_variance(wind(10.0)) - 0.0542).abs() < 1e-12);
    assert!(fit.is_fitted_wind(wind(14.0)));
    assert!(
        !fit.is_fitted_wind(wind(15.0)),
        "15 m/s is an extrapolation"
    );
}

#[test]
fn slope_density_is_normalised_with_the_declared_variances() {
    let g = GaussianSlopes::from_variance(SlopeVariance {
        upwind: 0.03,
        crosswind: 0.02,
    });
    let (sx, sy) = (0.03f64.sqrt(), 0.02f64.sqrt());
    let n = 600;
    let (mut norm, mut vxx, mut vyy) = (0.0, 0.0, 0.0);
    let h = 2.0 * 9.0 * sx / n as f64;
    let hy = 2.0 * 9.0 * sy / n as f64;
    for i in 0..n {
        let zx = -9.0 * sx + (i as f64 + 0.5) * h;
        for j in 0..n {
            let zy = -9.0 * sy + (j as f64 + 0.5) * hy;
            let p = g.density(zx, zy);
            norm += p * h * hy;
            vxx += zx * zx * p * h * hy;
            vyy += zy * zy * p * h * hy;
        }
    }
    assert!((norm - 1.0).abs() < 1e-6, "normalisation {norm}");
    assert!((vxx - 0.03).abs() < 1e-6, "upwind variance {vxx}");
    assert!((vyy - 0.02).abs() < 1e-6, "crosswind variance {vyy}");
}

#[test]
fn erf_and_erfc_match_quadrature() {
    for &x in &[0.3, 1.0, 2.0, 2.9, 3.1, 3.5, 4.5] {
        // erfc(x) = 2/sqrt(pi) ∫_x^∞ exp(-t²) dt, truncated at x + 12.
        let q = 2.0 / PI.sqrt() * simpson(|t| (-t * t).exp(), x, x + 12.0, 40_000);
        let e = erfc(x);
        assert!(
            (e - q).abs() <= 1e-9 * q.abs().max(1e-300) + 1e-15,
            "erfc({x}) = {e}, quadrature {q}"
        );
        assert!((erf(x) + erfc(x) - 1.0).abs() < 1e-12);
    }
    assert!((erf(-0.7) + erf(0.7)).abs() < 1e-14, "erf must be odd");
}

/// Smith's Lambda by the 1-D slope integral: `(1/c) ∫_c^∞ (s − c) p(s) ds` with a Gaussian
/// slope pdf of variance `sigma²` along the direction. `c` is cot(theta).
fn lambda_by_slope_integral(c: f64, sigma: f64) -> f64 {
    let p = |s: f64| (-(s * s) / (2.0 * sigma * sigma)).exp() / (2.0 * PI * sigma * sigma).sqrt();
    simpson(|s| (s - c) * p(s), c, c + 12.0 * sigma, 40_000) / c
}

#[test]
fn smith_lambda_matches_the_1d_slope_integral() {
    for &c in &[0.2, 1.0, 3.0] {
        for &sigma in &[0.05, 0.2] {
            let num = lambda_by_slope_integral(c, sigma);
            let got = smith_lambda(c, sigma);
            // Absolute floor: for large a both values underflow towards zero.
            assert!(
                (got - num).abs() <= 1e-8 * num.abs() + 1e-300,
                "c = {c}, sigma = {sigma}: {got} vs {num}"
            );
        }
    }
}

#[test]
fn shadowing_is_stronger_along_the_wind_than_across_it() {
    // Upwind slopes are rougher (sigma_u > sigma_c), so the masking term along x is larger.
    let g = GaussianSlopes::from_variance(fit_variance(10.0));
    let up = smith_lambda(0.5, g.variance_towards(0.0).sqrt());
    let cross = smith_lambda(0.5, g.variance_towards(PI / 2.0).sqrt());
    assert!(up > cross, "upwind {up}, crosswind {cross}");
}

fn fit_variance(u: f64) -> SlopeVariance {
    CoxMunkFit::load().expect("fit").variance(wind(u))
}

#[test]
fn reciprocity_holds_for_an_asymmetric_wind() {
    let s = surface(10.0, ShadowingMode::Smith);
    let a = unit(0.5, 0.3, 0.8);
    let b = unit(-0.2, 0.6, 0.7);
    let fab = s.brdf(a, b).expect("above horizon");
    let fba = s.brdf(b, a).expect("above horizon");
    assert!((fab - fba).abs() <= 1e-12 * fab.abs(), "{fab} vs {fba}");
}

#[test]
fn albedo_does_not_exceed_one_and_approaches_fresnel_for_flat_sea() {
    // Albedo by slope-space quadrature: ∫ f cos_o dω_o with dω_o = 4 (wi·h) h_z³ dζ.
    for &u in &[0.5, 2.0, 5.0, 10.0, 14.0, 15.0] {
        for &theta_i in &[5.0f64, 30.0, 60.0, 75.0] {
            let s = surface(u, ShadowingMode::Smith);
            let a = albedo(&s, theta_i.to_radians(), 240);
            assert!(a <= 1.0 + 1e-6, "U {u}, theta {theta_i}: albedo {a}");
            assert!(a > 0.0);
        }
    }
    // Small slopes (U = 1 m/s): the reflected energy is the Fresnel reflectance.
    let s = surface(1.0, ShadowingMode::Smith);
    for &theta_i in &[30.0f64, 45.0] {
        let a = albedo(&s, theta_i.to_radians(), 320);
        let f = amplitudes(ComplexIor::real(1.0), water_550nm(), theta_i.to_radians());
        let fres = 0.5 * (f.r_p.norm_sqr() + f.r_s.norm_sqr());
        assert!(
            (a - fres).abs() < 0.02,
            "theta {theta_i}: albedo {a}, Fresnel {fres}"
        );
    }
}

#[test]
fn shadowing_reduces_grazing_albedo() {
    let with = albedo(
        &surface(10.0, ShadowingMode::Smith),
        80f64.to_radians(),
        240,
    );
    let without = albedo(&surface(10.0, ShadowingMode::None), 80f64.to_radians(), 240);
    assert!(with < without, "shadowed {with} vs unshadowed {without}");
}

/// ∫ f cos_o dω_o over the upper hemisphere, using `dω_o = 4 (wi·h) h_z³ dζ`.
fn albedo(s: &SeaSurface, theta_i: f64, n: usize) -> f64 {
    let wi = Vec3::new(theta_i.sin(), 0.0, theta_i.cos());
    let sx = s.slopes().variances().upwind.sqrt();
    let sy = s.slopes().variances().crosswind.sqrt();
    let half = 9.0;
    let (hx, hy) = (2.0 * half * sx / n as f64, 2.0 * half * sy / n as f64);
    let mut sum = 0.0;
    for i in 0..n {
        let zx = -half * sx + (i as f64 + 0.5) * hx;
        for j in 0..n {
            let zy = -half * sy + (j as f64 + 0.5) * hy;
            let h = unit(-zx, -zy, 1.0);
            let wo = reflect(wi, h);
            if wo.z <= 0.0 {
                continue;
            }
            let f = s.brdf(wi, wo).unwrap_or(0.0);
            let jac = 4.0 * wi.dot(h) * h.z.powi(3);
            sum += f * wo.z * jac * hx * hy;
        }
    }
    sum
}

#[test]
fn facet_monte_carlo_agrees_with_the_normal_distribution() {
    // Direct sampling of Gaussian facets gives the reflected-direction density
    // D(h) h_z / (4 cos_d). The cap probability must agree with the model's D.
    let s = surface(10.0, ShadowingMode::None);
    let theta_i = 0.5f64; // about 29 degrees
    let wi = Vec3::new(theta_i.sin(), 0.0, theta_i.cos());
    let w0 = reflect(wi, Vec3::new(0.0, 0.0, 1.0));
    // A wide cap (0.3 rad) puts the facets at tilts where D's h_z⁴ factor matters (about 10 %
    // per 0.3 rad); 10⁶ samples give a standard error of about 0.4 % of the probability.
    let radius = 0.3f64;
    let cos_r = radius.cos();
    let n_mc = 1_000_000u32;
    let rng = Rng::new(2026, 7);
    let sx = s.slopes().variances().upwind.sqrt();
    let sy = s.slopes().variances().crosswind.sqrt();
    let mut hits = 0u64;
    for i in 0..n_mc {
        let u1 = rng.uniform_f64(0, i, 0).max(1e-300);
        let u2 = rng.uniform_f64(0, i, 1);
        let r = (-2.0 * u1.ln()).sqrt();
        let zx = sx * r * (2.0 * PI * u2).cos();
        let zy = sy * r * (2.0 * PI * u2).sin();
        let h = unit(-zx, -zy, 1.0);
        let wo = reflect(wi, h);
        if wo.z > 0.0 && wo.dot(w0) >= cos_r {
            hits += 1;
        }
    }
    let p_mc = hits as f64 / n_mc as f64;

    // Model: ∫_cap D(h) h_z / (4 cos_d) dω_o with dω_o = 4 cos_d dω_h and dω_h = h_z³ dζ.
    // The cap is an indicator on the grid, so the grid must be fine: n = 400 gives an error of
    // about 1.6 %, n = 800 to 2400 agree within 0.3 % (checked when this test was written).
    let n = 1200;
    let half = 9.0;
    let (hx, hy) = (2.0 * half * sx / n as f64, 2.0 * half * sy / n as f64);
    let mut p_model = 0.0;
    for i in 0..n {
        let zx = -half * sx + (i as f64 + 0.5) * hx;
        for j in 0..n {
            let zy = -half * sy + (j as f64 + 0.5) * hy;
            let h = unit(-zx, -zy, 1.0);
            let wo = reflect(wi, h);
            if wo.z > 0.0 && wo.dot(w0) >= cos_r {
                p_model += s.normal_distribution(h) * h.z.powi(4) * hx * hy;
            }
        }
    }
    let se = (p_mc * (1.0 - p_mc) / n_mc as f64).sqrt();
    assert!(
        (p_mc - p_model).abs() < 5.0 * se,
        "MC {p_mc} ± {se}, model {p_model}"
    );
}

#[test]
fn brewster_facet_gives_the_maximum_linear_polarisation() {
    let s = surface(10.0, ShadowingMode::Smith);
    let n_water = water_550nm().n;
    let theta_b = brewster_angle(1.0, n_water);
    let wi = unit(0.6, 0.0, 0.8);
    let mut best = (0.0f64, 0.0f64);
    for k in 1..800 {
        // Facet tilt in the x-z plane, from -80 to +80 degrees. The facet at theta_d = Brewster
        // is on the negative side for this incidence (theta_i - theta_d < 0).
        let t = -1.4 + 2.8 * k as f64 / 800.0;
        let h = Vec3::new(t.sin(), 0.0, t.cos());
        let wo = reflect(wi, h);
        if wo.z <= 0.0 {
            continue;
        }
        let theta_d = wi.dot(h).clamp(-1.0, 1.0).acos();
        if theta_d >= PI / 2.0 - 1e-3 {
            continue;
        }
        let m = s.brdf_mueller(wi, wo).expect("above horizon").m;
        let dolp = m[1][0].abs() / m[0][0];
        assert!(dolp <= 1.0 + 1e-12, "DoLP {dolp} above 1");
        if dolp > best.1 {
            best = (theta_d, dolp);
        }
    }
    assert!(
        (best.0 - theta_b).abs() < 0.5f64.to_radians(),
        "peak at {}, Brewster {theta_b}",
        best.0
    );
    assert!(best.1 > 0.999, "peak DoLP {}", best.1);
}

#[test]
fn glint_spreads_with_wind() {
    // Cap probability around the specular direction falls as the wind (and slope variance) grows.
    let weak = surface(5.0, ShadowingMode::None);
    let strong = surface(10.0, ShadowingMode::None);
    let wi = Vec3::new(0.5f64.sin(), 0.0, 0.5f64.cos());
    let w0 = reflect(wi, Vec3::new(0.0, 0.0, 1.0));
    let cap = |s: &SeaSurface| {
        let n = 300;
        let sx = s.slopes().variances().upwind.sqrt();
        let sy = s.slopes().variances().crosswind.sqrt();
        let half = 9.0;
        let (hx, hy) = (2.0 * half * sx / n as f64, 2.0 * half * sy / n as f64);
        let mut p = 0.0;
        for i in 0..n {
            let zx = -half * sx + (i as f64 + 0.5) * hx;
            for j in 0..n {
                let zy = -half * sy + (j as f64 + 0.5) * hy;
                let h = unit(-zx, -zy, 1.0);
                let wo = reflect(wi, h);
                if wo.z > 0.0 && wo.dot(w0) >= 0.1f64.cos() {
                    p += s.normal_distribution(h) * h.z.powi(4) * hx * hy;
                }
            }
        }
        p
    };
    assert!(cap(&weak) > cap(&strong));
}
