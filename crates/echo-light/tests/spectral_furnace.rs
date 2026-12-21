//! Spectral white-furnace, spectral integrating-sphere, and dispersive-glass tests (T-0034).
//!
//! Reference values are closed-form and do not use the path tracer:
//! - convex Lambertian body with spectral albedo ρ(λ) in a flat environment L: each
//!   wavelength returns ρ(λ)L, so the XYZ of the image is ∫ cmf(λ) ρ(λ) L dλ;
//! - closed integrating sphere with spectral albedo ρ(λ) and flat wall emission Lₑ:
//!   L(λ) = Lₑ / (1 − ρ(λ)) (geometric series of bounces, the colour-bleeding closed form);
//! - smooth N-BK7 sphere in a flat environment: energy conservation, the radiance is L at
//!   every wavelength.
//!
//! Estimator: a sample of hero wavelengths `λ_i`, `i < 4`, has `pdf = 1/470` per nm for each
//! wavelength. The XYZ estimate is `(470/4) Σ_i cmf(λ_i) L_i` averaged over samples.
//!
//! Error budget:
//! - Lambert tests: the path values are deterministic (no roulette, one bounce), so the only
//!   error is the quadrature over the hero offset. The hero offset is stratified
//!   (`u = (s + 1/2)/M`), a midpoint rule with `M = 20 000` points, error well below 1e-4.
//! - Integrating sphere: the paths are random (roulette, direction). The test reports the
//!   standard error of the XYZ mean from the per-sample spread and requires it below
//!   `REL_TOL / 3`. The sample count `M` is set so that this holds with margin.
//! - Dispersive glass: each hero path carries `N·L` only in the hero channel and the
//!   radiance is deterministic (every transmission/reflection pair has product 1), so the
//!   XYZ estimate is a stratified quadrature with no path noise.
//!
//! Terms: PH-08-085, PH-08-038, PH-08-086

use std::path::Path;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{LAMBDA_RANGE_NM, SampledWavelengths, Spectrum, cie1931_2deg};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Ray, Shape, Sphere};
use echo_light::integrator::Camera;
use echo_light::integrator::{
    Material, PathConfig, Primitive, Scene, SpectralSurface, render, trace_path,
};
use echo_optmat::dispersion::Glass;

const REL_TOL: f64 = 1e-3;
const HERO_STRATA: u32 = 20_000;
const SEED: u64 = 0x5EED_0034;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

/// Piecewise-linear spectrum from `(nm, value)` points.
fn spectrum(points: &[(f64, f64)]) -> Spectrum {
    let pts: Vec<(Length, f64)> = points
        .iter()
        .map(|&(nm, val)| (Length::new(nm * 1e-9), val))
        .collect();
    Spectrum::new(&pts).unwrap()
}

/// Coloured albedo: red-ish walls reflect strongly, blue-ish walls weakly.
fn coloured_albedo() -> Spectrum {
    spectrum(&[
        (360.0, 0.3),
        (500.0, 0.4),
        (600.0, 0.6),
        (700.0, 0.7),
        (830.0, 0.5),
    ])
}

/// SI value of a spectral radiance of 1 W sr⁻¹ m⁻² nm⁻¹ (the unit `value()` reports).
fn unit_radiance() -> f64 {
    SpectralRadiance::from_w_per_sr_m2_nm(1.0).value()
}

/// Analytic XYZ of a spectral function over the CMF range (1 nm sum).
fn expected_xyz(f: impl Fn(f64) -> f64) -> [f64; 3] {
    let mut acc = [0.0; 3];
    for (nm, cmf) in cie1931_2deg().rows() {
        let val = f(nm);
        for (a, c) in acc.iter_mut().zip(cmf) {
            *a += c * val;
        }
    }
    acc
}

/// Per-sample XYZ estimate from one path (hero-sampled wavelengths).
fn per_sample_xyz(waves: &SampledWavelengths<4>, l: &[SpectralRadiance; 4]) -> [f64; 3] {
    let nm = waves.nm();
    let cmf = cie1931_2deg();
    let mut out = [0.0; 3];
    for (i, radiance) in l.iter().enumerate() {
        let c = cmf.eval(Length::new(nm[i] * 1e-9));
        for (o, ci) in out.iter_mut().zip(c) {
            *o += ci * radiance.value();
        }
    }
    out.map(|x| x * LAMBDA_RANGE_NM / 4.0)
}

/// Running mean and standard error of a vector estimator.
#[derive(Default)]
struct Accumulator {
    n: f64,
    sum: [f64; 3],
    sum_sq: [f64; 3],
}

impl Accumulator {
    fn add(&mut self, x: [f64; 3]) {
        self.n += 1.0;
        for ((sum, sum_sq), xk) in self.sum.iter_mut().zip(&mut self.sum_sq).zip(x) {
            *sum += xk;
            *sum_sq += xk * xk;
        }
    }

    fn mean(&self) -> [f64; 3] {
        self.sum.map(|s| s / self.n)
    }

    fn std_err(&self) -> [f64; 3] {
        let mut se = [0.0; 3];
        for (k, out) in se.iter_mut().enumerate() {
            let mean = self.sum[k] / self.n;
            let var = (self.sum_sq[k] / self.n - mean * mean).max(0.0) * self.n / (self.n - 1.0);
            *out = (var / self.n).sqrt();
        }
        se
    }
}

fn assert_xyz_close(actual: [f64; 3], expected: [f64; 3], rel: f64, what: &str) {
    for (k, name) in ["X", "Y", "Z"].iter().enumerate() {
        let err = ((actual[k] - expected[k]) / expected[k]).abs();
        assert!(
            err <= rel,
            "{what} {name}: actual {:e}, expected {:e}, relative error {err:e} > {rel:e}",
            actual[k],
            expected[k]
        );
    }
}

/// Convex sphere of radius 1 m at the origin, viewed from z = -10 m.
fn sphere_ray_from_front() -> Ray {
    Ray::new(v(0.0, 0.0, -10.0), v(0.0, 0.0, 1.0))
}

fn load_nbk7() -> Glass {
    let path = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/optics/glass/N-BK7.toml"
    ));
    Glass::load(path).expect("N-BK7 data file")
}

/// Convex spectral Lambertian sphere in a flat environment: one bounce, each path returns
/// ρ(λ)L exactly. The XYZ of the stratified estimate matches ∫ cmf ρ L dλ within REL_TOL.
#[test]
fn spectral_lambert_convex_follows_albedo_spectrum() {
    let env = unit_radiance();
    let rho = coloured_albedo();
    let mut scene = Scene::new(SpectralRadiance::from_w_per_sr_m2_nm(1.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::lambertian(rho.clone()),
    ));
    let ray = sphere_ray_from_front();
    let rng = Rng::new(SEED, 1);
    let config = PathConfig::default();

    let mut acc = Accumulator::default();
    for s in 0..HERO_STRATA {
        let u = (f64::from(s) + 0.5) / f64::from(HERO_STRATA);
        let waves = SampledWavelengths::<4>::sample_hero(u);
        let l = trace_path(&scene, ray, &waves, &rng, s, 0, &config);
        acc.add(per_sample_xyz(&waves, &l));
    }
    let expected = expected_xyz(|nm| rho.eval(Length::new(nm * 1e-9)) * env);
    assert_xyz_close(acc.mean(), expected, REL_TOL, "spectral convex Lambert");
}

/// Closed integrating sphere with coloured walls and flat wall emission. Each path bounces
/// until roulette stops it, so the per-sample estimate is random. The test requires the
/// standard error of the XYZ mean to be below REL_TOL / 3, then checks the mean against the
/// colour-bleeding closed form L(λ) = Lₑ / (1 − ρ(λ)).
#[test]
fn spectral_integrating_sphere_colour_bleeding_closed_form() {
    const PATHS: u32 = 1 << 23;
    let emitted = unit_radiance();
    let rho = coloured_albedo();
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::lambertian(rho.clone()).with_emission(SpectralRadiance::new(emitted)),
    ));
    // Camera at the centre: every path starts from the same ray and hits the wall at radius 1.
    let ray = Ray::new(v(0.0, 0.0, 0.0), v(0.0, 0.0, 1.0));
    let rng = Rng::new(SEED, 2);
    let config = PathConfig::default();

    let mut acc = Accumulator::default();
    for s in 0..PATHS {
        let u = (f64::from(s) + 0.5) / f64::from(PATHS);
        let waves = SampledWavelengths::<4>::sample_hero(u);
        let l = trace_path(&scene, ray, &waves, &rng, s, 0, &config);
        acc.add(per_sample_xyz(&waves, &l));
    }
    let expected = expected_xyz(|nm| emitted / (1.0 - rho.eval(Length::new(nm * 1e-9))));
    let se = acc.std_err();
    let mean = acc.mean();
    for k in 0..3 {
        assert!(
            se[k] / mean[k] < REL_TOL / 3.0,
            "integrating sphere: standard error {:e} too large for the tolerance (component {k})",
            se[k] / mean[k]
        );
    }
    assert_xyz_close(mean, expected, REL_TOL, "spectral integrating sphere");
}

/// Smooth N-BK7 sphere in a flat environment. Every path crosses a wavelength-dependent
/// interface, so the hero-only rule applies. The per-pixel mean over the four wavelengths is
/// L, and the spectral XYZ of the stratified hero estimate equals the XYZ of the environment.
/// The XYZ check fails if the hero weight N is omitted (the hero channel would be short by 4).
#[test]
fn nbk7_sphere_white_furnace_conserves_energy() {
    let env_value = unit_radiance();
    let glass = SpectralSurface::dielectric(load_nbk7(), 0.0).expect("N-BK7 covers 360-830 nm");
    let mut scene = Scene::new(SpectralRadiance::from_w_per_sr_m2_nm(1.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::surface(glass),
    ));
    let ray = sphere_ray_from_front();
    let rng = Rng::new(SEED, 3);
    let config = PathConfig::default();

    let mut acc = Accumulator::default();
    for s in 0..HERO_STRATA {
        let u = (f64::from(s) + 0.5) / f64::from(HERO_STRATA);
        let waves = SampledWavelengths::<4>::sample_hero(u);
        let l = trace_path(&scene, ray, &waves, &rng, s, 0, &config);
        acc.add(per_sample_xyz(&waves, &l));
    }
    let expected = expected_xyz(|_| env_value);
    assert_xyz_close(acc.mean(), expected, REL_TOL, "N-BK7 furnace XYZ");
}

/// Per-pixel check through the image renderer: the average over the four hero wavelengths
/// of every pixel equals L (the flat environment), within REL_TOL.
#[test]
fn nbk7_sphere_furnace_pixels_equal_environment() {
    let env_value = unit_radiance();
    let glass = SpectralSurface::dielectric(load_nbk7(), 0.0).expect("N-BK7 covers 360-830 nm");
    let mut scene = Scene::new(SpectralRadiance::from_w_per_sr_m2_nm(1.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::surface(glass),
    ));
    let camera = Camera::look_at(v(0.0, 0.0, -10.0), v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.12);
    let image = render(&scene, &camera, (8, 8), 64, SEED, 2, &PathConfig::default());
    for (i, px) in image.iter().enumerate() {
        let mean = px.iter().map(|l| l.value()).sum::<f64>() / 4.0;
        let err = ((mean - env_value) / env_value).abs();
        assert!(
            err <= REL_TOL,
            "pixel {i}: mean {mean:e}, relative error {err:e}"
        );
    }
}
