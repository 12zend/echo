//! Solar-disk next-event estimation (T-0038): closed-form and cross-strategy tests.
//!
//! Reference values do not use the path tracer:
//! - Lambertian surface facing the Sun with albedo ρ(λ): the disk irradiance is
//!   E = π sin²α B(λ) (exact for the T0 limb law, see `echo_optmat::emission::sun`), so the
//!   radiance is L = ρ E / π = ρ sin²α B(λ). The sphere top is the only lit point, so the path
//!   returns the direct term alone.
//! - Half-plane occluder (here a rectangle at height h covering x < 0) above a Lambertian
//!   ground, Sun overhead. A ground point at x sees direction (θ, φ) unless x + h tanθ cosφ < 0.
//!   The fully dark and fully lit boundaries are x = ∓h tanα, and the visible fraction in between
//!   is a one-dimensional integral over θ with the limb weight g(μ) (computed below in closed form
//!   in φ).
//! - The three strategies (NEE only, BSDF only, MIS) share one expectation, so their means must
//!   agree within the combined standard error.
//!
//! Error budget:
//! - Each path is one sample. The mean over paths of the channel ratio Y = L_i / (ρ_i sin²α B_i)
//!   is an unbiased estimate with the standard error from the per-path spread. The hero offset is
//!   stratified (`u = (s + 1/2)/M`), so the wavelength quadrature has error well below 1e-4.
//! - The tests require the standard error below `REL_TOL / 3` (or report it), so the mean check
//!   is not vacuous.
//!
//! Terms: PH-08-087, PH-08-059, PH-08-058

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance, Temperature};
use echo_light::geometry::{Plane, Ray, Shape, Sphere, Triangle};
use echo_light::integrator::{
    Material, PathConfig, Primitive, Scene, SunDisk, SunSampling, angular_radius, trace_path,
};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use echo_optmat::emission::sun::{SunModel, limb_darkening};

const REL_TOL: f64 = 1e-3;
const SEED: u64 = 0x5EED_0038;
/// Default parameter set loaded from `params/` (single source of truth for
/// constants and solar values, ADR-0002 §2).
fn params() -> &'static echo_params::ParamSet {
    static PARAMS: std::sync::OnceLock<echo_params::ParamSet> = std::sync::OnceLock::new();
    PARAMS.get_or_init(|| {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params");
        echo_params::Registry::load_dir(dir)
            .expect("load params")
            .with_overrides(&echo_params::Overrides::new())
            .expect("default param set")
    })
}

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn constants() -> PlanckConstants {
    static C: std::sync::OnceLock<PlanckConstants> = std::sync::OnceLock::new();
    *C.get_or_init(|| PlanckConstants::from_params(params()).expect("planck constants"))
}

fn sun_model() -> SunModel {
    static S: std::sync::OnceLock<SunModel> = std::sync::OnceLock::new();
    *S.get_or_init(|| SunModel::from_params(params()).expect("sun model"))
}

/// Nominal angular radius of the Sun seen from 1 au (`astro.sun.radius`, `astro.au`).
fn nominal_alpha() -> f64 {
    let p = params();
    let r: Length = p.get("astro.sun.radius").expect("astro.sun.radius");
    let au: Length = p.get("astro.au").expect("astro.au");
    angular_radius(r, au)
}

fn sun_disk(dir: Vec3<f64>, half_angle: f64) -> SunDisk {
    SunDisk::new(sun_model(), constants(), dir, half_angle)
}

/// Blackbody spectral radiance B(λ, T_eff) at `nm`, SI (W sr⁻¹ m⁻² m⁻¹).
fn planck(nm: f64) -> f64 {
    spectral_radiance(&constants(), Length::new(nm * 1e-9), sun_model().t_eff).value()
}

/// Piecewise-linear spectrum from `(nm, value)` points.
fn spectrum(points: &[(f64, f64)]) -> Spectrum {
    let pts: Vec<(Length, f64)> = points
        .iter()
        .map(|&(nm, val)| (Length::new(nm * 1e-9), val))
        .collect();
    Spectrum::new(&pts).unwrap()
}

/// Coloured albedo of the spectral tests, all values in [0, 1].
fn coloured_albedo() -> Spectrum {
    spectrum(&[
        (360.0, 0.3),
        (500.0, 0.4),
        (600.0, 0.6),
        (700.0, 0.7),
        (830.0, 0.5),
    ])
}

/// Running mean and standard error of a scalar estimator.
#[derive(Default)]
struct Mean {
    n: f64,
    sum: f64,
    sum_sq: f64,
}

impl Mean {
    fn add(&mut self, x: f64) {
        self.n += 1.0;
        self.sum += x;
        self.sum_sq += x * x;
    }

    fn mean(&self) -> f64 {
        self.sum / self.n
    }

    fn std_err(&self) -> f64 {
        let mean = self.mean();
        let var = (self.sum_sq / self.n - mean * mean).max(0.0) * self.n / (self.n - 1.0);
        (var / self.n).sqrt()
    }
}

/// Channel average of `L_i / norm(λ_i)` for one path.
fn channel_ratio(
    waves: &SampledWavelengths<4>,
    l: &[SpectralRadiance; 4],
    norm: impl Fn(f64) -> f64,
) -> f64 {
    let nm = waves.nm();
    let mut acc = 0.0;
    for i in 0..4 {
        acc += l[i].value() / norm(nm[i]);
    }
    acc / 4.0
}

/// Runs `paths` paths from one ray with stratified hero wavelengths. `norm` gives the reference
/// radiance per wavelength, and the returned statistics are over the channel-averaged ratio.
fn estimate(
    scene: &Scene,
    ray: Ray,
    config: &PathConfig,
    paths: u32,
    stream: u32,
    norm: impl Fn(f64) -> f64,
) -> Mean {
    let rng = Rng::new(SEED, stream);
    let mut mean = Mean::default();
    for s in 0..paths {
        let u = (f64::from(s) + 0.5) / f64::from(paths);
        let waves = SampledWavelengths::<4>::sample_hero(u);
        let l = trace_path(scene, ray, &waves, &rng, 0, s, config);
        mean.add(channel_ratio(&waves, &l, &norm));
    }
    mean
}

/// Visible fraction of the Sun's irradiance at ground point `x` (metres, on the line y = 0,
/// z = 0) for an occluder covering `x' < 0` at height `h` and a Sun overhead with angular
/// radius `alpha`. Weighted with the limb law. The φ-integral is closed form:
/// the visible φ-set is `cos φ >= c` with `c = -x / (h tanθ)`, of measure `2 arccos(c)`.
fn expected_visible_fraction(alpha: f64, h: f64, x: f64) -> f64 {
    let s = alpha.sin();
    let n = 4000;
    let mut vis = 0.0;
    let mut all = 0.0;
    for iu in 0..n {
        let u = (f64::from(iu) + 0.5) / f64::from(n);
        let mu = (1.0 - u * u).sqrt();
        let weight = limb_darkening(mu) * u;
        let tan_theta = s * u / (1.0 - s * s * u * u).sqrt();
        let c = (-x / (h * tan_theta)).clamp(-1.0, 1.0);
        vis += weight * c.acos() / std::f64::consts::PI;
        all += weight;
    }
    vis / all
}

/// A Lambertian surface facing the Sun, with albedo ρ(λ), sees the disk irradiance
/// E = π sin²α B(λ). The radiance is ρ(λ) sin²α B(λ), exact for the T0 limb law.
/// The sphere top is the only lit point, so the path returns the direct term alone.
#[test]
fn lambert_facing_sun_matches_albedo_times_disk_irradiance() {
    let alpha = nominal_alpha();
    let s2 = alpha.sin().powi(2);
    let rho = coloured_albedo();

    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::lambertian(rho.clone()),
    ));
    scene.set_sun(sun_disk(v(0.0, 1.0, 0.0), alpha));

    let ray = Ray::new(v(0.0, 10.0, 0.0), v(0.0, -1.0, 0.0));
    let stats = estimate(&scene, ray, &PathConfig::default(), 1_000_000, 1, |nm| {
        rho.eval(Length::new(nm * 1e-9)) * s2 * planck(nm)
    });

    let (mean, se) = (stats.mean(), stats.std_err());
    eprintln!("lambert facing sun: mean ratio {mean:.6}, std err {se:.2e}");
    assert!(
        se < REL_TOL / 3.0,
        "standard error {se:e} too large for the check"
    );
    assert!(
        (mean - 1.0).abs() <= REL_TOL,
        "ρ E_sun / π mismatch: mean ratio {mean}, expected 1 within {REL_TOL}"
    );
}

/// Penumbra of a finite occluder: the boundaries are x = ∓h tanα (exact zero and full light
/// outside), and inside the penumbra the visible fraction matches the limb-weighted geometric
/// integral. All paths start on the ground directly under the occluder edge region.
#[test]
fn penumbra_width_follows_angular_radius() {
    let alpha = nominal_alpha();
    let h = 2.0;
    let h_tan = h * alpha.tan();
    let s2 = alpha.sin().powi(2);
    let rho = coloured_albedo();

    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    // Ground: Lambertian, normal up.
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(rho.clone()),
    ));
    // Occluder: a rectangle at height h covering x in [-1000, 0], z in [-1000, 1000]. Zero albedo,
    // so it absorbs and adds no indirect light.
    let black = Material::lambertian(spectrum(&[(360.0, 0.0), (830.0, 0.0)]));
    for tri in [
        Triangle::new(
            v(-1000.0, h, -1000.0),
            v(0.0, h, -1000.0),
            v(0.0, h, 1000.0),
        ),
        Triangle::new(
            v(-1000.0, h, -1000.0),
            v(0.0, h, 1000.0),
            v(-1000.0, h, 1000.0),
        ),
    ] {
        scene.push(Primitive::new(Shape::Triangle(tri), black.clone()));
    }
    scene.set_sun(sun_disk(v(0.0, 1.0, 0.0), alpha));

    let config = PathConfig::default();
    let norm = |nm: f64| rho.eval(Length::new(nm * 1e-9)) * s2 * planck(nm);
    let paths = 200_000;

    // Fully dark: every direction of the Sun is blocked, so the radiance is exactly zero.
    let dark_x = -1.5 * h_tan;
    let dark = estimate(
        &scene,
        Ray::new(v(dark_x, 1.0, 0.0), v(0.0, -1.0, 0.0)),
        &config,
        paths,
        2,
        norm,
    );
    assert!(
        dark.sum_sq == 0.0,
        "fully dark point received light (sum of squares {})",
        dark.sum_sq
    );

    // Penumbra and fully lit points. Each mean is compared with the geometric visible fraction.
    for (stream, k) in [(3, -0.5), (4, 0.0), (5, 0.5), (6, 1.5)] {
        let x = k * h_tan;
        let stats = estimate(
            &scene,
            Ray::new(v(x, 1.0, 0.0), v(0.0, -1.0, 0.0)),
            &config,
            paths,
            stream,
            norm,
        );
        let expected = expected_visible_fraction(alpha, h, x);
        let (mean, se) = (stats.mean(), stats.std_err());
        eprintln!(
            "penumbra x = {k:+.1} h tanα: mean {mean:.6}, expected {expected:.6}, std err {se:.2e}"
        );
        assert!(
            (mean - expected).abs() <= (5.0 * se).max(REL_TOL),
            "visible fraction at x = {k} h tanα: mean {mean}, expected {expected}, std err {se}"
        );
    }
}

/// The three strategies share one expectation. The estimates must agree within the combined
/// standard error (5σ). The ground is tilted relative to the Sun, so the reference is the
/// strategy mean itself, not a closed form.
#[test]
fn nee_bsdf_and_mis_agree_statistically() {
    // A wider disk keeps the BSDF strategy's hit rate usable (the variance scales with 1/α²).
    let alpha = 0.3;
    let rho = coloured_albedo();
    let dir = v(0.3, 1.0, 0.2);

    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(rho.clone()),
    ));
    scene.set_sun(sun_disk(dir, alpha));

    let ray = Ray::new(v(0.0, 1.0, 0.0), v(0.0, -1.0, 0.0));
    let paths = 1_000_000;
    let norm = |nm: f64| planck(nm);

    let mut results = Vec::new();
    for (stream, sampling) in [
        (7, SunSampling::NeeOnly),
        (8, SunSampling::BsdfOnly),
        (9, SunSampling::Mis),
    ] {
        let config = PathConfig {
            sun_sampling: sampling,
            ..PathConfig::default()
        };
        let stats = estimate(&scene, ray, &config, paths, stream, norm);
        eprintln!(
            "{sampling:?}: mean {:.6}, std err {:.2e}",
            stats.mean(),
            stats.std_err()
        );
        results.push((stats.mean(), stats.std_err()));
    }

    for (name, (a, b)) in [
        ("NEE vs BSDF", (0, 1)),
        ("NEE vs MIS", (0, 2)),
        ("BSDF vs MIS", (1, 2)),
    ] {
        let (ma, sa) = results[a];
        let (mb, sb) = results[b];
        let tol = 5.0 * (sa * sa + sb * sb).sqrt();
        assert!(
            (ma - mb).abs() <= tol,
            "{name}: means {ma} and {mb} differ by more than 5σ = {tol}"
        );
    }
    // The estimate must not be zero, otherwise the agreement is vacuous.
    assert!(results[2].0 > 0.0);
}

/// The solar disk's sampling density integrates to one over the cap, and `solid_angle_pdf`
/// agrees with the density returned by `sample_direction`.
#[test]
fn sun_sampling_density_is_normalised_and_consistent() {
    let alpha = 0.05;
    let sun = sun_disk(v(0.3, 1.0, -0.4), alpha);

    // ∫ pdf dΩ over the cap, with dΩ = sinθ dθ dφ: midpoint in θ and φ, closed form in φ.
    let n = 2000;
    let mut total = 0.0;
    for it in 0..n {
        let theta = alpha * (f64::from(it) + 0.5) / f64::from(n);
        let mut phi_sum = 0.0;
        for ip in 0..n {
            let phi = std::f64::consts::TAU * (f64::from(ip) + 0.5) / f64::from(n);
            let (st, ct) = theta.sin_cos();
            // Direction at (θ, φ) around the disk axis.
            let dir = sun.direction() * ct
                + (sun.direction().cross(v(0.0, 0.0, 1.0)).normalized()) * (st * phi.cos())
                + (sun
                    .direction()
                    .cross(sun.direction().cross(v(0.0, 0.0, 1.0)).normalized()))
                    * (st * phi.sin());
            phi_sum += sun.solid_angle_pdf(dir.normalized()) * st;
        }
        total += phi_sum * (std::f64::consts::TAU / f64::from(n)) * (alpha / f64::from(n));
    }
    assert!((total - 1.0).abs() < 1e-4, "pdf integrates to {total}");

    // Sampling returns the density that `solid_angle_pdf` reports for the same direction.
    for k in 0..100 {
        let u1 = (f64::from(k) + 0.5) / 100.0;
        let u2 = (f64::from(k) * 0.37).fract();
        let s = sun.sample_direction(u1, u2);
        assert!(sun.contains(s.dir));
        let check = sun.solid_angle_pdf(s.dir);
        assert!(
            (check - s.pdf).abs() <= 1e-9 * s.pdf,
            "pdf mismatch: sampled {} vs evaluated {check}",
            s.pdf
        );
    }
}

/// The Sun's angular radius from R☉ and 1 au: asin(R/d) ≈ 0.2665°.
#[test]
fn nominal_angular_radius_is_quarter_degree() {
    let deg = nominal_alpha().to_degrees();
    assert!((deg - 0.2665).abs() < 1e-3, "angular radius {deg}°");
    // asin(x) = x + x³/6 + ..., so compare the sine with the ratio.
    let p = params();
    let r: Length = p.get("astro.sun.radius").expect("radius");
    let au: Length = p.get("astro.au").expect("au");
    assert!((nominal_alpha().sin() - r.value() / au.value()).abs() < 1e-12);
}
