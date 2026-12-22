//! Participating media in the reference path tracer (T-0051).
//!
//! Reference values do not use the path tracer:
//! - Absorbing slab over a Lambertian floor, Sun at an oblique angle: the radiance seen straight
//!   down is `(ρ/π) ∫_disk L_Sun cosθ exp(−σ_a h (1 + 1/cosθ)) dΩ` (Beer–Lambert on the way down
//!   along `h / cosθ` and back up along `h`).
//! - White furnace: an albedo-1 medium inside a dielectric sphere under a uniform environment
//!   returns the environment radiance for every view.
//! - Thin sphere (τ ≤ 0.01): the single-scattering integral along the view ray with the Sun's
//!   attenuation to the sphere boundary, `∫ σ_s e^{−σ_t s} ∫_disk p_HG(ω·D) e^{−σ_t ℓ} L_Sun dΩ ds`.
//!   The remaining multiple scattering is estimated as `ω τ` relative and added to the tolerance.
//! - Split against the light tracer for an absorbing glass sphere: the unidirectional result
//!   with the caustic split on and off must agree block by block.
//!
//! Quadratures of the solar disk use midpoint grids on `SunDisk::sample_direction`, and the
//! wavelength dependence is tabulated on a 10 nm grid with linear interpolation. Both are built
//! from the disk and the Planck law only, not from the path tracer.
//!
//! Statistics: Monte Carlo means are checked within 5 standard errors (SE from the per-path
//! spread). Seeds are fixed, so the tests are deterministic.
//!
//! Test values, not defaults: the medium coefficients (σ_a, σ_s, g) and the disk half-angle of
//! the slab test (0.1 rad, so BSDF samples hit the disk often) are chosen for the tests. The
//! solar values of the other tests come from `params/`.
//!
//! Terms: PH-08-021, PH-08-022, PH-08-093, PH-08-051, PH-08-087

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Plane, Ray, Shape, Sphere};
use echo_light::integrator::light::{CameraConnector, LightConfig, Sensor, render_light};
use echo_light::integrator::{
    Camera, Material, PathConfig, Primitive, Scene, SpectralSurface, SunDisk, render, trace_path,
};
use echo_light::volume::{HenyeyGreenstein, MediumSpec};
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;

const SIGMA_LIMIT: f64 = 5.0;
const DISK_HALF_ANGLE: f64 = 0.02;
/// Test value (not the solar radius): a disk wide enough that the BSDF samples hit it often,
/// so that a wrong MIS weight for a specular boundary shows up in the statistics.
const SLAB_DISK_HALF_ANGLE: f64 = 0.1;
/// Quadrature grid per disk dimension for the reference integrals.
const DISK_GRID: u32 = 8;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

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

fn constant_glass(n: f64) -> Glass {
    let b1 = n * n - 1.0;
    let text = format!(
        "name = \"const\"\n[sellmeier]\nB = [{b1}, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n"
    );
    Glass::from_toml_str(&text).expect("constant glass")
}

fn spectrum(points: &[(f64, f64)]) -> Spectrum {
    let pts: Vec<(Length, f64)> = points
        .iter()
        .map(|&(nm, val)| (Length::new(nm * 1e-9), val))
        .collect();
    Spectrum::new(&pts).expect("spectrum")
}

fn flat(value: f64) -> Spectrum {
    spectrum(&[(360.0, value), (830.0, value)])
}

fn sun_at(dir: Vec3<f64>, half_angle: f64) -> SunDisk {
    let constants = PlanckConstants::from_params(params()).expect("constants");
    let model = SunModel::from_params(params()).expect("sun");
    SunDisk::new(model, constants, dir, half_angle)
}

/// Material of a dielectric with index `n` (constant, n = 1 gives a transparent boundary) and an
/// optional interior medium.
fn dielectric(n: f64, medium: Option<MediumSpec>) -> Material {
    let m = Material::surface(SpectralSurface::dielectric(constant_glass(n), 0.0).expect("range"));
    match medium {
        Some(spec) => m.with_interior(spec),
        None => m,
    }
}

/// Midpoint quadrature of `∫_disk L_Sun(λ, ω) g(ω) dΩ`, using the disk's own sampling density.
fn disk_integral(sun: &SunDisk, lambda: Length, g: impl Fn(Vec3<f64>) -> f64) -> f64 {
    let n = DISK_GRID;
    let mut sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            let u1 = (f64::from(i) + 0.5) / f64::from(n);
            let u2 = (f64::from(j) + 0.5) / f64::from(n);
            let s = sun.sample_direction(u1, u2);
            sum += sun.radiance(lambda, s.dir).value() * g(s.dir) / s.pdf;
        }
    }
    sum / f64::from(n * n)
}

/// Tabulates a reference over 360–830 nm on a 10 nm grid and interpolates linearly.
fn tabulate(f: impl Fn(Length) -> f64) -> impl Fn(Length) -> f64 {
    let nm: Vec<f64> = (0..=47).map(|k| 360.0 + 10.0 * f64::from(k)).collect();
    let values: Vec<f64> = nm.iter().map(|&x| f(Length::new(x * 1e-9))).collect();
    move |lambda: Length| {
        let x = lambda.value() * 1e9;
        let k = (((x - 360.0) / 10.0).floor() as usize).min(nm.len() - 2);
        let t = (x - nm[k]) / 10.0;
        values[k] * (1.0 - t) + values[k + 1] * t
    }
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

/// Channel average of `L_i / reference(λ_i)` over `paths` paths from one ray, with stratified
/// hero wavelengths (the hero offset is `(s + 1/2) / paths`).
fn ratio_estimate(
    scene: &Scene,
    ray: Ray,
    config: &PathConfig,
    paths: u32,
    stream: u32,
    reference: impl Fn(Length) -> f64,
) -> Mean {
    let rng = Rng::new(0x5EED_0051, stream);
    let mut mean = Mean::default();
    for s in 0..paths {
        let u = (f64::from(s) + 0.5) / f64::from(paths);
        let waves = SampledWavelengths::<4>::sample_hero(u);
        let l = trace_path(scene, ray, &waves, &rng, 0, s, config);
        let lambdas = waves.wavelengths();
        let mut acc = 0.0;
        for i in 0..4 {
            acc += l[i].value() / reference(lambdas[i]);
        }
        mean.add(acc / 4.0);
    }
    mean
}

fn assert_within(name: &str, mean: &Mean, reference: f64, extra_tolerance: f64) {
    let dev = (mean.mean() - reference).abs();
    let se = mean.std_err();
    eprintln!(
        "{name}: mean {:.6}, reference {reference:.6}, |dev| {dev:.2e}, SE {se:.2e} ({:.2} SE)",
        mean.mean(),
        dev / se
    );
    assert!(
        dev <= SIGMA_LIMIT * se + extra_tolerance,
        "{name}: |{} - {reference}| = {dev} exceeds {SIGMA_LIMIT} SE ({}) + {extra_tolerance}",
        mean.mean(),
        SIGMA_LIMIT * se
    );
}

/// Scene without any medium: a glass sphere and a Lambertian floor under a Sun. The output of
/// the path tracer on it is pinned (bit-identical, T-0051).
fn baseline_scene() -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.3));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 1.0, 0.0), 1.0)),
        dielectric(1.5, None),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(spectrum(&[(360.0, 0.3), (600.0, 0.6), (830.0, 0.5)])),
    ));
    scene.set_sun(sun_at(v(0.3, 1.0, 0.2), 0.02));
    scene
}

fn fnv(acc: u64, bits: u64) -> u64 {
    (acc ^ bits).wrapping_mul(0x0000_0100_0000_01B3)
}

/// Checksum of the path tracer output over a fixed set of rays and paths.
fn baseline_checksum() -> u64 {
    let scene = baseline_scene();
    let config = PathConfig::default();
    let rng = Rng::new(0x5EED_0051, 1);
    let rays = [
        Ray::new(v(0.1, 3.0, -4.0), v(0.0, -0.6, 1.0)),
        Ray::new(v(0.0, 0.5, -4.0), v(0.02, 0.0, 1.0)),
        Ray::new(v(-2.0, 2.0, -3.0), v(0.5, -0.5, 1.0)),
    ];
    let mut acc = 0xcbf2_9ce4_8422_2325_u64;
    for (r, ray) in rays.iter().enumerate() {
        for s in 0..400_u32 {
            let u = (f64::from(s) + 0.5) / 400.0;
            let waves = SampledWavelengths::<4>::sample_hero(u);
            let l = trace_path(&scene, *ray, &waves, &rng, r as u32, s, &config);
            for li in l {
                acc = fnv(acc, li.value().to_bits());
            }
        }
    }
    acc
}

/// Pinned before the medium integration (T-0051 acceptance: no-medium output is bit-identical).
const BASELINE_CHECKSUM: u64 = 0x6de8_fb2c_84e4_ad59;

#[test]
fn no_medium_output_is_bit_identical_to_baseline() {
    let got = baseline_checksum();
    eprintln!("baseline checksum = {got:#018x}");
    assert_eq!(got, BASELINE_CHECKSUM);
}

/// Absorbing slab (n = 1, σ_a(λ) from 0.2 to 0.8 m⁻¹, thickness 1 m) over a Lambertian floor
/// with albedo 0.5. The Sun is at zenith angle 36.9°. Seen straight down through the slab, the
/// floor's radiance is `(ρ/π) ∫ L_Sun cosθ exp(−σ_a h (1 + 1/cosθ)) dΩ`.
#[test]
fn absorbing_slab_over_floor_matches_beer_lambert() {
    const H: f64 = 1.0;
    const RHO: f64 = 0.5;
    let sigma_a = spectrum(&[(360.0, 0.2), (700.0, 0.8), (830.0, 0.8)]);
    let slab = MediumSpec::new(sigma_a.clone(), flat(0.0), 0.0).expect("medium");
    // Cos of the zenith angle of the Sun is 0.8.
    let dir = v(0.6, 0.8, 0.0);

    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(flat(RHO)),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, H, 0.0), v(0.0, 1.0, 0.0))),
        dielectric(1.0, Some(slab)),
    ));
    scene.set_sun(sun_at(dir, SLAB_DISK_HALF_ANGLE));

    let reference_sun = sun_at(dir, SLAB_DISK_HALF_ANGLE);
    let reference = tabulate(|lambda| {
        let sigma = sigma_a.eval(lambda);
        RHO / PI
            * disk_integral(&reference_sun, lambda, |w| {
                w.y * (-sigma * H * (1.0 + 1.0 / w.y)).exp()
            })
    });

    let ray = Ray::new(v(0.0, 3.0, 0.0), v(0.0, -1.0, 0.0));
    let mean = ratio_estimate(&scene, ray, &PathConfig::default(), 200_000, 1, reference);
    assert_within("absorbing slab floor", &mean, 1.0, 0.0);
}

/// Albedo-1 medium (σ_s(λ) from 1 to 3 m⁻¹, g = 0 and 0.7) in a sphere of radius 1 m with index
/// 1 and index 1.5 under a uniform environment. Every view returns the environment radiance.
#[test]
fn albedo_one_medium_sphere_is_a_white_furnace() {
    let env = 1.0;
    let sigma_s = spectrum(&[(360.0, 1.0), (600.0, 2.0), (830.0, 3.0)]);
    let config = PathConfig::default();
    let views = [
        Ray::new(v(-3.0, 0.0, 0.0), v(1.0, 0.0, 0.0)),
        Ray::new(v(-3.0, 0.5, 0.2), v(1.0, 0.1, 0.0)),
    ];
    for (k, (n, g)) in [(1.0, 0.0), (1.5, 0.0), (1.0, 0.7), (1.5, 0.7)]
        .into_iter()
        .enumerate()
    {
        let medium = MediumSpec::new(flat(0.0), sigma_s.clone(), g).expect("medium");
        let mut scene = Scene::new(SpectralRadiance::new(env));
        scene.push(Primitive::new(
            Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
            dielectric(n, Some(medium)),
        ));
        for (j, ray) in views.iter().enumerate() {
            let name = format!("furnace n={n} g={g} view {j}");
            let mean = ratio_estimate(
                &scene,
                *ray,
                &config,
                40_000,
                10 + k as u32 * 2 + j as u32,
                |_| env,
            );
            assert_within(&name, &mean, 1.0, 0.0);
        }
    }
}

/// Thin sphere (radius 1 m, σ_a = 0.001, σ_s = 0.003 m⁻¹, so τ = 0.008 along a diameter), with
/// g = 0.6, index 1, and vacuum outside. The view ray through the centre scatters at 60° (the
/// Sun at ω·D = 0.5). The reference is the single-scattering integral. The double-scattering
/// term is about `ω τ` of the single term, and that bound is added to the tolerance.
#[test]
fn thin_sphere_matches_single_scattering_integral() {
    const R: f64 = 1.0;
    const SIGMA_A: f64 = 0.001;
    const SIGMA_S: f64 = 0.003;
    const G: f64 = 0.6;
    let sigma_t = SIGMA_A + SIGMA_S;
    let albedo = SIGMA_S / sigma_t;
    let tau = sigma_t * 2.0 * R;
    assert!(tau <= 0.01, "τ = {tau} must be thin");

    let medium = MediumSpec::new(flat(SIGMA_A), flat(SIGMA_S), G).expect("medium");
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), R)),
        dielectric(1.0, Some(medium)),
    ));
    let sun_dir = v(0.5, 0.5, 0.707_106_781_186_547_5).normalized();
    scene.set_sun(sun_at(sun_dir, DISK_HALF_ANGLE));

    let view = Ray::new(v(-3.0, 0.0, 0.0), v(1.0, 0.0, 0.0));
    let phase = HenyeyGreenstein::new(G).expect("g");
    let reference_sun = sun_at(sun_dir, DISK_HALF_ANGLE);
    // Distance from x (inside the sphere) to the sphere along the unit direction w.
    let exit_distance = |x: Vec3<f64>, w: Vec3<f64>| {
        let b = x.dot(w);
        let c = x.dot(x) - R * R;
        -b + (b * b - c).sqrt()
    };
    let steps = 64;
    let reference = tabulate(|lambda| {
        let mut total = 0.0;
        for k in 0..steps {
            let s = -R + 2.0 * R * (f64::from(k) + 0.5) / f64::from(steps);
            let x = v(s, 0.0, 0.0);
            let camera_leg = (-sigma_t * (s + R)).exp();
            let inner = disk_integral(&reference_sun, lambda, |w| {
                let sun_leg = (-sigma_t * exit_distance(x, w)).exp();
                phase.value(w.dot(view.dir)) * sun_leg
            });
            total += SIGMA_S * camera_leg * inner * (2.0 * R / f64::from(steps));
        }
        total
    });

    // The single-scattering reference per sampled wavelength is in radiance units; the path
    // tracer returns the same units, so the ratio is compared with 1.
    let mean = ratio_estimate(
        &scene,
        view,
        &PathConfig::default(),
        10_000_000,
        30,
        reference,
    );
    let remainder = albedo * tau;
    eprintln!(
        "thin sphere: τ = {tau}, ω = {albedo}, double-scattering bound ω τ = {remainder:.2e}"
    );
    assert_within("thin sphere single scattering", &mean, 1.0, remainder);
}

/// Camera with a pinhole at `eye` looking at `target`, for the light tracer's connection.
struct Pinhole {
    eye: Vec3<f64>,
    forward: Vec3<f64>,
    right: Vec3<f64>,
    up: Vec3<f64>,
    tan_half: f64,
    aspect: f64,
    width: f64,
    height: f64,
}

impl Pinhole {
    fn new(eye: Vec3<f64>, target: Vec3<f64>, vfov: f64, (w, h): (usize, usize)) -> Self {
        let forward = (target - eye).normalized();
        let right = forward.cross(v(0.0, 1.0, 0.0)).normalized();
        let up = right.cross(forward);
        Self {
            eye,
            forward,
            right,
            up,
            tan_half: (0.5 * vfov).tan(),
            aspect: w as f64 / h as f64,
            width: w as f64,
            height: h as f64,
        }
    }
}

impl CameraConnector for Pinhole {
    fn eye(&self, _u: [f64; 2]) -> Vec3<f64> {
        self.eye
    }

    fn sensor(&self, eye: Vec3<f64>, point: Vec3<f64>) -> Option<Sensor> {
        let w = point - eye;
        let depth = w.dot(self.forward);
        if depth <= 0.0 {
            return None;
        }
        let q = w * (1.0 / depth) - self.forward;
        let s = q.dot(self.right);
        let t = q.dot(self.up);
        let x = (s / (self.tan_half * self.aspect) + 1.0) * self.width / 2.0;
        let y = (1.0 - t / self.tan_half) * self.height / 2.0;
        let norm_sq = 1.0 + s * s + t * t;
        let plane_area =
            4.0 * self.tan_half * self.tan_half * self.aspect / (self.width * self.height);
        Some(Sensor {
            x,
            y,
            inv_jacobian: norm_sq.powf(1.5) / plane_area,
        })
    }
}

/// Glass sphere with an absorbing and scattering interior, on a floor under a Sun at 60° zenith.
/// The caustic split (ADR-0004) must keep the image: with the split on, the path tracer
/// discards the `E D S⁺ L` paths and the light tracer supplies them through the absorbing
/// sphere (Beer–Lambert on the specular chain). Compared block by block against the
/// unidirectional path tracer.
#[test]
fn caustic_split_is_unchanged_by_an_absorbing_glass_sphere() {
    assert_split_matches_by_region(1.5);
}

/// The same check with an index-matched sphere. Here the Sun's shadow ray crosses the boundary,
/// so next-event estimation and the light tracer can both build `E D S⁺ L`; the split must take
/// it from the light tracer only.
#[test]
fn caustic_split_is_unchanged_by_an_index_matched_sphere() {
    assert_split_matches_by_region(1.0);
}

fn assert_split_matches_by_region(index: f64) {
    const GRID: usize = 2;
    const SEEDS: u64 = 4;
    let size = (16, 16);
    let spp = 512;
    let medium = MediumSpec::new(flat(0.1), flat(0.1), 0.3).expect("medium");

    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(flat(0.5)),
    ));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 1.0, 0.0), 1.0)),
        dielectric(index, Some(medium)),
    ));
    let sun_dir = v(3.0_f64.sqrt(), 1.0, 0.0).normalized();
    scene.set_sun(sun_at(sun_dir, 0.2));

    // The focus of the caustic lies beside the sphere (zenith 60°), where the camera sees it.
    let eye = v(-1.7, 5.0, 3.0);
    let target = v(-1.7, 0.0, 0.0);
    let camera = Camera::look_at(eye, target, v(0.0, 1.0, 0.0), 0.7);
    let connector = Pinhole::new(eye, target, 0.7, size);
    let light_cfg = LightConfig {
        center: v(0.0, 1.0, 0.0),
        radius: 1.0,
        max_depth: 64,
    };
    let split_cfg = PathConfig {
        light_split: true,
        ..PathConfig::default()
    };
    let blocks = GRID * GRID;
    let mut uni = vec![Vec::new(); blocks];
    let mut split = vec![Vec::new(); blocks];
    let mut light = vec![Vec::new(); blocks];
    for seed in 0..SEEDS {
        let u = render(
            &scene,
            &camera,
            size,
            spp,
            100 + seed,
            4,
            &PathConfig::default(),
        );
        let p = render(&scene, &camera, size, spp, 100 + seed, 4, &split_cfg);
        let l = render_light(
            &scene,
            &connector,
            size,
            spp * size.0 as u32 * size.1 as u32,
            200 + seed,
            &light_cfg,
        );
        let pixel = |c: &[SpectralRadiance; 4]| c.iter().map(|x| x.value()).sum::<f64>() / 4.0;
        let u_img: Vec<f64> = u.iter().map(pixel).collect();
        let s_img: Vec<f64> = p.iter().zip(&l).map(|(a, b)| pixel(a) + pixel(b)).collect();
        let l_img: Vec<f64> = l.iter().map(pixel).collect();
        for b in 0..blocks {
            uni[b].push(block_mean(&u_img, size, GRID, b));
            split[b].push(block_mean(&s_img, size, GRID, b));
            light[b].push(block_mean(&l_img, size, GRID, b));
        }
    }
    for b in 0..blocks {
        let (mu, eu) = mean_and_error(&uni[b]);
        let (ms, es) = mean_and_error(&split[b]);
        let (ml, _) = mean_and_error(&light[b]);
        let sigma = (eu * eu + es * es).sqrt();
        eprintln!(
            "block {b}: unidirectional {mu:.5e} ± {eu:.1e}, split {ms:.5e} ± {es:.1e}, |diff|/σ = {:.2}, light-tracer share {:.3}",
            (mu - ms).abs() / sigma,
            ml / mu
        );
        assert!(
            (mu - ms).abs() <= SIGMA_LIMIT * sigma,
            "block {b}: |{mu} - {ms}| exceeds {SIGMA_LIMIT} σ = {}",
            SIGMA_LIMIT * sigma
        );
    }
}

/// Mean of one of `GRID × GRID` blocks of a row-major image.
fn block_mean(img: &[f64], (w, h): (usize, usize), grid: usize, b: usize) -> f64 {
    let (bx, by) = (b % grid, b / grid);
    let (x0, x1) = (bx * w / grid, (bx + 1) * w / grid);
    let (y0, y1) = (by * h / grid, (by + 1) * h / grid);
    let mut sum = 0.0;
    let mut count = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += img[y * w + x];
            count += 1.0;
        }
    }
    sum / count
}

/// Mean and standard error of independent samples.
fn mean_and_error(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}
