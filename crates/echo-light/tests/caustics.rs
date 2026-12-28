//! Caustic split between the path tracer and the light tracer (T-0040, ADR-0004 decision 1).
//!
//! Tests:
//! 1. Unbiasedness of the split: the image of the unidirectional path tracer (no split) and
//!    the image of the split (path tracer discarding `E D S⁺ L`, plus the light tracer) agree
//!    region by region within 5σ. The scene has a wide Sun (α = 0.2 rad) and a second
//!    diffuse wall, so the classes `E D D S⁺ L` and `E S⁺ D S⁺ L` also contribute and must
//!    not be discarded.
//! 2. Absolute check of the light tracer alone: a narrow Sun (small α) at zenith angle 60°, a
//!    refractive index equal to air (the plate does not bend light), and a diffuse floor. The
//!    estimate must match the closed form `E ρ / π` with `E = π sin²α B`, using the spectral
//!    sampling marginal of the hero wavelength (see `expected_floor_radiance`).
//! 3. Caustic under a glass sphere with the physical Sun radius and N-BK7 dispersion.
//!    Reported numbers: the light tracer alone at 64 spp equivalent, several seeds.
//!
//! Reference values do not use the tracers under test. Constants and Sun values come from
//! `params/`, and the glass indices are from the data files or from the constant-index glass
//! below (`n = 1.5` by Sellmeier coefficients `B1 = 1.25`, so `n² = 1 + B1 = 2.25`).
//!
//! Error budget: every mean is over `SEEDS` independent renders. The standard error is the
//! sample standard deviation over seeds divided by `√SEEDS`, and a comparison passes when the
//! difference is below 5σ of the two combined standard errors. Tolerances are never widened.
//!
//! Terms: PH-08-051, PH-08-085, PH-08-087, PH-08-038

use std::path::Path;
use std::sync::Arc;

use echo_core::formula::{Builder, One, Op, Two};
use echo_core::math::Vec3;
use echo_core::spectral::{SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Plane, Shape, Sphere};
use echo_light::integrator::extended::grain::Grain;
use echo_light::integrator::extended::surface::{Extended, Real};
use echo_light::integrator::light::{CameraConnector, LightConfig, Sensor, render_light};
use echo_light::integrator::{
    Camera, Material, PathConfig, Primitive, Scene, SpectralSurface, SunDisk, angular_radius,
    render,
};
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use echo_optmat::emission::sun::SunModel;

const SEEDS: u64 = 6;
const SIGMA_LIMIT: f64 = 5.0;

fn params() -> &'static echo_params::ParamSet {
    static PARAMS: std::sync::OnceLock<echo_params::ParamSet> = std::sync::OnceLock::new();
    PARAMS.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params");
        echo_params::Registry::load_dir(dir)
            .expect("load params")
            .with_overrides(&echo_params::Overrides::new())
            .expect("default param set")
    })
}

fn constants() -> PlanckConstants {
    static C: std::sync::OnceLock<PlanckConstants> = std::sync::OnceLock::new();
    *C.get_or_init(|| PlanckConstants::from_params(params()).expect("planck constants"))
}

fn sun_model() -> SunModel {
    static S: std::sync::OnceLock<SunModel> = std::sync::OnceLock::new();
    *S.get_or_init(|| SunModel::from_params(params()).expect("sun model"))
}

/// Angular radius of the Sun from `astro.sun.radius` and `astro.au`.
fn physical_alpha() -> f64 {
    let p = params();
    let r: Length = p.get("astro.sun.radius").expect("astro.sun.radius");
    let au: Length = p.get("astro.au").expect("astro.au");
    angular_radius(r, au)
}

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn sun_disk(dir: Vec3<f64>, alpha: f64) -> SunDisk {
    SunDisk::new(sun_model(), constants(), dir, alpha)
}

fn spectrum(points: &[(f64, f64)]) -> Spectrum {
    let pts: Vec<(Length, f64)> = points
        .iter()
        .map(|&(nm, val)| (Length::new(nm * 1e-9), val))
        .collect();
    Spectrum::new(&pts).unwrap()
}

fn flat_albedo(rho: f64) -> Spectrum {
    spectrum(&[(360.0, rho), (830.0, rho)])
}

/// Constant-index glass `n = 1.5` (no dispersion).
fn constant_glass(n: f64) -> Glass {
    let b1 = n * n - 1.0;
    let text = format!(
        "name = \"const\"\n[sellmeier]\nB = [{b1}, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n"
    );
    Glass::from_toml_str(&text).expect("constant glass")
}

/// Dispersive N-BK7 from the data file.
fn nbk7() -> Glass {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/glass/N-BK7.toml");
    Glass::load(&path).expect("N-BK7 data file")
}

/// Pinhole with the same conventions as [`Camera::look_at`], as a connector for the light
/// tracer. The connection is written independently of `Camera::primary_ray` (the inverse
/// mapping of its pixel coordinates).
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
        // Point on the image plane at unit distance, in camera coordinates (s, t).
        let q = w * (1.0 / depth) - self.forward;
        let s = q.dot(self.right);
        let t = q.dot(self.up);
        let x = (s / (self.tan_half * self.aspect) + 1.0) * self.width / 2.0;
        let y = (1.0 - t / self.tan_half) * self.height / 2.0;
        // dω/dx dy = (dA/dx dy) / |d|³ with dA/dx dy = (2 tan·aspect / W)(2 tan / H).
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

/// Mean over the channels of a pixel.
fn pixel_mean(p: &[SpectralRadiance; 4]) -> f64 {
    p.iter().map(|l| l.value()).sum::<f64>() / 4.0
}

/// Mean and standard error over seeds.
fn mean_and_error(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Mean over the pixels of block (`bx`, `by`) of an `n x n` grid laid over a `w x h` image.
fn block_mean(img: &[f64], (w, h): (usize, usize), n: usize, bx: usize, by: usize) -> f64 {
    let (x0, x1) = (bx * w / n, (bx + 1) * w / n);
    let (y0, y1) = (by * h / n, (by + 1) * h / n);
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

/// Scene of test 1: glass sphere on a floor, plus a diffuse wall at x = -3.
fn split_scene(alpha: f64) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(flat_albedo(0.5)),
    ));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 1.0, 0.0), 1.0)),
        Material::surface(
            SpectralSurface::dielectric(constant_glass(1.5), 0.0).expect("glass range"),
        ),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(-3.0, 0.0, 0.0), v(1.0, 0.0, 0.0))),
        Material::lambertian(flat_albedo(0.6)),
    ));
    scene.set_sun(sun_disk(v(0.3, 1.0, 0.2).normalized(), alpha));
    scene
}

fn light_config() -> LightConfig {
    LightConfig {
        center: v(0.0, 1.0, 0.0),
        radius: 1.0,
        max_depth: 64,
    }
}

/// Test 1: the split is unbiased, block by block, against the unidirectional path tracer.
///
/// The image is split into a 4 x 4 grid. For each block the difference between the
/// unidirectional mean and the split mean must be below 5σ. The test also requires the light
/// tracer part to be a visible share of some block, so that a missing or wrongly discarded
/// class would show up.
#[test]
fn split_matches_unidirectional_by_region() {
    assert_split_matches(&split_scene(0.2));
}

/// Test 1 on a floor whose colour, gloss and slope change from place to place: the light
/// tracer ends on extended surfaces with the response that the path tracer gives them.
#[test]
fn split_matches_unidirectional_on_extended_surfaces() {
    // `middle + height·sin(turns·input)`; the sine of a formula takes degrees.
    let wave = |middle: f64, height: f64, input: u8, turns: f64| {
        let mut b = Builder::new();
        for op in [
            Op::Input(input),
            Op::Const(turns),
            Op::Two(Two::Mul),
            Op::One(One::Sin),
            Op::Const(height),
            Op::Two(Two::Mul),
            Op::Const(middle),
            Op::Two(Two::Add),
        ] {
            b.push(op);
        }
        Arc::new(b.done().expect("formula"))
    };
    let mut floor = Real::new(vec![flat_albedo(0.5)], Grain::even(0.0), 1.5).expect("index");
    floor.paint = Some(wave(0.5, 0.3, 0, 200.0));
    floor.alpha = Grain::formula(wave(0.35, 0.15, 2, 300.0), (0.1, 0.6));
    floor.relief = Some(Grain::formula(wave(0.0, 0.05, 0, 400.0), (-1.0, 1.0)));
    floor.through = 0.2;
    let mut scene = split_scene(0.2);
    let mut parts = scene.primitives().to_vec();
    parts[0].material =
        Material::surface(SpectralSurface::Extended(Arc::new(Extended::Real(floor))));
    scene = Scene::new(SpectralRadiance::new(0.0));
    for p in parts {
        scene.push(p);
    }
    scene.set_sun(sun_disk(v(0.3, 1.0, 0.2).normalized(), 0.2));
    assert_split_matches(&scene);
}

fn assert_split_matches(scene: &Scene) {
    const GRID: usize = 4;
    const SPLIT_SEEDS: u64 = 8;
    let size = (24, 24);
    let spp = 1024;
    let eye = v(3.0, 3.0, 6.0);
    let camera = Camera::look_at(eye, v(0.0, 0.3, 0.0), v(0.0, 1.0, 0.0), 0.7);
    let connector = Pinhole::new(eye, v(0.0, 0.3, 0.0), 0.7, size);

    let uni_cfg = PathConfig::default();
    let split_cfg = PathConfig {
        light_split: true,
        ..PathConfig::default()
    };

    let blocks = GRID * GRID;
    let mut uni = vec![Vec::new(); blocks];
    let mut split = vec![Vec::new(); blocks];
    let mut light_only = vec![Vec::new(); blocks];
    for seed in 0..SPLIT_SEEDS {
        let u = render(scene, &camera, size, spp, 100 + seed, 4, &uni_cfg);
        let p = render(scene, &camera, size, spp, 100 + seed, 4, &split_cfg);
        let l = render_light(
            scene,
            &connector,
            size,
            spp * size.0 as u32 * size.1 as u32,
            200 + seed,
            &light_config(),
        );
        let u_img: Vec<f64> = u.iter().map(pixel_mean).collect();
        let s_img: Vec<f64> = p
            .iter()
            .zip(&l)
            .map(|(a, b)| pixel_mean(a) + pixel_mean(b))
            .collect();
        let l_img: Vec<f64> = l.iter().map(pixel_mean).collect();
        for b in 0..blocks {
            let (bx, by) = (b % GRID, b / GRID);
            uni[b].push(block_mean(&u_img, size, GRID, bx, by));
            split[b].push(block_mean(&s_img, size, GRID, bx, by));
            light_only[b].push(block_mean(&l_img, size, GRID, bx, by));
        }
    }

    let mut max_share = 0.0_f64;
    for b in 0..blocks {
        let (mu, eu) = mean_and_error(&uni[b]);
        let (ms, es) = mean_and_error(&split[b]);
        let (ml, _) = mean_and_error(&light_only[b]);
        let sigma = (eu * eu + es * es).sqrt();
        max_share = max_share.max(ml / mu);
        eprintln!(
            "block {b:2}: unidirectional {mu:.5e} ± {eu:.1e}, split {ms:.5e} ± {es:.1e}, \
             |diff|/σ = {:.2}, light share {:.4}",
            (mu - ms).abs() / sigma,
            ml / mu
        );
        assert!(
            (mu - ms).abs() <= SIGMA_LIMIT * sigma,
            "block {b}: |{mu} - {ms}| exceeds {SIGMA_LIMIT} σ = {}",
            SIGMA_LIMIT * sigma
        );
    }
    eprintln!("largest light-tracer share of a block: {max_share:.4}");
    assert!(
        max_share > 0.005,
        "light tracer share {max_share} is too small for the test to be sensitive"
    );
}

/// Expected floor radiance per channel: `ρ sin²α ⟨B⟩`, where `⟨B⟩` is the Planck radiance at
/// the Sun's effective temperature averaged over the hero marginal (`u` uniform on [0, 1)).
fn expected_floor_radiance(rho: f64, alpha: f64) -> f64 {
    let t = sun_model().t_eff;
    let m = 512;
    let mut acc = 0.0;
    for k in 0..m {
        let u = (f64::from(k) + 0.5) / f64::from(m);
        let nm = SampledWavelengths::<4>::sample_hero(u).nm()[0];
        acc += spectral_radiance(&constants(), Length::new(nm * 1e-9), t).value();
    }
    rho * alpha.sin().powi(2) * acc / f64::from(m)
}

/// Test 2: light tracer alone, on a floor seen through a plate whose index equals air.
#[test]
fn light_tracer_alone_matches_closed_form_floor() {
    let alpha = 0.02;
    let rho = 0.5;
    let size = (16, 16);
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    // Plate at y = 1, index 1 (no bending, no reflection): a glass with B = 0.
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 1.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::surface(SpectralSurface::dielectric(constant_glass(1.0), 0.0).expect("range")),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(flat_albedo(rho)),
    ));
    // Zenith angle 60°. An overhead Sun (cos θ = 1) cannot detect a wrong power of the
    // light-side cosine, which is how a double-counted cosine passed at first (T-0043).
    let sun_dir = v(3.0_f64.sqrt(), 1.0, 0.0).normalized();
    scene.set_sun(sun_disk(sun_dir, alpha));

    // The camera is below the plate, looking down at the floor.
    let eye = v(0.0, 0.5, 6.0);
    let connector = Pinhole::new(eye, v(0.0, 0.0, 0.0), 0.5, size);
    let cfg = LightConfig {
        // Raised by 1 m so that the whole tilted emission disk lies above the plate (at y = 0 its
        // lower edge dips under it, and that light would be lost).
        center: v(0.0, 1.0, 0.0),
        radius: 8.0,
        max_depth: 8,
    };
    let expected = expected_floor_radiance(rho, alpha) * sun_dir.y;

    let mut means = Vec::new();
    for seed in 0..SEEDS {
        let img = render_light(&scene, &connector, size, 1_000_000, 300 + seed, &cfg);
        let vals: Vec<f64> = img.iter().map(pixel_mean).collect();
        // Pixels whose eye ray hits the floor inside the emission disk (radius 8 m, so every
        // floor point within 6 m is covered by the sampled sun rays). The disk must cover the
        // region the image sees, since the floor is unbounded; the others are not compared.
        let camera = Camera::look_at(eye, v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.5);
        let mut sum = 0.0;
        let mut n = 0.0;
        for y in 0..size.1 {
            for x in 0..size.0 {
                let ray = camera.primary_ray(x as f64 + 0.5, y as f64 + 0.5, size.0, size.1);
                if ray.dir.y >= 0.0 {
                    continue;
                }
                let t = eye.y / (-ray.dir.y);
                let hit = eye + ray.dir * t;
                if (hit.x * hit.x + hit.z * hit.z).sqrt() < 6.0 {
                    sum += vals[y * size.0 + x];
                    n += 1.0;
                }
            }
        }
        means.push(sum / n);
    }
    let (m, e) = mean_and_error(&means);
    eprintln!(
        "floor radiance: light tracer {m:.6e} ± {e:.1e}, closed form {expected:.6e}, \
         ratio {:.5}, |diff|/σ = {:.2}",
        m / expected,
        (m - expected).abs() / e
    );
    assert!(
        (m - expected).abs() <= SIGMA_LIMIT * e,
        "light tracer {m} vs closed form {expected}: |diff| exceeds {SIGMA_LIMIT} σ"
    );
}

/// Test 3 (report): caustic brightness under a dispersive N-BK7 sphere at the physical Sun
/// radius, light tracer alone at 64 spp equivalent.
#[test]
fn physical_sun_caustic_brighter_than_floor() {
    let alpha = physical_alpha();
    let size = (32, 32);
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(flat_albedo(0.5)),
    ));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 1.0, 0.0), 1.0)),
        Material::surface(SpectralSurface::dielectric(nbk7(), 0.0).expect("N-BK7 range")),
    ));
    // Zenith angle 60°: the focus falls beside the sphere (near x = -√3), not under it, so the
    // camera sees it directly. With a high Sun the sphere itself hides the caustic.
    let sun_dir = v(3.0_f64.sqrt(), 1.0, 0.0).normalized();
    scene.set_sun(sun_disk(sun_dir, alpha));
    let eye = v(-1.7, 5.0, 3.0);
    let target = v(-1.7, 0.0, 0.0);
    let connector = Pinhole::new(eye, target, 0.7, size);
    let paths = 64 * (size.0 * size.1) as u32;

    for seed in 0..3 {
        let img = render_light(&scene, &connector, size, paths, 400 + seed, &light_config());
        let vals: Vec<f64> = img.iter().map(pixel_mean).collect();
        // Brightest 3x3 block mean.
        let mut best = 0.0_f64;
        for y in 1..size.1 - 1 {
            for x in 1..size.0 - 1 {
                let mut s = 0.0;
                for dy in 0..3 {
                    for dx in 0..3 {
                        s += vals[(y + dy - 1) * size.0 + (x + dx - 1)];
                    }
                }
                best = best.max(s / 9.0);
            }
        }
        // Floor in direct sunlight, in closed form: ρ sin²α cosθ_z ⟨B⟩. It does not come from
        // the light tracer, whose image contains the caustic layer only.
        let floor = expected_floor_radiance(0.5, alpha) * sun_dir.y;
        eprintln!(
            "seed {seed}: brightest 3x3 block {best:.4e}, sunlit floor {floor:.4e}, ratio {:.3}",
            best / floor
        );
        assert!(
            best > floor,
            "seed {seed}: brightest block {best} is not brighter than the sunlit floor {floor}"
        );
    }
}

/// Renders with and without the split from the same random numbers. Every path outside the
/// class `E D S⁺ L` must be untouched, so the images must be bit-identical.
fn assert_split_changes_nothing(scene: &Scene, camera: &Camera, seed: u64) {
    let size = (8, 8);
    let split_cfg = PathConfig {
        light_split: true,
        ..PathConfig::default()
    };
    let full = render(scene, camera, size, 256, seed, 4, &PathConfig::default());
    let split = render(scene, camera, size, 256, seed, 4, &split_cfg);
    let total: f64 = full.iter().map(pixel_mean).sum();
    assert!(total > 0.0, "the class under test does not contribute");
    for (a, b) in full.iter().zip(&split) {
        assert_eq!(pixel_mean(a).to_bits(), pixel_mean(b).to_bits());
    }
}

/// Glass interface at y = 1 over a diffuse floor, with a wide Sun overhead.
fn covered_floor(alpha: f64) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 1.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::surface(SpectralSurface::dielectric(constant_glass(1.5), 0.0).expect("range")),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(flat_albedo(0.5)),
    ));
    scene.set_sun(sun_disk(v(0.0, 1.0, 0.0), alpha));
    scene
}

/// `E S⁺ D S⁺ L` (a caustic seen through glass) stays in the path tracer. The eye is above the
/// interface, so every path to the floor starts with a specular vertex.
#[test]
fn split_keeps_caustics_seen_through_glass() {
    let camera = Camera::look_at(v(0.0, 3.0, 2.0), v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.3);
    assert_split_changes_nothing(&covered_floor(0.2), &camera, 500);
}

/// `E D D S⁺ L` (light scattered from a caustic) stays in the path tracer. The eye sees only
/// the underside of a diffuse ball, which cannot reach the Sun itself.
#[test]
fn split_keeps_light_scattered_from_a_caustic() {
    let mut scene = covered_floor(0.2);
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.6, 0.0), 0.1)),
        Material::lambertian(flat_albedo(0.5)),
    ));
    let camera = Camera::look_at(v(0.0, 0.2, 0.0), v(0.0, 0.6, 0.0), v(0.0, 0.0, 1.0), 0.1);
    assert_split_changes_nothing(&scene, &camera, 501);
}
