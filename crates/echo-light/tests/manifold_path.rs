//! Manifold search inside the path tracer (T-0095, PH-08-051, ADR-0004 correction).
//!
//! Tests:
//! 1. Switched off, the default path tracer is bit-identical to the render of the code before
//!    T-0095 (fingerprint recorded before the change; see `REFERENCE_FNV`).
//! 2. Switched on, the image does not depend on the thread count (same seed, bitwise).
//! 3. Unbiasedness of the replacement, by region and at 5σ, against the unidirectional path
//!    tracer with the same wide Sun (α = 0.2 rad, where the path tracer alone converges). Three
//!    scenes: a glass slab (two parallel planes), a glass sphere on a floor, and a water surface
//!    over a floor.
//! 4. Sabotage: a drop length different from the chain length of the search overlaps or leaves a gap
//!    in the partition of the paths (max 2 with drop 1, max 1 with drop 2). Both must fail.
//! 5. At the physical Sun radius, the pixel variance per unit time of the caustic region with
//!    and without the search is reported (the factor is printed).
//!
//! Reference values do not use the search under test: the unidirectional path tracer, the
//! fingerprint of the old code, and the Sun's physical radius from `params/`. Glass indices are
//! constant-index test inputs (`n = 1.5` for glass, `n = 1.333` for water, Hale & Querry 1973
//! value at 589 nm recorded from memory and marked 要確認; it is only a test input).
//!
//! Error budget: every mean is over `SEEDS` independent renders. The standard error is the
//! sample standard deviation over seeds divided by `√SEEDS`. A comparison passes when the
//! difference is below 5σ of the two combined standard errors. Tolerances are never widened.
//!
//! Terms: PH-08-051, PH-08-085, PH-08-087, PH-08-038

use std::path::Path;

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Plane, Shape, Sphere};
use echo_light::integrator::manifold::estimate_counts;
use echo_light::integrator::{
    Camera, ManifoldConfig, Material, PathConfig, Primitive, Scene, SpectralSurface, SunDisk,
    angular_radius, render,
};
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;

const SEEDS: u64 = 16;
const SIGMA_LIMIT: f64 = 5.0;
const WIDE_SUN: f64 = 0.2;
const SIZE: (usize, usize) = (12, 12);
const SPP: u32 = 512;
/// FNV-1a of the little-endian bits of the 12 × 10 reference render (see `reference_render`),
/// taken from the code before T-0095. The switched-off path tracer must reproduce it exactly.
const REFERENCE_FNV: u64 = 0x5b99_6411_84bb_f676;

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

fn sun_disk(alpha: f64) -> SunDisk {
    SunDisk::new(sun_model(), constants(), v(0.3, 1.0, 0.2), alpha)
}

fn flat_albedo(rho: f64) -> Spectrum {
    let pts = [(Length::new(360e-9), rho), (Length::new(830e-9), rho)];
    Spectrum::new(&pts).expect("flat albedo")
}

/// Constant-index glass (no dispersion), `n² = 1 + B1`.
fn constant_glass(n: f64) -> Glass {
    let b1 = n * n - 1.0;
    let text = format!(
        "name = \"const\"\n[sellmeier]\nB = [{b1}, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n"
    );
    Glass::from_toml_str(&text).expect("constant glass")
}

fn dielectric(n: f64) -> Material {
    Material::surface(SpectralSurface::dielectric(constant_glass(n), 0.0).expect("glass range"))
}

fn camera() -> Camera {
    Camera::look_at(v(3.0, 3.0, 6.0), v(0.0, 0.3, 0.0), v(0.0, 1.0, 0.0), 0.7)
}

/// Camera on the far side of the glass sphere, looking at its shadow and caustic on the floor.
fn shadow_camera() -> Camera {
    Camera::look_at(
        v(-1.5, 2.5, -4.0),
        v(-0.3, 0.0, -0.2),
        v(0.0, 1.0, 0.0),
        0.6,
    )
}

fn floor() -> Primitive {
    Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(flat_albedo(0.5)),
    )
}

/// Reference scene of the fingerprint test: a glass sphere on a floor, 12 × 10 pixels.
fn reference_scene() -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(floor());
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 1.0, 0.0), 1.0)),
        dielectric(1.5),
    ));
    scene.set_sun(sun_disk(0.2));
    scene
}

/// Glass slab: two infinite parallel planes of glass (`n = 1.5`) at heights 0.9 and 1.0 over
/// the floor. Both interfaces are smooth dielectrics, so the chain from the Sun to the floor is
/// two refractions.
fn plate_scene(alpha: f64) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(floor());
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 1.0, 0.0), v(0.0, 1.0, 0.0))),
        dielectric(1.5),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.9, 0.0), v(0.0, -1.0, 0.0))),
        dielectric(1.5),
    ));
    scene.set_sun(sun_disk(alpha));
    scene
}

/// Glass sphere (`n = 1.5`, radius 1 at height 1) on a floor. The chain is two refractions
/// through the same sphere.
fn ball_scene(alpha: f64) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(floor());
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 1.0, 0.0), 1.0)),
        dielectric(1.5),
    ));
    scene.set_sun(sun_disk(alpha));
    scene
}

/// Water surface (`n = 1.333`, test input) at height 1 over the floor. The chain is one
/// refraction, and the floor point receives `n²` of radiance.
fn water_scene(alpha: f64) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(floor());
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 1.0, 0.0), v(0.0, 1.0, 0.0))),
        dielectric(1.333),
    ));
    scene.set_sun(sun_disk(alpha));
    scene
}

fn on_config() -> PathConfig {
    PathConfig {
        manifold: Some(ManifoldConfig::default()),
        ..PathConfig::default()
    }
}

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

/// Mean over the pixels of block (`bx`, `by`) of an `n × n` grid laid over a `w × h` image.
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

/// Region-by-region comparison of the path tracer with `on` against the unidirectional path
/// tracer (no search). Returns, for each of the 4 × 4 blocks, `(μ_uni, σ_uni, μ_on, σ_on)`.
fn compare(scene: &Scene, cam: &Camera, on: &PathConfig) -> Vec<(f64, f64, f64, f64)> {
    const GRID: usize = 4;
    let blocks = GRID * GRID;
    let mut uni = vec![Vec::new(); blocks];
    let mut onv = vec![Vec::new(); blocks];
    for seed in 0..SEEDS {
        let u = render(scene, cam, SIZE, SPP, 300 + seed, 4, &PathConfig::default());
        let o = render(scene, cam, SIZE, SPP, 300 + seed, 4, on);
        let u_img: Vec<f64> = u.iter().map(pixel_mean).collect();
        let o_img: Vec<f64> = o.iter().map(pixel_mean).collect();
        for b in 0..blocks {
            let (bx, by) = (b % GRID, b / GRID);
            uni[b].push(block_mean(&u_img, SIZE, GRID, bx, by));
            onv[b].push(block_mean(&o_img, SIZE, GRID, bx, by));
        }
    }
    (0..blocks)
        .map(|b| {
            let (mu, eu) = mean_and_error(&uni[b]);
            let (mo, eo) = mean_and_error(&onv[b]);
            (mu, eu, mo, eo)
        })
        .collect()
}

/// Number of blocks whose difference exceeds 5σ, and the largest |difference|/σ.
fn failures(rows: &[(f64, f64, f64, f64)]) -> (usize, f64) {
    let mut count = 0;
    let mut worst = 0.0_f64;
    for (i, &(mu, eu, mo, eo)) in rows.iter().enumerate() {
        let sigma = (eu * eu + eo * eo).sqrt();
        let z = (mu - mo).abs() / sigma;
        eprintln!(
            "block {i:2}: uni {mu:.5e} ± {eu:.1e}, on {mo:.5e} ± {eo:.1e}, |diff|/σ = {z:.2}"
        );
        worst = worst.max(z);
        if z > SIGMA_LIMIT {
            count += 1;
        }
    }
    (count, worst)
}

/// FNV-1a over the little-endian bits of a render.
fn fnv(img: &[[SpectralRadiance; 4]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for px in img {
        for l in px {
            for byte in l.value().to_bits().to_le_bytes() {
                h ^= u64::from(byte);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    h
}

/// Test 1: with the search switched off, the render is bit-identical to the code before T-0095. The
/// stratified wavelengths (T-0107, on by default) are switched off: they draw other numbers.
#[test]
fn default_path_is_bit_identical_to_the_pre_change_render() {
    let scene = reference_scene();
    let img = render(
        &scene,
        &camera(),
        (12, 10),
        32,
        7,
        3,
        &PathConfig {
            hero_stratified: false,
            ..PathConfig::default()
        },
    );
    assert_eq!(fnv(&img), REFERENCE_FNV, "default render changed");
    let off = PathConfig {
        manifold: None,
        hero_stratified: false,
        ..PathConfig::default()
    };
    let img_off = render(&scene, &camera(), (12, 10), 32, 7, 3, &off);
    assert_eq!(fnv(&img_off), REFERENCE_FNV, "explicit None changed");
}

/// Test 2: the search does not depend on the number of threads.
#[test]
fn manifold_render_is_independent_of_thread_count() {
    let scene = ball_scene(WIDE_SUN);
    let one = render(&scene, &camera(), (8, 8), 64, 11, 1, &on_config());
    let four = render(&scene, &camera(), (8, 8), 64, 11, 4, &on_config());
    assert_eq!(fnv(&one), fnv(&four), "thread count changed the render");
}

/// Test 3a: glass slab, unbiased by region.
#[test]
fn plate_manifold_matches_path_tracer_by_region() {
    let rows = compare(&plate_scene(WIDE_SUN), &camera(), &on_config());
    let (bad, worst) = failures(&rows);
    eprintln!("plate: worst |diff|/σ = {worst:.2}");
    assert_eq!(bad, 0, "{bad} blocks differ beyond {SIGMA_LIMIT} σ");
}

/// Test 3b: glass sphere, unbiased by region.
#[test]
fn ball_manifold_matches_path_tracer_by_region() {
    let rows = compare(&ball_scene(WIDE_SUN), &shadow_camera(), &on_config());
    let (bad, worst) = failures(&rows);
    eprintln!("ball: worst |diff|/σ = {worst:.2}");
    assert_eq!(bad, 0, "{bad} blocks differ beyond {SIGMA_LIMIT} σ");
}

/// Test 3c: water surface, unbiased by region.
#[test]
fn water_manifold_matches_path_tracer_by_region() {
    let rows = compare(&water_scene(WIDE_SUN), &camera(), &on_config());
    let (bad, worst) = failures(&rows);
    eprintln!("water: worst |diff|/σ = {worst:.2}");
    assert_eq!(bad, 0, "{bad} blocks differ beyond {SIGMA_LIMIT} σ");
}

/// Test 4: a drop length different from the search's chain length breaks the partition, and the
/// comparison must then fail. Both an overlap (drop 1, the 2-element chains are counted twice)
/// and a gap (drop 3, the 2-element chains are dropped and never estimated) are checked.
#[test]
fn sabotaged_drop_length_fails_the_comparison() {
    // The plate has no direct Sun on its floor, so nearly all of the floor light is in the class.
    let scene = plate_scene(WIDE_SUN);
    // Overlap: the search estimates chains of 1..=2, but the escapes of 1..=1 are dropped, so the
    // 2-element chains are counted twice.
    // Gap: the search estimates only 1-element chains, but the escapes of 1..=2 are dropped, so
    // the 2-element chains are never counted.
    for (max_len, drop_len) in [(2, 1), (1, 2)] {
        let bad = PathConfig {
            manifold: Some(ManifoldConfig {
                max_len,
                drop_len,
                ..ManifoldConfig::default()
            }),
            ..PathConfig::default()
        };
        let rows = compare(&scene, &camera(), &bad);
        let (count, worst) = failures(&rows);
        eprintln!(
            "max_len {max_len}, drop_len {drop_len}: {count} blocks beyond 5 σ, worst {worst:.2}"
        );
        assert!(
            count > 0,
            "max_len {max_len}, drop_len {drop_len} was not detected (worst |diff|/σ = {worst:.2})"
        );
    }
}

/// Test 5: pixel variance per unit time of the caustic region at the physical Sun radius, with
/// and without the search. The factor is printed for the report.
#[test]
fn physical_sun_variance_per_time_is_reported() {
    let scene = ball_scene(physical_alpha());
    let size = (12, 12);
    let seeds = 8;
    // An escape into the real disk happens about once in 5e4 diffuse vertices (Omega cos / pi). With
    // few samples most runs hold no hit and the sample variance of the path tracer is far too
    // small, so the path tracer needs many more samples than the manifold search. The variance is
    // per camera sample (variance of the mean times spp), which does not depend on spp.
    let measure = |config: &PathConfig, spp: u32| -> (f64, f64) {
        let start = std::time::Instant::now();
        let mut runs = Vec::new();
        for seed in 0..seeds {
            let img = render(&scene, &camera(), size, spp, 500 + seed, 4, config);
            runs.push(img.iter().map(pixel_mean).collect::<Vec<f64>>());
        }
        let secs = start.elapsed().as_secs_f64();
        let n = runs[0].len();
        let mut total_var = 0.0;
        for p in 0..n {
            let xs: Vec<f64> = runs.iter().map(|r| r[p]).collect();
            total_var += mean_and_error(&xs).1.powi(2) * seeds as f64;
        }
        (total_var / n as f64 * f64::from(spp), secs / f64::from(spp))
    };
    let (var_off, t_off) = measure(&PathConfig::default(), 10_000);
    let (var_on, t_on) = measure(&on_config(), 256);
    let per_time_off = var_off * t_off;
    let per_time_on = var_on * t_on;
    eprintln!(
        "physical sun: var off {var_off:.3e} ({t_off:.2e} s per spp), var on {var_on:.3e} ({t_on:.2e} s per spp), \
         variance×time factor off/on = {:.2}",
        per_time_off / per_time_on
    );
    let (count, _) = estimate_counts();
    eprintln!("estimates counted so far (process total): {count}");
    // The factor per camera sample does not depend on the machine (measured: about 1500 with
    // 40 000 samples per pixel, 2026-12-23; the path tracer's variance is still a lower estimate).
    assert!(
        var_off / var_on > 100.0,
        "variance per sample: off/on = {}",
        var_off / var_on
    );
}
