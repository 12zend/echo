//! Hero-wavelength stratification and camera-side specular branching (T-0107, PH-08-038).
//!
//! Tests:
//! 1. Stratification: the per-slot, per-region means with stratification on and off agree by 5σ
//!    over seeds, on a dispersive glass plate and on a dispersive glass sphere.
//! 2. Branching: `camera_branch = 2` and `0` agree by 5σ in the same two scenes.
//! 3. Sanity of the strata: for each pixel, the stratum indices of the `spp` samples are a
//!    permutation of `0..spp`, and a stratified draw is in its own stratum.
//! 4. Off is the old draw: with stratification off, the hero number is the independent draw of
//!    the earlier renders, bit for bit.
//! 5. Threads: stratified and branched images are bitwise equal for 1 and 4 threads.
//!
//! Reference values do not use the new options: the means with the options off are the
//! references (both are unbiased estimators of the same image). Scenes lie in the test's own
//! builders. The plate is 16 m wide, so no edge of it is visible from the floor patch (the plate
//! has no sides, see the lead's notes). Normals point outward (the lower face points down).
//!
//! Error budget: every mean is over `SEEDS` independent renders. A comparison passes when the
//! difference is below 5σ of the two combined standard errors. Tolerances are never widened.
//!
//! Terms: PH-08-038, PH-08-051, PH-08-085

use std::path::Path;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Mesh, Shape, Sphere, TriangleMesh};
use echo_light::integrator::{
    Camera, HeroStrata, Material, PathConfig, Primitive, Scene, SpectralSurface, render_mapped,
};
use echo_optmat::dispersion::Glass;

const SEEDS: u64 = 16;
const SIGMA_LIMIT: f64 = 5.0;
const SIZE: (usize, usize) = (8, 8);
const SPP: u32 = 512;
/// Quadrant regions of the image: 2 × 2 blocks.
const REGIONS: usize = 4;
const SLOTS: usize = 4;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn flat_albedo(rho: f64) -> Spectrum {
    let pts = [(Length::new(360e-9), rho), (Length::new(830e-9), rho)];
    Spectrum::new(&pts).expect("flat albedo")
}

/// N-BK7 with its dispersion (the file of `data/optics/glass`).
fn nbk7() -> Glass {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/glass/N-BK7.toml");
    Glass::load(&path).expect("N-BK7 data file")
}

fn dispersive_glass() -> Material {
    Material::surface(SpectralSurface::dielectric(nbk7(), 0.0).expect("glass range"))
}

/// Horizontal square of side `side` at `origin`, outward normal `+y` (`up`) or `-y`.
fn square(origin: Vec3<f64>, side: f64, material: Material, up: bool) -> Primitive {
    let o = origin;
    let vertices = vec![
        o,
        o + v(0.0, 0.0, side),
        o + v(side, 0.0, side),
        o + v(side, 0.0, 0.0),
    ];
    let faces = if up {
        vec![[0, 1, 2], [0, 2, 3]]
    } else {
        vec![[0, 2, 1], [0, 3, 2]]
    };
    let mesh = TriangleMesh::new(vertices, faces).expect("square mesh");
    Primitive::new(Mesh::new(mesh), material)
}

/// A dispersive glass plate, 16 m wide (half width 8 m), at heights 0.9 and 1.0 over a floor
/// patch of albedo 0.5. The Sun is blocked over the patch; the patch is lit through the plate.
fn plate_scene() -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(square(
        v(-0.3, 0.0, -0.3),
        0.6,
        Material::lambertian(flat_albedo(0.5)),
        true,
    ));
    scene.push(square(v(-8.0, 0.9, -8.0), 16.0, dispersive_glass(), false));
    scene.push(square(v(-8.0, 1.0, -8.0), 16.0, dispersive_glass(), true));
    scene.push(square(
        v(-8.0, 0.0, -8.0),
        16.0,
        Material::lambertian(flat_albedo(0.5)),
        true,
    ));
    scene.set_sun(sun(v(0.3, 1.0, 0.2)));
    scene
}

/// A dispersive glass sphere (radius 1 m) over a Lambertian floor, lit by the Sun.
fn sphere_scene() -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Plane(echo_light::geometry::Plane::new(
            v(0.0, 0.0, 0.0),
            v(0.0, 1.0, 0.0),
        )),
        Material::lambertian(flat_albedo(0.5)),
    ));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 1.0, 0.0), 1.0)),
        dispersive_glass(),
    ));
    scene.set_sun(sun(v(0.3, 1.0, 0.2)));
    scene
}

/// A wide Sun (half angle 0.2 rad): the path tracer alone converges in the test budget.
fn sun(dir: Vec3<f64>) -> echo_light::integrator::SunDisk {
    use echo_optmat::emission::planck::PlanckConstants;
    use echo_optmat::emission::sun::SunModel;
    let params = {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params");
        echo_params::Registry::load_dir(dir)
            .expect("load params")
            .with_overrides(&echo_params::Overrides::new())
            .expect("default param set")
    };
    let constants = PlanckConstants::from_params(&params).expect("planck constants");
    let model = SunModel::from_params(&params).expect("sun model");
    echo_light::integrator::SunDisk::new(model, constants, dir.normalized(), 0.2)
}

fn camera() -> Camera {
    Camera::look_at(v(0.0, 3.0, 2.2), v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.7)
}

/// Mean per (region, slot) of one image, and the per-seed values are summed by the caller.
fn region_sums(image: &[[SpectralRadiance; 4]]) -> Vec<f64> {
    let (w, h) = SIZE;
    let mut out = [0.0; REGIONS * SLOTS];
    for (index, pixel) in image.iter().enumerate() {
        let (x, y) = (index % w, index / w);
        let region = (y * 2 / h) * 2 + (x * 2 / w);
        for (slot, value) in pixel.iter().enumerate() {
            out[region * SLOTS + slot] += value.value();
        }
    }
    let per_region = (w * h / REGIONS) as f64;
    out.iter().map(|s| s / per_region).collect()
}

fn mean_and_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// For each (region, slot), the seed means of the two configurations. Returns the number of
/// entries whose difference exceeded 5σ, the worst ratio of the difference to 5σ, and the
/// total signal, so a test can tell a real comparison from an empty one.
fn compare(scene: &Scene, a: &PathConfig, b: &PathConfig) -> (usize, f64, f64) {
    let cam = camera();
    let mut xa: Vec<Vec<f64>> = vec![Vec::new(); REGIONS * SLOTS];
    let mut xb: Vec<Vec<f64>> = vec![Vec::new(); REGIONS * SLOTS];
    for seed in 0..SEEDS {
        let ia = render_mapped(scene, &cam, SIZE, SPP, seed, 2, a, None);
        let ib = render_mapped(scene, &cam, SIZE, SPP, seed, 2, b, None);
        for (k, value) in region_sums(&ia).into_iter().enumerate() {
            xa[k].push(value);
        }
        for (k, value) in region_sums(&ib).into_iter().enumerate() {
            xb[k].push(value);
        }
    }
    let mut failures = 0;
    let mut worst: f64 = 0.0;
    let mut signal = 0.0;
    for k in 0..REGIONS * SLOTS {
        let (ma, sa) = mean_and_se(&xa[k]);
        let (mb, sb) = mean_and_se(&xb[k]);
        signal += ma.abs();
        let se = (sa * sa + sb * sb).sqrt();
        let ratio = if se > 0.0 {
            (ma - mb).abs() / (SIGMA_LIMIT * se)
        } else {
            0.0
        };
        worst = worst.max(ratio);
        if ratio > 1.0 {
            failures += 1;
            eprintln!(
                "region {} slot {}: {ma:.6e} ± {sa:.2e} vs {mb:.6e} ± {sb:.2e}",
                k / SLOTS,
                k % SLOTS
            );
        }
    }
    eprintln!("worst ratio (diff / 5σ) {worst:.3e}, total |mean| {signal:.6e}");
    (failures, worst, signal)
}

fn off() -> PathConfig {
    PathConfig {
        hero_stratified: false,
        camera_branch: 0,
        ..PathConfig::default()
    }
}

fn stratified() -> PathConfig {
    PathConfig {
        hero_stratified: true,
        camera_branch: 0,
        ..PathConfig::default()
    }
}

fn branched() -> PathConfig {
    PathConfig {
        hero_stratified: false,
        camera_branch: 2,
        ..PathConfig::default()
    }
}

#[test]
fn stratification_keeps_the_mean_on_the_plate() {
    let (failures, worst, signal) = compare(&plate_scene(), &off(), &stratified());
    assert!(signal > 0.0, "the plate scene has no signal");
    assert_eq!(
        failures, 0,
        "stratified differs by 5σ (worst ratio {worst:.2})"
    );
}

#[test]
fn stratification_keeps_the_mean_on_the_sphere() {
    let (failures, worst, signal) = compare(&sphere_scene(), &off(), &stratified());
    assert!(signal > 0.0, "the sphere scene has no signal");
    assert_eq!(
        failures, 0,
        "stratified differs by 5σ (worst ratio {worst:.2})"
    );
}

#[test]
fn branching_keeps_the_mean_on_the_plate() {
    let (failures, worst, signal) = compare(&plate_scene(), &off(), &branched());
    assert!(signal > 0.0, "the plate scene has no signal");
    assert_eq!(
        failures, 0,
        "branched differs by 5σ (worst ratio {worst:.2})"
    );
}

#[test]
fn branching_keeps_the_mean_on_the_sphere() {
    let (failures, worst, signal) = compare(&sphere_scene(), &off(), &branched());
    assert!(signal > 0.0, "the sphere scene has no signal");
    assert_eq!(
        failures, 0,
        "branched differs by 5σ (worst ratio {worst:.2})"
    );
}

#[test]
fn strata_are_a_permutation_of_the_sample_indices() {
    let rng = Rng::new(7, 1);
    for pixel in [0_u32, 5, 63] {
        let spp = 64;
        let strata = HeroStrata::new(&rng, pixel, spp, true);
        let mut seen = vec![false; spp as usize];
        for s in 0..spp {
            let u = strata.uniform(&rng, pixel, s);
            assert!((0.0..1.0).contains(&u), "u = {u} outside [0, 1)");
            let k = (u * f64::from(spp)).floor() as usize;
            assert!(!seen[k], "stratum {k} used twice in pixel {pixel}");
            seen[k] = true;
        }
        assert!(
            seen.iter().all(|&x| x),
            "some stratum is empty in pixel {pixel}"
        );
    }
}

#[test]
fn off_draws_the_independent_numbers_bit_for_bit() {
    let rng = Rng::new(42, 1);
    let strata = HeroStrata::new(&rng, 9, 100, false);
    for s in 0..100 {
        assert_eq!(
            strata.uniform(&rng, 9, s).to_bits(),
            rng.uniform_f64(9, s, 2).to_bits(),
            "sample {s}"
        );
    }
}

#[test]
fn stratified_and_branched_images_do_not_depend_on_threads() {
    let scene = plate_scene();
    let cam = camera();
    for cfg in [stratified(), branched()] {
        let one = render_mapped(&scene, &cam, SIZE, 16, 3, 1, &cfg, None);
        let four = render_mapped(&scene, &cam, SIZE, 16, 3, 4, &cfg, None);
        assert_eq!(one, four, "image differs between 1 and 4 threads: {cfg:?}");
    }
}
