//! Hero-wavelength stratification and camera-side specular branching (T-0107, PH-08-038).
//!
//! Tests:
//! 1. Stratification: the per-slot, per-region means with stratification on and off agree by 5σ
//!    over seeds, on a dispersive glass plate, a constant-index plate and a dispersive sphere.
//!    On dispersive scenes only the hero slot (0) is non-zero (a dispersive path carries the hero
//!    alone), so the comparison there is of that slot; the constant plate compares all four.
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

/// Constant-index glass (`n = 1.5` at every wavelength): all four slots carry signal.
fn constant_glass_material() -> Material {
    let n: f64 = 1.5;
    let b1 = n * n - 1.0;
    let text = format!(
        "name = \"const\"\n[sellmeier]\nB = [{b1}, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n"
    );
    let glass = Glass::from_toml_str(&text).expect("constant glass");
    Material::surface(SpectralSurface::dielectric(glass, 0.0).expect("glass range"))
}

/// A dispersive glass plate, 16 m wide (half width 8 m), at heights 0.9 and 1.0 over a floor
/// patch of albedo 0.5. The Sun is blocked over the patch; the patch is lit through the plate.
fn plate_scene() -> Scene {
    plate_with(dispersive_glass)
}

/// The same plate with constant-index glass.
fn constant_plate_scene() -> Scene {
    plate_with(constant_glass_material)
}

fn plate_with(glass: fn() -> Material) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(square(
        v(-0.3, 0.0, -0.3),
        0.6,
        Material::lambertian(flat_albedo(0.5)),
        true,
    ));
    scene.push(square(v(-8.0, 0.9, -8.0), 16.0, glass(), false));
    scene.push(square(v(-8.0, 1.0, -8.0), 16.0, glass(), true));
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
fn stratification_keeps_the_mean_on_the_constant_plate() {
    let (failures, worst, signal) = compare(&constant_plate_scene(), &off(), &stratified());
    assert!(signal > 0.0, "the constant plate scene has no signal");
    assert_eq!(
        failures, 0,
        "stratified differs by 5σ (worst ratio {worst:.2})"
    );
}

#[test]
fn branching_keeps_the_mean_on_the_constant_plate() {
    let (failures, worst, signal) = compare(&constant_plate_scene(), &off(), &branched());
    assert!(signal > 0.0, "the constant plate scene has no signal");
    assert_eq!(
        failures, 0,
        "branched differs by 5σ (worst ratio {worst:.2})"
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

/// What stratification is for: a path through dispersive glass carries one wavelength, so the colour of
/// a pixel is a sum over the wavelengths its samples happened to draw. For a flat spectrum the pixel's
/// XYZ must be the same whatever the draw; its spread over pixels is pure colour noise. With one sample
/// per stratum the spread falls faster than 1/N.
///
/// (2026-12-23: on the D1 scene, 64 spp, the colour spread of the table fell to 1/4 and of the table seen
/// through the water to about 1/2, at the same time. The plate scene below does not show it: its floor is
/// lit through the plate as well, and the noise of that light hides the wavelength noise.)
#[test]
fn stratification_removes_colour_noise_of_single_wavelength_paths() {
    use echo_core::spectral::{SampledWavelengths, cie1931_2deg};
    let cmf = cie1931_2deg();
    let rng = Rng::new(11, 0);
    let spp = 64;
    let spread = |on: bool| -> f64 {
        let xy: Vec<f64> = (0..400)
            .map(|pixel| {
                let strata = HeroStrata::new(&rng, pixel, spp, on);
                let (mut x, mut y) = (0.0, 0.0);
                for s in 0..spp {
                    let u = strata.uniform(&rng, pixel, s);
                    let w = SampledWavelengths::<1>::sample_hero(u);
                    let c = cmf.eval(w.wavelengths()[0]);
                    x += c[0];
                    y += c[1];
                }
                x / y
            })
            .collect();
        let mean = xy.iter().sum::<f64>() / xy.len() as f64;
        (xy.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / xy.len() as f64).sqrt() / mean
    };
    let (off, on) = (spread(false), spread(true));
    println!("relative spread of X/Y over pixels: independent {off:.4}, stratified {on:.4}");
    assert!(on < off / 8.0, "independent {off}, stratified {on}");
}

/// Measurement, not a check: the variance across seeds of the luminance and of the colour (the
/// spectral shape of the four slots, normalised per pixel) of the plate scene, and the time of the
/// pixel computation alone (one thread, no start-up work). Prints `variance × time` ratios.
#[test]
#[ignore = "measurement: cargo test --release -- --ignored --nocapture"]
fn variance_times_time_on_the_plate() {
    // Constant-index glass: the colour of the four slots is meaningful. The dispersive plate
    // carries the hero alone, so only its luminance column (the hero slot) means something.
    report_variance_times_time("constant", &constant_plate_scene());
    report_variance_times_time("dispersive", &plate_scene());
}

fn report_variance_times_time(label: &str, scene: &Scene) {
    use std::time::{Duration, Instant};
    let cam = camera();
    let size = (32, 32);
    let spp = 64;
    let seeds = 16_u64;
    let mut report = Vec::new();
    for (name, cfg) in [
        ("off", off()),
        ("stratified", stratified()),
        ("branch2", branched()),
    ] {
        let mut images = Vec::new();
        let mut time = Duration::ZERO;
        for seed in 0..seeds {
            let start = Instant::now();
            let image = render_mapped(scene, &cam, size, spp, seed, 1, &cfg, None);
            time += start.elapsed();
            images.push(image);
        }
        let (mut var_y, mut var_c, mut n) = (0.0, 0.0, 0.0);
        for p in 0..size.0 * size.1 {
            let slots: Vec<[f64; 4]> = images.iter().map(|im| im[p].map(|s| s.value())).collect();
            let lum: Vec<f64> = slots.iter().map(|s| s.iter().sum::<f64>() / 4.0).collect();
            let mean_y = lum.iter().sum::<f64>() / seeds as f64;
            if mean_y <= 0.0 {
                continue;
            }
            // Chromatic residual: each slot minus its share of the luminance, the share taken
            // from the pixel's mean spectrum. Its sum over the slots is zero for every seed, and
            // it is defined for every seed, so pixels with a dark seed are kept. Normalised by
            // the mean luminance squared.
            let mean_slot: [f64; 4] =
                std::array::from_fn(|k| slots.iter().map(|s| s[k]).sum::<f64>() / seeds as f64);
            let residual: Vec<[f64; 4]> = slots
                .iter()
                .zip(&lum)
                .map(|(s, y)| std::array::from_fn(|k| s[k] - mean_slot[k] / mean_y * y))
                .collect();
            var_y += sample_variance(&lum);
            for k in 0..4 {
                let xs: Vec<f64> = residual.iter().map(|r| r[k]).collect();
                var_c += sample_variance(&xs) / (mean_y * mean_y) / 4.0;
            }
            // Luminance variance normalised the same way, so the two columns are comparable.
            n += 1.0;
        }
        let (vy, vc) = (var_y / n, var_c / n);
        let t = time.as_secs_f64();
        eprintln!("{label} {name}: time {t:.3} s, mean var(Y) {vy:.6e}, mean var(colour) {vc:.6e}");
        report.push((name, t, vy, vc));
    }
    let (_, t0, vy0, vc0) = report[0];
    for (name, t, vy, vc) in &report {
        eprintln!(
            "{label} {name}: var×time ratio vs off: luminance {:.3}, colour {:.3} (time ratio {:.3})",
            (vy * t) / (vy0 * t0),
            (vc * t) / (vc0 * t0),
            t / t0
        );
    }
}

fn sample_variance(xs: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)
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
