//! Caustic estimator of the CLI (T-0043, ADR-0004): thin-lens connection, the split of the
//! path tracer and the light tracer, the caustic brightness and the thread determinism.
//!
//! Reference values never use the tracers under test:
//! - the connection is checked against `ThinLensCamera::generate_ray` (the inverse map) and a
//!   finite-difference solid angle of the same ray map;
//! - the light tracer alone is checked against the closed-form daylight ground
//!   (`echo_cli::reference::predicted_expected_e`), for an index-one sphere that transmits the
//!   Sun without bending;
//! - the brightness of the caustic is compared with the sunlit ground of the same geometry.
//!
//! Error budget: every mean is over `SEEDS` independent renders, the standard error is the
//! sample standard deviation over seeds divided by `√SEEDS`, and a comparison passes when it is
//! below 5σ of the combined standard errors. Tolerances are never widened.
//!
//! Terms: PH-08-051, PH-08-085, PH-08-087, PH-28-001, PH-28-004, PH-28-009

use std::path::{Path, PathBuf};

use echo_cli::caustics::{ThinLensConnector, light_image};
use echo_cli::config::SceneFile;
use echo_cli::load_registry;
use echo_cli::reference::predicted_expected_e;
use echo_cli::render::{Frame, render};
use echo_cli::setup::{RenderSetup, build_from_file};
use echo_core::math::Vec3;
use echo_core::units::Length;
use echo_light::geometry::Ray;
use echo_light::integrator::SunDisk;
use echo_light::integrator::light::CameraConnector;
use echo_observer::camera::sample_unit_disk;

const SEEDS: u64 = 6;
const SIGMA_LIMIT: f64 = 5.0;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The caustic scene, parsed.
fn caustic_file() -> SceneFile {
    let path = repo_root().join("scenes/caustic.echo.toml");
    let text = std::fs::read_to_string(&path).expect("read caustic scene");
    toml::from_str(&text).expect("parse caustic scene")
}

/// Builds the setup of `file` with the defaults of `params/` and the scene directory as base.
fn setup_of(file: &SceneFile) -> RenderSetup {
    let registry = load_registry(&repo_root().join("params")).expect("load params");
    build_from_file(file, &repo_root().join("scenes"), &registry).expect("build setup")
}

/// Mean and standard error of the mean over seeds.
fn mean_and_error(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Maximum over the `3 × 3` blocks of `values` whose pixels all satisfy `ok`, with its block
/// mean. Row-major `w × h`.
fn brightest_3x3(values: &[f64], (w, h): (usize, usize), ok: &[bool]) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for y in 0..h - 2 {
        for x in 0..w - 2 {
            let mut sum = 0.0;
            let mut all = true;
            for dy in 0..3 {
                for dx in 0..3 {
                    let i = (y + dy) * w + x + dx;
                    all &= ok[i];
                    sum += values[i];
                }
            }
            if all {
                best = best.max(sum / 9.0);
            }
        }
    }
    best
}

/// Eye ray of pixel `(px, py)` (continuous pixel coordinates) through the lens sample `lens`
/// (a point of the unit disk), in world coordinates. Returns `(eye, unit direction)`.
fn world_eye_ray(
    setup: &RenderSetup,
    px: f64,
    py: f64,
    lens: (f64, f64),
) -> (Vec3<f64>, Vec3<f64>) {
    let (w, h) = (setup.width as f64, setup.height as f64);
    let sx = Length::new((px - 0.5 * w) * setup.pitch.0.value());
    let sy = Length::new((py - 0.5 * h) * setup.pitch.1.value());
    let r = setup
        .camera
        .generate_ray(sx, sy, lens)
        .expect("pixel is inside the sensor");
    let [ex, ey, ez] = setup.axes;
    let eye = setup.eye + ex * r.origin.x + ey * r.origin.y;
    let dir = ex * r.direction.x + ey * r.direction.y + ez * r.direction.z;
    (eye, dir)
}

/// The thin-lens connection is the inverse of `generate_ray`: an eye ray generated for a pixel
/// and a lens point maps back to the same pixel from the same eye.
///
/// Terms: PH-08-047, PH-08-048
#[test]
fn thin_lens_connection_inverts_generate_ray() {
    let setup = setup_of(&caustic_file());
    let connector = ThinLensConnector::new(&setup);
    let mut checked = 0;
    for &(px, py) in &[
        (3.2, 7.9),
        (40.5, 64.0),
        (100.7, 20.1),
        (127.0, 127.0),
        (64.0, 1.5),
    ] {
        for &(u, v) in &[(0.0, 0.0), (0.6, -0.3), (-0.2, 0.7), (0.1, -0.9)] {
            let (eye, dir) = world_eye_ray(&setup, px, py, (u, v));
            // A point in front of the focus plane, along the eye ray.
            let point = eye + dir * 0.9;
            let s = connector
                .sensor(eye, point)
                .expect("point in front of the lens is imaged");
            assert!(
                (s.x - px).abs() < 1e-9 && (s.y - py).abs() < 1e-9,
                "pixel ({px}, {py}) lens ({u}, {v}) came back as ({}, {})",
                s.x,
                s.y
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 20);
}

/// `eye(u)` is the lens disk of radius `D / 2` centred on the lens centre, in the camera frame.
///
/// Terms: PH-08-048
#[test]
fn eye_sample_lies_on_the_pupil() {
    let setup = setup_of(&caustic_file());
    let connector = ThinLensConnector::new(&setup);
    let radius = 0.5 * setup.camera.aperture_diameter().value();
    for &(u0, u1) in &[(0.0, 0.0), (0.25, 0.5), (0.9, 0.1), (0.5, 0.99)] {
        let eye = connector.eye([u0, u1]);
        let r = eye - setup.eye;
        // In the lens plane: the component along the optical axis vanishes.
        assert!(r.dot(setup.axes[2]).abs() < 1e-15);
        let (dx, dy) = sample_unit_disk(u0, u1);
        let expected = setup.eye + setup.axes[0] * (radius * dx) + setup.axes[1] * (radius * dy);
        assert!((eye - expected).norm_sq().sqrt() < 1e-15);
        assert!(r.norm_sq().sqrt() <= radius * (1.0 + 1e-12));
    }
}

/// The solid-angle Jacobian of the connection equals the finite-difference solid angle of the
/// eye-ray map `pixel → unit direction` of `generate_ray`: `dω = |∂_X d × ∂_Y d| dX dY` for a unit
/// direction `d`.
///
/// Terms: PH-08-051, PH-28-001
#[test]
fn thin_lens_jacobian_matches_finite_difference_solid_angle() {
    let setup = setup_of(&caustic_file());
    let connector = ThinLensConnector::new(&setup);
    let lens = (0.3, -0.4);
    let (px, py) = (40.3, 57.1);
    let (eye, dir) = world_eye_ray(&setup, px, py, lens);
    let point = eye + dir * 0.9;
    let got = connector.sensor(eye, point).expect("visible").inv_jacobian;

    let h = 1e-4;
    let d_of = |x: f64, y: f64| world_eye_ray(&setup, x, y, lens).1;
    let dx = (d_of(px + h, py) - d_of(px - h, py)) * (0.5 / h);
    let dy = (d_of(px, py + h) - d_of(px, py - h)) * (0.5 / h);
    let area = cross(dx, dy).norm_sq().sqrt();
    let expected = 1.0 / area;
    let rel = (got - expected).abs() / expected;
    assert!(
        rel < 1e-6,
        "inv_jacobian {got} vs finite difference {expected} (relative {rel})"
    );
}

fn cross(a: Vec3<f64>, b: Vec3<f64>) -> Vec3<f64> {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

/// A glass file for an index-one material (`B = 0`, so `n² = 1`): the sphere transmits the Sun
/// without bending and without reflection, which makes the light tracer's result known.
fn unit_index_glass_file() -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("unit_index_glass.toml");
    let text = "name = \"unit-index test glass\"\n\
        [sellmeier]\n\
        B = [0.0, 0.0, 0.0]\n\
        C_um2 = [1.0, 1.0, 1.0]\n\
        valid_range_um = [0.3, 2.5]\n";
    std::fs::write(&path, text).expect("write test glass");
    path
}

/// Light tracer alone against the closed form, with an index-one sphere.
///
/// Classification of the pixels by their ground point `P` (pixel centre, lens centre):
/// - `Through`: the Sun's ray from `P` passes through the sphere with a margin, so the light
///   tracer must deliver the whole daylight of the ground, `predicted_expected_e`;
/// - `Outside`: the Sun's ray misses the sphere with a margin, so the light tracer delivers
///   exactly zero (the transmitted light has no other way to reach `P`);
/// - the others (margin band, occluded eye rays) are not compared.
///
/// The margin (1.5 cm) exceeds the ground footprint of a pixel (about 1 cm), so a pixel lies
/// wholly in one class.
///
/// Terms: PH-08-051, PH-28-001, PH-28-004
#[test]
fn light_tracer_matches_closed_form_with_unit_index_sphere() {
    let mut file = caustic_file();
    file.render.width = 64;
    file.render.height = 64;
    file.render.spp = 64;
    file.spheres.truncate(1);
    file.spheres[0].glass_file = Some(unit_index_glass_file().display().to_string());
    let setup = setup_of(&file);
    let cfg = setup.caustic_light.expect("caustic estimator is on");
    let (w, h) = (setup.width, setup.height);

    let sphere_c = Vec3::new(
        file.spheres[0].center[0],
        file.spheres[0].center[1],
        file.spheres[0].center[2],
    );
    let sphere_r = file.spheres[0].radius_m;
    let margin = 0.015;
    let sun = setup.sun_direction;
    let predicted = predicted_expected_e(&setup);

    // 0 = through, 1 = outside, 2 = not compared.
    let mut class = vec![2_u8; w * h];
    for py in 0..h {
        for px in 0..w {
            let (eye, dir) = world_eye_ray(&setup, px as f64 + 0.5, py as f64 + 0.5, (0.0, 0.0));
            let Some((hit, prim)) = setup.scene.intersect(&Ray::new(eye, dir)) else {
                continue;
            };
            // The sphere touches the ground at one point only; the ground is the plane y = 0.
            let _ = prim;
            if hit.point.y.abs() >= 1e-12 {
                continue;
            }
            // The eye rays from the ground point must reach the pupil. The centre alone is not
            // enough: the penumbra of the sphere's shadow on the pupil is narrow, so the ring of
            // points at 1.5 × the pupil radius is checked too. Pixels touching the penumbra are
            // not compared.
            let p = hit.point;
            let a = 0.5 * setup.camera.aperture_diameter().value();
            let mut blocked = false;
            for k in 0..9 {
                let (ex, ey) = if k == 0 {
                    (0.0, 0.0)
                } else {
                    let phi = std::f64::consts::TAU * f64::from(k - 1) / 8.0;
                    (1.5 * a * phi.cos(), 1.5 * a * phi.sin())
                };
                let eye_pt = setup.eye + setup.axes[0] * ex + setup.axes[1] * ey;
                let to_eye = eye_pt - p;
                let dist = to_eye.norm_sq().sqrt();
                blocked |= setup
                    .scene
                    .intersect(&Ray::new(p + to_eye * (1e-9 / dist), to_eye * (1.0 / dist)))
                    .is_some_and(|(h2, _)| h2.t < dist - 1e-9);
            }
            if blocked {
                continue;
            }
            // The whole pixel must see the ground, not only its centre: a pixel that the
            // sphere's outline crosses receives the ground's light over a part of its area.
            // The corners are taken 10 % outside the pixel to cover the pupil's parallax.
            let partly_covered = [(-0.6, -0.6), (0.6, -0.6), (-0.6, 0.6), (0.6, 0.6)]
                .into_iter()
                .any(|(cx, cy)| {
                    let (x, y) = (px as f64 + 0.5 + cx, py as f64 + 0.5 + cy);
                    if x < 0.0 || y < 0.0 || x > w as f64 || y > h as f64 {
                        return false;
                    }
                    let (eye, dir) = world_eye_ray(&setup, x, y, (0.0, 0.0));
                    setup
                        .scene
                        .intersect(&Ray::new(eye, dir))
                        .is_none_or(|(c, _)| c.point.y.abs() >= 1e-12)
                });
            if partly_covered {
                continue;
            }
            // Perpendicular distance of the sphere centre from the Sun's ray through `p`.
            let v = sphere_c - p;
            let t = v.dot(sun);
            let d_perp = (v - sun * t).norm_sq().sqrt();
            class[py * w + px] = if t > 0.0 && d_perp < sphere_r - margin {
                0
            } else if d_perp > sphere_r + margin || t <= 0.0 {
                1
            } else {
                2
            };
        }
    }
    assert!(class.contains(&0), "no pixel is lit through the sphere");

    let mut through_lt = Vec::new();
    let mut through_pred = 0.0;
    let mut outside_max: f64 = 0.0;
    for seed in 0..SEEDS {
        let mut s = setup_of(&file);
        s.seed = 500 + seed;
        let (mu, _) = light_image(&s, &cfg, 4).expect("light image");
        let mut sum_through = 0.0;
        for i in 0..w * h {
            match class[i] {
                0 => sum_through += mu[i],
                1 => outside_max = outside_max.max(mu[i].abs()),
                _ => {}
            }
        }
        through_lt.push(sum_through);
    }
    for (i, &c) in class.iter().enumerate() {
        if c == 0 {
            through_pred += predicted[i];
        }
    }
    assert!(
        outside_max == 0.0,
        "light reached a pixel whose Sun ray misses the sphere: {outside_max}"
    );
    let (mean, err) = mean_and_error(&through_lt);
    let sigma = SIGMA_LIMIT * err;
    eprintln!(
        "light tracer {mean:.6e} ± {err:.1e}, closed form {through_pred:.6e}, ratio {:.5}, \
         |diff|/σ = {:.2}, {} pixels",
        mean / through_pred,
        (mean - through_pred).abs() / err,
        class.iter().filter(|&&c| c == 0).count()
    );
    assert!(
        (mean - through_pred).abs() < sigma,
        "light tracer {mean} vs closed form {through_pred} (5σ = {sigma})"
    );
}

/// Blocks of the image for the split comparison: a `grid × grid` partition, row-major.
fn block_means(values: &[f64], (w, h): (usize, usize), grid: usize) -> Vec<f64> {
    let mut out = vec![0.0; grid * grid];
    let mut count = vec![0usize; grid * grid];
    for y in 0..h {
        for x in 0..w {
            let b = (y * grid / h) * grid + x * grid / w;
            out[b] += values[y * w + x];
            count[b] += 1;
        }
    }
    out.iter().zip(count).map(|(s, c)| s / c as f64).collect()
}

/// The split is unbiased by region: with a wide Sun (α = 0.2 rad, so the unidirectional path
/// tracer converges), the image of the path tracer alone and the image of the split (path
/// tracer discarding `E D S⁺ L`, plus the light tracer) agree in each block within 5σ.
///
/// Terms: PH-08-051, PH-08-085, PH-08-038
#[test]
fn split_matches_unidirectional_by_region() {
    const GRID: usize = 4;
    const SPLIT_SEEDS: u64 = 6;
    let alpha = 0.2;
    let mut file = caustic_file();
    file.render.width = 32;
    file.render.height = 32;
    file.render.spp = 256;
    file.spheres.truncate(1);
    file.spheres[0].glass_file = Some(unit_index_glass_file().display().to_string());
    let size = (file.render.width, file.render.height);

    let mut blocks_uni = vec![Vec::new(); GRID * GRID];
    let mut blocks_split = vec![Vec::new(); GRID * GRID];
    let mut light_share = 0.0;
    for seed in 0..SPLIT_SEEDS {
        let mut off = file.clone();
        off.render.caustics = None;
        off.render.seed = 100 + seed;
        let mut on = file.clone();
        on.render.seed = 100 + seed;
        let mut uni = setup_of(&off);
        let mut split = setup_of(&on);
        // The wide Sun: the same direction, with the solid angle α instead of the physical one.
        for s in [&mut uni, &mut split] {
            let wide = SunDisk::new(s.sun_model, s.constants, s.sun_direction, alpha);
            s.scene.set_sun(wide);
        }
        let fu: Frame = render(&uni, 4).expect("unidirectional render");
        let fs: Frame = render(&split, 4).expect("split render");
        for (b, v) in block_means(&fu.expected_e, size, GRID)
            .into_iter()
            .enumerate()
        {
            blocks_uni[b].push(v);
        }
        for (b, v) in block_means(&fs.expected_e, size, GRID)
            .into_iter()
            .enumerate()
        {
            blocks_split[b].push(v);
        }
        let cfg = split.caustic_light.expect("caustic estimator is on");
        let (lt, _) = light_image(&split, &cfg, 4).expect("light image");
        light_share += lt.iter().sum::<f64>() / fs.expected_e.iter().sum::<f64>();
    }
    assert!(
        light_share / SPLIT_SEEDS as f64 > 0.01,
        "the light tracer must carry a visible share, got {}",
        light_share / SPLIT_SEEDS as f64
    );
    for b in 0..GRID * GRID {
        let (mu_u, e_u) = mean_and_error(&blocks_uni[b]);
        let (mu_s, e_s) = mean_and_error(&blocks_split[b]);
        let limit = SIGMA_LIMIT * (e_u * e_u + e_s * e_s).sqrt();
        assert!(
            (mu_u - mu_s).abs() < limit,
            "block {b}: unidirectional {mu_u} vs split {mu_s} (5σ = {limit})"
        );
    }
}

/// The caustic (the brightest 3 × 3 ground pixels) is at least twice the sunlit ground of the
/// same geometry, at 64 spp, for several seeds. The reference is the closed-form daylight of the
/// unoccluded ground, not the light tracer's own image.
///
/// Terms: PH-08-051, PH-08-087, PH-28-004
#[test]
fn caustic_region_is_twice_the_sunlit_ground() {
    let file = caustic_file();
    let mut setup = setup_of(&file);
    let reference = predicted_expected_e(&setup);
    let daylight = reference.iter().sum::<f64>() / reference.len() as f64;
    let size = (setup.width, setup.height);
    // Ground pixels only (the copper sphere has its own highlights): the primary ray hits the
    // ground plane at y = 0 first.
    let mut ground = vec![false; size.0 * size.1];
    for py in 0..size.1 {
        for px in 0..size.0 {
            let (eye, dir) = world_eye_ray(&setup, px as f64 + 0.5, py as f64 + 0.5, (0.0, 0.0));
            if let Some((hit, _)) = setup.scene.intersect(&Ray::new(eye, dir)) {
                ground[py * size.0 + px] = hit.point.y.abs() < 1e-12;
            }
        }
    }
    for seed in [43_u64, 1, 2] {
        setup.seed = seed;
        let frame = render(&setup, 4).expect("render");
        let peak = brightest_3x3(&frame.expected_e, size, &ground) / daylight;
        assert!(
            peak >= 2.0,
            "seed {seed}: caustic peak is {peak:.3} times the sunlit ground (need at least 2)"
        );
        eprintln!("caustic peak / sunlit ground, seed {seed}: {peak:.3}");
    }
}
