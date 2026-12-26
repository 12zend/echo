//! Lens camera in `echo-cli` (T-0050).
//!
//! Reference values do not come from the lens-camera code path under test:
//! - the on-axis irradiance of a uniform radiance is compared with the paraxial camera equation
//!   `E = π L / (4 N² (1 + m)²)` and with its first high-order correction;
//! - the sphere image is compared with a thin lens of the same focal length and focus, which
//!   is an independent renderer of the same scene;
//! - the hero-only estimator is compared with the closed-form integral `∫ QE λ / (h c) dλ` of a
//!   non-dispersive lens (the expectation of the four-wavelength estimator).
//!
//! Terms: PH-08-047, PH-28-007, PH-28-004

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use echo_cli::config::{SceneFile, SphereSection};
use echo_cli::render::{Frame, render};
use echo_cli::setup::{RenderSetup, build_from_file, build_from_file_with_lens};
use echo_cli::{err, load_registry};
use echo_core::math::Vec3;
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::{Material, Primitive, Scene, SpectralSurface};
use echo_observer::lens::{Lens, Medium, Ray, Surface, TraceOutcome};
use echo_optmat::dispersion::Glass;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn scenes_dir() -> PathBuf {
    repo_root().join("scenes")
}

fn registry() -> echo_params::Registry {
    load_registry(&repo_root().join("params")).expect("load params")
}

fn lens_scene() -> SceneFile {
    let text = std::fs::read_to_string(scenes_dir().join("lens.echo.toml")).expect("read scene");
    toml::from_str(&text).expect("parse lens scene")
}

/// The prescription of the scene (stop radius 12.5 mm).
fn prescription() -> Lens {
    let glass_dir = repo_root().join("data/optics/glass");
    let path = repo_root().join("data/optics/lenses/test_biconvex_bk7.toml");
    Lens::load(&path, &glass_dir).expect("load prescription")
}

/// The same prescription with every semi-aperture set to `a` (m).
fn with_semi_aperture(lens: &Lens, a: f64) -> Lens {
    let surfaces: Vec<Surface> = lens
        .surfaces()
        .iter()
        .map(|s| Surface {
            semi_aperture: Length::new(a),
            ..s.clone()
        })
        .collect();
    Lens::from_parts(lens.name(), surfaces, lens.aperture_stop()).expect("valid lens")
}

/// A glass with a constant index `n² = 1.5` (Sellmeier `C = 0`, `B = 0.5`). It is non-dispersive,
/// so every wavelength takes the same ray through the lens. Test value only.
fn constant_glass() -> Glass {
    Glass::from_toml_str(
        "name = \"constant-test\"\n\
         [sellmeier]\n\
         B = [0.5, 0.0, 0.0]\n\
         C_um2 = [0.0, 0.01, 0.01]\n\
         valid_range_um = [0.3, 2.5]\n\
         range_status = \"test\"\n",
    )
    .expect("constant test glass")
}

/// The scene with a single Lambertian sphere off the axis, no ground light and no caustics.
fn sphere_scene() -> SceneFile {
    let mut file = lens_scene();
    file.ground.albedo = 0.0;
    file.spheres = vec![SphereSection {
        center: [0.02, 0.1, -0.02],
        radius_m: 0.1,
        material: "lambert".into(),
        glass_file: None,
        albedo: Some(0.5),
        ggx_alpha: None,
        finish: None,
        interior: None,
    }];
    file.render.width = 128;
    file.render.height = 128;
    file.render.spp = 32;
    file
}

/// Thin lens of the same focal length, f-number and focus as the lens setup (the comparison).
fn thin_twin(file: &SceneFile, setup: &RenderSetup) -> RenderSetup {
    let optics = setup.lens.as_ref().expect("lens optics");
    let mut thin = file.clone();
    thin.camera.model = "thin_lens".into();
    thin.camera.focal_length_m = Some(optics.focal_length_m);
    thin.camera.f_number = Some(optics.f_number);
    thin.camera.lens_file = None;
    build_from_file(&thin, &scenes_dir(), &registry()).expect("build thin twin")
}

fn lens_setup(file: &SceneFile, lens: Lens) -> RenderSetup {
    build_from_file_with_lens(file, &scenes_dir(), &registry(), lens).expect("build lens setup")
}

/// Intensity-weighted centroid `(x, y)` of the pixels above 20 % of the brightest, in pixel units.
fn centroid(frame: &Frame) -> (f64, f64) {
    let max = frame.expected_e.iter().cloned().fold(0.0, f64::max);
    let (mut sw, mut sx, mut sy) = (0.0, 0.0, 0.0);
    for (i, &v) in frame.expected_e.iter().enumerate() {
        if v > 0.2 * max {
            sw += v;
            sx += v * ((i % frame.width) as f64 + 0.5);
            sy += v * ((i / frame.width) as f64 + 0.5);
        }
    }
    (sx / sw, sy / sw)
}

/// On-axis irradiance of a uniform radiance `L = 1`, from the lens camera's own estimator
/// (`E = mean(weight · L)` over a deterministic grid on the cap), against the paraxial camera
/// equation. The high-order term is `tan² α` with `tan α = 1 / (2 N (1 + m))`: the paraxial
/// equation is `π tan² α`, and the exact projected solid angle of the pupil is `π sin² α`,
/// so the relative difference should be about `-tan² α`.
#[test]
fn on_axis_irradiance_matches_camera_equation() {
    let file = lens_scene();
    let setup = build_from_file(&file, &scenes_dir(), &registry()).expect("build");
    let optics = setup.lens.as_ref().expect("lens optics");
    let (f, n) = (optics.focal_length_m, optics.f_number);
    let s = file.camera.focus_distance_m;
    let m = f / (s - f);
    let e_paraxial = PI / (4.0 * n * n * (1.0 + m) * (1.0 + m));

    let grid = 400;
    let lambda = Length::new(echo_cli::setup::LAMBDA_REF_M);
    let mut sum = 0.0;
    for i in 0..grid {
        for j in 0..grid {
            let uv = (
                (i as f64 + 0.5) / grid as f64,
                (j as f64 + 0.5) / grid as f64,
            );
            let sample = optics
                .camera
                .sample_ray(Length::new(0.0), Length::new(0.0), lambda, uv)
                .expect("axis is on the sensor");
            sum += sample.weight.value();
        }
    }
    let e_mc = sum / (grid * grid) as f64;
    let tan_a = 1.0 / (2.0 * n * (1.0 + m));
    let high_order = tan_a * tan_a;
    let rel = e_mc / e_paraxial - 1.0;
    eprintln!(
        "on-axis E: Monte Carlo {e_mc:.6}, paraxial {e_paraxial:.6}, rel {rel:+.4}, \
         high-order tan² α {high_order:.4} (N = {n:.4}, m = {m:.5})"
    );
    assert!(
        (rel + high_order).abs() <= 0.25 * high_order,
        "rel {rel} is not the high-order term -{high_order} within 25 %"
    );
}

/// Small aperture (thin-lens limit): the sphere image of the lens camera lies within one pixel of
/// the thin-lens image, and both point the same way (image inversion included).
#[test]
fn small_aperture_matches_thin_lens_image_within_a_pixel() {
    let file = sphere_scene();
    let setup = lens_setup(&file, with_semi_aperture(&prescription(), 0.001));
    let thin = thin_twin(&file, &setup);
    let lens_frame = render(&setup, 4).expect("render lens");
    let thin_frame = render(&thin, 4).expect("render thin");
    let (lx, ly) = centroid(&lens_frame);
    let (tx, ty) = centroid(&thin_frame);
    eprintln!(
        "sphere centroid: lens ({lx:.3}, {ly:.3}), thin ({tx:.3}, {ty:.3}), \
         diff ({:.3}, {:.3}) px",
        lx - tx,
        ly - ty
    );
    assert!((lx - tx).abs() <= 1.0, "x differs by {} px", lx - tx);
    assert!((ly - ty).abs() <= 1.0, "y differs by {} px", ly - ty);
    // The sphere is at +x (image right) and -z (image up) of the centre.
    let centre = lens_frame.width as f64 * 0.5;
    assert!(
        lx > centre && ly < centre,
        "lens image is not at the expected quadrant"
    );
}

/// Without dispersion the hero-only estimator is unbiased: its block mean agrees with the
/// closed-form integral `μ = A t E ∫ QE λ / (h c) dλ` of a uniform radiance, within 5 σ.
/// σ is the standard error of the pixel residuals.
#[test]
fn hero_only_is_unbiased_without_dispersion() {
    let mut file = lens_scene();
    file.spheres.clear();
    file.render.width = 8;
    file.render.height = 8;
    file.render.spp = 4096;
    let mut setup = build_from_file(&file, &scenes_dir(), &registry()).expect("build");
    // Uniform environment of radiance 1 and a constant-index lens, no objects and no sun.
    setup.scene = Scene::new(SpectralRadiance::new(1.0));
    let lens = Lens::from_parts(
        "constant",
        vec![
            Surface {
                radius: Length::new(0.05),
                thickness: Length::new(0.005),
                medium_after: Medium::Glass(constant_glass()),
                semi_aperture: Length::new(0.0125),
            },
            Surface {
                radius: Length::new(-0.05),
                thickness: Length::new(0.0),
                medium_after: Medium::Air,
                semi_aperture: Length::new(0.0125),
            },
        ],
        0,
    )
    .expect("valid lens");
    let setup = {
        let mut s = lens_setup(&file, lens);
        s.scene = setup.scene;
        s
    };
    let frame = render(&setup, 4).expect("render");

    // Closed-form integral of QE λ / (h c) over the sampled range, 1 nm steps.
    let h_c = setup.constants.h.value() * setup.constants.c.value();
    let mut integral = 0.0;
    for nm in 360..830 {
        let lambda = Length::new((f64::from(nm) + 0.5) * 1e-9);
        integral += setup.qe.eval(lambda) * lambda.value() / h_c * 1e-9;
    }
    let area_time = setup.sensor.pixel_area.value() * setup.sensor.exposure.value();
    let optics = setup.lens.as_ref().expect("lens optics");
    let lambda = Length::new(echo_cli::setup::LAMBDA_REF_M);
    let grid = 64;

    let mut residuals = Vec::new();
    for py in 0..frame.height {
        for px in 0..frame.width {
            let sx = (px as f64 + 0.5 - 0.5 * frame.width as f64) * setup.pitch.0.value();
            let sy = (py as f64 + 0.5 - 0.5 * frame.height as f64) * setup.pitch.1.value();
            let mut e = 0.0;
            for i in 0..grid {
                for j in 0..grid {
                    let uv = (
                        (i as f64 + 0.5) / grid as f64,
                        (j as f64 + 0.5) / grid as f64,
                    );
                    let s = optics
                        .camera
                        .sample_ray(Length::new(sx), Length::new(sy), lambda, uv)
                        .expect("on sensor");
                    e += s.weight.value();
                }
            }
            e /= (grid * grid) as f64;
            let exact = area_time * e * integral;
            let measured = frame.expected_e[py * frame.width + px];
            residuals.push(measured - exact);
        }
    }
    let n = residuals.len() as f64;
    let mean = residuals.iter().sum::<f64>() / n;
    let var = residuals.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let sigma = (var / n).sqrt();
    let scale = frame.expected_e.iter().sum::<f64>() / n;
    eprintln!(
        "hero-only: block mean residual {mean:.4e} (mean μ {scale:.4e}), σ of the mean {sigma:.4e}, \
         z = {:.2}",
        mean / sigma
    );
    assert!(
        mean.abs() <= 5.0 * sigma,
        "hero-only estimator is biased: residual {mean} at 5σ {}",
        5.0 * sigma
    );
}

/// The lens render is bit-identical for one and several threads.
#[test]
fn lens_render_is_thread_count_independent() {
    let mut file = sphere_scene();
    file.render.width = 32;
    file.render.height = 32;
    file.render.spp = 4;
    let setup = lens_setup(&file, prescription());
    let one = render(&setup, 1).expect("one thread");
    let many = render(&setup, 3).expect("three threads");
    assert_eq!(one.raw, many.raw, "thread count changed the RAW");
}

/// The light tracer needs the thin lens: caustics with a lens camera is an error.
#[test]
fn caustics_with_lens_camera_is_an_error() {
    let mut file = sphere_scene();
    file.render.caustics = Some("light_tracer".into());
    let result = build_from_file_with_lens(&file, &scenes_dir(), &registry(), prescription());
    let message = match result {
        Ok(_) => panic!("caustics with a lens camera must be rejected"),
        Err(e) => err(e).to_string(),
    };
    assert!(
        message.contains("thin lens"),
        "unexpected message: {message}"
    );
}

/// On-axis irradiance against the real marginal ray.
///
/// The light of a uniform radiance `L` that reaches the axial sensor point fills the cone of the
/// marginal ray, so `E = π L sin² θ'` exactly, with `θ'` the angle of the ray that crosses the
/// rim of the stop and then the axis at the sensor. The ray is found by a bisection on the
/// forward trace of the lens, which the lens camera (a reversed trace) does not use. This
/// explains the part of the paraxial comparison that `tan² α` leaves over: principal planes
/// and spherical aberration.
///
/// Terms: PH-08-047, PH-28-001
#[test]
fn on_axis_irradiance_matches_the_real_marginal_ray() {
    let file = lens_scene();
    let setup = build_from_file(&file, &scenes_dir(), &registry()).expect("build");
    let optics = setup.lens.as_ref().expect("lens optics");
    let lens = optics.camera.lens();
    let lambda = Length::new(echo_cli::setup::LAMBDA_REF_M);
    let indices = lens.refractive_indices(lambda).expect("indices");
    let stop = lens.surfaces()[0].semi_aperture.value() * (1.0 - 1e-9);
    let radius = lens.surfaces()[0].radius.value();
    let sag = radius - (radius * radius - stop * stop).sqrt();
    let last_vertex: f64 = lens.surfaces()[..lens.surfaces().len() - 1]
        .iter()
        .map(|s| s.thickness.value())
        .sum();
    let sensor_z = last_vertex + optics.camera.sensor_distance().value();

    // Height at the sensor and exit direction of the rim ray with object-side slope `u`.
    let trace = |u: f64| -> (f64, [f64; 3]) {
        let back = 0.01;
        let ray = Ray {
            origin: [
                Length::new(stop - u * back),
                Length::new(0.0),
                Length::new(sag - back),
            ],
            direction: [u, 0.0, 1.0],
        };
        match lens.trace(&ray, &indices) {
            TraceOutcome::Transmitted(r) => {
                let (x, z) = (r.origin[0].value(), r.origin[2].value());
                let d = r.direction;
                (x + (sensor_z - z) * d[0] / d[2], d)
            }
            other => panic!("rim ray lost: {other:?}"),
        }
    };
    let (mut lo, mut hi) = (-0.05, 0.05);
    assert!(trace(lo).0 < 0.0 && trace(hi).0 > 0.0, "no bracket");
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if trace(mid).0 < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let sin_theta = trace(0.5 * (lo + hi)).1[0].abs();
    let exact = PI * sin_theta * sin_theta;

    let grid = 1000;
    let mut sum = 0.0;
    for i in 0..grid {
        for j in 0..grid {
            let uv = (
                (f64::from(i) + 0.5) / f64::from(grid),
                (f64::from(j) + 0.5) / f64::from(grid),
            );
            sum += optics
                .camera
                .sample_ray(Length::new(0.0), Length::new(0.0), lambda, uv)
                .expect("axis is on the sensor")
                .weight
                .value();
        }
    }
    let measured = sum / f64::from(grid * grid);
    let rel = measured / exact - 1.0;
    eprintln!("on-axis E: camera {measured:.6}, marginal ray {exact:.6}, rel {rel:+.2e}");
    // The rim cuts the radial coordinate of the grid, whose cells are 1/1000 wide.
    assert!(rel.abs() <= 1.0 / f64::from(grid), "relative error {rel}");
}

/// A lossless dispersive glass sphere in a uniform environment is invisible: every path leaves
/// with the radiance of the environment. A wrong weight of the hero wavelength after a dispersive
/// vertex would make the sphere brighter or darker than its surroundings.
///
/// Terms: PH-08-038, PH-08-047
#[test]
fn dispersive_sphere_is_invisible_in_a_uniform_environment() {
    let mut file = lens_scene();
    file.render.width = 16;
    file.render.height = 16;
    file.render.spp = 256;
    let mut setup = build_from_file(&file, &scenes_dir(), &registry()).expect("build");
    // Russian roulette is unbiased but noisy. Without it every path carries exactly the
    // radiance of the environment, so the comparison is deterministic.
    setup.path.rr_start_depth = u32::MAX;
    let render_scene = |setup: &mut RenderSetup, with_sphere: bool| {
        let mut scene = Scene::new(SpectralRadiance::new(1.0));
        if with_sphere {
            let glass = Glass::load(&repo_root().join("data/optics/glass/N-BK7.toml")).unwrap();
            scene.push(Primitive::new(
                Shape::Sphere(Sphere::new(Vec3::new(0.0, 0.1, 0.0), 0.1)),
                Material::surface(SpectralSurface::dielectric(glass, 0.0).unwrap()),
            ));
        }
        setup.scene = scene;
        let frame = render(setup, 4).expect("render");
        frame.expected_e.iter().sum::<f64>()
    };
    let empty = render_scene(&mut setup, false);
    let sphere = render_scene(&mut setup, true);
    eprintln!("sphere / empty = {}", sphere / empty);
    assert!(
        (sphere / empty - 1.0).abs() < 1e-9,
        "the sphere changes the image: ratio {}",
        sphere / empty
    );
}
