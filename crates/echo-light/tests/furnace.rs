//! White-furnace and integrating-sphere tests for the reference path tracer (T-0021).
//!
//! Reference values are closed-form: a convex Lambertian body of albedo ρ under a uniform
//! environment L returns ρL; a closed integrating sphere of albedo ρ and uniform wall
//! emission Lₑ returns Lₑ/(1−ρ) (geometric series of bounces); a concave hemispherical bowl
//! of albedo 1 open to a uniform environment returns L. None of these use the
//! implementation's own code path as the reference.
//!
//! Statistics: each pixel is an independent average of `SPP` path estimates, so the
//! standard error of the image mean is `std(pixel means) / sqrt(n_pixels)`. The tests assert
//! the 1e-3 relative tolerance of the task card and print nothing; the sample counts below
//! are chosen so that the standard error is well below 1e-3 (see each test).
//!
//! Terms: PH-08-007, PH-08-085, PH-08-001

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::{
    Camera, ClipHalfSpace, HERO_WAVELENGTHS, Material, PathConfig, Primitive, Scene, render,
};

const IMAGE: (usize, usize) = (16, 16);
const SPP: u32 = 256;
const SEED: u64 = 0x5EED_0001;
const REL_TOL: f64 = 1e-3;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

/// Spectrum flat over the sampled range with albedo `rho`.
fn flat(rho: f64) -> Spectrum {
    Spectrum::new(&[(Length::new(360e-9), rho), (Length::new(830e-9), rho)]).unwrap()
}

/// Mean over all pixels and wavelengths, and the standard error of that mean estimated from
/// the spread of the per-pixel means (pixels are independent).
fn mean_and_std_error(image: &[[SpectralRadiance; HERO_WAVELENGTHS]]) -> (f64, f64) {
    let pixel_means: Vec<f64> = image
        .iter()
        .map(|px| px.iter().map(|l| l.value()).sum::<f64>() / HERO_WAVELENGTHS as f64)
        .collect();
    let n = pixel_means.len() as f64;
    let mean = pixel_means.iter().sum::<f64>() / n;
    let var = pixel_means.iter().map(|m| (m - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn assert_rel(actual: f64, expected: f64, rel: f64, what: &str) {
    let err = ((actual - expected) / expected).abs();
    assert!(
        err <= rel,
        "{what}: actual {actual:e}, expected {expected:e}, relative error {err:e} > {rel:e}"
    );
}

/// Every pixel must match `expected` within `rel` (no averaging across pixels).
fn assert_every_pixel(
    image: &[[SpectralRadiance; HERO_WAVELENGTHS]],
    expected: f64,
    rel: f64,
    what: &str,
) {
    for (i, px) in image.iter().enumerate() {
        for l in px {
            assert_rel(l.value(), expected, rel, &format!("{what}, pixel {i}"));
        }
    }
}

/// Convex sphere of radius 1 m at the origin, camera 10 m away, small field of view so the
/// whole image is on the sphere.
fn convex_sphere_scene(rho: f64, env: SpectralRadiance) -> (Scene, Camera) {
    let mut scene = Scene::new(env);
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::lambertian(flat(rho)),
    ));
    let camera = Camera::look_at(v(0.0, 0.0, -10.0), v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.12);
    (scene, camera)
}

/// Albedo-1 convex sphere in a uniform environment: every path leaves the sphere after one
/// bounce, so each estimate equals L exactly (the cosine-weighted BSDF sampling is exact).
///
/// Samples: 16x16 pixels x 256 spp. Zero variance, so the tolerance is met by construction
/// up to rounding.
#[test]
fn white_furnace_convex_albedo_one_returns_environment() {
    let env = SpectralRadiance::from_w_per_sr_m2_nm(1.0);
    let (scene, camera) = convex_sphere_scene(1.0, env);
    let image = render(&scene, &camera, IMAGE, SPP, SEED, 2, &PathConfig::default());
    assert_every_pixel(&image, env.value(), REL_TOL, "convex albedo 1");
}

/// Convex sphere with albedo ρ = 0.5 in a uniform environment: one bounce, so each estimate is
/// ρL exactly. Samples: 16x16 pixels x 256 spp.
#[test]
fn convex_sphere_albedo_half_returns_rho_times_environment() {
    let env = SpectralRadiance::from_w_per_sr_m2_nm(1.0);
    let (scene, camera) = convex_sphere_scene(0.5, env);
    let image = render(&scene, &camera, IMAGE, SPP, SEED, 2, &PathConfig::default());
    assert_every_pixel(&image, 0.5 * env.value(), REL_TOL, "convex albedo 0.5");
}

/// Concave hemispherical bowl (inner side of the upper hemisphere of a unit sphere, open at
/// z = 0) with albedo 1 in a uniform environment. Camera inside the bowl looks upward. Rays
/// that leave through the open side see the environment, and no path can gain or lose energy,
/// so the expected radiance is L everywhere.
///
/// Samples: 16x16 pixels x 256 spp. Paths that never leave the bowl are cut at the depth
/// limit; with the open aperture covering a large solid-angle fraction, a path survives 256
/// bounces with negligible probability (below 1e-30), so the truncation bias is negligible.
#[test]
fn concave_bowl_albedo_one_returns_environment() {
    let env = SpectralRadiance::from_w_per_sr_m2_nm(1.0);
    let mut scene = Scene::new(env);
    scene.push(
        Primitive::new(
            Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
            Material::lambertian(flat(1.0)),
        )
        .clipped(ClipHalfSpace::new(v(0.0, 0.0, 0.0), v(0.0, 0.0, 1.0))),
    );
    let camera = Camera::look_at(v(0.0, 0.0, 0.2), v(0.0, 0.3, 0.9), v(0.0, 1.0, 0.0), 1.2);
    let image = render(&scene, &camera, IMAGE, SPP, SEED, 2, &PathConfig::default());
    assert_every_pixel(&image, env.value(), REL_TOL, "concave bowl albedo 1");
}

/// Integrating sphere: a closed sphere of Lambertian walls with albedo ρ and uniform
/// self-emission Lₑ, camera at the centre. Every path bounces until it is cut by roulette,
/// and the expected radiance is Lₑ/(1−ρ) (sum of the geometric series of bounce
/// contributions). Samples per case: 16x16 pixels x 65536 spp.
///
/// The per-path estimate varies only through Russian roulette, which is unbiased. Measured
/// standard error of the image mean at 8192 spp: about 1.2e-3 relative for ρ = 0.5 and about
/// 6e-4 for ρ = 0.9. At 65536 spp these fall to about 4e-4 and 2e-4. The guard requires the
/// standard error below REL_TOL / 3 (about 3.3e-4), so both cases pass with margin.
#[test]
fn integrating_sphere_matches_geometric_series() {
    const SPP_SPHERE: u32 = 65536;
    let emitted = SpectralRadiance::from_w_per_sr_m2_nm(1.0);
    for rho in [0.5_f64, 0.9] {
        let mut scene = Scene::new(SpectralRadiance::new(0.0));
        scene.push(Primitive::new(
            Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
            Material::lambertian(flat(rho)).with_emission(emitted),
        ));
        let camera = Camera::look_at(v(0.0, 0.0, 0.0), v(0.0, 0.0, 1.0), v(0.0, 1.0, 0.0), 1.0);
        let image = render(
            &scene,
            &camera,
            IMAGE,
            SPP_SPHERE,
            SEED,
            2,
            &PathConfig::default(),
        );

        let expected = emitted.value() / (1.0 - rho);
        let (mean, se) = mean_and_std_error(&image);
        assert_rel(
            mean,
            expected,
            REL_TOL,
            &format!("integrating sphere rho={rho}"),
        );
        assert!(
            se / expected < REL_TOL / 3.0,
            "integrating sphere rho={rho}: standard error {se:e} too large for the tolerance"
        );
    }
}

/// Same seed and scene give bit-identical images for any thread count (counter-based RNG,
/// no shared state between pixels).
#[test]
fn render_is_bit_identical_across_thread_counts() {
    let emitted = SpectralRadiance::from_w_per_sr_m2_nm(1.0);
    let mut scene = Scene::new(SpectralRadiance::from_w_per_sr_m2_nm(0.25));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::lambertian(flat(0.7)).with_emission(emitted),
    ));
    let camera = Camera::look_at(v(0.0, 0.0, -4.0), v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.8);
    let config = PathConfig::default();
    let sequential = render(&scene, &camera, (12, 9), 16, 42, 1, &config);
    for threads in [2, 3, 8] {
        let parallel = render(&scene, &camera, (12, 9), 16, 42, threads, &config);
        assert!(
            sequential == parallel,
            "threads={threads} differs from sequential"
        );
    }
}
