//! Next-event estimation through an opening (window) of the environment (T-0064, items 3 and 4).
//!
//! Setup: a tilted Lambertian receiver (albedo 1) inside a closed black room whose only opening
//! is a parallelogram window in the ceiling. The environment is uniform (radiance 1) and seen
//! only through the window. With `max_depth = 2`, the radiance leaving the receiver is the
//! single-bounce direct light: `L_out = E / pi`, where `E` is the irradiance from the window.
//!
//! Reference: the irradiance of a uniform polygonal source (Lambert's formula): for a point `x`
//! with unit normal `n` and polygon corners `C_i`, `E = (L/2) |sum_i gamma_i (n . e_i)|`, where
//! `a_i = unit(C_i - x)`, `gamma_i = arccos(a_i . a_{i+1})` and `e_i = unit(a_i x a_{i+1})`.
//!
//! Terms: PH-08-001, PH-08-087

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Mesh, Plane, Ray, Shape, Sphere, TriangleMesh};
use echo_light::integrator::{
    Material, PathConfig, Portal, Primitive, Scene, SpectralSurface, trace_path,
};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

/// Spectrally flat value over the sampled range.
fn flat(value: f64) -> Spectrum {
    let pts: Vec<(Length, f64)> = [360.0, 830.0]
        .iter()
        .map(|&nm| (Length::new(nm * 1e-9), value))
        .collect();
    Spectrum::new(&pts).expect("flat spectrum")
}

/// Lambert's formula: irradiance at `x` (normal `n`) from a uniform source of radiance 1 bounded
/// by the polygon `corners` (in order around the boundary).
fn polygon_irradiance(x: Vec3<f64>, n: Vec3<f64>, corners: &[Vec3<f64>]) -> f64 {
    let mut sum = 0.0;
    for i in 0..corners.len() {
        let a = (corners[i] - x).normalized();
        let b = (corners[(i + 1) % corners.len()] - x).normalized();
        let gamma = a.dot(b).clamp(-1.0, 1.0).acos();
        let e = a.cross(b).normalized();
        sum += gamma * n.dot(e);
    }
    0.5 * sum.abs()
}

const H: f64 = 2.0; // ceiling height, m
const W: f64 = 3.0; // room half-width, m
const HALF: f64 = 0.5; // half-width of the window, m

/// Corners of the window in the ceiling.
fn window_corners() -> [Vec3<f64>; 4] {
    [
        v(-HALF, H, -HALF),
        v(HALF, H, -HALF),
        v(HALF, H, HALF),
        v(-HALF, H, HALF),
    ]
}

/// The window as a parallelogram.
fn window() -> Portal {
    Portal::new(
        v(-HALF, H, -HALF),
        v(2.0 * HALF, 0.0, 0.0),
        v(0.0, 0.0, 2.0 * HALF),
    )
}

/// Walls and ceiling of the room, all black, as quadrilaterals of two triangles each. The walls
/// are finite (from 50 m below the receiver up to the ceiling), so that the window is the only
/// way out of the room. The ceiling is four rectangles around the window.
fn room_mesh() -> TriangleMesh {
    const BELOW: f64 = -50.0;
    let quads = [
        // Ceiling around the window.
        [v(-W, H, HALF), v(W, H, HALF), v(W, H, W), v(-W, H, W)],
        [v(-W, H, -W), v(W, H, -W), v(W, H, -HALF), v(-W, H, -HALF)],
        [
            v(-W, H, -HALF),
            v(-HALF, H, -HALF),
            v(-HALF, H, HALF),
            v(-W, H, HALF),
        ],
        [
            v(HALF, H, -HALF),
            v(W, H, -HALF),
            v(W, H, HALF),
            v(HALF, H, HALF),
        ],
        // Walls.
        [v(W, BELOW, -W), v(W, BELOW, W), v(W, H, W), v(W, H, -W)],
        [v(-W, BELOW, -W), v(-W, BELOW, W), v(-W, H, W), v(-W, H, -W)],
        [v(-W, BELOW, W), v(W, BELOW, W), v(W, H, W), v(-W, H, W)],
        [v(-W, BELOW, -W), v(W, BELOW, -W), v(W, H, -W), v(-W, H, -W)],
    ];
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for quad in quads {
        let base = vertices.len() as u32;
        vertices.extend_from_slice(&quad);
        triangles.push([base, base + 1, base + 2]);
        triangles.push([base, base + 2, base + 3]);
    }
    TriangleMesh::new(vertices, triangles).expect("room mesh")
}

/// The room: black walls and ceiling with the window as the only opening, and a tilted
/// Lambertian receiver through `x0`. Returns the scene and the receiver's point and normal.
fn room(portal_on: bool) -> (Scene, Vec3<f64>, Vec3<f64>) {
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    let black = || Material::lambertian(flat(0.0));
    scene.push(Primitive::new(Mesh::new(room_mesh()), black()));
    let x0 = v(0.4, 0.0, -0.3);
    let n = v(0.3, 1.0, 0.2).normalized();
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(x0, n)),
        Material::lambertian(flat(1.0)),
    ));
    if portal_on {
        scene.add_portal(window());
    }
    (scene, x0, n)
}

/// Mean and standard error of the radiance leaving the receiver, over `count` paths, with the
/// opening sampling on or off.
fn receiver_radiance(portal_on: bool, portal_sampling: bool, count: u32) -> (f64, f64) {
    let (scene, x0, n) = room(portal_on);
    let config = PathConfig {
        max_depth: 2,
        rr_start_depth: 100,
        portal_sampling,
        ..PathConfig::default()
    };
    // Camera ray from just above the receiver, straight down to x0.
    let ray = Ray::new(x0 + n * 2.0, -n);
    let rng = Rng::new(0x0064_0301, 6);
    let mut values = Vec::with_capacity(count as usize);
    for i in 0..count {
        let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(i, 0, 0));
        let l = trace_path(&scene, ray, &waves, &rng, i, 0, &config);
        values.push(l.iter().map(|x| x.value()).sum::<f64>() / 4.0);
    }
    let n_f = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n_f;
    let var = values.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n_f - 1.0);
    (mean, (var / n_f).sqrt())
}

/// The polygon formula is correct: a window much larger than its distance gives the full
/// hemisphere, `E = pi`.
#[test]
fn polygon_formula_gives_pi_for_a_large_source() {
    let big = 1.0e4;
    let corners = [
        v(-big, 1.0, -big),
        v(big, 1.0, -big),
        v(big, 1.0, big),
        v(-big, 1.0, big),
    ];
    let e = polygon_irradiance(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), &corners);
    assert!((e - std::f64::consts::PI).abs() < 1e-3, "E = {e}");
}

/// The same window split into two openings of equal area: the openings are chosen in proportion
/// to area, and the density of a direction sums over the openings it crosses. The estimate
/// agrees with the closed form of the single window (5 sigma).
///
/// Terms: PH-08-001
#[test]
fn two_openings_of_equal_area_agree_with_one_window() {
    const COUNT: u32 = 200_000;
    const SIGMA_LIMIT: f64 = 5.0;
    let (mut scene, x0, n) = room(false);
    // Two halves of the window, split along x.
    scene.add_portal(Portal::new(
        v(-HALF, H, -HALF),
        v(HALF, 0.0, 0.0),
        v(0.0, 0.0, 2.0 * HALF),
    ));
    scene.add_portal(Portal::new(
        v(0.0, H, -HALF),
        v(HALF, 0.0, 0.0),
        v(0.0, 0.0, 2.0 * HALF),
    ));
    let expected = polygon_irradiance(x0, n, &window_corners()) / std::f64::consts::PI;
    let config = PathConfig {
        max_depth: 2,
        rr_start_depth: 100,
        ..PathConfig::default()
    };
    let ray = Ray::new(x0 + n * 2.0, -n);
    let rng = Rng::new(0x0064_0301, 6);
    let mut values = Vec::with_capacity(COUNT as usize);
    for i in 0..COUNT {
        let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(i, 0, 0));
        let l = trace_path(&scene, ray, &waves, &rng, i, 0, &config);
        values.push(l.iter().map(|x| x.value()).sum::<f64>() / 4.0);
    }
    let n_f = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n_f;
    let var = values.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n_f - 1.0);
    let err = (var / n_f).sqrt();
    eprintln!("two openings: {mean:.6} +- {err:.1e}, expected {expected:.6}");
    assert!(
        (mean - expected).abs() <= SIGMA_LIMIT * err,
        "two openings: {mean} vs {expected} ({:.2} sigma)",
        (mean - expected).abs() / err
    );
}

/// Radiance from a tilted, off-centre receiver through the window: closed form against the
/// estimate with the opening sampling on and off (5 sigma each). Both estimates agree in
/// expectation, which is the requirement that the openings are a sampling device only.
///
/// Terms: PH-08-001, PH-08-087
#[test]
fn window_irradiance_matches_polygon_formula_with_and_without_openings() {
    const COUNT: u32 = 200_000;
    const SIGMA_LIMIT: f64 = 5.0;
    let (_, x0, n) = room(true);
    let expected = polygon_irradiance(x0, n, &window_corners()) / std::f64::consts::PI;
    let (mean_on, err_on) = receiver_radiance(true, true, COUNT);
    let (mean_off, err_off) = receiver_radiance(true, false, COUNT);
    eprintln!(
        "window: expected {expected:.6}; opening NEE on {mean_on:.6} +- {err_on:.1e}; off {mean_off:.6} +- {err_off:.1e}"
    );
    assert!(
        (mean_on - expected).abs() <= SIGMA_LIMIT * err_on,
        "opening NEE on: {mean_on} vs {expected} ({:.2} sigma)",
        (mean_on - expected).abs() / err_on
    );
    assert!(
        (mean_off - expected).abs() <= SIGMA_LIMIT * err_off,
        "opening NEE off: {mean_off} vs {expected} ({:.2} sigma)",
        (mean_off - expected).abs() / err_off
    );
}

/// Receiver radiance with one more object in the room or outside it, with and without the
/// opening strategy: `(mean, standard error)` for each.
fn with_object(object: impl Fn() -> Primitive, max_depth: u32) -> [(f64, f64); 2] {
    let (mut scene, x0, n) = room(true);
    scene.push(object());
    let ray = Ray::new(x0 + n * 0.05, -n);
    let rng = Rng::new(0x0064_0302, 6);
    [(true, 200_000_u32), (false, 1_500_000)].map(|(portal_sampling, count)| {
        let config = PathConfig {
            max_depth,
            rr_start_depth: 100,
            portal_sampling,
            ..PathConfig::default()
        };
        let (mut sum, mut sum_sq) = (0.0, 0.0);
        for k in 0..count {
            let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(1, k, 0));
            let l = trace_path(&scene, ray, &waves, &rng, 0, k, &config)
                .iter()
                .map(|l| l.value())
                .sum::<f64>()
                / 4.0;
            sum += l;
            sum_sq += l * l;
        }
        let m = f64::from(count);
        let mean = sum / m;
        (mean, ((sum_sq / m - mean * mean) / m).sqrt())
    })
}

fn assert_strategies_agree(what: &str, [on, off]: [(f64, f64); 2]) {
    let z = (on.0 - off.0) / (on.1 * on.1 + off.1 * off.1).sqrt();
    eprintln!("{what}: with openings {on:.5?}, BSDF only {off:.5?}, z {z:.2}");
    assert!(off.1 / off.0 < 0.02, "{what}: too noisy to be sensitive");
    assert!(z.abs() < 5.0, "{what}: {on:?} vs {off:?} ({z} sigma)");
}

/// An object outside the window hides part of the sky. The shadow ray must therefore go on
/// beyond the opening.
#[test]
fn object_beyond_the_window_blocks_the_sky() {
    let free = window_corners();
    let (_, x0, n) = room(true);
    let unobstructed = polygon_irradiance(x0, n, &free) / std::f64::consts::PI;
    let result = with_object(
        || {
            Primitive::new(
                Shape::Sphere(Sphere::new(v(0.6, 4.0, 0.0), 1.0)),
                Material::lambertian(flat(0.0)),
            )
        },
        2,
    );
    assert_strategies_agree("object beyond the window", result);
    assert!(result[0].0 < 0.8 * unobstructed, "the object hides nothing");
}

/// The light crosses an index-matched boundary (a body of absorbing gas) on its way. Both the
/// opening sample and the BSDF sample go straight through it, so they must share the MIS weight.
#[test]
fn index_matched_medium_between_window_and_receiver() {
    let result = with_object(
        || {
            let glass = Glass::from_toml_str(
                "name = \"n1\"\n[sellmeier]\nB = [0.0, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n",
            )
            .expect("index one");
            Primitive::new(
                Shape::Sphere(Sphere::new(v(0.2, 1.1, -0.1), 0.5)),
                Material::surface(SpectralSurface::dielectric(glass, 0.0).expect("range"))
                    .with_interior(MediumSpec::new(flat(1.0), flat(0.0), 0.0).expect("medium")),
            )
        },
        8,
    );
    assert_strategies_agree("index-matched medium", result);
}
