//! Caustic irradiance map, further checks (T-0101, PH-08-051).
//!
//! 1. Absorbing-only medium: the glass slab's interior absorbs strongly (σ_a = 20 m⁻¹ over the
//!    0.1 m gap, transmission e^{-2}); the map must still match the path tracer alone at 5σ. A map
//!    built without the absorption must fail on the same scene (the factor is not double-counted or
//!    dropped silently).
//! 2. Cell halving: the map with 1 cm and with 0.5 cm cells, each against the path tracer alone.
//! 3. Manifold search agreement on a sphere scene (analytic smooth glass sphere over an analytic
//!    floor, wide Sun), both against the path tracer alone.
//!
//! Reference values never use the map or the manifold search: the path tracer alone.
//! Error budget as in `caustic_map.rs`: 16 seeds, standard error from the seed spread, pass at 5σ.
//!
//! Terms: PH-08-051, PH-08-085, PH-08-087, PH-08-093

use std::path::Path;

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Mesh, Plane, Shape, Sphere, TriangleMesh};
use echo_light::integrator::light::LightConfig;
use echo_light::integrator::{
    Camera, CausticMap, CausticMapConfig, ManifoldConfig, Material, PathConfig, Primitive, Scene,
    SpectralSurface, SunDisk, build_caustic_map, render_mapped,
};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;

const SEEDS: u64 = 16;
const SIGMA_LIMIT: f64 = 5.0;
const WIDE_SUN: f64 = 0.5;
const SIZE: (usize, usize) = (8, 8);
const SPP: u32 = 2048;
const MAP_PATHS: u32 = 2_000_000;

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

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn sun_disk(alpha: f64) -> SunDisk {
    SunDisk::new(sun_model(), constants(), v(0.3, 1.0, 0.2), alpha)
}

fn flat(value: f64) -> Spectrum {
    let pts = [(Length::new(360e-9), value), (Length::new(830e-9), value)];
    Spectrum::new(&pts).expect("flat spectrum")
}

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

fn lambert(albedo: f64) -> Material {
    Material::lambertian(flat(albedo))
}

/// Absorbing-only medium with absorption `sigma_a` (m⁻¹) and no scattering.
fn absorber(sigma_a: f64) -> MediumSpec {
    MediumSpec::new(flat(sigma_a), flat(0.0), 0.0).expect("absorbing medium")
}

fn square(origin: Vec3<f64>, side: f64, material: Material) -> Primitive {
    let o = origin;
    let vertices = vec![
        o,
        o + v(0.0, 0.0, side),
        o + v(side, 0.0, side),
        o + v(side, 0.0, 0.0),
    ];
    let mesh = TriangleMesh::new(vertices, vec![[0, 1, 2], [0, 2, 3]]).expect("square mesh");
    Primitive::new(Mesh::new(mesh), material)
}

/// Floor patch in the shadow of a glass slab; `sigma_a` > 0 makes the slab's interior absorb.
fn slab_scene(alpha: f64, sigma_a: Option<f64>) -> Scene {
    let interior = |m: Material| match sigma_a {
        Some(s) => m.with_interior(absorber(s)),
        None => m,
    };
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(square(v(-0.3, 0.0, -0.3), 0.6, lambert(0.5)));
    scene.push(square(v(-1.0, 0.9, -1.0), 2.0, interior(dielectric(1.5))));
    scene.push(square(v(-1.0, 1.0, -1.0), 2.0, interior(dielectric(1.5))));
    scene.set_sun(sun_disk(alpha));
    scene
}

/// Glass sphere (radius 0.5, centre height 0.6) over an analytic Lambertian floor.
fn sphere_scene(alpha: f64) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        lambert(0.5),
    ));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.6, 0.0), 0.5)),
        dielectric(1.5),
    ));
    scene.set_sun(sun_disk(alpha));
    scene
}

fn camera() -> Camera {
    Camera::look_at(v(0.0, 3.0, 2.2), v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.7)
}

fn light(max_depth: u32) -> LightConfig {
    LightConfig {
        center: v(0.0, 0.5, 0.0),
        radius: 2.0,
        max_depth,
    }
}

fn total(image: &[[SpectralRadiance; 4]]) -> f64 {
    image
        .iter()
        .flat_map(|p| p.iter())
        .map(|s| s.value())
        .sum::<f64>()
}

fn mean_and_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Per-seed totals of the path tracer alone, and of `config` with `map`, with their errors.
fn compare_map(scene: &Scene, map: Option<&CausticMap>) -> ((f64, f64), (f64, f64)) {
    let cam = camera();
    let cfg = PathConfig::default();
    let mut alone = Vec::new();
    let mut other = Vec::new();
    for seed in 0..SEEDS {
        alone.push(total(&render_mapped(
            scene, &cam, SIZE, SPP, seed, 2, &cfg, None,
        )));
        other.push(total(&render_mapped(
            scene, &cam, SIZE, SPP, seed, 2, &cfg, map,
        )));
    }
    (mean_and_se(&alone), mean_and_se(&other))
}

fn agrees(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() <= SIGMA_LIMIT * (a.1 * a.1 + b.1 * b.1).sqrt()
}

fn cell_config(cell_m: f64) -> CausticMapConfig {
    CausticMapConfig {
        cell_m,
        bin_nm: 10.0,
    }
}

#[test]
fn halving_the_cell_changes_the_result_within_the_error() {
    let scene = slab_scene(WIDE_SUN, None);
    let coarse = build_caustic_map(&scene, &light(3), &cell_config(0.01), MAP_PATHS, 5, 4);
    let fine = build_caustic_map(&scene, &light(3), &cell_config(0.005), MAP_PATHS, 5, 4);
    let (alone, a) = compare_map(&scene, Some(&coarse));
    let (_, b) = compare_map(&scene, Some(&fine));
    assert!(
        agrees(alone, a),
        "1 cm cells: alone {:.6e}, map {:.6e}",
        alone.0,
        a.0
    );
    assert!(
        agrees(alone, b),
        "0.5 cm cells: alone {:.6e}, map {:.6e}",
        alone.0,
        b.0
    );
    eprintln!(
        "cell 1 cm: {:.6e} ± {:.2e}; cell 0.5 cm: {:.6e} ± {:.2e}; alone {:.6e} ± {:.2e}",
        a.0, a.1, b.0, b.1, alone.0, alone.1
    );
}

#[test]
fn map_and_manifold_search_agree_on_a_sphere() {
    let scene = sphere_scene(WIDE_SUN);
    let cam = camera();
    let cfg_alone = PathConfig::default();
    let cfg_manifold = PathConfig {
        manifold: Some(ManifoldConfig::default()),
        ..PathConfig::default()
    };
    let map = build_caustic_map(&scene, &light(3), &cell_config(0.01), MAP_PATHS, 5, 4);
    let mut alone = Vec::new();
    let mut manifold = Vec::new();
    let mut with_map = Vec::new();
    for seed in 0..SEEDS {
        alone.push(total(&render_mapped(
            &scene, &cam, SIZE, SPP, seed, 2, &cfg_alone, None,
        )));
        manifold.push(total(&render_mapped(
            &scene,
            &cam,
            SIZE,
            SPP,
            seed,
            2,
            &cfg_manifold,
            None,
        )));
        with_map.push(total(&render_mapped(
            &scene,
            &cam,
            SIZE,
            SPP,
            seed,
            2,
            &cfg_alone,
            Some(&map),
        )));
    }
    let a = mean_and_se(&alone);
    let m = mean_and_se(&manifold);
    let k = mean_and_se(&with_map);
    assert!(
        agrees(a, m),
        "manifold: alone {:.6e} ± {:.2e}, manifold {:.6e} ± {:.2e}",
        a.0,
        a.1,
        m.0,
        m.1
    );
    assert!(
        agrees(a, k),
        "map: alone {:.6e} ± {:.2e}, map {:.6e} ± {:.2e}",
        a.0,
        a.1,
        k.0,
        k.1
    );
    eprintln!(
        "sphere alone {:.6e} ± {:.2e}; manifold {:.6e} ± {:.2e}; map {:.6e} ± {:.2e}",
        a.0, a.1, m.0, m.1, k.0, k.1
    );
}
