//! Caustic irradiance map (T-0101, PH-08-051, ADR-0004 decision 3).
//!
//! Tests:
//! 1. Flux conservation: the map holds exactly the power the light paths deposit on the targets
//!    (relative error 1e-12), from the sums of the walks themselves.
//! 2. Determinism: the map and the image do not depend on the thread count (bitwise).
//! 3. Expectation: the path tracer with the map equals the path tracer alone, by 5σ over seeds, on
//!    a glass slab of two finite squares over a Lambertian floor, with a wide Sun (α = 0.2 rad,
//!    where the path tracer alone converges). The map is built once and its own noise is part of
//!    the error budget (it is far below the path tracer's).
//! 4. Sabotage: a discard bound that differs from the walk's bound overlaps (too bright) or leaves
//!    a gap (too dark) in the partition of the paths. Both must fail the same test.
//!
//! Reference values do not use the map: the path tracer alone. Glass is a constant-index test
//! input (`n = 1.5`).
//!
//! Error budget: every mean is over `SEEDS` independent renders. The standard error is the sample
//! standard deviation over seeds divided by `√SEEDS`. A comparison passes when the difference is
//! below 5σ of the two combined standard errors. Tolerances are never widened.
//!
//! Terms: PH-08-051, PH-08-085, PH-08-087, PH-08-038

use std::path::Path;

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Mesh, TriangleMesh};
use echo_light::integrator::caustic_map::arrival_flux;
use echo_light::integrator::light::LightConfig;
use echo_light::integrator::{
    Camera, CausticMap, CausticMapConfig, Material, PathConfig, Primitive, Scene, SpectralSurface,
    SunDisk, build_caustic_map, render_mapped,
};
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;

const SEEDS: u64 = 16;
const SIGMA_LIMIT: f64 = 5.0;
/// Wide Sun (rad) so that the path tracer alone converges on the slab's two-vertex chains.
const WIDE_SUN: f64 = 0.5;
const SIZE: (usize, usize) = (8, 8);
const SPP: u32 = 2048;
/// Map cell side (m). The arrivals per cell are then several hundred for the test light count.
const CELL_M: f64 = 0.01;
/// Light paths of the map used in the expectation test.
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

/// A horizontal square of side `side` at `origin`, with its winding normal pointing up (+y).
/// Horizontal square whose outward normal is `+y` (`up`) or `-y`.
fn square_facing(origin: Vec3<f64>, side: f64, material: Material, up: bool) -> Primitive {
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

fn square(origin: Vec3<f64>, side: f64, material: Material) -> Primitive {
    let o = origin;
    // Winding (0, 2, 1 order along the corners) so that the geometric normal is +y.
    let vertices = vec![
        o,
        o + v(0.0, 0.0, side),
        o + v(side, 0.0, side),
        o + v(side, 0.0, 0.0),
    ];
    let mesh = TriangleMesh::new(vertices, vec![[0, 1, 2], [0, 2, 3]]).expect("square mesh");
    Primitive::new(Mesh::new(mesh), material)
}

/// Floor patch (Lambertian mesh, albedo 0.5, side 0.6 m) inside the shadow of a glass slab of two
/// finite squares (side 2 m) at heights 0.9 and 1.0. The Sun is blocked on the patch, so the patch
/// is lit only through the slab: the class `E S⁺ D S⁺ L` is the whole of the image's floor light.
fn slab_scene(alpha: f64) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(square(
        v(-0.3, 0.0, -0.3),
        0.6,
        Material::lambertian(flat_albedo(0.5)),
    ));
    // The lower face points down (outward normal of the plate), so the plate is consistent.
    scene.push(square_facing(
        v(-1.0, 0.9, -1.0),
        2.0,
        dielectric(1.5),
        false,
    ));
    scene.push(square(v(-1.0, 1.0, -1.0), 2.0, dielectric(1.5)));
    scene.set_sun(sun_disk(alpha));
    scene
}

fn camera() -> Camera {
    Camera::look_at(v(0.0, 3.0, 2.2), v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), 0.7)
}

/// Light tracer configuration whose sphere contains the slab (specular objects must lie inside).
fn light(max_depth: u32) -> LightConfig {
    LightConfig {
        center: v(0.0, 0.5, 0.0),
        radius: 2.0,
        max_depth,
    }
}

fn path_config() -> PathConfig {
    PathConfig::default()
}

/// Sum over the image of the four hero values of each pixel: an unbiased measure of the image
/// integral for the stratified wavelengths.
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

/// Per-seed totals of the path tracer alone and with `map`, and their standard errors.
fn compare(scene: &Scene, map: &CausticMap) -> (f64, f64, f64, f64) {
    let cam = camera();
    let cfg = path_config();
    let mut alone = Vec::new();
    let mut mapped = Vec::new();
    for seed in 0..SEEDS {
        let a = render_mapped(scene, &cam, SIZE, SPP, seed, 2, &cfg, None);
        let b = render_mapped(scene, &cam, SIZE, SPP, seed, 2, &cfg, Some(map));
        alone.push(total(&a));
        mapped.push(total(&b));
    }
    let (ma, sa) = mean_and_se(&alone);
    let (mb, sb) = mean_and_se(&mapped);
    (ma, sa, mb, sb)
}

fn within_sigma(a: (f64, f64), b: (f64, f64)) -> bool {
    let se = (a.1 * a.1 + b.1 * b.1).sqrt();
    (a.0 - b.0).abs() <= SIGMA_LIMIT * se
}

#[test]
fn flux_is_conserved_exactly() {
    let scene = slab_scene(WIDE_SUN);
    let cfg = CausticMapConfig {
        cell_m: CELL_M,
        bin_nm: 10.0,
    };
    let map = build_caustic_map(&scene, &light(3), &cfg, 200_000, 7, 2);
    let deposited = arrival_flux(&scene, &light(3), 200_000, 7);
    assert!(map.arrivals() > 0, "no light path reached the floor");
    let rel = (map.total_flux() - deposited).abs() / deposited;
    assert!(rel < 1e-12, "flux mismatch: relative {rel:e}");
}

#[test]
fn map_and_image_do_not_depend_on_threads() {
    let scene = slab_scene(WIDE_SUN);
    let cfg = CausticMapConfig {
        cell_m: CELL_M,
        bin_nm: 10.0,
    };
    let one = build_caustic_map(&scene, &light(3), &cfg, 150_000, 11, 1);
    let four = build_caustic_map(&scene, &light(3), &cfg, 150_000, 11, 4);
    assert_eq!(
        one, four,
        "the map must be bitwise equal for 1 and 4 threads"
    );

    let cam = camera();
    let cfg_path = path_config();
    let a = render_mapped(&scene, &cam, SIZE, 16, 3, 1, &cfg_path, Some(&one));
    let b = render_mapped(&scene, &cam, SIZE, 16, 3, 4, &cfg_path, Some(&one));
    assert_eq!(a, b, "the image must be bitwise equal for 1 and 4 threads");
}

#[test]
fn path_tracer_with_map_matches_path_tracer_alone() {
    let scene = slab_scene(WIDE_SUN);
    let cfg = CausticMapConfig {
        cell_m: CELL_M,
        bin_nm: 10.0,
    };
    let map = build_caustic_map(&scene, &light(3), &cfg, MAP_PATHS, 5, 4);
    let (ma, sa, mb, sb) = compare(&scene, &map);
    assert!(
        within_sigma((ma, sa), (mb, sb)),
        "alone {ma:.6} ± {sa:.6}, with map {mb:.6} ± {sb:.6}: outside {SIGMA_LIMIT}σ"
    );
    eprintln!("alone {ma:.6} ± {sa:.6}, with map {mb:.6} ± {sb:.6}");
}

#[test]
fn discard_bound_too_large_leaves_a_gap_and_fails() {
    // The walk keeps chains of at most 1 specular vertex (max_depth 2), so the slab's two-vertex
    // chains are not in the map. Discarding them anyway loses their light.
    let scene = slab_scene(WIDE_SUN);
    let cfg = CausticMapConfig {
        cell_m: CELL_M,
        bin_nm: 10.0,
    };
    let map = build_caustic_map(&scene, &light(2), &cfg, MAP_PATHS, 5, 4).with_drop_max(2);
    let (ma, sa, mb, sb) = compare(&scene, &map);
    assert!(
        !within_sigma((ma, sa), (mb, sb)),
        "a gap in the partition must be detected: alone {ma:.6} ± {sa:.6}, sabotaged {mb:.6} ± {sb:.6}"
    );
}

#[test]
fn discard_bound_too_small_overlaps_and_fails() {
    // The map holds the two-vertex chains, and the path tracer keeps them too (bound 0).
    let scene = slab_scene(WIDE_SUN);
    let cfg = CausticMapConfig {
        cell_m: CELL_M,
        bin_nm: 10.0,
    };
    let map = build_caustic_map(&scene, &light(3), &cfg, MAP_PATHS, 5, 4).with_drop_max(0);
    let (ma, sa, mb, sb) = compare(&scene, &map);
    assert!(
        !within_sigma((ma, sa), (mb, sb)),
        "an overlap in the partition must be detected: alone {ma:.6} ± {sa:.6}, sabotaged {mb:.6} ± {sb:.6}"
    );
}
