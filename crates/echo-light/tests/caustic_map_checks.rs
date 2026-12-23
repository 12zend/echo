//! Caustic irradiance map, further checks (T-0101, PH-08-051).
//!
//! 1. Absorbing glass slab (interior σ_a = 2 and 20 m⁻¹, a plate of 0.1 m: transmission e^{-0.2}
//!    and e^{-2} per vertical pass). The map matches the path tracer alone at 5σ. A map built
//!    without the absorption, or with it doubled, fails on the same scene.
//! 2. Wide Sun (α = 0.5 rad) over a floor: glass sphere, compared in four quadrants of the image
//!    (the shadow and the lit ground are both inside); a dispersive N-BK7 plate; a faceted glass
//!    tetrahedron (triangle mesh, outward winding).
//! 3. Manifold search on the sphere, with its draw cap at the default (64) and at 256.
//!
//! Reference values never use the map or the manifold search: the path tracer alone.
//! Error budget as in `caustic_map.rs`: standard error from the seed spread over `SEEDS` seeds,
//! pass at 5σ, tolerances never widened.
//!
//! Terms: PH-08-051, PH-08-085, PH-08-087, PH-08-093, PH-08-038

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

const SEEDS: u64 = 12;
const SIGMA_LIMIT: f64 = 5.0;
const WIDE_SUN: f64 = 0.5;
const SIZE: (usize, usize) = (8, 8);
const SPP: u32 = 1024;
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

/// N-BK7 from the repository's data (dispersive).
fn nbk7() -> Glass {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/glass/N-BK7.toml");
    let text = std::fs::read_to_string(path).expect("read N-BK7");
    Glass::from_toml_str(&text).expect("N-BK7")
}

fn glass_material(glass: Glass) -> Material {
    Material::surface(SpectralSurface::dielectric(glass, 0.0).expect("glass range"))
}

fn lambert(albedo: f64) -> Material {
    Material::lambertian(flat(albedo))
}

/// Absorbing-only medium with absorption `sigma_a` (m⁻¹) and no scattering.
fn absorber(sigma_a: f64) -> MediumSpec {
    MediumSpec::new(flat(sigma_a), flat(0.0), 0.0).expect("absorbing medium")
}

/// Triangle mesh with outward winding: each face is turned to point away from the centroid.
fn oriented_mesh(vertices: Vec<Vec3<f64>>, faces: Vec<[u32; 3]>) -> TriangleMesh {
    let c =
        vertices.iter().fold(v(0.0, 0.0, 0.0), |acc, p| acc + *p) * (1.0 / vertices.len() as f64);
    let faces: Vec<[u32; 3]> = faces
        .into_iter()
        .map(|[a, b, d]| {
            let (pa, pb, pd) = (
                vertices[a as usize],
                vertices[b as usize],
                vertices[d as usize],
            );
            let n = (pb - pa).cross(pd - pa);
            let mid = (pa + pb + pd) * (1.0 / 3.0);
            if n.dot(mid - c) < 0.0 {
                [a, d, b]
            } else {
                [a, b, d]
            }
        })
        .collect();
    TriangleMesh::new(vertices, faces).expect("mesh")
}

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
    Primitive::new(
        Mesh::new(TriangleMesh::new(vertices, faces).expect("square")),
        material,
    )
}

fn floor_patch(side: f64) -> Primitive {
    square_facing(v(-side / 2.0, 0.0, -side / 2.0), side, lambert(0.5), true)
}

/// Half width of the slab faces (m). The slab has no side faces, so it must be wide enough that no
/// ray of the wide Sun reaches the floor through the open sides: such a ray would cross only one face,
/// and the medium it is in would depend on the direction of travel (a half width of 1 m let 2 % of the
/// light in this way, which looked like a 57 % error of the map at strong absorption, 2026-12-23).
const SLAB_HALF: f64 = 8.0;

/// Glass slab (two faces, both with outward normals, interior `sigma_a` between them) over a
/// floor patch in its shadow.
fn slab_scene(alpha: f64, sigma_a: Option<f64>) -> Scene {
    let plate = |m: Material| match sigma_a {
        Some(s) => m.with_interior(absorber(s)),
        None => m,
    };
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(floor_patch(0.6));
    scene.push(square_facing(
        v(-SLAB_HALF, 0.9, -SLAB_HALF),
        2.0 * SLAB_HALF,
        plate(glass_material(constant_glass(1.5))),
        false,
    ));
    scene.push(square_facing(
        v(-SLAB_HALF, 1.0, -SLAB_HALF),
        2.0 * SLAB_HALF,
        plate(glass_material(constant_glass(1.5))),
        true,
    ));
    scene.set_sun(sun_disk(alpha));
    scene
}

/// Same slab with N-BK7 (dispersive): the hero wavelength is carried after a dispersive event.
fn dispersive_slab_scene(alpha: f64) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(floor_patch(0.6));
    scene.push(square_facing(
        v(-SLAB_HALF, 0.9, -SLAB_HALF),
        2.0 * SLAB_HALF,
        glass_material(nbk7()),
        false,
    ));
    scene.push(square_facing(
        v(-SLAB_HALF, 1.0, -SLAB_HALF),
        2.0 * SLAB_HALF,
        glass_material(nbk7()),
        true,
    ));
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
        glass_material(constant_glass(1.5)),
    ));
    scene.set_sun(sun_disk(alpha));
    scene
}

/// Faceted glass tetrahedron (outward faces) over a floor patch.
fn tetra_scene(alpha: f64) -> Scene {
    let vertices = vec![
        v(0.6, 0.2, 0.6),
        v(-0.6, 0.2, 0.6),
        v(0.0, 0.2, -0.6),
        v(0.0, 1.0, 0.0),
    ];
    let faces = vec![[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(floor_patch(2.0));
    scene.push(Primitive::new(
        Mesh::new(oriented_mesh(vertices, faces)),
        glass_material(constant_glass(1.5)),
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

fn cell_config(cell_m: f64) -> CausticMapConfig {
    CausticMapConfig {
        cell_m,
        bin_nm: 10.0,
    }
}

/// Image sum of the four hero values of each pixel, and the four quadrant sums (2 × 2 regions).
fn regions(image: &[[SpectralRadiance; 4]]) -> [f64; 5] {
    let (w, h) = SIZE;
    let mut out = [0.0; 5];
    for (i, p) in image.iter().enumerate() {
        let (x, y) = (i % w, i / w);
        let s: f64 = p.iter().map(|s| s.value()).sum();
        out[4] += s;
        out[usize::from(x >= w / 2) + 2 * usize::from(y >= h / 2)] += s;
    }
    out
}

fn mean_and_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn agrees(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() <= SIGMA_LIMIT * (a.1 * a.1 + b.1 * b.1).sqrt()
}

/// For each of the five region sums (four quadrants, whole image): path tracer alone, and the
/// path tracer with `map` (or with `manifold` as the second estimator).
fn compare(
    scene: &Scene,
    map: Option<&CausticMap>,
    manifold: Option<ManifoldConfig>,
) -> Vec<((f64, f64), (f64, f64))> {
    let cam = camera();
    let alone_cfg = PathConfig::default();
    let other_cfg = PathConfig {
        manifold,
        ..PathConfig::default()
    };
    let mut alone: Vec<Vec<f64>> = vec![Vec::new(); 5];
    let mut other: Vec<Vec<f64>> = vec![Vec::new(); 5];
    for seed in 0..SEEDS {
        let a = regions(&render_mapped(
            scene, &cam, SIZE, SPP, seed, 2, &alone_cfg, None,
        ));
        let b = regions(&render_mapped(
            scene, &cam, SIZE, SPP, seed, 2, &other_cfg, map,
        ));
        for r in 0..5 {
            alone[r].push(a[r]);
            other[r].push(b[r]);
        }
    }
    (0..5)
        .map(|r| (mean_and_se(&alone[r]), mean_and_se(&other[r])))
        .collect()
}

/// Mean and standard error of the path tracer alone and of the other estimator, for one region.
type Estimate = ((f64, f64), (f64, f64));

fn report(label: &str, rows: &[Estimate]) -> bool {
    let names = ["q00", "q10", "q01", "q11", "all"];
    let mut ok = true;
    for (name, (a, b)) in names.iter().zip(rows) {
        eprintln!(
            "{label} {name}: alone {:.6e} ± {:.2e}, other {:.6e} ± {:.2e}, z = {:.2}",
            a.0,
            a.1,
            b.0,
            b.1,
            (a.0 - b.0) / (a.1 * a.1 + b.1 * b.1).sqrt()
        );
        ok &= agrees(*a, *b);
    }
    ok
}

#[test]
fn absorbing_slab_matches_the_path_tracer() {
    // Weak absorption across the plate (σ_a = 2 m⁻¹ over 0.1 m: e^{-0.2} per pass).
    let scene = slab_scene(WIDE_SUN, Some(2.0));
    let map = build_caustic_map(&scene, &light(3), &cell_config(0.01), MAP_PATHS, 5, 4);
    assert!(map.arrivals() > 0, "no light path reached the floor");
    let rows = compare(&scene, Some(&map), None);
    assert!(report("absorbing σ=2", &rows), "σ=2 disagrees at 5σ");
}

#[test]
fn absorbing_slab_sabotage_fails() {
    // Absorption e^{-0.5} per pass: a map without the factor is about 1.7 times too bright and one
    // with it twice about 0.6 times too dark, far outside the 5 % error of the path tracer.
    let scene = slab_scene(WIDE_SUN, Some(5.0));
    let clear = build_caustic_map(
        &slab_scene(WIDE_SUN, None),
        &light(3),
        &cell_config(0.01),
        MAP_PATHS,
        5,
        4,
    );
    let rows = compare(&scene, Some(&clear), None);
    assert!(
        !report("sabotage no-absorption", &rows),
        "a missing factor must fail"
    );
    let twice = build_caustic_map(
        &slab_scene(WIDE_SUN, Some(10.0)),
        &light(3),
        &cell_config(0.01),
        MAP_PATHS,
        5,
        4,
    );
    let rows = compare(&scene, Some(&twice), None);
    assert!(
        !report("sabotage doubled", &rows),
        "a doubled factor must fail"
    );
}

/// Strong absorption (σ_a = 20 m⁻¹, e^{-2} per pass) agrees as well.
#[test]
fn strongly_absorbing_slab_matches() {
    let scene = slab_scene(WIDE_SUN, Some(20.0));
    let map = build_caustic_map(&scene, &light(3), &cell_config(0.01), MAP_PATHS, 5, 4);
    let rows = compare(&scene, Some(&map), None);
    assert!(report("absorbing σ=20", &rows), "σ=20 disagrees at 5σ");
}

/// The attenuation follows Beer–Lambert along the two slanted passes. The mirror image of the Sun in
/// the slab's top face does not depend on σ, so it is removed with the σ = 20 image:
/// `(I(5) − I(20)) / (I(0) − I(20)) = (t(5) − t(20)) / (1 − t(20)) = 0.334`, where `t(σ)` is the mean of
/// `exp(−σ d / cos θ')` over the wide Sun (cosine weighted) times the same factor of the view ray, computed
/// separately by direct sampling of the Sun's directions at the centre of the floor.
#[test]
fn absorption_follows_beer_lambert_along_both_passes() {
    let image = |sigma: f64| -> f64 {
        let scene = slab_scene(WIDE_SUN, Some(sigma));
        let map = build_caustic_map(&scene, &light(3), &cell_config(0.01), MAP_PATHS, 5, 4);
        (0..8)
            .map(|seed| {
                let cfg = PathConfig::default();
                regions(&render_mapped(
                    &scene,
                    &camera(),
                    SIZE,
                    SPP,
                    seed,
                    2,
                    &cfg,
                    Some(&map),
                ))[4]
            })
            .sum()
    };
    let (i0, i5, i20) = (image(0.0), image(5.0), image(20.0));
    let ratio = (i5 - i20) / (i0 - i20);
    println!("Beer–Lambert ratio {ratio:.4} (expected 0.334)");
    assert!((ratio - 0.334).abs() < 0.03, "ratio {ratio}");
}

#[test]
fn dispersive_glass_matches() {
    let scene = dispersive_slab_scene(WIDE_SUN);
    let map = build_caustic_map(&scene, &light(3), &cell_config(0.01), MAP_PATHS, 5, 4);
    let rows = compare(&scene, Some(&map), None);
    assert!(report("N-BK7", &rows), "N-BK7 slab disagrees at 5σ");
}

#[test]
fn faceted_mesh_matches() {
    let scene = tetra_scene(WIDE_SUN);
    let map = build_caustic_map(&scene, &light(3), &cell_config(0.01), MAP_PATHS, 5, 4);
    assert!(
        map.arrivals() > 0,
        "no light path reached the floor through the tetrahedron"
    );
    let rows = compare(&scene, Some(&map), None);
    assert!(report("tetrahedron", &rows), "tetrahedron disagrees at 5σ");
}

#[test]
fn sphere_regions_match_the_path_tracer() {
    let scene = sphere_scene(WIDE_SUN);
    let map = build_caustic_map(&scene, &light(3), &cell_config(0.01), MAP_PATHS, 5, 4);
    let rows = compare(&scene, Some(&map), None);
    assert!(report("sphere map", &rows), "sphere disagrees at 5σ");
}

#[test]
fn manifold_draw_cap_bias() {
    let scene = sphere_scene(WIDE_SUN);
    for cap in [64_u32, 256] {
        let cfg = ManifoldConfig {
            max_draws: cap,
            ..ManifoldConfig::default()
        };
        let rows = compare(&scene, None, Some(cfg));
        let label = format!("manifold cap {cap}");
        let ok = report(&label, &rows);
        if cap == 256 {
            assert!(ok, "the manifold search with cap 256 must agree at 5σ");
        }
    }
}
