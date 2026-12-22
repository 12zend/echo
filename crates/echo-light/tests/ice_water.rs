//! Convex ice and the floating height (T-0071, items 2 and 4).
//!
//! Reference values do not use the code under test:
//! - a box `[0, a] x [0, b] x [0, c]` has volume `a b c` and, for a plane at height `h`,
//!   the volume below it `a b h` (closed forms);
//! - an irregular cube is measured by quadrature over the footprint, where the vertical extent of
//!   the solid at each `(x, y)` is the distance between the first hit from above and the first
//!   hit from below, both found on the triangle mesh (a method independent of the half-space
//!   formulas);
//! - Archimedes: a body of density `ρ_body` floats with the fraction `ρ_body / ρ_water` of its
//!   volume below the surface. The densities are the values of the constants below.
//!
//! Terms: PH-08-002, PH-03-030

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::SampledWavelengths;
use echo_core::units::{Density, SpectralRadiance, Temperature};
use echo_light::geometry::{ConvexSolid, CupRegion, CupSpec, HalfSpace, Mesh, Ray, irregular_cube};
use echo_light::integrator::{
    ClipHalfSpace, Material, PathConfig, Primitive, Scene, SpectralSurface, trace_path,
};
use echo_optmat::transparent::{IceOptics, WaterOptics};
use std::path::Path;

/// Density of ice Ih at 0 °C and 0.1 MPa, in kg m⁻³ (Feistel & Wagner 2006, to be verified
/// against the table; the value used here is the commonly quoted 917).
const RHO_ICE: f64 = 917.0;
/// Density of liquid water at 1 °C and 0.1 MPa, in kg m⁻³ (IAPWS R6-95 / Kell 1975, about
/// 999.90). The temperature of the D1 water.
const RHO_WATER: f64 = 999.90;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn box_solid(a: f64, b: f64, c: f64) -> ConvexSolid {
    ConvexSolid::from_half_spaces(&[
        HalfSpace::new(Vec3::new(-1.0, 0.0, 0.0), 0.0),
        HalfSpace::new(Vec3::new(1.0, 0.0, 0.0), a),
        HalfSpace::new(Vec3::new(0.0, -1.0, 0.0), 0.0),
        HalfSpace::new(Vec3::new(0.0, 1.0, 0.0), b),
        HalfSpace::new(Vec3::new(0.0, 0.0, -1.0), 0.0),
        HalfSpace::new(Vec3::new(0.0, 0.0, 1.0), c),
    ])
    .expect("box")
}

#[test]
fn box_volume_and_volume_below_are_exact() {
    let (a, b, c) = (0.3, 0.2, 0.5);
    let s = box_solid(a, b, c);
    assert!(
        (s.volume() - a * b * c).abs() < 1e-15,
        "volume {}",
        s.volume()
    );
    assert!(s.mesh().is_closed());
    for h in [0.0, 0.1, 0.25, 0.5] {
        let v = s.volume_below(h).expect("below");
        assert!((v - a * b * h).abs() < 1e-15, "h {h}: {v}");
    }
    // A plane above the top leaves the whole box, below the bottom nothing.
    assert!((s.volume_below(10.0).expect("above") - s.volume()).abs() < 1e-15);
    assert_eq!(s.volume_below(-1.0).expect("below bottom"), 0.0);
}

#[test]
fn box_floats_at_the_archimedes_height() {
    // Density ratio 0.5 for a box of height 0.5: the surface is at half the height.
    let s = box_solid(0.3, 0.2, 0.5);
    let h = s.height_for_submerged_fraction(0.5).expect("height");
    assert!((h - 0.25).abs() < 1e-12, "h = {h}");
}

#[test]
fn irregular_cube_is_closed_and_convex_by_construction() {
    for seed in 0..20 {
        let s = irregular_cube(0.1, seed, 0.1, 0.2).expect("cube");
        assert!(s.mesh().is_closed(), "seed {seed}");
        assert!(s.volume() > 0.0);
        // The mesh volume (divergence theorem on triangles) agrees with the facet formula.
        let mesh_volume = s.mesh().signed_volume();
        assert!(
            (mesh_volume - s.volume()).abs() <= 1e-12 * s.volume(),
            "seed {seed}: mesh {mesh_volume} facet {}",
            s.volume()
        );
    }
}

/// Volume by quadrature of the vertical extent measured on the triangle mesh, over an `n x n`
/// grid of the footprint.
fn volume_by_mesh_rays(s: &ConvexSolid, n: usize) -> f64 {
    let mesh = Mesh::new(s.mesh());
    let (mut lo, mut hi) = (
        Vec3::new(f64::MAX, f64::MAX, f64::MAX),
        Vec3::new(f64::MIN, f64::MIN, f64::MIN),
    );
    for p in s.vertices() {
        lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    let (dx, dy) = ((hi.x - lo.x) / n as f64, (hi.y - lo.y) / n as f64);
    let mut total = 0.0;
    for i in 0..n {
        for j in 0..n {
            let x = lo.x + (i as f64 + 0.5) * dx;
            let y = lo.y + (j as f64 + 0.5) * dy;
            let from_above = mesh.intersect(&Ray::new(
                Vec3::new(x, y, hi.z + 1.0),
                Vec3::new(0.0, 0.0, -1.0),
            ));
            let from_below = mesh.intersect(&Ray::new(
                Vec3::new(x, y, lo.z - 1.0),
                Vec3::new(0.0, 0.0, 1.0),
            ));
            if let (Some(top), Some(bottom)) = (from_above, from_below) {
                let z_top = top.hit.point.z;
                let z_bottom = bottom.hit.point.z;
                total += (z_top - z_bottom).max(0.0) * dx * dy;
            }
        }
    }
    total
}

#[test]
fn irregular_cube_volume_agrees_with_mesh_ray_quadrature() {
    let s = irregular_cube(0.1, 7, 0.1, 0.2).expect("cube");
    let exact = s.volume();
    // Midpoint quadrature over the footprint: the error falls with the grid size.
    let coarse = volume_by_mesh_rays(&s, 200);
    let fine = volume_by_mesh_rays(&s, 800);
    eprintln!("exact {exact:.9e}, 200² {coarse:.9e}, 800² {fine:.9e}");
    let rel = |x: f64| (x - exact).abs() / exact;
    assert!(rel(fine) < 1e-4, "relative error {}", rel(fine));
    assert!(rel(fine) < rel(coarse), "the error must fall with the grid");
}

#[test]
fn submerged_fraction_of_a_floating_ice_cube_is_the_density_ratio() {
    let fraction = RHO_ICE / RHO_WATER;
    for seed in [1_u64, 2, 3] {
        let s = irregular_cube(0.04, seed, 0.1, 0.2).expect("cube");
        let h = s.height_for_submerged_fraction(fraction).expect("height");
        let below = s.volume_below(h).expect("below");
        let got = below / s.volume();
        eprintln!(
            "seed {seed}: |fraction - ratio| = {:.3e}",
            (got - fraction).abs()
        );
        assert!(
            (got - fraction).abs() < 1e-9,
            "seed {seed}: fraction {got} vs {fraction}"
        );
    }
}

/// Axis-aligned box `lo <= x <= hi`.
fn slab_box(lo: [f64; 3], hi: [f64; 3]) -> ConvexSolid {
    let mut hs = Vec::new();
    for axis in 0..3 {
        let mut n = [0.0; 3];
        n[axis] = 1.0;
        hs.push(HalfSpace::new(Vec3::new(n[0], n[1], n[2]), hi[axis]));
        hs.push(HalfSpace::new(Vec3::new(-n[0], -n[1], -n[2]), -lo[axis]));
    }
    ConvexSolid::from_half_spaces(&hs).expect("box")
}

/// Temperature of the water of D1 (1 °C), in kelvin.
const T_WATER_K: f64 = 274.15;

/// A water body (a closed box whose top face is the free surface at `top`) with the ice `ice`
/// floating in it. The water is lossless and the environment is uniform, so the scene is a
/// white furnace: every path that leaves carries the radiance 1.
fn floating_ice_scene(ices: &[ConvexSolid], top: f64) -> Scene {
    let water = WaterOptics::load()
        .expect("water data")
        .glass_at(Temperature::new(T_WATER_K), Density::new(RHO_WATER))
        .expect("water index");
    let ice_glass = IceOptics::load()
        .expect("ice data")
        .glass()
        .expect("ice index");
    let body = slab_box([-0.1, -0.1, -0.05], [0.1, 0.1, top]);
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    // The free surface is the top face of the body; the hits inside the ice do not exist there.
    let mut surface = Primitive::new(
        Mesh::new(body.mesh()),
        Material::surface(
            SpectralSurface::dielectric_between(water.clone(), None, 0.0).expect("range"),
        ),
    );
    for ice in ices {
        surface = surface.excluding(ice.clone());
    }
    scene.push(surface);
    for ice in ices {
        // The ice is cut at the free surface: the part below is surrounded by water, the part
        // above by air. The cut itself is not a surface.
        let below = ClipHalfSpace::new(v(0.0, 0.0, top), v(0.0, 0.0, -1.0));
        let above = ClipHalfSpace::new(v(0.0, 0.0, top), v(0.0, 0.0, 1.0));
        let ice_mesh = Mesh::new(ice.mesh());
        scene.push(
            Primitive::new(
                ice_mesh.clone(),
                Material::surface(
                    SpectralSurface::dielectric_between(
                        ice_glass.clone(),
                        Some(water.clone()),
                        0.0,
                    )
                    .expect("range"),
                ),
            )
            .clipped(below),
        );
        scene.push(
            Primitive::new(
                ice_mesh,
                Material::surface(
                    SpectralSurface::dielectric_between(ice_glass.clone(), None, 0.0)
                        .expect("range"),
                ),
            )
            .clipped(above),
        );
    }
    scene
}

/// Rays from outside the body, aimed at the given points: a lossless white furnace must give
/// exactly 1 for every path that leaves. Returns (paths with a wrong radiance, paths that never
/// left).
fn furnace_leaks(scene: &Scene, targets: &[Vec3<f64>], count: u32) -> (u32, u32) {
    let config = PathConfig {
        max_depth: 4096,
        rr_start_depth: u32::MAX,
        ..PathConfig::default()
    };
    let rng = Rng::new(0x0071, 1);
    let (mut wrong, mut trapped) = (0, 0);
    for k in 0..count {
        let u = |d: u32| rng.uniform_f64(1, k, d);
        let cos: f64 = 2.0 * u(0) - 1.0;
        let sin = (1.0 - cos * cos).sqrt();
        let (sp, cp) = (std::f64::consts::TAU * u(1)).sin_cos();
        let from = v(sin * cp, sin * sp, cos) * 0.3;
        let pick = (u(2) * targets.len() as f64) as usize % targets.len();
        let ray = Ray::new(from, (targets[pick] - from).normalized());
        let waves = SampledWavelengths::<1>::sample_hero(u(3));
        let l = trace_path(scene, ray, &waves, &rng, 0, k, &config)[0].value();
        if l == 0.0 {
            trapped += 1;
        } else if (l - 1.0).abs() > 1e-9 {
            wrong += 1;
        }
    }
    (wrong, trapped)
}

/// Random points inside the ice and inside the water below the free surface.
fn interior_points(ices: &[ConvexSolid], top: f64, count: u32) -> Vec<Vec3<f64>> {
    let rng = Rng::new(0x0071, 2);
    let mut points = Vec::new();
    for k in 0..count {
        let p = v(
            0.09 * (2.0 * rng.uniform_f64(2, k, 0) - 1.0),
            0.09 * (2.0 * rng.uniform_f64(2, k, 1) - 1.0),
            -0.04 + (top + 0.04) * rng.uniform_f64(2, k, 2),
        );
        if p.z < top || ices.iter().any(|ice| ice.contains_strictly(p)) {
            points.push(p);
        }
    }
    points
}

/// The ice that floats in the water, at the height of its Archimedes equilibrium, is a closed
/// interface: a lossless furnace with rays aimed at points inside the ice and the water (both
/// below and above the free surface) leaks nothing, in 10⁶ paths.
///
/// Terms: PH-08-002, PH-03-030
#[test]
fn floating_ice_in_water_has_no_leaks() {
    let ice = irregular_cube(0.04, 11, 0.1, 0.2).expect("ice");
    let top = ice
        .height_for_submerged_fraction(RHO_ICE / RHO_WATER)
        .expect("floating height");
    let scene = floating_ice_scene(std::slice::from_ref(&ice), top);
    let targets = interior_points(std::slice::from_ref(&ice), top, 400);
    let (wrong, trapped) = furnace_leaks(&scene, &targets, 1_000_000);
    eprintln!("one floating ice: {wrong} wrong, {trapped} never left, out of 1000000");
    assert_eq!(
        wrong, 0,
        "a path through the interior carries a wrong factor"
    );
}

/// Three ices of different shapes at well-separated positions, each moved vertically to float at
/// the same free surface. The ices do not overlap, and their submerged parts lie in the body.
#[test]
fn three_floating_ices_in_water_have_no_leaks() {
    let centres = [(11_u64, -0.05, -0.03), (12, 0.05, -0.03), (13, 0.0, 0.06)];
    let probe = irregular_cube(0.04, 11, 0.1, 0.2).expect("ice");
    let top = probe
        .height_for_submerged_fraction(RHO_ICE / RHO_WATER)
        .expect("floating height");
    let mut ices = Vec::new();
    for (seed, x, y) in centres {
        let cube = irregular_cube(0.04, seed, 0.1, 0.2).expect("ice");
        let h = cube
            .height_for_submerged_fraction(RHO_ICE / RHO_WATER)
            .expect("height");
        ices.push(cube.translated(v(x, y, top - h)).expect("moved ice"));
    }
    for (i, a) in ices.iter().enumerate() {
        for (j, b) in ices.iter().enumerate() {
            if i != j {
                assert!(
                    !a.vertices().iter().any(|p| b.contains_strictly(*p)),
                    "ices {i} and {j} overlap"
                );
            }
        }
        for p in a.vertices().iter().filter(|p| p.z < top) {
            assert!(
                p.x.abs() < 0.1 && p.y.abs() < 0.1 && p.z > -0.05,
                "ice {i} leaves the body at {p:?}"
            );
        }
    }
    let scene = floating_ice_scene(&ices, top);
    let targets = interior_points(&ices, top, 600);
    let (wrong, trapped) = furnace_leaks(&scene, &targets, 1_000_000);
    eprintln!("three floating ices: {wrong} wrong, {trapped} never left, out of 1000000");
    assert_eq!(
        wrong, 0,
        "a path through the interior carries a wrong factor"
    );
}

/// Rays aimed exactly at the ice vertices. A ray that only touches a convex vertex (it does not
/// enter) is a measure-zero contact whose front/back classification is not defined by the
/// local normal, so such paths carry a wrong factor. The number is pinned as the known extent,
/// as for the seams of the cup (`cup.rs`); ordinary rays are not affected (test above).
#[test]
fn rays_aimed_at_vertices_show_the_known_grazing_extent() {
    let ice = irregular_cube(0.04, 11, 0.1, 0.2).expect("ice");
    let top = ice
        .height_for_submerged_fraction(RHO_ICE / RHO_WATER)
        .expect("floating height");
    let scene = floating_ice_scene(std::slice::from_ref(&ice), top);
    let targets = ice.vertices().to_vec();
    let count = 1_000_000;
    let (wrong, trapped) = furnace_leaks(&scene, &targets, count);
    eprintln!("vertex aims: {wrong} wrong, {trapped} never left, out of {count}");
    assert!(wrong < count / 20, "{wrong} wrong out of {count}");
}

/// The glass of D1 (N-BK7, the data file of the repository).
fn nbk7() -> echo_optmat::dispersion::Glass {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/glass/N-BK7.toml");
    echo_optmat::dispersion::Glass::load(&path).expect("N-BK7")
}

/// The cup of `cup.rs` (test dimensions), filled to `fill`, with three small floating ices in its
/// water. The water surface of the cup is excluded inside each ice.
///
/// Terms: PH-08-002, PH-08-051
#[test]
fn cup_with_water_and_three_floating_ices_has_no_leaks() {
    let spec = CupSpec {
        outer_radius: 0.036,
        inner_radius: 0.033,
        height: 0.10,
        bottom_thickness: 0.008,
        rim_radius: 0.0012,
        segments: 64,
    };
    let fill = 0.07;
    let water = WaterOptics::load()
        .expect("water data")
        .glass_at(Temperature::new(T_WATER_K), Density::new(RHO_WATER))
        .expect("water index");
    let ice_glass = IceOptics::load()
        .expect("ice data")
        .glass()
        .expect("ice index");
    let glass = nbk7();

    // Three ices of side 0.012 m, moved to float at the water level `fill`.
    let mut ices = Vec::new();
    for (seed, x, y) in [
        (21_u64, -0.012, -0.012),
        (22, 0.012, -0.012),
        (23, 0.0, 0.014),
    ] {
        let cube = irregular_cube(0.012, seed, 0.1, 0.2).expect("ice");
        let h = cube
            .height_for_submerged_fraction(RHO_ICE / RHO_WATER)
            .expect("height");
        ices.push(cube.translated(v(x, y, fill - h)).expect("moved ice"));
    }

    for (i, a) in ices.iter().enumerate() {
        for (j, b) in ices.iter().enumerate() {
            assert!(
                i == j || !a.vertices().iter().any(|p| b.contains_strictly(*p)),
                "ices overlap"
            );
        }
        for p in a.vertices() {
            let radial = (p.x * p.x + p.y * p.y).sqrt();
            assert!(
                radial < spec.inner_radius - 0.001,
                "ice {i} touches the wall at {p:?}"
            );
        }
    }

    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    let index = |region: CupRegion| match region {
        CupRegion::Air => None,
        CupRegion::Glass => Some(glass.clone()),
        CupRegion::Water => Some(water.clone()),
    };
    for face in spec.surfaces(Some(fill)).expect("cup").faces {
        let inside = index(face.inside).expect("no face has air inside");
        let surface =
            SpectralSurface::dielectric_between(inside, index(face.outside), 0.0).expect("range");
        let mut primitive = Primitive::new(face.shape, Material::surface(surface));
        for ice in &ices {
            primitive = primitive.excluding(ice.clone());
        }
        scene.push(primitive);
    }
    for ice in &ices {
        let below = ClipHalfSpace::new(v(0.0, 0.0, fill), v(0.0, 0.0, -1.0));
        let above = ClipHalfSpace::new(v(0.0, 0.0, fill), v(0.0, 0.0, 1.0));
        let mesh = Mesh::new(ice.mesh());
        scene.push(
            Primitive::new(
                mesh.clone(),
                Material::surface(
                    SpectralSurface::dielectric_between(
                        ice_glass.clone(),
                        Some(water.clone()),
                        0.0,
                    )
                    .expect("range"),
                ),
            )
            .clipped(below),
        );
        scene.push(
            Primitive::new(
                mesh,
                Material::surface(
                    SpectralSurface::dielectric_between(ice_glass.clone(), None, 0.0)
                        .expect("range"),
                ),
            )
            .clipped(above),
        );
    }

    // Aims: inside the water of the cup (below the surface, inside the inner wall) and inside
    // the ices.
    let rng = Rng::new(0x0071, 3);
    let mut targets = Vec::new();
    for k in 0..800 {
        let (a, b, c) = (
            rng.uniform_f64(3, k, 0),
            rng.uniform_f64(3, k, 1),
            rng.uniform_f64(3, k, 2),
        );
        let r = spec.inner_radius * b.sqrt() * 0.95;
        let (sn, cs) = (std::f64::consts::TAU * a).sin_cos();
        let p = v(
            r * cs,
            r * sn,
            spec.bottom_thickness + (fill - spec.bottom_thickness) * c,
        );
        if !ices.iter().any(|ice| ice.contains_strictly(p)) {
            targets.push(p);
        }
    }
    for ice in &ices {
        let bounds = ice.vertices();
        for k in 0..400 {
            let (a, b, c) = (
                rng.uniform_f64(4, k, 0),
                rng.uniform_f64(4, k, 1),
                rng.uniform_f64(4, k, 2),
            );
            let lo = bounds.iter().fold(v(f64::MAX, f64::MAX, f64::MAX), |m, p| {
                v(m.x.min(p.x), m.y.min(p.y), m.z.min(p.z))
            });
            let hi = bounds.iter().fold(v(f64::MIN, f64::MIN, f64::MIN), |m, p| {
                v(m.x.max(p.x), m.y.max(p.y), m.z.max(p.z))
            });
            let p = v(
                lo.x + (hi.x - lo.x) * a,
                lo.y + (hi.y - lo.y) * b,
                lo.z + (hi.z - lo.z) * c,
            );
            if ice.contains_strictly(p) {
                targets.push(p);
            }
        }
    }
    let (wrong, trapped) = furnace_leaks(&scene, &targets, 1_000_000);
    eprintln!("cup + water + three ices: {wrong} wrong, {trapped} never left, out of 1000000");
    assert_eq!(
        wrong, 0,
        "a path through the cup, the water or an ice carries a wrong factor"
    );
}
