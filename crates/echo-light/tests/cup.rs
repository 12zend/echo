//! The assembled drinking glass of D1: exact surfaces, water, and the ray offset (T-0070).
//!
//! A lossless glass of water under a uniform environment is invisible: every path carries exactly
//! the radiance of the environment. A path that slips through a seam enters the wrong medium and
//! picks up a factor `n²` that is never removed, so any leak shows as a value other than 1.
//!
//! Terms: PH-08-002, PH-08-008

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::SampledWavelengths;
use echo_core::units::SpectralRadiance;
use echo_light::geometry::{
    CupRegion, CupSpec, Mesh, Plane, Ray, Shape, Sphere, icosphere, offset_ray_origin,
};
use echo_light::integrator::{Material, PathConfig, Primitive, Scene, SpectralSurface, trace_path};
use echo_optmat::dispersion::Glass;
use std::path::Path;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

/// Test dimensions, not a measured glass.
fn cup() -> CupSpec {
    CupSpec {
        outer_radius: 0.036,
        inner_radius: 0.033,
        height: 0.10,
        bottom_thickness: 0.008,
        rim_radius: 0.0012,
        segments: 64,
    }
}

const FILL: f64 = 0.07;

fn glass() -> Glass {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/glass/N-BK7.toml");
    Glass::load(&path).expect("N-BK7")
}

/// Water-like test medium (Sellmeier form), not the IAPWS index.
fn water() -> Glass {
    Glass::from_toml_str(
        "name = \"water-like\"\n[sellmeier]\nB = [0.6, 0.15, 0.0]\nC_um2 = [0.005, 0.02, 0.0]\nvalid_range_um = [0.3, 2.0]\n",
    )
    .expect("water-like")
}

fn cup_scene() -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    let index = |region: CupRegion| match region {
        CupRegion::Air => None,
        CupRegion::Glass => Some(glass()),
        CupRegion::Water => Some(water()),
    };
    for face in cup().surfaces(Some(FILL)).expect("cup").faces {
        let inside = index(face.inside).expect("no face has air inside");
        let surface =
            SpectralSurface::dielectric_between(inside, index(face.outside), 0.0).expect("range");
        scene.push(Primitive::new(face.shape, Material::surface(surface)));
    }
    scene
}

/// Points that rays aim at: random points of the volume, or (`seams`) the edges where two faces
/// meet, hit exactly.
fn target(seams: bool, k: u32, a: f64, b: f64) -> Vec3<f64> {
    let c = cup();
    let (s, co) = (std::f64::consts::TAU * a).sin_cos();
    let ring = |r: f64, z: f64| v(r * co, r * s, z);
    if !seams {
        return ring(c.outer_radius * b.sqrt(), c.height * ((a * 7.3) % 1.0));
    }
    match k % 6 {
        0 => ring(c.outer_radius, 0.0),
        1 => ring(c.inner_radius, c.bottom_thickness),
        2 => ring(c.inner_radius, FILL),
        3 => ring(c.outer_radius, c.height - c.rim_radius),
        4 => ring(c.inner_radius, c.height - c.rim_radius),
        _ => ring(c.outer_radius - c.rim_radius, c.height),
    }
}

/// Number of paths that end with the wrong radiance, and that never leave, out of `count`.
fn leaks(seams: bool, count: u32) -> (u32, u32) {
    let scene = cup_scene();
    let config = PathConfig {
        max_depth: 4096,
        rr_start_depth: u32::MAX,
        ..PathConfig::default()
    };
    let rng = Rng::new(0x0070, u32::from(seams));
    let (mut wrong, mut trapped) = (0, 0);
    for k in 0..count {
        let u = |d: u32| rng.uniform_f64(1, k, d);
        let cos: f64 = 2.0 * u(0) - 1.0;
        let sin = (1.0 - cos * cos).sqrt();
        let (sp, cp) = (std::f64::consts::TAU * u(1)).sin_cos();
        let from = v(sin * cp, sin * sp, cos) * 0.5 + v(0.0, 0.0, 0.05);
        let ray = Ray::new(from, (target(seams, k, u(2), u(3)) - from).normalized());
        let waves = SampledWavelengths::<1>::sample_hero(u(4));
        let l = trace_path(&scene, ray, &waves, &rng, 0, k, &config)[0].value();
        if l == 0.0 {
            trapped += 1;
        } else if (l - 1.0).abs() > 1e-9 {
            wrong += 1;
        }
    }
    eprintln!("seams {seams}: {count} paths, {wrong} leaked, {trapped} never left");
    (wrong, trapped)
}

/// Rays at random points of the glass: none may leak.
#[test]
fn lossless_glass_of_water_is_invisible() {
    assert_eq!(leaks(false, 1_000_000), (0, 0));
}

/// Rays aimed exactly at an edge. The offset (1 nm) can put the next origin on the wrong side of
/// the neighbouring face there. This concerns only hits within about 1 nm of an edge, one in 10⁷
/// for a glass of this size, and the error of such a path is bounded by `n²`. The test pins the
/// known extent of the problem.
#[test]
fn rays_aimed_exactly_at_edges_leak_rarely() {
    let count = 60_000;
    let (wrong, trapped) = leaks(true, count);
    assert!(
        wrong + trapped < count / 20,
        "{wrong} + {trapped} of {count}"
    );
}

/// The offset is parallel to the normal, and a ray that leaves a surface never meets it again
/// from the outside of a convex shape or a plane, at any scale and near grazing.
#[test]
fn offset_is_along_the_normal_and_prevents_self_hits() {
    let rng = Rng::new(0x0070, 2);
    let unit = |k: u32, d: u32| {
        let cos: f64 = 2.0 * rng.uniform_f64(2, k, d) - 1.0;
        let (s, c) = (std::f64::consts::TAU * rng.uniform_f64(2, k, d + 1)).sin_cos();
        let sin = (1.0 - cos * cos).sqrt();
        v(sin * c, sin * s, cos)
    };
    let mesh = Mesh::new(icosphere(1.0, 3).expect("sphere mesh"));
    for k in 0..100_000_u32 {
        let distance = [0.0, 0.01, 1.0, 1e6, 1.495_978_707e11][(k % 5) as usize];
        let n = unit(k, 0);
        let radius = 0.04;
        let center = unit(k, 2) * distance;
        let p = center + n * radius;
        let q = offset_ray_origin(p, n);
        // Rounding of the coordinates limits how parallel the difference can be.
        let rounding = 4.0 * f64::EPSILON * distance.max(0.1);
        assert!(
            (q - p).cross(n).norm() <= rounding,
            "sideways offset at {distance} m"
        );

        // A direction on the outer side, down to 1e-6 rad from the surface.
        let t = n.cross(unit(k, 4)).normalized();
        let lift = 10.0_f64.powf(-6.0 * rng.uniform_f64(2, k, 6));
        let dir = (t + n * lift).normalized();
        let plane = Shape::Plane(Plane::new(p, n));
        assert!(
            plane.intersect(&Ray::new(q, dir)).is_none(),
            "plane, {distance} m"
        );
        // The hit point of a sphere far away carries the rounding of its centre.
        let sphere = Shape::Sphere(Sphere::new(center, radius));
        assert!(
            sphere.intersect(&Ray::new(q, dir)).is_none(),
            "sphere, {distance} m"
        );
        if distance == 0.0 {
            let hit = mesh
                .intersect(&Ray::new(n * 3.0, -n))
                .expect("the ray aims at the centre");
            let m = hit.hit.normal;
            let out = m + m.cross(t) * 0.999;
            let ray = Ray::new(offset_ray_origin(hit.hit.point, m), out.normalized());
            assert!(mesh.intersect(&ray).is_none(), "mesh");
        }
    }
}
