//! Tests for `echo_core::frames`: hierarchical frames and camera-relative conversion.
//!
//! Terms: PH-01-002, PH-30-036

use echo_core::frames::{CameraRelative, FrameId, FrameTree};
use echo_core::math::{Quat, RigidTransform, Vec3};

/// One astronomical unit in metres (IAU 2012 definition, exact).
const AU_M: f64 = 149_597_870_700.0;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn rot(axis: [f64; 3], angle: f64) -> Quat<f64> {
    Quat::from_axis_angle(v(axis[0], axis[1], axis[2]), angle)
}

fn assert_vec_close(a: Vec3<f64>, b: Vec3<f64>, tol: f64, what: &str) {
    let d = (a - b).norm();
    assert!(d <= tol, "{what}: {a:?} vs {b:?}, distance {d} > {tol}");
}

/// Builds: root (ICRS-like) -> star (origin) -> planet (1 AU out, rotated)
/// -> camera (on the planet surface, rotated) and a sibling satellite of the star.
struct Scene {
    tree: FrameTree,
    star: FrameId,
    planet: FrameId,
    camera: FrameId,
    sat: FrameId,
}

fn scene() -> Scene {
    let mut tree = FrameTree::new("root");
    let star = tree.add_frame("star", tree.root(), RigidTransform::identity());
    let planet = tree.add_frame(
        "planet",
        star,
        RigidTransform::new(rot([0.0, 1.0, 0.0], 0.7), v(AU_M, 0.0, 0.0)),
    );
    let camera = tree.add_frame(
        "camera",
        planet,
        RigidTransform::new(rot([0.3, -0.5, 0.8], 1.1), v(-2000.0, 1000.0, 10.0)),
    );
    let sat = tree.add_frame(
        "sat",
        star,
        RigidTransform::new(rot([1.0, 0.0, 0.0], -0.4), v(0.0, 3.0 * AU_M, 0.0)),
    );
    Scene {
        tree,
        star,
        planet,
        camera,
        sat,
    }
}

#[test]
fn world_from_composes_the_chain() {
    let s = scene();
    // planet origin in world coordinates is 1 AU along x from the star (star at origin)
    let planet_origin = s.tree.world_from(s.planet).apply_point(v(0.0, 0.0, 0.0));
    assert_vec_close(
        planet_origin,
        v(AU_M, 0.0, 0.0),
        1e-6,
        "planet origin in world",
    );
    let star_origin = s.tree.world_from(s.star).apply_point(v(0.0, 0.0, 0.0));
    assert_vec_close(star_origin, v(0.0, 0.0, 0.0), 1e-9, "star origin in world");
}

#[test]
fn relative_matches_world_composition() {
    let s = scene();
    let frames = [s.tree.root(), s.star, s.planet, s.camera, s.sat];
    let probes = [v(0.0, 0.0, 0.0), v(1.0, -2.0, 3.0), v(-1500.0, 800.0, 40.0)];
    for &a in &frames {
        for &b in &frames {
            let rel = s.tree.relative(a, b);
            // reference: go through the world frame (which is fine at this tolerance)
            let reference = s.tree.world_from(b).inverse() * s.tree.world_from(a);
            for &p in &probes {
                // tolerance: f64 relative error at 1 AU is ~3e-5 m; use 1e-4 m
                assert_vec_close(
                    rel.apply_point(p),
                    reference.apply_point(p),
                    1e-4,
                    &format!("relative {} -> {}", s.tree.name(a), s.tree.name(b)),
                );
            }
        }
    }
}

#[test]
fn relative_is_inverse_of_reverse_relative() {
    let s = scene();
    let ab = s.tree.relative(s.camera, s.sat);
    let ba = s.tree.relative(s.sat, s.camera);
    let id = ab * ba;
    // The camera-to-satellite path crosses 1 AU, so f64 rounding is about 3e-5 m per
    // operation; 1e-3 m is the realistic bound here.
    for p in [v(0.0, 0.0, 0.0), v(12.0, -7.0, 0.5)] {
        assert_vec_close(id.apply_point(p), p, 1e-3, "relative(a,b) * relative(b,a)");
    }
}

#[test]
fn camera_relative_keeps_one_millimetre_separation_at_one_au() {
    // Acceptance (T-0011): two points 1 m apart inside the planet frame, seen from a
    // camera on that planet 1 AU from the star, keep their separation to within 1 mm
    // after conversion to camera-relative f32.
    let s = scene();
    let cam = CameraRelative::new(&s.tree, s.camera);

    let p1 = v(100.0, 200.0, 300.0);
    let p2 = v(101.0, 200.0, 300.0); // 1 m along planet x
    let c1 = cam.to_camera_relative_f32(s.planet, p1);
    let c2 = cam.to_camera_relative_f32(s.planet, p2);

    // Separation in camera coordinates, from the f32 results (widened to f64).
    let d = Vec3::new(
        f64::from(c2.x) - f64::from(c1.x),
        f64::from(c2.y) - f64::from(c1.y),
        f64::from(c2.z) - f64::from(c1.z),
    );
    // Reference: the same separation computed entirely in f64 in camera coordinates.
    let d64 = cam.to_camera_f64(s.planet, p2) - cam.to_camera_f64(s.planet, p1);
    assert!(
        (d64.norm() - 1.0).abs() <= 1e-9,
        "f64 separation {}",
        d64.norm()
    );
    assert_vec_close(
        d,
        d64,
        1e-3,
        "camera-relative f32 separation vs f64 reference",
    );
}

#[test]
fn naive_world_f32_loses_the_separation() {
    // Comparison only: narrowing world coordinates to f32 directly destroys a 1 m
    // separation at 1 AU (f32 spacing there is ~16 km), which is why camera-relative
    // conversion is required.
    let s = scene();
    let w = s.tree.world_from(s.planet);
    let p1 = v(100.0, 200.0, 300.0);
    let p2 = v(101.0, 200.0, 300.0);
    let w1 = w.apply_point(p1);
    let w2 = w.apply_point(p2);
    let n1 = w1.cast::<f32>();
    let n2 = w2.cast::<f32>();
    let d = Vec3::new(
        f64::from(n2.x) - f64::from(n1.x),
        f64::from(n2.y) - f64::from(n1.y),
        f64::from(n2.z) - f64::from(n1.z),
    );
    // Exact separation in world coordinates (f64), compared against the f32 version.
    let exact = w2 - w1;
    let err = (d - exact).norm();
    assert!(
        err > 0.01,
        "expected naive f32 world coordinates to be off by more than 1 cm, got {err} m"
    );
}

#[test]
fn sibling_frames_relative_uses_common_ancestor() {
    // planet and sat are both children of star; their relative transform must not need root
    let s = scene();
    let planet_to_sat = s.tree.relative(s.planet, s.sat);
    let p = v(5.0, -4.0, 2.0);
    let via_world = s
        .tree
        .world_from(s.sat)
        .inverse()
        .apply_point(s.tree.world_from(s.planet).apply_point(p));
    assert_vec_close(
        planet_to_sat.apply_point(p),
        via_world,
        1e-4,
        "sibling relative",
    );
    assert_eq!(s.tree.parent(s.planet), Some(s.star));
    assert_eq!(s.tree.parent(s.tree.root()), None);
}
