//! Tests for `echo_light::geometry` (T-0020, PH-08-001, PH-08-002).
//!
//! Reference values come from closed-form geometry, conservation of solid angle and
//! Monte-Carlo moment identities, not from re-running the implementation.

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_light::geometry::{
    Plane, Ray, Scene, Shape, Sphere, Triangle, UNIFORM_SPHERE_PDF, cosine_hemisphere,
    cosine_hemisphere_pdf, offset_ray_origin, sample_sphere_surface, uniform_sphere_direction,
};

/// One astronomical unit in metres (IAU 2012 exact value).
const AU: f64 = 1.495_978_707e11;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn rel_close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(1e-300)
}

fn vec_close(a: Vec3<f64>, b: Vec3<f64>, abs: f64) -> bool {
    (a - b).norm() <= abs
}

/// Two uniforms in [0, 1) for work item `i`, drawn from the counter-based generator.
fn uniforms(rng: &Rng, i: u32) -> (f64, f64) {
    (rng.uniform_f64(i, 0, 0), rng.uniform_f64(i, 0, 1))
}

/// Sample mean and standard error of the mean.
fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

// ---------------------------------------------------------------- Ray

#[test]
fn ray_new_normalizes_direction_and_at_is_linear() {
    let r = Ray::new(v(1.0, 2.0, 3.0), v(0.0, 0.0, 5.0));
    assert!(rel_close(r.dir.norm(), 1.0, 1e-15));
    assert_eq!(r.t_min, 0.0);
    assert!(r.t_max.is_infinite());
    assert!(vec_close(r.at(2.0), v(1.0, 2.0, 5.0), 1e-15));
}

// ---------------------------------------------------------------- Sphere

#[test]
fn sphere_head_on_hit_matches_closed_form() {
    // Centre at distance 5 on the -z axis, radius 1: first contact at t = 4.
    let s = Sphere::new(v(0.0, 0.0, -5.0), 1.0);
    let hit = s
        .intersect(&Ray::new(v(0.0, 0.0, 0.0), v(0.0, 0.0, -1.0)))
        .unwrap();
    assert!(rel_close(hit.t, 4.0, 1e-12));
    assert!(vec_close(hit.point, v(0.0, 0.0, -4.0), 1e-12));
    assert!(vec_close(hit.normal, v(0.0, 0.0, 1.0), 1e-12));
    assert!(hit.front_face);
}

#[test]
fn sphere_generic_hit_is_on_surface_and_at_closed_form_distance() {
    // Origin at distance D from the centre, ray aimed at the centre: t = D - R exactly.
    let c = v(3.0, -4.0, 12.0); // |c| = 13
    let s = Sphere::new(c, 2.5);
    let o = v(0.0, 0.0, 0.0);
    let d = c.normalized();
    let hit = s.intersect(&Ray::new(o, d)).unwrap();
    assert!(rel_close(hit.t, 13.0 - 2.5, 1e-12));
    assert!(rel_close((hit.point - c).norm(), 2.5, 1e-12));
}

#[test]
fn sphere_tangent_ray_gives_single_hit() {
    // Ray along +z at x = 1 touches the unit sphere at (1, 0, 0), t = 5.
    let s = Sphere::new(v(0.0, 0.0, 0.0), 1.0);
    let hit = s
        .intersect(&Ray::new(v(1.0, 0.0, -5.0), v(0.0, 0.0, 1.0)))
        .unwrap();
    assert!(rel_close(hit.t, 5.0, 1e-12));
    assert!(vec_close(hit.point, v(1.0, 0.0, 0.0), 1e-12));
}

#[test]
fn sphere_miss_returns_none() {
    let s = Sphere::new(v(0.0, 0.0, -5.0), 1.0);
    assert!(
        s.intersect(&Ray::new(v(1.5, 0.0, 0.0), v(0.0, 0.0, -1.0)))
            .is_none()
    );
    // Pointing away.
    assert!(
        s.intersect(&Ray::new(v(0.0, 0.0, 0.0), v(0.0, 0.0, 1.0)))
            .is_none()
    );
}

#[test]
fn sphere_hit_from_inside_is_back_face_with_outward_normal() {
    let s = Sphere::new(v(0.0, 0.0, 0.0), 2.0);
    let hit = s
        .intersect(&Ray::new(v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0)))
        .unwrap();
    assert!(rel_close(hit.t, 2.0, 1e-12));
    assert!(vec_close(hit.normal, v(1.0, 0.0, 0.0), 1e-12));
    assert!(!hit.front_face);
}

#[test]
fn sphere_t_range_is_respected() {
    let s = Sphere::new(v(0.0, 0.0, -5.0), 1.0);
    let mut r = Ray::new(v(0.0, 0.0, 0.0), v(0.0, 0.0, -1.0));
    // Both roots are 4 and 6 for this ray going through the sphere.
    r.t_max = 3.9;
    assert!(s.intersect(&r).is_none());
    r.t_max = f64::INFINITY;
    r.t_min = 4.1;
    let hit = s.intersect(&r).unwrap();
    assert!(
        rel_close(hit.t, 6.0, 1e-12),
        "far root expected, got {}",
        hit.t
    );
    assert!(!hit.front_face);
}

// ---------------------------------------------------------------- Plane

#[test]
fn plane_hit_and_side_are_correct() {
    let p = Plane::new(v(0.0, -1.0, 0.0), v(0.0, 2.0, 0.0)); // normal normalized to +y
    assert!(rel_close(p.normal.norm(), 1.0, 1e-15));
    let down = p
        .intersect(&Ray::new(v(0.0, 0.0, 0.0), v(0.0, -1.0, 0.0)))
        .unwrap();
    assert!(rel_close(down.t, 1.0, 1e-12));
    assert!(vec_close(down.point, v(0.0, -1.0, 0.0), 1e-12));
    assert!(down.front_face, "arrives against +y normal");
    let up = p
        .intersect(&Ray::new(v(0.0, -2.0, 0.0), v(0.0, 1.0, 0.0)))
        .unwrap();
    assert!(rel_close(up.t, 1.0, 1e-12));
    assert!(!up.front_face);
}

#[test]
fn plane_parallel_and_behind_return_none() {
    let p = Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0));
    assert!(
        p.intersect(&Ray::new(v(0.0, 1.0, 0.0), v(1.0, 0.0, 0.0)))
            .is_none()
    );
    assert!(
        p.intersect(&Ray::new(v(0.0, 1.0, 0.0), v(0.0, 1.0, 0.0)))
            .is_none()
    );
}

// ---------------------------------------------------------------- Triangle

fn unit_tri() -> Triangle {
    Triangle::new(v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(0.0, 1.0, 0.0))
}

#[test]
fn triangle_hit_matches_plane_solution_and_winding_normal() {
    let hit = unit_tri()
        .intersect(&Ray::new(v(0.25, 0.25, 1.0), v(0.0, 0.0, -1.0)))
        .unwrap();
    assert!(rel_close(hit.t, 1.0, 1e-12));
    assert!(vec_close(hit.point, v(0.25, 0.25, 0.0), 1e-12));
    assert!(vec_close(hit.normal, v(0.0, 0.0, 1.0), 1e-12));
    assert!(hit.front_face);
    // Hit from the back: same normal, back face.
    let back = unit_tri()
        .intersect(&Ray::new(v(0.25, 0.25, -1.0), v(0.0, 0.0, 1.0)))
        .unwrap();
    assert!(!back.front_face);
    assert!(vec_close(back.normal, v(0.0, 0.0, 1.0), 1e-12));
}

#[test]
fn triangle_edges_and_outside_points() {
    let tri = unit_tri();
    // On the edge x = 0 (barycentric u = 0): accepted.
    assert!(
        tri.intersect(&Ray::new(v(0.0, 0.5, 1.0), v(0.0, 0.0, -1.0)))
            .is_some()
    );
    // Outside the hypotenuse: rejected.
    assert!(
        tri.intersect(&Ray::new(v(0.9, 0.9, 1.0), v(0.0, 0.0, -1.0)))
            .is_none()
    );
    // Outside on the other side of x = 0.
    assert!(
        tri.intersect(&Ray::new(v(-0.1, 0.1, 1.0), v(0.0, 0.0, -1.0)))
            .is_none()
    );
}

#[test]
fn degenerate_triangle_is_never_hit() {
    let tri = Triangle::new(v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(2.0, 0.0, 0.0));
    assert!(
        tri.intersect(&Ray::new(v(0.5, 0.0, 1.0), v(0.0, 0.0, -1.0)))
            .is_none()
    );
}

// ---------------------------------------------------------------- Scene

#[test]
fn scene_returns_nearest_hit_regardless_of_insertion_order() {
    let near = Shape::Sphere(Sphere::new(v(0.0, 0.0, -3.0), 1.0)); // first hit t = 2
    let far = Shape::Plane(Plane::new(v(0.0, 0.0, -10.0), v(0.0, 0.0, 1.0))); // t = 10
    let ray = Ray::new(v(0.0, 0.0, 0.0), v(0.0, 0.0, -1.0));
    for order in [[near, far], [far, near]] {
        let mut scene = Scene::new();
        for s in order {
            scene.push(s);
        }
        assert_eq!(scene.len(), 2);
        let hit = scene.intersect(&ray).unwrap();
        assert!(rel_close(hit.t, 2.0, 1e-12));
    }
    assert!(Scene::new().intersect(&ray).is_none());
    assert!(Scene::new().is_empty());
}

// ---------------------------------------------------------------- Offset

#[test]
fn offset_moves_along_normal_side_by_small_relative_amount() {
    let p = v(AU, 0.0, 0.0);
    let q = offset_ray_origin(p, v(1.0, 0.0, 0.0));
    let d = q.x - p.x;
    assert!(
        d > 0.0 && d < 1e-2,
        "offset {d} m should be millimetres at 1 AU"
    );
    assert_eq!(q.y, 0.0);
    assert_eq!(q.z, 0.0);
    let q_neg = offset_ray_origin(p, v(-1.0, 0.0, 0.0));
    assert!(q_neg.x < p.x);
}

#[test]
fn offset_sign_for_negative_coordinate_moves_along_normal() {
    let p = v(-AU, 0.0, 0.0);
    let q = offset_ray_origin(p, v(1.0, 0.0, 0.0));
    assert!(q.x > p.x, "moving +x from a negative coordinate");
}

#[test]
fn offset_near_origin_uses_fixed_displacement() {
    let q = offset_ray_origin(v(0.0, 0.0, 0.0), v(0.0, 0.0, 1.0));
    assert_eq!(q.z, 1.0 / 65536.0);
}

/// Ray Tracing Gems ch. 6 scenario, scaled to 1 AU: a unit sphere 1 AU away.
/// After the first bounce, 10^4 outgoing rays from the offset origin must never re-hit.
#[test]
fn offset_prevents_self_intersection_at_one_au() {
    let sphere = Sphere::new(v(AU, 0.0, 0.0), 1.0);
    let entry = sphere
        .intersect(&Ray::new(v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0)))
        .unwrap();
    assert!(rel_close(entry.t, AU - 1.0, 1e-12));
    // Outward normal at the entry point; outgoing rays satisfy dir · n > 0.
    let n = entry.normal;
    let origin = offset_ray_origin(entry.point, n);
    assert!(
        (origin - AU_CENTER).norm() > 1.0,
        "offset must leave the sphere"
    );
    let rng = Rng::new(0xEC40_0020, 1);
    let mut hits = 0usize;
    for i in 0..10_000u32 {
        let (u1, u2) = uniforms(&rng, i);
        let s = cosine_hemisphere(n, u1, u2);
        let ray = Ray::new(origin, s.dir);
        assert!(ray.dir.dot(n) >= 0.0);
        if sphere.intersect(&ray).is_some() {
            hits += 1;
        }
    }
    assert_eq!(hits, 0, "self-intersection after offset");
}

const AU_CENTER: Vec3<f64> = Vec3 {
    x: AU,
    y: 0.0,
    z: 0.0,
};

// ---------------------------------------------------------------- Sampling

#[test]
fn uniform_sphere_directions_are_unit_and_have_isotropic_moments() {
    let rng = Rng::new(7, 3);
    let n = 200_000u32;
    let mut zs = Vec::with_capacity(n as usize);
    let mut z2s = Vec::with_capacity(n as usize);
    for i in 0..n {
        let (u1, u2) = uniforms(&rng, i);
        let d = uniform_sphere_direction(u1, u2);
        assert!(rel_close(d.norm(), 1.0, 1e-12));
        zs.push(d.z);
        z2s.push(d.z * d.z);
    }
    let (mz, sz) = mean_se(&zs);
    assert!(mz.abs() < 5.0 * sz, "E[z] = {mz}");
    // E[z^2] = 1/3 for isotropic directions.
    let (mz2, sz2) = mean_se(&z2s);
    assert!((mz2 - 1.0 / 3.0).abs() < 5.0 * sz2, "E[z^2] = {mz2}");
    // Solid-angle normalization: MC estimate of the integral of the constant pdf over S^2.
    // E_uniform[pdf / pdf_uniform] = 1 exactly; this checks the constant itself.
    assert!(rel_close(
        UNIFORM_SPHERE_PDF * 4.0 * core::f64::consts::PI,
        1.0,
        1e-15
    ));
}

#[test]
fn cosine_hemisphere_pdf_integrates_to_one_by_mc() {
    // Estimate \int_H cos(theta)/pi dw with independent uniform sphere samples.
    // Each sample contributes 4 pi * pdf * 1{cos > 0}.
    let normal = v(0.0, 0.0, 1.0);
    let rng = Rng::new(11, 5);
    let n = 400_000u32;
    let mut xs = Vec::with_capacity(n as usize);
    for i in 0..n {
        let (u1, u2) = uniforms(&rng, i);
        let w = uniform_sphere_direction(u1, u2);
        let c = w.dot(normal);
        let contrib = if c > 0.0 {
            cosine_hemisphere_pdf(c) / UNIFORM_SPHERE_PDF
        } else {
            0.0
        };
        xs.push(contrib);
    }
    let (m, se) = mean_se(&xs);
    assert!((m - 1.0).abs() < 5.0 * se, "integral = {m} +- {se}");
}

#[test]
fn cosine_hemisphere_samples_have_correct_mean_cosine_and_pdf() {
    let rng = Rng::new(19, 9);
    let n = 300_000u32;
    // Mean of cos(theta) under pdf cos/pi is 2/3; E[cos^2] = 1/2.
    for normal in [
        v(0.0, 0.0, 1.0),
        v(0.0, 0.0, -1.0),
        v(1.0, 0.0, 0.0),
        v(0.36, -0.48, 0.8),
    ] {
        let mut cs = Vec::with_capacity(n as usize);
        let mut comps: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for i in 0..n {
            let (u1, u2) = uniforms(&rng, i);
            let s = cosine_hemisphere(normal, u1, u2);
            assert!(rel_close(s.dir.norm(), 1.0, 1e-12), "unit direction");
            let c = s.dir.dot(normal);
            assert!(c >= -1e-12, "direction must lie in the normal's hemisphere");
            assert!(
                (s.pdf - cosine_hemisphere_pdf(c)).abs() < 1e-12,
                "pdf = cos/pi"
            );
            cs.push(c);
            comps[0].push(s.dir.x);
            comps[1].push(s.dir.y);
            comps[2].push(s.dir.z);
        }
        let (mc, sc) = mean_se(&cs);
        assert!(
            (mc - 2.0 / 3.0).abs() < 5.0 * sc,
            "E[cos] = {mc} for {normal:?}"
        );
        // E[dir] = normal * E[cos] = normal * 2/3: each component checked at 5 sigma.
        let target = normal * (2.0 / 3.0);
        for (k, xs) in comps.iter().enumerate() {
            let (m, se) = mean_se(xs);
            let t = [target.x, target.y, target.z][k];
            assert!(
                (m - t).abs() < 5.0 * se,
                "E[dir_{k}] = {m}, expected {t} for {normal:?}"
            );
        }
    }
}

#[test]
fn sphere_surface_samples_lie_on_sphere_with_area_pdf() {
    let s = Sphere::new(v(1.0, -2.0, 3.0), 2.5);
    let rng = Rng::new(23, 2);
    let n = 200_000u32;
    let area = 4.0 * core::f64::consts::PI * 2.5 * 2.5;
    let mut dx = Vec::with_capacity(n as usize);
    for i in 0..n {
        let (u1, u2) = uniforms(&rng, i);
        let ss = sample_sphere_surface(&s, u1, u2);
        assert!(rel_close((ss.point - s.center).norm(), 2.5, 1e-12));
        assert!(vec_close(
            ss.normal,
            (ss.point - s.center) * (1.0 / 2.5),
            1e-12
        ));
        assert!(rel_close(ss.pdf_area, 1.0 / area, 1e-12));
        dx.push((ss.point - s.center).x);
    }
    let (m, se) = mean_se(&dx);
    assert!(m.abs() < 5.0 * se, "centroid offset {m}");
}
