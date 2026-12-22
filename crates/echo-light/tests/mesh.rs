//! Tests for triangle meshes, the BVH and procedural generators (T-0062, PH-08-002).
//!
//! References are closed-form values (sphere area and volume, the circumscribed-polygon area
//! of a regular polygon, Pappus–Guldin volumes of the cup cross-section and the quadratic-formula
//! sphere intersection), not the implementation's own output. Faceted meshes are compared
//! after Richardson extrapolation in the segment count, where the error is `O(n^-2)`.
//!
//! Test fixtures: the cup dimensions below are fixtures chosen for the tests only
//! (outer radius 0.04 m, inner 0.036 m, height 0.10 m, base 0.005 m). They are not a measured glass.

use core::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_light::geometry::{
    CupSpec, Mesh, Ray, Triangle, TriangleMesh, disc, icosphere, revolve, uniform_sphere_direction,
};

const CUP: CupSpec = CupSpec {
    outer_radius: 0.04,
    inner_radius: 0.036,
    height: 0.10,
    bottom_thickness: 0.005,
    rim_radius: 0.0,
    segments: 96,
};

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn rel_err(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// Richardson extrapolation for an `O(n^-2)` error: `f(inf) ~ (4 f(2n) - f(n)) / 3`.
fn richardson(f_n: f64, f_2n: f64) -> f64 {
    (4.0 * f_2n - f_n) / 3.0
}

/// Uniform sample in `[lo, hi)^3` from the counter-based generator.
fn uniform_point(rng: &Rng, i: u32, lo: f64, hi: f64) -> Vec3<f64> {
    let u = |d| rng.uniform_f64(i, 7, d);
    v(
        lo + (hi - lo) * u(0),
        lo + (hi - lo) * u(1),
        lo + (hi - lo) * u(2),
    )
}

fn ray_from(rng: &Rng, i: u32, origin_range: (f64, f64)) -> Ray {
    let o = uniform_point(rng, i, origin_range.0, origin_range.1);
    let d = uniform_sphere_direction(rng.uniform_f64(i, 3, 0), rng.uniform_f64(i, 3, 1));
    Ray::new(o, d)
}

/// Rays from `origin` through the vertices and through the points at 1/4, 1/2, 3/4 of every edge.
fn rays_through_seams(mesh: &TriangleMesh, origin: Vec3<f64>) -> Vec<Ray> {
    let mut rays = Vec::new();
    for p in &mesh.vertices {
        rays.push(Ray::new(origin, *p - origin));
    }
    for &[a, b, c] in &mesh.triangles {
        for (i, j) in [(a, b), (b, c), (c, a)] {
            let (pa, pb) = (mesh.vertices[i as usize], mesh.vertices[j as usize]);
            for f in [0.25, 0.5, 0.75] {
                let p = pa + (pb - pa) * f;
                rays.push(Ray::new(origin, p - origin));
            }
        }
    }
    rays
}

// ---------------------------------------------------------------- closed-surface check

#[test]
fn generated_solids_are_closed_and_oriented_outward() {
    let sphere = icosphere(1.0, 2).unwrap();
    assert!(sphere.is_closed());
    assert!(sphere.signed_volume() > 0.0);

    let glass = CUP.glass_mesh().unwrap();
    assert!(glass.is_closed());
    assert!(glass.signed_volume() > 0.0);

    let water = CUP.water_mesh(0.07).unwrap();
    assert!(water.is_closed());
    assert!(water.signed_volume() > 0.0);
}

#[test]
fn open_disc_is_not_closed_and_broken_meshes_are_detected() {
    let d = disc(0.03, 0.02, 32).unwrap();
    assert!(!d.is_closed());

    // Remove one triangle from a closed sphere: the hole must be detected.
    let mut s = icosphere(1.0, 1).unwrap();
    s.triangles.pop();
    assert!(!s.is_closed());

    // Flip one triangle: mixed winding must be detected.
    let mut s = icosphere(1.0, 1).unwrap();
    s.triangles[0].swap(1, 2);
    assert!(!s.is_closed());
}

// ---------------------------------------------------------------- BVH vs brute force

#[test]
fn bvh_matches_brute_force_bit_for_bit_on_100k_random_rays() {
    let rng = Rng::new(0x5EED_0062, 1);
    for mesh in [icosphere(1.0, 3).unwrap(), CUP.glass_mesh().unwrap()] {
        let range = if mesh.vertices.iter().any(|p| p.z > 0.05) {
            (-0.06, 0.06)
        } else {
            (-1.5, 1.5)
        };
        let bvh = Mesh::new(mesh);
        let mut hits = 0usize;
        for i in 0..100_000u32 {
            let ray = ray_from(&rng, i, range);
            let a = bvh.intersect(&ray);
            let b = bvh.intersect_brute_force(&ray);
            match (a, b) {
                (None, None) => {}
                (Some(x), Some(y)) => {
                    hits += 1;
                    assert_eq!(x.triangle, y.triangle, "ray {i}");
                    assert_eq!(x.hit.t.to_bits(), y.hit.t.to_bits(), "ray {i}");
                    assert_eq!(x.hit.normal, y.hit.normal, "ray {i}");
                }
                _ => panic!("BVH and brute force disagree on ray {i}"),
            }
        }
        assert!(hits > 10_000, "too few hits to be meaningful: {hits}");
    }
}

// ---------------------------------------------------------------- watertightness

#[test]
fn no_leaks_from_inside_a_closed_sphere_including_seams() {
    let mesh = Mesh::new(icosphere(1.0, 3).unwrap());
    let origin = v(0.1, -0.2, 0.3);
    let rng = Rng::new(0x1EA4, 2);
    let mut misses = 0usize;
    let mut total = 0usize;
    for i in 0..1_000_000u32 {
        total += 1;
        let d = uniform_sphere_direction(rng.uniform_f64(i, 0, 0), rng.uniform_f64(i, 0, 1));
        if mesh.intersect(&Ray::new(origin, d)).is_none() {
            misses += 1;
        }
    }
    for ray in rays_through_seams(mesh.mesh(), origin) {
        total += 1;
        if mesh.intersect(&ray).is_none() {
            misses += 1;
        }
    }
    println!("sphere leak test: {misses} misses out of {total} rays");
    assert_eq!(misses, 0);
}

#[test]
fn no_leaks_from_inside_the_glass_base_including_seams() {
    let mesh = Mesh::new(CUP.glass_mesh().unwrap());
    // Inside the solid base: r = 0 to the outer radius, z in (0, bottom_thickness).
    let origin = v(0.0, 0.0, 0.5 * CUP.bottom_thickness);
    let rng = Rng::new(0xC0FFEE, 3);
    let mut misses = 0usize;
    let mut total = 0usize;
    for i in 0..1_000_000u32 {
        total += 1;
        let d = uniform_sphere_direction(rng.uniform_f64(i, 0, 0), rng.uniform_f64(i, 0, 1));
        if mesh.intersect(&Ray::new(origin, d)).is_none() {
            misses += 1;
        }
    }
    let seam_rays = rays_through_seams(mesh.mesh(), origin);
    for ray in &seam_rays {
        total += 1;
        if mesh.intersect(ray).is_none() {
            misses += 1;
        }
    }
    println!(
        "glass leak test: {misses} misses out of {total} rays ({} seam rays)",
        seam_rays.len()
    );
    assert_eq!(misses, 0);
}

#[test]
fn no_leaks_for_rays_from_outside_aimed_at_edges() {
    // Rays from outside, along the radial line through a vertex or an edge point p of the
    // convex icosphere, enter the solid at p. The ray from 3p towards the origin is not grazing
    // (the origin is strictly inside), so the first hit must be exactly p. A leak would show as a
    // miss or as a hit elsewhere.
    let mesh = Mesh::new(icosphere(1.0, 2).unwrap());
    let mut seam_points = Vec::new();
    for p in &mesh.mesh().vertices {
        seam_points.push(*p);
    }
    for &[a, b, c] in &mesh.mesh().triangles {
        for (i, j) in [(a, b), (b, c), (c, a)] {
            let (pa, pb) = (
                mesh.mesh().vertices[i as usize],
                mesh.mesh().vertices[j as usize],
            );
            for f in [0.25, 0.5, 0.75] {
                seam_points.push(pa + (pb - pa) * f);
            }
        }
    }
    let mut misses = 0usize;
    let mut worst: f64 = 0.0;
    for p in &seam_points {
        let r = Ray::new(*p * 3.0, -*p);
        match mesh.intersect(&r) {
            None => misses += 1,
            Some(h) => worst = worst.max((h.hit.point - *p).norm()),
        }
    }
    println!(
        "outside seam rays: {misses} misses out of {}, worst hit offset {worst:.2e} m",
        seam_points.len()
    );
    assert_eq!(misses, 0);
    assert!(worst < 1e-12);
}

// ---------------------------------------------------------------- convergence

#[test]
fn sphere_area_and_volume_converge_quadratically() {
    let exact_area = 4.0 * PI;
    let exact_volume = 4.0 / 3.0 * PI;
    let mut area_err = Vec::new();
    let mut vol_err = Vec::new();
    for level in 2..=5 {
        let m = icosphere(1.0, level).unwrap();
        area_err.push(rel_err(m.surface_area(), exact_area));
        vol_err.push(rel_err(m.signed_volume(), exact_volume));
    }
    for k in 0..area_err.len() - 1 {
        let ra = area_err[k] / area_err[k + 1];
        let rv = vol_err[k] / vol_err[k + 1];
        println!(
            "level {}->{}: area ratio {ra:.4}, volume ratio {rv:.4}",
            k + 2,
            k + 3
        );
        // Each subdivision halves the edge length, so the error falls by 4 (second order).
        assert!((3.8..4.2).contains(&ra), "area ratio {ra}");
        assert!((3.8..4.2).contains(&rv), "volume ratio {rv}");
    }
    assert!(area_err[3] < 1e-3, "level 5 area error {}", area_err[3]);
}

#[test]
fn sphere_ray_intersection_converges_quadratically() {
    // Quadratic-formula distance to the unit sphere for rays from distance 3 m.
    let exact_t = |o: Vec3<f64>, d: Vec3<f64>| {
        let b = o.dot(d);
        let c = o.norm_sq() - 1.0;
        -b - (b * b - c).sqrt()
    };
    let rng = Rng::new(0x51DE, 4);
    let rays: Vec<Ray> = (0..2000u32)
        .map(|i| {
            let o =
                uniform_sphere_direction(rng.uniform_f64(i, 0, 0), rng.uniform_f64(i, 0, 1)) * 3.0;
            let target =
                uniform_sphere_direction(rng.uniform_f64(i, 1, 0), rng.uniform_f64(i, 1, 1)) * 0.5;
            Ray::new(o, target - o)
        })
        .collect();
    let mut max_err = Vec::new();
    for level in 3..=5 {
        let mesh = Mesh::new(icosphere(1.0, level).unwrap());
        let mut worst: f64 = 0.0;
        for r in &rays {
            let hit = mesh.intersect(r).expect("ray aimed at the sphere must hit");
            worst = worst.max((hit.hit.t - exact_t(r.origin, r.dir)).abs());
        }
        max_err.push(worst);
    }
    for k in 0..2 {
        let ratio = max_err[k] / max_err[k + 1];
        println!("ray error ratio level {}->{}: {ratio:.4}", k + 3, k + 4);
        assert!((3.5..4.5).contains(&ratio), "ratio {ratio}");
    }
}

// ---------------------------------------------------------------- cup volumes (Pappus-Guldin)

/// Volume of the glass solid with rounding removed at both top corners, by Pappus–Guldin:
/// the flat-rim solid minus the two removed corner pieces. A corner piece has cross-section area
/// `(1 - pi/4) rho^2`, and its centroid lies `rho / (6 (1 - pi/4))` inside the corner square.
fn glass_pappus(s: &CupSpec) -> f64 {
    let (ro, ri, h, t, rho) = (
        s.outer_radius,
        s.inner_radius,
        s.height,
        s.bottom_thickness,
        s.rim_radius,
    );
    let flat = PI * ro * ro * t + PI * (ro * ro - ri * ri) * (h - t);
    let corner_area = (1.0 - PI / 4.0) * rho * rho;
    let offset = rho / (6.0 * (1.0 - PI / 4.0));
    let r_out = (ro - rho) + offset;
    let r_in = (ri + rho) - offset;
    flat - 2.0 * PI * corner_area * (r_out + r_in)
}

fn water_pappus(s: &CupSpec, fill: f64) -> f64 {
    PI * s.inner_radius * s.inner_radius * (fill - s.bottom_thickness)
}

/// Volume at `segments` and `2 * segments`, Richardson-extrapolated to the smooth solid.
fn extrapolated_volume(make: impl Fn(usize) -> TriangleMesh, segments: usize) -> f64 {
    let v1 = make(segments).signed_volume();
    let v2 = make(2 * segments).signed_volume();
    richardson(v1, v2)
}

#[test]
fn glass_volume_matches_pappus_guldin_with_sharp_rim() {
    let exact = glass_pappus(&CUP);
    let est = extrapolated_volume(|n| CupSpec { segments: n, ..CUP }.glass_mesh().unwrap(), 48);
    let err = rel_err(est, exact);
    println!("glass (sharp rim): extrapolated {est:.9e}, Pappus {exact:.9e}, rel {err:.2e}");
    assert!(err < 1e-6, "relative error {err}");
}

#[test]
fn glass_volume_matches_pappus_guldin_with_rounded_rim() {
    let spec = CupSpec {
        rim_radius: 0.002,
        ..CUP
    };
    assert!(spec.glass_mesh().unwrap().is_closed());
    let exact = glass_pappus(&spec);
    let est = extrapolated_volume(
        |n| {
            CupSpec {
                segments: n,
                ..spec
            }
            .glass_mesh()
            .unwrap()
        },
        48,
    );
    let err = rel_err(est, exact);
    println!("glass (rounded rim): extrapolated {est:.9e}, Pappus {exact:.9e}, rel {err:.2e}");
    // The rim arc is a 64-chord polygon per quarter: an extra O(n^-2) error, measured 1.9e-6.
    assert!(err < 1e-5, "relative error {err}");
    // The rounding removes material, so the volume must be below the sharp-rim value.
    assert!(est < glass_pappus(&CUP));
}

#[test]
fn water_volume_and_surface_match_pappus_and_polygon_formula() {
    let fill = 0.07;
    let exact = water_pappus(&CUP, fill);
    let est = extrapolated_volume(
        |n| CupSpec { segments: n, ..CUP }.water_mesh(fill).unwrap(),
        48,
    );
    let err = rel_err(est, exact);
    println!("water: extrapolated {est:.9e}, Pappus {exact:.9e}, rel {err:.2e}");
    assert!(err < 1e-6, "relative error {err}");

    // The free surface is a regular n-gon inscribed in the inner radius: area (n/2) r^2 sin(2 pi / n).
    let n = 96;
    let surface = disc(CUP.inner_radius, fill, n).unwrap().surface_area();
    let polygon =
        0.5 * n as f64 * CUP.inner_radius * CUP.inner_radius * (2.0 * PI / n as f64).sin();
    assert!(rel_err(surface, polygon) < 1e-12);
}

// ---------------------------------------------------------------- single triangle and shading

#[test]
fn single_triangle_mesh_agrees_with_analytic_triangle() {
    let (a, b, c) = (v(-0.3, -0.2, 0.5), v(0.4, -0.1, 0.6), v(0.0, 0.5, 0.4));
    let mesh = Mesh::new(TriangleMesh::new(vec![a, b, c], vec![[0, 1, 2]]).unwrap());
    let tri = Triangle::new(a, b, c);
    let rng = Rng::new(7, 5);
    for i in 0..10_000u32 {
        let ray = ray_from(&rng, i, (-1.0, 1.0));
        let m = mesh.intersect(&ray).map(|h| h.hit.t);
        let t = tri.intersect(&ray).map(|h| h.t);
        match (m, t) {
            (None, None) => {}
            (Some(x), Some(y)) => assert!(rel_err(x, y) < 1e-10, "ray {i}: {x} vs {y}"),
            _ => panic!("hit/miss disagreement on ray {i}"),
        }
    }
}

#[test]
fn barycentric_weights_map_to_vertices_and_shading_normal_blends() {
    let (a, b, c) = (v(0.0, 0.0, 0.0), v(1.0, 0.0, 0.0), v(0.0, 1.0, 0.0));
    let (na, nb, nc) = (
        v(0.0, 0.0, 1.0),
        v(1.0, 0.0, 1.0).normalized(),
        v(0.0, 1.0, 1.0).normalized(),
    );
    let mesh = Mesh::new(
        TriangleMesh::new(vec![a, b, c], vec![[0, 1, 2]])
            .unwrap()
            .with_normals(vec![na, nb, nc])
            .unwrap(),
    );
    // Point with barycentric weights (0.5, 0.3, 0.2) for (a, b, c): = 0.5 a + 0.3 b + 0.2 c.
    let target = a * 0.5 + b * 0.3 + c * 0.2;
    let ray = Ray::new(target + v(0.0, 0.0, 2.0), v(0.0, 0.0, -1.0));
    let hit = mesh.intersect(&ray).expect("hit");
    assert!((hit.hit.point - target).norm() < 1e-14);
    let expected = (na * 0.5 + nb * 0.3 + nc * 0.2).normalized();
    assert!((hit.shading_normal - expected).norm() < 1e-14);
    // Geometric normal is the winding normal (+z for this counter-clockwise triangle).
    assert!((hit.hit.normal - v(0.0, 0.0, 1.0)).norm() < 1e-15);
    assert!(hit.hit.front_face);
}

#[test]
fn revolve_rejects_bad_parameters() {
    assert!(icosphere(-1.0, 1).is_err());
    assert!(revolve(&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)], 2).is_err());
    assert!(
        CupSpec {
            rim_radius: 0.01,
            ..CUP
        }
        .glass_mesh()
        .is_err()
    );
}
