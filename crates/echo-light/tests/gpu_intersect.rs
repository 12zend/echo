//! Conformance of the WGSL ray–shape intersection kernel (f32) against the CPU
//! reference (`echo_light::geometry`, f64). Tests skip (and pass) when no GPU
//! adapter is available.
//!
//! Error model (used for every bound below). Let `u = 2^-24` be the binary32
//! unit roundoff and `S` the largest magnitude of any coordinate relative to the
//! batch frame (the first ray origin, i.e. the camera). Inputs are rounded once,
//! and each of the at most ~8 roundings in the kernel's dot/cross/sqrt chain adds
//! at most `u` times a quantity of size `S`. So every intermediate has absolute
//! error `<= K u S` with `K = 8`, and that is the metre margin `delta` below.
//! A decision (hit/miss, which shape wins, which side of an edge) can only flip
//! when the CPU f64 margin of that decision is `<= delta`. A mismatch whose margin
//! is above `delta` is a bug ("bulk").
//!
//! Terms: PH-30-037, PH-08-002

#![cfg(feature = "gpu")]

use std::collections::BTreeMap;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_light::geometry::{Plane, Ray, Scene, Shape, Sphere, Triangle, uniform_sphere_direction};
use echo_light::gpu::{GpuContext, GpuHit};

/// Binary32 unit roundoff, `2^-24`.
const U32_ROUNDOFF: f64 = 1.0 / 16_777_216.0;
/// Error-model constant `K` (see the module comment).
const K: f64 = 8.0;
const N_RAYS: u32 = 100_000;
const N_SHAPES: u32 = 8;
const SEED: u64 = 0x54_0054;

fn context_or_skip(test: &str) -> Option<GpuContext> {
    let ctx = GpuContext::new();
    if ctx.is_none() {
        eprintln!("skipped {test}: no GPU adapter available");
    }
    ctx
}

/// Uniform in `[0, 1)` from the counter-based RNG; `a` is the item, `b` the dimension.
fn u(rng: &Rng, a: u32, b: u32) -> f64 {
    rng.uniform_f64(a, 1, b)
}

/// Point in a cube of side 10 m centred on `offset`.
fn point_in_box(rng: &Rng, item: u32, dim: u32, offset: Vec3<f64>) -> Vec3<f64> {
    let p = |k: u32| (u(rng, item, dim + k) - 0.5) * 10.0;
    offset + Vec3::new(p(0), p(1), p(2))
}

/// A mixed scene of spheres, planes and triangles around `offset` (metres).
fn make_shapes(rng: &Rng, offset: Vec3<f64>) -> Vec<Shape> {
    (0..N_SHAPES)
        .map(|i| match i % 4 {
            0 | 1 => {
                let c = point_in_box(rng, i, 0, offset);
                let r = 0.5 + 1.5 * u(rng, i, 3);
                Shape::Sphere(Sphere::new(c, r))
            }
            2 => {
                // Background plane 30 m from the camera, so the 10 m box stays visible.
                let n = uniform_sphere_direction(u(rng, i, 3), u(rng, i, 4));
                Shape::Plane(Plane::new(offset + n * 30.0, n))
            }
            _ => {
                let v0 = point_in_box(rng, i, 0, offset);
                let v1 = point_in_box(rng, i, 3, offset);
                let v2 = point_in_box(rng, i, 6, offset);
                Shape::Triangle(Triangle::new(v0, v1, v2))
            }
        })
        .collect()
}

/// Rays from one camera (`offset`) in uniformly random directions.
fn make_rays(rng: &Rng, origin: Vec3<f64>) -> Vec<Ray> {
    (0..N_RAYS)
        .map(|i| {
            let dir = uniform_sphere_direction(rng.uniform_f64(i, 2, 0), rng.uniform_f64(i, 2, 1));
            Ray::new(origin, dir)
        })
        .collect()
}

/// CPU reference, same nearest-hit rule as `Scene::intersect` but also returning
/// the index of the winning shape. Returns `(t, normal, index)`.
fn cpu_nearest(ray: &Ray, shapes: &[Shape]) -> Option<(f64, Vec3<f64>, usize)> {
    let mut query = *ray;
    let mut best = None;
    for (i, s) in shapes.iter().enumerate() {
        if let Some(h) = s.intersect(&query) {
            query.t_max = h.t;
            best = Some((h.t, h.normal, i));
        }
    }
    best
}

/// Metre margin of the hit/miss decision of one shape for this ray (CPU f64),
/// together with the label of the decision that is closest to flipping.
fn shape_margin(shape: &Shape, ray: &Ray) -> (f64, &'static str) {
    let o = ray.origin;
    let d = ray.dir;
    match *shape {
        Shape::Sphere(s) => {
            let oc = o - s.center;
            let b = oc.dot(d);
            let perp = (oc - d * b).norm();
            let tangent = (perp - s.radius).abs();
            let on_surface = (oc.norm() - s.radius).abs();
            if tangent <= on_surface {
                (tangent, "sphere-tangent")
            } else {
                (on_surface, "sphere-origin-on-surface")
            }
        }
        Shape::Plane(p) => {
            let num = ((p.point - o).dot(p.normal)).abs();
            let par = d.dot(p.normal).abs() * (p.point - o).norm();
            if num <= par {
                (num, "plane-origin-on-plane")
            } else {
                (par, "plane-parallel")
            }
        }
        Shape::Cylinder(_) | Shape::Annulus(_) | Shape::Torus(_) => {
            unreachable!("GPU test scenes use only sphere, plane and triangle")
        }
        Shape::Triangle(tr) => {
            let [a, b, c] = tr.v;
            let n = (b - a).cross(c - a).normalized();
            let num = ((a - o).dot(n)).abs();
            let den = d.dot(n);
            let par = den.abs() * (a - o).norm();
            let mut best = (num, "tri-origin-on-plane");
            if par < best.0 {
                best = (par, "tri-parallel");
            }
            if den != 0.0 {
                let t = (a - o).dot(n) / den;
                let p = o + d * t;
                for (x, y) in [(a, b), (b, c), (c, a)] {
                    let edge = y - x;
                    let s = (edge.cross(p - x).dot(n) / edge.norm()).abs();
                    if s < best.0 {
                        best = (s, "tri-edge");
                    }
                }
            }
            best
        }
    }
}

/// Gap between the two nearest independent shape hits (metres), if there are two.
fn tie_gap(ray: &Ray, shapes: &[Shape]) -> Option<f64> {
    let mut ts: Vec<f64> = shapes
        .iter()
        .filter_map(|s| s.intersect(ray))
        .map(|h| h.t)
        .collect();
    if ts.len() < 2 {
        return None;
    }
    ts.sort_by(f64::total_cmp);
    Some(ts[1] - ts[0])
}

/// Largest absolute coordinate of the scene relative to `frame` (the `S` of the error model).
fn scene_scale(shapes: &[Shape], frame: Vec3<f64>) -> f64 {
    let mut s: f64 = 1.0;
    for sh in shapes {
        let pts: Vec<Vec3<f64>> = match *sh {
            Shape::Sphere(x) => {
                s = s.max(x.radius);
                vec![x.center]
            }
            Shape::Plane(x) => vec![x.point],
            Shape::Cylinder(_) | Shape::Annulus(_) | Shape::Torus(_) => {
                unreachable!("GPU test scenes use only sphere, plane and triangle")
            }
            Shape::Triangle(x) => x.v.to_vec(),
        };
        for p in pts {
            s = s.max((p - frame).norm());
        }
    }
    s
}

/// Outcome of comparing a GPU batch with the CPU reference.
#[derive(Default, Debug)]
struct Report {
    both_hit_same: usize,
    both_miss: usize,
    /// Matched hits per shape kind, `[sphere, plane, triangle]`.
    hits_by_kind: [usize; 3],
    /// Object or hit/miss mismatches whose CPU margin is within `delta`, by label.
    edge: BTreeMap<&'static str, usize>,
    /// Mismatches whose CPU margin exceeds `delta`. Must be zero.
    bulk: usize,
    /// Matched hits where `|dt|` exceeds the analytic bound.
    t_over_bound: usize,
    /// Matched hits where `|dn|` exceeds the analytic bound.
    n_over_bound: usize,
    /// Largest `|dt| / t` over matched hits with `t > 0`.
    max_rel_t: f64,
    /// Largest `|dt| / bound_t` over matched hits (must stay `<= 1`).
    max_t_ratio: f64,
    /// Largest `|dn|` over matched hits.
    max_normal: f64,
    /// Largest `|dn| / bound_n` over matched hits (must stay `<= 1`).
    max_n_ratio: f64,
    /// Metre margin `delta` of the batch.
    delta: f64,
}

fn compare(rays: &[Ray], shapes: &[Shape], frame: Vec3<f64>, gpu: &[GpuHit]) -> Report {
    assert_eq!(gpu.len(), rays.len());
    let s = scene_scale(shapes, frame);
    let delta = K * U32_ROUNDOFF * s;
    let mut rep = Report {
        delta,
        ..Default::default()
    };
    for (ray, g) in rays.iter().zip(gpu) {
        let cpu = cpu_nearest(ray, shapes);
        let cpu_idx = cpu.map(|c| c.2);
        let gpu_idx = g.is_hit().then_some(g.object as usize);
        if cpu_idx != gpu_idx {
            // Mismatch: the decision is ill-conditioned only if some decision
            // involved has a margin within delta (or two hits tie within delta).
            let mut margin = f64::INFINITY;
            let mut label = "";
            let mut consider = |m: f64, l: &'static str| {
                if m < margin {
                    margin = m;
                    label = l;
                }
            };
            for idx in [cpu_idx, gpu_idx].into_iter().flatten() {
                let (m, l) = shape_margin(&shapes[idx], ray);
                consider(m, l);
            }
            if let Some(gap) = tie_gap(ray, shapes) {
                consider(gap, "tie");
            }
            if margin <= delta {
                *rep.edge.entry(label).or_default() += 1;
            } else {
                rep.bulk += 1;
            }
            continue;
        }
        let Some((t_cpu, n_cpu, idx)) = cpu else {
            rep.both_miss += 1;
            continue;
        };
        rep.both_hit_same += 1;
        rep.hits_by_kind[match shapes[idx] {
            Shape::Sphere(_) => 0,
            Shape::Plane(_) => 1,
            Shape::Cylinder(_) | Shape::Annulus(_) | Shape::Torus(_) => {
                unreachable!("GPU test scenes use only sphere, plane and triangle")
            }
            Shape::Triangle(_) => 2,
        }] += 1;
        let t_gpu = f64::from(g.t);
        let n_gpu = Vec3::new(
            f64::from(g.normal[0]),
            f64::from(g.normal[1]),
            f64::from(g.normal[2]),
        );
        // First-order sensitivity: a origin shift of delta or a direction error
        // eps changes t by (delta + |t| u K) / |cos|, with cos the incidence cosine.
        let cos = n_cpu.dot(ray.dir).abs();
        let bound_t = (delta + t_cpu.abs() * K * U32_ROUNDOFF) / cos;
        let dt = (t_gpu - t_cpu).abs();
        rep.max_t_ratio = rep.max_t_ratio.max(dt / bound_t);
        if dt > bound_t {
            rep.t_over_bound += 1;
        }
        if t_cpu > 0.0 {
            rep.max_rel_t = rep.max_rel_t.max(dt / t_cpu);
        }
        let (bound_n, dn) = match shapes[idx] {
            Shape::Sphere(x) => (
                (bound_t + 2.0 * delta) / x.radius + K * U32_ROUNDOFF,
                (n_gpu - n_cpu).norm(),
            ),
            Shape::Plane(_) => (K * U32_ROUNDOFF, (n_gpu - n_cpu).norm()),
            Shape::Cylinder(_) | Shape::Annulus(_) | Shape::Torus(_) => {
                unreachable!("GPU test scenes use only sphere, plane and triangle")
            }
            Shape::Triangle(tr) => {
                let [a, b, c] = tr.v;
                let (e1, e2) = (b - a, c - a);
                let cross = e1.cross(e2).norm();
                let b_n = K * U32_ROUNDOFF * s * (e1.norm() + e2.norm()) / cross + K * U32_ROUNDOFF;
                (b_n, (n_gpu - n_cpu).norm())
            }
        };
        rep.max_normal = rep.max_normal.max(dn);
        rep.max_n_ratio = rep.max_n_ratio.max(dn / bound_n);
        if dn > bound_n {
            rep.n_over_bound += 1;
        }
    }
    rep
}

fn print_report(name: &str, rep: &Report) {
    eprintln!("[{name}] {rep:#?}");
}

fn assert_conformant(name: &str, rep: &Report) {
    print_report(name, rep);
    assert!(rep.delta > 0.0);
    assert_eq!(rep.bulk, 0, "[{name}] mismatches above the error margin");
    assert_eq!(rep.t_over_bound, 0, "[{name}] t outside analytic bound");
    assert_eq!(
        rep.n_over_bound, 0,
        "[{name}] normal outside analytic bound"
    );
}

/// Batch run with the production entry point (frame = camera origin).
#[test]
fn random_rays_agree_with_cpu_reference() {
    let Some(ctx) = context_or_skip("random_rays_agree_with_cpu_reference") else {
        return;
    };
    let rng = Rng::new(SEED, 0);
    let camera = Vec3::zero();
    let shapes = make_shapes(&rng, camera);
    let rays = make_rays(&rng, camera);
    let gpu = ctx.intersect_batch(&rays, &shapes);
    let rep = compare(&rays, &shapes, camera, &gpu);
    assert_conformant("near", &rep);
    assert!(rep.both_hit_same > 0, "no hits in the test scene");
}

/// Same comparison with the whole scene and camera 10^6 m away from the world origin.
#[test]
fn far_scene_has_the_same_error_as_near_scene() {
    let Some(ctx) = context_or_skip("far_scene_has_the_same_error_as_near_scene") else {
        return;
    };
    let rng = Rng::new(SEED, 0);
    let camera = Vec3::new(1.0e6, -2.0e6, 5.0e5);
    let shapes = make_shapes(&rng, camera);
    let rays = make_rays(&rng, camera);
    let gpu = ctx.intersect_batch(&rays, &shapes);
    let rep = compare(&rays, &shapes, camera, &gpu);
    assert_conformant("far", &rep);
}

/// Control: the same far scene with the frame fixed at the world origin, i.e.
/// absolute f32 coordinates. The error must be much larger, which shows that
/// the camera-relative frame is what keeps the far scene accurate.
#[test]
fn absolute_frame_control_is_much_worse_on_far_scene() {
    let Some(ctx) = context_or_skip("absolute_frame_control_is_much_worse_on_far_scene") else {
        return;
    };
    let rng = Rng::new(SEED, 0);
    let camera = Vec3::new(1.0e6, -2.0e6, 5.0e5);
    let shapes = make_shapes(&rng, camera);
    let rays = make_rays(&rng, camera);
    let relative = ctx.intersect_batch(&rays, &shapes);
    let absolute = ctx.intersect_batch_in_frame(Vec3::zero(), &rays, &shapes);
    let rel = compare(&rays, &shapes, camera, &relative);
    let abs = compare(&rays, &shapes, camera, &absolute);
    eprintln!(
        "[control] max_rel_t relative={:.3e} absolute={:.3e}",
        rel.max_rel_t, abs.max_rel_t
    );
    eprintln!(
        "[control] t_over_bound relative={} absolute={}; max_t_ratio relative={:.3} absolute={:.3}",
        rel.t_over_bound, abs.t_over_bound, rel.max_t_ratio, abs.max_t_ratio
    );
    assert!(abs.max_rel_t > 10.0 * rel.max_rel_t);
    assert!(
        abs.t_over_bound > 0,
        "absolute frame should break the analytic bound"
    );
}

#[test]
fn empty_inputs() {
    let Some(ctx) = context_or_skip("empty_inputs") else {
        return;
    };
    let rng = Rng::new(SEED, 0);
    let shapes = make_shapes(&rng, Vec3::zero());
    assert!(ctx.intersect_batch(&[], &shapes).is_empty());
    let rays = make_rays(&rng, Vec3::zero());
    let none = ctx.intersect_batch(&rays[..4], &[]);
    assert!(none.iter().all(|h| !h.is_hit()));
}

/// Sanity check of the CPU reference itself: `cpu_nearest` must agree with `Scene`.
#[test]
fn cpu_reference_matches_scene_type() {
    let rng = Rng::new(SEED, 0);
    let shapes = make_shapes(&rng, Vec3::zero());
    let mut scene = Scene::new();
    for s in &shapes {
        scene.push(*s);
    }
    for ray in make_rays(&rng, Vec3::zero()).iter().take(1000) {
        let a = scene.intersect(ray).map(|h| h.t);
        let b = cpu_nearest(ray, &shapes).map(|c| c.0);
        assert_eq!(a, b);
    }
}

/// Exact ties: coincident shapes give the same `t`. `Scene` lets the later shape win
/// (the interval is closed), and the GPU must agree. Random rays never produce exact
/// ties, so this case is checked explicitly.
#[test]
fn exact_ties_resolve_like_cpu_scene() {
    let Some(ctx) = context_or_skip("exact_ties_resolve_like_cpu_scene") else {
        return;
    };
    let c = Vec3::new(0.0, 0.0, 10.0);
    let v0 = Vec3::new(-1.0, -1.0, 5.0);
    let v1 = Vec3::new(1.0, -1.0, 5.0);
    let v2 = Vec3::new(0.0, 1.0, 5.0);
    let shapes = [
        Shape::Sphere(Sphere::new(c, 2.0)),
        Shape::Sphere(Sphere::new(c, 2.0)),
        Shape::Triangle(Triangle::new(v0, v1, v2)),
        Shape::Triangle(Triangle::new(v0, v1, v2)),
    ];
    let origin = Vec3::zero();
    // Along +z the two triangles tie at t = 5 and the two spheres at t = 8.
    // The triangles are nearer, so the later triangle (index 3) must win.
    let rays = [
        Ray::new(origin, Vec3::new(0.0, 0.0, 1.0)),
        Ray::new(origin, Vec3::new(0.0, 0.0, 1.0)),
    ];
    let gpu = ctx.intersect_batch(&rays, &shapes);
    for (ray, g) in rays.iter().zip(&gpu) {
        let cpu = cpu_nearest(ray, &shapes).map(|c| c.2 as u32);
        let got = g.is_hit().then_some(g.object);
        assert_eq!(got, cpu, "tie resolution differs from CPU Scene");
    }
    assert_eq!(gpu[0].object, 3, "later triangle must win the exact tie");
}
