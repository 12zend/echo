//! Tests for the exact curved surfaces of a glass cup (T-0069, PH-08-002).
//!
//! References are independent of the implementation. Intersections are checked against the
//! implicit equations of the primitives, solved by a sign scan with bisection. Volumes are
//! checked against the Pappus formula `V = 2 pi ∫∫ r dA` of the profile, and against a Monte
//! Carlo integral of chord lengths. Crossing parity is checked with point-membership tests
//! written from the cup dimensions, not from the face list.

use std::f64::consts::{PI, TAU};

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_light::geometry::{
    Annulus, CupRegion, CupSpec, CupSurfaces, Cylinder, Orientation, Ray, Shape, Torus,
    uniform_sphere_direction,
};

const SEED: u64 = 0x69_0069;
/// Agreement required between the analytic and the scanned roots (metres).
const ROOT_TOL: f64 = 1e-9;
/// Grid steps of the reference scan along the ray.
const SCAN_STEPS: usize = 800;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn uni(rng: &Rng, item: u32, dim: u32) -> f64 {
    rng.uniform_f64(item, 1, dim)
}

/// Orthonormal basis `(e1, e2)` perpendicular to the unit `axis`.
fn basis(axis: Vec3<f64>) -> (Vec3<f64>, Vec3<f64>) {
    let helper = if axis.x.abs() < 0.9 {
        v(1.0, 0.0, 0.0)
    } else {
        v(0.0, 1.0, 0.0)
    };
    let e1 = axis.cross(helper).normalized();
    let e2 = axis.cross(e1);
    (e1, e2)
}

/// Mean and standard error of the mean.
fn mean_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

// ---------------------------------------------------------------------------
// Independent reference: implicit functions and a sign scan.
// ---------------------------------------------------------------------------

/// A primitive with its implicit function `g` (zero on the full surface), the admissible part
/// of the surface, and the analytic gradient (outward for the `Outward` orientation).
#[derive(Clone, Copy)]
enum Case {
    Cylinder {
        base: Vec3<f64>,
        axis: Vec3<f64>,
        radius: f64,
        height: f64,
        inward: bool,
    },
    Annulus {
        center: Vec3<f64>,
        normal: Vec3<f64>,
        r0: f64,
        r1: f64,
    },
    Torus {
        center: Vec3<f64>,
        axis: Vec3<f64>,
        major: f64,
        minor: f64,
        phi: (f64, f64),
        inward: bool,
    },
}

impl Case {
    /// Characteristic length of the primitive, used to scale rays and tolerances.
    fn scale(&self) -> f64 {
        match *self {
            Case::Cylinder { radius, height, .. } => radius.max(height),
            Case::Annulus { r1, .. } => r1,
            Case::Torus { major, minor, .. } => major + minor,
        }
    }

    fn shape(&self) -> Shape {
        match *self {
            Case::Cylinder {
                base,
                axis,
                radius,
                height,
                inward,
            } => Shape::Cylinder(Cylinder::new(
                base,
                axis,
                radius,
                height,
                if inward {
                    Orientation::Inward
                } else {
                    Orientation::Outward
                },
            )),
            Case::Annulus {
                center,
                normal,
                r0,
                r1,
            } => Shape::Annulus(Annulus::new(center, normal, r0, r1)),
            Case::Torus {
                center,
                axis,
                major,
                minor,
                phi,
                inward,
            } => Shape::Torus(Torus::new(
                center,
                axis,
                major,
                minor,
                phi,
                if inward {
                    Orientation::Inward
                } else {
                    Orientation::Outward
                },
            )),
        }
    }

    /// Implicit function: zero on the infinite primitive, `|g|` is the distance in metres.
    fn g(&self, p: Vec3<f64>) -> f64 {
        match *self {
            Case::Cylinder {
                base, axis, radius, ..
            } => {
                let rel = p - base;
                let z = rel.dot(axis);
                (rel - axis * z).norm() - radius
            }
            Case::Annulus { center, normal, .. } => (p - center).dot(normal),
            Case::Torus {
                center,
                axis,
                major,
                minor,
                ..
            } => {
                let rel = p - center;
                let z = rel.dot(axis);
                let rho = (rel - axis * z).norm();
                ((rho - major).powi(2) + z * z).sqrt() - minor
            }
        }
    }

    /// Whether a point of the infinite primitive belongs to the finite, admissible surface.
    fn admissible(&self, p: Vec3<f64>) -> bool {
        match *self {
            Case::Cylinder {
                base, axis, height, ..
            } => {
                let z = (p - base).dot(axis);
                (0.0..=height).contains(&z)
            }
            Case::Annulus {
                center,
                normal,
                r0,
                r1,
            } => {
                let rel = p - center;
                let rho = (rel - normal * rel.dot(normal)).norm();
                rho >= r0 && rho <= r1
            }
            Case::Torus {
                center,
                axis,
                major,
                phi,
                ..
            } => {
                let rel = p - center;
                let z = rel.dot(axis);
                let rho = (rel - axis * z).norm();
                let mut angle = z.atan2(rho - major);
                if angle < 0.0 {
                    angle += TAU;
                }
                angle >= phi.0 && angle <= phi.1
            }
        }
    }

    /// Outward normal from the gradient of `g`, flipped for the inward orientation.
    fn reference_normal(&self, p: Vec3<f64>) -> Vec3<f64> {
        match *self {
            Case::Cylinder {
                base, axis, inward, ..
            } => {
                let rel = p - base;
                let z = rel.dot(axis);
                let n = (rel - axis * z).normalized();
                if inward { -n } else { n }
            }
            Case::Annulus { normal, .. } => normal,
            Case::Torus {
                center,
                axis,
                major,
                minor,
                inward,
                ..
            } => {
                let rel = p - center;
                let z = rel.dot(axis);
                let radial = rel - axis * z;
                let rho = radial.norm();
                let rho_hat = radial * (1.0 / rho);
                // grad g = ((rho - R) rho_hat + z a) / r
                let grad = (rho_hat * (rho - major) + axis * z) * (1.0 / minor);
                let n = grad.normalized();
                if inward { -n } else { n }
            }
        }
    }
}

/// Reference nearest hit: sign changes of `g` on a grid over `[0, t_end]`, each bracket
/// bisected to machine precision, keeping only admissible roots. Returns `(t, normal)` of the
/// nearest, plus the smallest `|g|` seen on the grid (small means a near-tangent ray).
fn reference_nearest(case: &Case, ray: &Ray, t_end: f64) -> (Option<(f64, Vec3<f64>)>, f64) {
    let at = |t: f64| ray.origin + ray.dir * t;
    let dt = t_end / SCAN_STEPS as f64;
    let mut t0 = 0.0;
    let mut g0 = case.g(at(0.0));
    let mut min_abs = g0.abs();
    let mut nearest = None;
    for k in 1..=SCAN_STEPS {
        let t1 = k as f64 * dt;
        let g1 = case.g(at(t1));
        min_abs = min_abs.min(g1.abs());
        if (g0 < 0.0) != (g1 < 0.0) {
            let (mut a, mut b, mut ga) = (t0, t1, g0);
            for _ in 0..200 {
                let m = 0.5 * (a + b);
                let gm = case.g(at(m));
                if (gm < 0.0) == (ga < 0.0) {
                    a = m;
                    ga = gm;
                } else {
                    b = m;
                }
            }
            let t = 0.5 * (a + b);
            let p = at(t);
            if case.admissible(p) && nearest.is_none() {
                nearest = Some((t, case.reference_normal(p)));
            }
        }
        t0 = t1;
        g0 = g1;
    }
    (nearest, min_abs)
}

/// Random ray for the shape: half from random origins, half grazing the surface.
fn make_ray(rng: &Rng, case: &Case, i: u32) -> Ray {
    let c = match *case {
        Case::Cylinder { base, .. } => base,
        Case::Annulus { center, .. } => center,
        Case::Torus { center, .. } => center,
    };
    let s = case.scale();
    if i % 2 == 0 {
        let o = c + v(
            (2.0 * uni(rng, i, 0) - 1.0) * 2.0 * s,
            (2.0 * uni(rng, i, 1) - 1.0) * 2.0 * s,
            (2.0 * uni(rng, i, 2) - 1.0) * 2.0 * s,
        );
        let dir = uniform_sphere_direction(uni(rng, i, 3), uni(rng, i, 4));
        return Ray::new(o, dir);
    }
    // Grazing: a surface point P with tangent T, aimed at P with a tiny tilt eps.
    let (p, n, tangent) = surface_point(case, uni(rng, i, 5), uni(rng, i, 6));
    let eps = [1e-7, 1e-5, 1e-3][(uni(rng, i, 7) * 3.0) as usize % 3];
    let sign = if uni(rng, i, 8) < 0.5 { -1.0 } else { 1.0 };
    let dir = (tangent + n * (sign * eps)).normalized();
    let len = s * (0.5 + 1.5 * uni(rng, i, 9));
    Ray::new(p - dir * len, dir)
}

/// A point on the surface with outward normal `n` and an in-surface tangent `t`.
fn surface_point(case: &Case, u1: f64, u2: f64) -> (Vec3<f64>, Vec3<f64>, Vec3<f64>) {
    let theta = TAU * u2;
    match *case {
        Case::Cylinder {
            base,
            axis,
            radius,
            height,
            ..
        } => {
            let (e1, e2) = basis(axis);
            let n = e1 * theta.cos() + e2 * theta.sin();
            let t = e1 * (-theta.sin()) + e2 * theta.cos();
            let p = base + axis * (height * u1) + n * radius;
            (p, n, t)
        }
        Case::Annulus {
            center,
            normal,
            r0,
            r1,
        } => {
            let (e1, e2) = basis(normal);
            let rho = r0 + (r1 - r0) * u1;
            let radial = e1 * theta.cos() + e2 * theta.sin();
            let t = e1 * (-theta.sin()) + e2 * theta.cos();
            (center + radial * rho, normal, t)
        }
        Case::Torus {
            center,
            axis,
            major,
            minor,
            ..
        } => {
            let (e1, e2) = basis(axis);
            let phi = TAU * u1;
            let u = e1 * theta.cos() + e2 * theta.sin();
            let t = e1 * (-theta.sin()) + e2 * theta.cos();
            let n = u * phi.cos() + axis * phi.sin();
            let p = center + u * (major + minor * phi.cos()) + axis * (minor * phi.sin());
            (p, n, t)
        }
    }
}

/// Reference point of a case, used for the conditioning estimate of the root.
fn centre(case: &Case) -> Vec3<f64> {
    match *case {
        Case::Cylinder { base, .. } => base,
        Case::Annulus { center, .. } | Case::Torus { center, .. } => center,
    }
}

/// Tolerance on `t` for one ray. A root carries rounding error of about
/// `eps * (|origin - centre| + t) / |cos|`, where `cos` is the incidence cosine, so
/// grazing rays get a larger allowance. The floor is `ROOT_TOL` (1e-9 m). The factor 8
/// is the same error model as the GPU conformance test.
fn root_tolerance(case: &Case, ray: &Ray, t: f64, normal: Vec3<f64>) -> f64 {
    let cos = normal.dot(ray.dir).abs();
    let scale = (ray.origin - centre(case)).norm() + t.abs();
    let eps = f64::EPSILON;
    ROOT_TOL.max(8.0 * eps * scale / cos)
}

/// Compares the analytic nearest hit with the reference for `n` random rays.
/// Returns `(matched, both_miss, unresolved, failures, max_dt, max_dn)`.
fn compare_case(case: &Case, rng: &Rng, n: u32) -> (usize, usize, usize, usize, f64, f64) {
    let shape = case.shape();
    let s = case.scale();
    let t_end = 8.0 * s;
    let (mut matched, mut both_miss, mut unresolved, mut failures) = (0, 0, 0, 0);
    let (mut max_dt, mut max_dn): (f64, f64) = (0.0, 0.0);
    for i in 0..n {
        let ray = make_ray(rng, case, i);
        let ours = shape.intersect(&ray);
        let (reference, min_abs) = reference_nearest(case, &ray, t_end);
        match (ours, reference) {
            (None, None) => both_miss += 1,
            (Some(h), Some((t, n_ref)))
                if (h.t - t).abs() <= root_tolerance(case, &ray, t, n_ref) =>
            {
                matched += 1;
                max_dt = max_dt.max((h.t - t).abs());
                let dn = (h.normal - n_ref).norm();
                max_dn = max_dn.max(dn);
                if dn > ROOT_TOL.max(8.0 * f64::EPSILON / n_ref.dot(ray.dir).abs()) {
                    failures += 1;
                }
            }
            (ours_opt, ref_opt) => {
                // The scan brackets a root only if its chord spans a grid step, so it can miss a
                // grazing pair. That is excused only when the analytic hit is a genuine point of the
                // admissible surface and the scan found no earlier root that the analytic code missed.
                let ours_t = ours_opt.map(|h| h.t);
                // A missed root is excused only for a grazing ray whose closest approach to the
                // surface is below the resolution of the scan, so the root sits at rounding level.
                let tangent = min_abs <= 1e-6 * s;
                let missed = match (ours_t, ref_opt.map(|r| r.0)) {
                    (None, Some(_)) => !(i % 2 == 1 && tangent),
                    (Some(to), Some(tr)) => tr < to - ROOT_TOL,
                    _ => false,
                };
                let genuine = ours_opt
                    .is_none_or(|h| case.g(h.point).abs() <= 1e-9 * s && case.admissible(h.point));
                if missed || !genuine || i % 2 == 0 {
                    failures += 1;
                } else {
                    unresolved += 1;
                }
            }
        }
    }
    (matched, both_miss, unresolved, failures, max_dt, max_dn)
}

#[test]
fn cylinder_matches_independent_scan() {
    let rng = Rng::new(SEED, 0);
    let axis = v(0.3, -0.5, 0.8).normalized();
    for inward in [false, true] {
        let case = Case::Cylinder {
            base: v(0.2, -0.1, 0.3),
            axis,
            radius: 0.5,
            height: 1.2,
            inward,
        };
        let (m, miss, amb, fail, dt, dn) = compare_case(&case, &rng, 100_000);
        eprintln!(
            "[cylinder inward={inward}] matched={m} miss={miss} unresolved={amb} fail={fail} max|dt|={dt:.3e} max|dn|={dn:.3e}"
        );
        assert_eq!(fail, 0, "cylinder disagrees with the scan");
        assert!(m > 1_000, "too few matched hits: {m}");
    }
}

#[test]
fn annulus_matches_independent_scan() {
    let rng = Rng::new(SEED + 1, 0);
    let case = Case::Annulus {
        center: v(0.1, 0.2, -0.3),
        normal: v(0.3, -0.5, 0.8).normalized(),
        r0: 0.2,
        r1: 0.7,
    };
    let (m, miss, amb, fail, dt, dn) = compare_case(&case, &rng, 100_000);
    eprintln!(
        "[annulus] matched={m} miss={miss} unresolved={amb} fail={fail} max|dt|={dt:.3e} max|dn|={dn:.3e}"
    );
    assert_eq!(fail, 0, "annulus disagrees with the scan");
    assert!(m > 10_000, "too few matched hits: {m}");
}

#[test]
fn torus_segment_matches_independent_scan() {
    let rng = Rng::new(SEED + 2, 0);
    let axis = v(0.3, -0.5, 0.8).normalized();
    for (phi, inward) in [
        ((0.3, 2.5), false),
        ((PI / 2.0, PI), true),
        ((0.0, TAU), false),
    ] {
        let case = Case::Torus {
            center: v(-0.2, 0.1, 0.4),
            axis,
            major: 0.6,
            minor: 0.15,
            phi,
            inward,
        };
        let (m, miss, amb, fail, dt, dn) = compare_case(&case, &rng, 100_000);
        eprintln!(
            "[torus phi={phi:?} inward={inward}] matched={m} miss={miss} unresolved={amb} fail={fail} max|dt|={dt:.3e} max|dn|={dn:.3e}"
        );
        assert_eq!(fail, 0, "torus disagrees with the scan");
        assert!(m > 1_000, "too few matched hits: {m}");
    }
}

/// Two simple, exact checks on the sign convention and the hit side.
#[test]
fn normals_are_outward_and_front_face_tells_the_arrival_side() {
    // Cylinder of radius 1 about z. From the axis, the ray leaves through the side at +x.
    let cyl = Shape::Cylinder(Cylinder::new(
        v(0.0, 0.0, 0.0),
        v(0.0, 0.0, 1.0),
        1.0,
        2.0,
        Orientation::Outward,
    ));
    let inside = Ray::new(v(0.0, 0.0, 1.0), v(1.0, 0.0, 0.0));
    let h = cyl.intersect(&inside).expect("exit hit");
    assert!((h.t - 1.0).abs() < 1e-15);
    assert!((h.normal - v(1.0, 0.0, 0.0)).norm() < 1e-15);
    assert!(
        !h.front_face,
        "ray leaves the solid through its outward side"
    );
    let outside = Ray::new(v(3.0, 0.0, 1.0), v(-1.0, 0.0, 0.0));
    let h = cyl.intersect(&outside).expect("entry hit");
    assert!((h.t - 2.0).abs() < 1e-15);
    assert!(h.front_face, "ray arrives from the outward side");
    // Inward orientation flips the normal but keeps the same hit.
    let inward = Shape::Cylinder(Cylinder::new(
        v(0.0, 0.0, 0.0),
        v(0.0, 0.0, 1.0),
        1.0,
        2.0,
        Orientation::Inward,
    ));
    let h = inward.intersect(&outside).expect("entry hit");
    assert!((h.normal - v(-1.0, 0.0, 0.0)).norm() < 1e-15);
    assert!(!h.front_face);
}

// ---------------------------------------------------------------------------
// The cup.
// ---------------------------------------------------------------------------

/// Cup dimensions for the tests (fixtures, not measured values).
#[derive(Clone, Copy)]
struct Cup {
    ro: f64,
    ri: f64,
    h: f64,
    t: f64,
    rho: f64,
    fill: Option<f64>,
}

impl Cup {
    fn spec(&self) -> CupSpec {
        CupSpec {
            outer_radius: self.ro,
            inner_radius: self.ri,
            height: self.h,
            bottom_thickness: self.t,
            rim_radius: self.rho,
            segments: 64,
        }
    }

    fn surfaces(&self) -> CupSurfaces {
        self.spec().surfaces(self.fill).expect("valid cup")
    }

    /// Region of a point, written from the dimensions only (independent of the faces).
    fn region_of(&self, p: Vec3<f64>) -> CupRegion {
        let r = (p.x * p.x + p.y * p.y).sqrt();
        let z = p.z;
        if r > self.ro || z < 0.0 || z > self.h {
            return CupRegion::Air;
        }
        if z <= self.t {
            return CupRegion::Glass;
        }
        if r < self.ri {
            return match self.fill {
                Some(f) if z <= f => CupRegion::Water,
                _ => CupRegion::Air,
            };
        }
        let zc = self.h - self.rho;
        let rho2 = self.rho * self.rho;
        // Removed corner regions: outside the rounding arc, beside the corner point.
        let co = self.ro - self.rho;
        if z > zc && r > co && (r - co).powi(2) + (z - zc).powi(2) > rho2 {
            return CupRegion::Air;
        }
        let ci = self.ri + self.rho;
        if z > zc && r < ci && (r - ci).powi(2) + (z - zc).powi(2) > rho2 {
            return CupRegion::Air;
        }
        CupRegion::Glass
    }

    /// Pappus: `V = 2 pi ∫∫ r dA` over the glass profile, with the two rounded corners
    /// removed from the rectangles. Each corner is a square minus a quarter disc.
    fn glass_volume_closed_form(&self) -> f64 {
        let (ro, ri, h, t, rho) = (self.ro, self.ri, self.h, self.t, self.rho);
        let co = ro - rho;
        let ci = ri + rho;
        let bottom = 0.5 * ro * ro * t;
        let wall = 0.5 * (ro * ro - ri * ri) * (h - t);
        // ∫∫ r over the quarter disc centred at r = c is c * pi rho^2 / 4 +- rho^3 / 3.
        let outer_corner =
            0.5 * (ro * ro - co * co) * rho - (co * PI * rho * rho / 4.0 + rho.powi(3) / 3.0);
        let inner_corner =
            0.5 * (ci * ci - ri * ri) * rho - (ci * PI * rho * rho / 4.0 - rho.powi(3) / 3.0);
        2.0 * PI * (bottom + wall - outer_corner - inner_corner)
    }
}

/// Physical crossings of a set of faces along the ray, as sorted ray parameters.
///
/// Each face is queried for its roots one at a time: after a root, the next query starts just
/// past it. The origin is never moved, so no offset can push the ray off a seam.
///
/// Two faces that share a seam both report a crossing at a seam point, so one physical crossing
/// can appear twice. Roots that coincide (within 1e-9 m) and have the same `front_face` are
/// merged into one. Coincident roots with opposite `front_face` are kept, since they are a
/// real exit and re-entry, which keeps the parity.
fn all_crossings(shapes: &[Shape], origin: Vec3<f64>, dir: Vec3<f64>) -> Vec<f64> {
    let mut hits: Vec<(f64, bool)> = Vec::new();
    for shape in shapes {
        let mut t_min = 0.0;
        for _ in 0..16 {
            let ray = Ray {
                origin,
                dir,
                t_min,
                t_max: f64::INFINITY,
            };
            let Some(h) = shape.intersect(&ray) else {
                break;
            };
            hits.push((h.t, h.front_face));
            t_min = h.t + 1e-12;
        }
    }
    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, bool)> = Vec::new();
    for (t, front) in hits {
        if let Some(&(last_t, last_front)) = out.last() {
            if t - last_t <= 1e-9 && front == last_front {
                continue;
            }
        }
        out.push((t, front));
    }
    out.into_iter().map(|(t, _)| t).collect()
}

/// Points on a random seam or rim circle, with a random azimuth and a tiny jitter.
fn seam_target(cup: &Cup, rng: &Rng, i: u32) -> Vec3<f64> {
    let theta = TAU * uni(rng, i, 20);
    let jitter = 1e-9 * (2.0 * uni(rng, i, 21) - 1.0);
    let zc = cup.h - cup.rho;
    let ci = cup.ri + cup.rho;
    let co = cup.ro - cup.rho;
    let (r, z) = match (uni(rng, i, 22) * 6.0) as u32 {
        0 => (cup.ri, cup.t),
        1 => (cup.ri, zc),
        2 => (cup.ro, zc),
        3 => (co, cup.h),
        4 => (ci, cup.h),
        _ => (cup.ro, 0.0),
    };
    v(
        (r + jitter) * theta.cos(),
        (r + jitter) * theta.sin(),
        z + jitter,
    )
}

fn cup_configs() -> Vec<Cup> {
    vec![
        // Main case with water, rounded rim, flat top.
        Cup {
            ro: 0.040,
            ri: 0.036,
            h: 0.100,
            t: 0.005,
            rho: 0.0015,
            fill: Some(0.070),
        },
        // Sharp rim, no water.
        Cup {
            ro: 0.040,
            ri: 0.036,
            h: 0.100,
            t: 0.005,
            rho: 0.0,
            fill: None,
        },
        // Half-round rim: the flat top has zero width, water at the top of the wall.
        Cup {
            ro: 0.040,
            ri: 0.036,
            h: 0.100,
            t: 0.005,
            rho: 0.002,
            fill: Some(0.097),
        },
    ]
}

/// Shapes of the faces whose region on either side is `region`.
fn faces_bounding(surfaces: &CupSurfaces, region: CupRegion) -> Vec<Shape> {
    surfaces
        .faces
        .iter()
        .filter(|f| f.inside == region || f.outside == region)
        .map(|f| f.shape)
        .collect()
}

#[test]
fn cup_closed_surfaces_have_even_crossings_from_outside_and_odd_from_inside() {
    let rng = Rng::new(SEED + 3, 0);
    const N_IN: u32 = 200_000;
    for (k, cup) in cup_configs().into_iter().enumerate() {
        let n_out: u32 = if k == 0 { 1_000_000 } else { 200_000 };
        let surfaces = cup.surfaces();
        let regions: &[CupRegion] = if cup.fill.is_some() {
            &[CupRegion::Glass, CupRegion::Water]
        } else {
            &[CupRegion::Glass]
        };
        for &region in regions {
            let shapes = faces_bounding(&surfaces, region);
            let mut bad_outside = 0usize;
            let mut bad_inside = 0usize;
            let mut seam_rays = 0usize;
            for i in 0..n_out {
                // Outside origin, aimed at a seam or at a random point of the cup.
                let target = if i % 3 == 0 {
                    seam_rays += 1;
                    seam_target(&cup, &rng, i)
                } else {
                    let p = |d: u32| 2.0 * uni(&rng, i, d) - 1.0;
                    v(p(0) * cup.ro, p(1) * cup.ro, uni(&rng, i, 2) * cup.h)
                };
                let dir = uniform_sphere_direction(uni(&rng, i, 3), uni(&rng, i, 4));
                let origin = target - dir * (0.5 + 0.3 * uni(&rng, i, 5));
                let n = all_crossings(&shapes, origin, dir).len();
                if n % 2 != 0 {
                    bad_outside += 1;
                }
            }
            // Inside origin: sample a point of the region by rejection, cast in a random dir.
            let mut sampled = 0u32;
            let mut i = 0u32;
            while sampled < N_IN {
                i += 1;
                let p = v(
                    uni(&rng, i + n_out, 0) * cup.ro,
                    (2.0 * uni(&rng, i + n_out, 1) - 1.0) * cup.ro,
                    uni(&rng, i + n_out, 2) * cup.h,
                );
                if cup.region_of(p) != region {
                    continue;
                }
                let dir = uniform_sphere_direction(uni(&rng, i, 6), uni(&rng, i, 7));
                let n = all_crossings(&shapes, p, dir).len();
                if n % 2 != 1 {
                    bad_inside += 1;
                }
                sampled += 1;
            }
            eprintln!(
                "[cup {k} {region:?}] outside rays={n_out} (seam-aimed={seam_rays}) bad={bad_outside}; inside rays={sampled} bad={bad_inside}"
            );
            assert_eq!(
                bad_outside, 0,
                "cup {k} {region:?}: odd crossing from outside"
            );
            assert_eq!(
                bad_inside, 0,
                "cup {k} {region:?}: even crossing from inside"
            );
        }
    }
}

#[test]
fn cup_glass_volume_matches_pappus_closed_form() {
    let rng = Rng::new(SEED + 4, 0);
    const N: u32 = 400_000;
    for (k, cup) in cup_configs().into_iter().enumerate() {
        let surfaces = cup.surfaces();
        let shapes = faces_bounding(&surfaces, CupRegion::Glass);
        let mut chord = Vec::with_capacity(N as usize);
        for i in 0..N {
            // Vertical chords through a random point of the bounding square.
            let x = (2.0 * uni(&rng, i, 0) - 1.0) * cup.ro;
            let y = (2.0 * uni(&rng, i, 1) - 1.0) * cup.ro;
            let origin = v(x, y, -0.1 * cup.h);
            let ts = all_crossings(&shapes, origin, v(0.0, 0.0, 1.0));
            assert_eq!(ts.len() % 2, 0, "odd crossings on a vertical chord");
            let len: f64 = ts.chunks_exact(2).map(|pair| pair[1] - pair[0]).sum();
            chord.push(len);
        }
        let square = (2.0 * cup.ro).powi(2);
        let (mean, se) = mean_se(&chord);
        let volume = square * mean;
        let sigma = square * se;
        let exact = cup.glass_volume_closed_form();
        let z = (volume - exact) / sigma;
        eprintln!(
            "[cup {k}] V_mc={volume:.9e} V_exact={exact:.9e} rel_err={:.3e} rel_se={:.3e} z={z:+.2}",
            (volume - exact) / exact,
            sigma / exact
        );
        assert!(z.abs() < 5.0, "cup {k}: volume off by {z:.2} sigma");
    }
}

/// Every face's normal points into its `outside` region, and the `inside` region is behind it.
#[test]
fn face_labels_and_normals_agree_with_regions() {
    let rng = Rng::new(SEED + 5, 0);
    for (k, cup) in cup_configs().into_iter().enumerate() {
        let surfaces = cup.surfaces();
        let eps = 1e-7;
        let mut checked = 0usize;
        let mut bad = 0usize;
        for (idx, face) in surfaces.faces.iter().enumerate() {
            for i in 0..4_000u32 {
                let target = seam_target_or_random(&cup, &rng, i + 10_000 * idx as u32);
                let dir = uniform_sphere_direction(uni(&rng, i, 30), uni(&rng, i, 31));
                let origin = target - dir * 0.3;
                let ray = Ray::new(origin, dir);
                let Some(h) = face.shape.intersect(&ray) else {
                    continue;
                };
                // Skip points on a seam, where the two sides are ambiguous at this scale.
                let near_seam = surfaces.faces.iter().any(|other| {
                    let Some(oh) = other.shape.intersect(&ray) else {
                        return false;
                    };
                    !std::ptr::eq(other, face) && (oh.point - h.point).norm() < 1e-6
                });
                if near_seam {
                    continue;
                }
                checked += 1;
                let out_side = cup.region_of(h.point + h.normal * eps);
                let in_side = cup.region_of(h.point - h.normal * eps);
                if out_side != face.outside || in_side != face.inside {
                    bad += 1;
                }
            }
        }
        eprintln!("[cup {k}] face labels checked={checked} bad={bad}");
        assert!(checked > 1_000, "too few samples on cup {k}");
        assert_eq!(
            bad, 0,
            "cup {k}: face label or normal disagrees with the regions"
        );
    }
}

fn seam_target_or_random(cup: &Cup, rng: &Rng, i: u32) -> Vec3<f64> {
    if i % 2 == 0 {
        seam_target(cup, rng, i)
    } else {
        let p = |d: u32| 2.0 * uni(rng, i, d) - 1.0;
        v(p(40) * cup.ro, p(41) * cup.ro, uni(rng, i, 42) * cup.h)
    }
}

#[test]
fn cup_surfaces_reject_water_above_the_rim_and_below_the_base() {
    let cup = cup_configs()[0];
    let spec = cup.spec();
    assert!(spec.surfaces(Some(cup.t)).is_err());
    assert!(spec.surfaces(Some(cup.h - cup.rho + 1e-6)).is_err());
    assert!(spec.surfaces(Some(cup.h - cup.rho)).is_ok());
    assert!(spec.surfaces(None).is_ok());
}
