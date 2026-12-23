//! Collision detection for spheres and boxes against planes, and for box against box.
//!
//! - Sphere against plane: a contact at the lowest point of the sphere.
//! - Box against plane: one contact per corner that is below the plane (plus `margin`).
//! - Box against box: the separating-axis test over the 15 candidate axes (3 + 3 face
//!   normals and 9 edge cross products). The axis of least overlap gives the normal, and the
//!   contacts are the corners of each box that lie inside the other box. This is exact for
//!   face-to-face contact between aligned boxes (stacks) and approximate for edge contacts
//!   (documented limit: no edge-edge contact points).
//!
//! The first contact time of a body moving with constant linear and angular velocity is found
//! by conservative advancement on the gap function, which is exact for planes in the limit of
//! the tolerance.
//!
//! Terms: PH-03-020, PH-03-055

use super::body::{Material, RigidBody, Shape, combine};
use super::quat::Quat;
use super::vec3::{V3, add, cross, dot, norm, normalize, scale, sub};
use super::world::Plane;

/// A contact between body `a` and either body `b` or a static plane (`b = None`).
///
/// The normal points from `b` (or the plane) toward `a`, so an impulse `+j n` acts on `a`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Contact {
    pub(crate) a: usize,
    pub(crate) b: Option<usize>,
    pub(crate) point: V3,
    pub(crate) normal: V3,
    pub(crate) material: Material,
}

/// Corners of a box with centre `c`, orientation `q`, and half-extents `h` (body axes).
pub(crate) fn box_corners(c: V3, q: Quat, h: V3) -> [V3; 8] {
    let r = q.to_matrix();
    let axes = [
        [r[0][0], r[1][0], r[2][0]],
        [r[0][1], r[1][1], r[2][1]],
        [r[0][2], r[1][2], r[2][2]],
    ];
    let mut out = [[0.0_f64; 3]; 8];
    for (idx, corner) in out.iter_mut().enumerate() {
        let s = [
            if idx & 1 == 0 { -1.0 } else { 1.0 },
            if idx & 2 == 0 { -1.0 } else { 1.0 },
            if idx & 4 == 0 { -1.0 } else { 1.0 },
        ];
        let mut p = c;
        for ((axis, sk), hk) in axes.iter().zip(s).zip(h) {
            p = add(p, scale(*axis, sk * hk));
        }
        *corner = p;
    }
    out
}

/// Half-extents of a body's shape in SI, or `None` for a shape without a collision model.
pub(crate) fn collision_half_extents(body: &RigidBody) -> Option<V3> {
    match body.shape {
        Shape::Box { half_extents } => Some(half_extents.map(|h| h.value())),
        Shape::Sphere { radius } => {
            let r = radius.value();
            Some([r, r, r])
        }
        Shape::Cylinder { .. } => None,
    }
}

/// Generates contacts for all bodies against the planes and against each other (boxes only).
///
/// `margin` is the separation (metres) within which a contact is kept, so that resting bodies
/// that touch exactly still generate contacts.
pub(crate) fn generate_contacts(
    bodies: &[RigidBody],
    planes: &[Plane],
    margin: f64,
) -> Vec<Contact> {
    let mut out = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        for plane in planes {
            contacts_with_plane(i, body, plane, margin, &mut out);
        }
    }
    for i in 0..bodies.len() {
        for j in (i + 1)..bodies.len() {
            if let (Shape::Box { .. }, Shape::Box { .. }) = (bodies[i].shape, bodies[j].shape) {
                box_box(i, &bodies[i], j, &bodies[j], margin, &mut out);
            }
        }
    }
    out
}

fn contacts_with_plane(
    i: usize,
    body: &RigidBody,
    plane: &Plane,
    margin: f64,
    out: &mut Vec<Contact>,
) {
    let n = plane.normal;
    let p0 = plane.point;
    let c = body.center;
    let material = combine(body.material, plane.material);
    match body.shape {
        Shape::Sphere { radius } => {
            let r = radius.value();
            let s = dot(n, sub(c, p0)) - r;
            if s < margin {
                let point = sub(c, scale(n, r));
                out.push(Contact {
                    a: i,
                    b: None,
                    point,
                    normal: n,
                    material,
                });
            }
        }
        Shape::Box { half_extents } => {
            let h = half_extents.map(|x| x.value());
            for corner in box_corners(c, body.orientation, h) {
                let s = dot(n, sub(corner, p0));
                if s < margin {
                    // Midpoint between the corner and its projection on the plane.
                    let point = sub(corner, scale(n, 0.5 * s));
                    out.push(Contact {
                        a: i,
                        b: None,
                        point,
                        normal: n,
                        material,
                    });
                }
            }
        }
        Shape::Cylinder { .. } => {}
    }
}

/// Separating-axis test for two boxes. Pushes the contacts between `ia` and `ib` if they overlap
/// (or touch within `margin`). The normal points from `b` to `a`.
fn box_box(
    ia: usize,
    a: &RigidBody,
    ib: usize,
    b: &RigidBody,
    margin: f64,
    out: &mut Vec<Contact>,
) {
    let (Some(ha), Some(hb)) = (collision_half_extents(a), collision_half_extents(b)) else {
        return;
    };
    let ra = a.orientation.to_matrix();
    let rb = b.orientation.to_matrix();
    let axes_a = columns(&ra);
    let axes_b = columns(&rb);

    let mut candidates: Vec<V3> = Vec::with_capacity(15);
    candidates.extend(axes_a);
    candidates.extend(axes_b);
    for u in axes_a {
        for v in axes_b {
            let w = cross(u, v);
            if norm(w) > 1e-9 {
                candidates.push(normalize(w));
            }
        }
    }

    let d = sub(a.center, b.center);
    let mut best_overlap = f64::INFINITY;
    let mut best_axis = [0.0_f64; 3];
    for l in candidates {
        let proj_a = radius_on(&axes_a, ha, l);
        let proj_b = radius_on(&axes_b, hb, l);
        let overlap = proj_a + proj_b - dot(d, l).abs();
        if overlap < -margin {
            return;
        }
        if overlap < best_overlap {
            best_overlap = overlap;
            best_axis = l;
        }
    }
    // Normal from b to a.
    let n = if dot(best_axis, d) >= 0.0 {
        best_axis
    } else {
        scale(best_axis, -1.0)
    };

    // Corners of a inside b.
    let ca = box_corners(a.center, a.orientation, ha);
    let cb = box_corners(b.center, b.orientation, hb);
    let material = combine(a.material, b.material);
    let top_b = cb
        .iter()
        .map(|p| dot(n, *p))
        .fold(f64::NEG_INFINITY, f64::max);
    for v in ca {
        let depth = top_b - dot(n, v);
        if depth > -margin && inside_box(v, b.center, &axes_b, hb, margin) {
            let point = add(v, scale(n, 0.5 * depth));
            out.push(Contact {
                a: ia,
                b: Some(ib),
                point,
                normal: n,
                material,
            });
        }
    }
    // Corners of b inside a.
    let minus_n = scale(n, -1.0);
    let top_a = ca
        .iter()
        .map(|p| dot(minus_n, *p))
        .fold(f64::NEG_INFINITY, f64::max);
    for w in cb {
        let depth = top_a - dot(minus_n, w);
        if depth > -margin && inside_box(w, a.center, &axes_a, ha, margin) {
            let point = add(w, scale(minus_n, 0.5 * depth));
            out.push(Contact {
                a: ia,
                b: Some(ib),
                point,
                normal: n,
                material,
            });
        }
    }
}

/// Columns of a rotation matrix as body axes in the world frame.
fn columns(r: &[V3; 3]) -> [V3; 3] {
    [
        [r[0][0], r[1][0], r[2][0]],
        [r[0][1], r[1][1], r[2][1]],
        [r[0][2], r[1][2], r[2][2]],
    ]
}

/// Half-length of a box's projection onto the unit axis `l`.
fn radius_on(axes: &[V3; 3], h: V3, l: V3) -> f64 {
    h[0] * dot(axes[0], l).abs() + h[1] * dot(axes[1], l).abs() + h[2] * dot(axes[2], l).abs()
}

/// Whether point `p` lies inside the box (centre `c`, body axes, half-extents `h`), up to `tol`.
fn inside_box(p: V3, c: V3, axes: &[V3; 3], h: V3, tol: f64) -> bool {
    let d = sub(p, c);
    (0..3).all(|k| dot(d, axes[k]).abs() <= h[k] + tol)
}

/// First time `t ∈ [0, t_max]` at which the body touches the plane, for a body that keeps its
/// current linear velocity and angular velocity (world frame). `None` if it does not touch
/// within `t_max`.
///
/// Conservative advancement on the gap `g(t)`: each step advances by `g / v_bound`, where
/// `v_bound = |v| + |ω| R` bounds the speed of any material point. The gap at `t` is evaluated
/// from the pose `(c + v t, exp(ω t) q)`.
///
/// Terms: PH-03-020
pub fn first_contact_time(body: &RigidBody, plane: &Plane, t_max: f64, tol: f64) -> Option<f64> {
    let half = collision_half_extents(body)?;
    let radius_bound = norm(half);
    let v = body.velocity;
    let w = body.world_omega();
    let w_norm = norm(w);
    let v_bound = norm(v) + w_norm * radius_bound;
    let n = plane.normal;
    let gap = |t: f64| -> f64 {
        let c = add(body.center, scale(v, t));
        let q = if w_norm > 0.0 {
            Quat::from_axis_angle(w, w_norm * t).hamilton(body.orientation)
        } else {
            body.orientation
        };
        match body.shape {
            Shape::Sphere { radius } => dot(n, sub(c, plane.point)) - radius.value(),
            Shape::Box { .. } => box_corners(c, q, half)
                .iter()
                .map(|p| dot(n, sub(*p, plane.point)))
                .fold(f64::INFINITY, f64::min),
            Shape::Cylinder { .. } => f64::INFINITY,
        }
    };
    if v_bound <= 0.0 {
        return if gap(0.0) < tol { Some(0.0) } else { None };
    }
    let mut t = 0.0;
    for _ in 0..1_000_000 {
        let g = gap(t);
        if g < tol {
            return Some(t);
        }
        t += g / v_bound;
        if t > t_max {
            return None;
        }
    }
    None
}
