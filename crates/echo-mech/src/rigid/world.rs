//! A world of rigid bodies and static planes, stepped with impulses.
//!
//! One step (`dt`):
//!
//! 1. add gravity to the velocities;
//! 2. generate contacts at the current positions ([`collision`](super::collision));
//! 3. solve the contacts by sequential impulses: a normal impulse with restitution, then a
//!    friction impulse that stops the tangential motion within the Coulomb cone
//!    `|λ_t| ≤ μ_s λ_n` (sticking), or sits on the cone `|λ_t| = μ_k λ_n` against the slip
//!    (sliding). Several passes over all contacts are repeated (projected Gauss–Seidel);
//! 4. advance the centres with the new velocities (semi-implicit Euler) and the orientations
//!    with the free-rotation integrator.
//!
//! The contact impulses are exact for one contact, so a rolling sphere or a sliding box
//! has the analytic acceleration in the limit of the number of passes. For a stack, the
//! passes converge geometrically; the tests report the residual.
//!
//! Limits (stated in the report): no position correction (penetration is not removed, only
//! the normal velocity is), no edge-edge contacts, no sphere-sphere or sphere-box contacts,
//! no warm starting.
//!
//! Terms: PH-03-020, PH-03-021, PH-03-022, PH-03-025, PH-03-026, PH-03-037, PH-03-055

use echo_core::units::{Acceleration, Energy, Length, Time};

use super::body::{Material, RigidBody};
use super::collision::{Contact, generate_contacts};
use super::vec3::{V3, add, cross, dot, normalize, scale, sub};

/// An infinite static plane `{x : n · (x − p) = 0}` with the normal `n` pointing into the
/// free space. Bodies rest on the side that `n` points to.
///
/// Terms: PH-03-020
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    pub(crate) point: V3,
    pub(crate) normal: V3,
    pub(crate) material: Material,
}

impl Plane {
    /// Creates a plane through `point` with the unit normal `normal` (normalized here).
    ///
    /// Terms: PH-03-020
    pub fn new(point: [Length; 3], normal: [f64; 3], material: Material) -> Self {
        Self {
            point: point.map(|x| x.value()),
            normal: normalize(normal),
            material,
        }
    }
}

/// Bodies, planes, gravity and the solver settings.
///
/// Terms: PH-03-020, PH-03-055
#[derive(Debug, Clone, PartialEq)]
pub struct World {
    bodies: Vec<RigidBody>,
    planes: Vec<Plane>,
    gravity: V3,
    /// Number of Gauss–Seidel passes over the contacts per step.
    pub iterations: usize,
    /// Normal approach speed (m/s) below which restitution is not applied, so that resting
    /// bodies do not bounce under gravity.
    pub restitution_threshold: f64,
    /// Contact margin (m): a contact is kept while the separation is below this value.
    pub margin: f64,
}

impl World {
    /// Creates an empty world with the uniform gravity `gravity`.
    ///
    /// Terms: PH-03-020
    pub fn new(gravity: [Acceleration; 3]) -> Self {
        Self {
            bodies: Vec::new(),
            planes: Vec::new(),
            gravity: gravity.map(|g| g.value()),
            iterations: 30,
            restitution_threshold: 0.5,
            margin: 1e-6,
        }
    }

    /// Adds a body and returns its index.
    pub fn add_body(&mut self, body: RigidBody) -> usize {
        self.bodies.push(body);
        self.bodies.len() - 1
    }

    /// Adds a static plane.
    pub fn add_plane(&mut self, plane: Plane) {
        self.planes.push(plane);
    }

    /// Body by index.
    pub fn body(&self, index: usize) -> &RigidBody {
        &self.bodies[index]
    }

    /// Mutable body by index (for setting the initial state).
    pub fn body_mut(&mut self, index: usize) -> &mut RigidBody {
        &mut self.bodies[index]
    }

    /// Kinetic plus gravitational potential energy of all bodies, with the potential zero at
    /// the origin. Planes contribute no energy.
    ///
    /// Terms: PH-03-022
    pub fn total_energy(&self) -> echo_core::units::Energy {
        let mut e = 0.0;
        for b in &self.bodies {
            e += b.kinetic_energy_si() - b.mass * dot(self.gravity, b.center);
        }
        Energy::new(e)
    }

    /// Advances the world by `dt`.
    ///
    /// Terms: PH-03-020, PH-03-021, PH-03-025, PH-03-026, PH-03-037
    pub fn step(&mut self, dt: Time) {
        let h = dt.value();
        for b in &mut self.bodies {
            b.add_gravity(self.gravity, h);
        }
        let contacts = generate_contacts(&self.bodies, &self.planes, self.margin);
        solve_contacts(
            &mut self.bodies,
            &contacts,
            self.iterations,
            self.restitution_threshold,
        );
        for b in &mut self.bodies {
            b.advance_center(h);
            b.advance_rotation(h);
        }
    }
}

/// Per-contact data computed once per step.
struct Prepared {
    a: usize,
    b: Option<usize>,
    r_a: V3,
    r_b: V3,
    n: V3,
    t: [V3; 2],
    k_n: f64,
    k_t: [[f64; 2]; 2],
    bias: f64,
    mu_s: f64,
    mu_k: f64,
    lam_n: f64,
    lam_t: [f64; 2],
}

/// Effective inverse mass of a body for two directions at offset `r`:
/// `(1/m) d₁·d₂ + (r × d₁)·I_w⁻¹(r × d₂)`.
fn eff(body: &RigidBody, r: V3, d1: V3, d2: V3) -> f64 {
    dot(d1, d2) / body.mass + dot(cross(r, d1), body.inv_inertia_world(cross(r, d2)))
}

/// Relative velocity of the two contact points (`a` minus `b`).
fn rel_velocity(bodies: &[RigidBody], p: &Prepared) -> V3 {
    let va = bodies[p.a].point_velocity(p.r_a);
    match p.b {
        Some(ib) => sub(va, bodies[ib].point_velocity(p.r_b)),
        None => va,
    }
}

/// Applies `+j` at contact `p` on body `a` and `−j` on body `b`.
fn apply(bodies: &mut [RigidBody], p: &Prepared, j: V3) {
    bodies[p.a].apply_impulse(j, p.r_a);
    if let Some(ib) = p.b {
        bodies[ib].apply_impulse(scale(j, -1.0), p.r_b);
    }
}

/// Two unit vectors orthogonal to the unit vector `n`.
fn tangents(n: V3) -> [V3; 2] {
    let helper = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1 = normalize(cross(n, helper));
    let t2 = cross(n, t1);
    [t1, t2]
}

fn prepare(bodies: &[RigidBody], contacts: &[Contact], threshold: f64) -> Vec<Prepared> {
    contacts
        .iter()
        .map(|c| {
            let ba = &bodies[c.a];
            let r_a = sub(c.point, ba.center);
            let r_b = match c.b {
                Some(ib) => sub(c.point, bodies[ib].center),
                None => [0.0; 3],
            };
            let n = c.normal;
            let t = tangents(n);
            let (k_n, k_t) = match c.b {
                Some(ib) => {
                    let bb = &bodies[ib];
                    let kn = eff(ba, r_a, n, n) + eff(bb, r_b, n, n);
                    let mut kt = [[0.0_f64; 2]; 2];
                    for (p, row) in kt.iter_mut().enumerate() {
                        for (q, slot) in row.iter_mut().enumerate() {
                            *slot = eff(ba, r_a, t[p], t[q]) + eff(bb, r_b, t[p], t[q]);
                        }
                    }
                    (kn, kt)
                }
                None => {
                    let kn = eff(ba, r_a, n, n);
                    let mut kt = [[0.0_f64; 2]; 2];
                    for (p, row) in kt.iter_mut().enumerate() {
                        for (q, slot) in row.iter_mut().enumerate() {
                            *slot = eff(ba, r_a, t[p], t[q]);
                        }
                    }
                    (kn, kt)
                }
            };
            let prep_partial = Prepared {
                a: c.a,
                b: c.b,
                r_a,
                r_b,
                n,
                t,
                k_n,
                k_t,
                bias: 0.0,
                mu_s: c.material.mu_static,
                mu_k: c.material.mu_kinetic,
                lam_n: 0.0,
                lam_t: [0.0; 2],
            };
            let vn0 = dot(n, rel_velocity(bodies, &prep_partial));
            let e = c.material.restitution;
            let bias = if vn0 < -threshold { -e * vn0 } else { 0.0 };
            Prepared {
                bias,
                ..prep_partial
            }
        })
        .collect()
}

/// Solves the contacts for impulses by projected Gauss–Seidel and updates the velocities.
fn solve_contacts(
    bodies: &mut [RigidBody],
    contacts: &[Contact],
    iterations: usize,
    threshold: f64,
) {
    if contacts.is_empty() {
        return;
    }
    let mut prep = prepare(bodies, contacts, threshold);
    for _ in 0..iterations {
        for p in &mut prep {
            // Normal impulse: drive the normal relative velocity to the bias, λ_n ≥ 0.
            let vn = dot(p.n, rel_velocity(bodies, p));
            let dj = (p.bias - vn) / p.k_n;
            let new_n = (p.lam_n + dj).max(0.0);
            let d_n = new_n - p.lam_n;
            p.lam_n = new_n;
            apply(bodies, p, scale(p.n, d_n));

            // Friction: zero the tangential relative velocity within the cone.
            let vrel = rel_velocity(bodies, p);
            let vt = [dot(p.t[0], vrel), dot(p.t[1], vrel)];
            let [[k00, k01], [_, k11]] = p.k_t;
            let det = k00 * k11 - k01 * k01;
            if det.abs() < 1e-300 {
                continue;
            }
            // Solve K dλ = −vt for the 2×2 tangential effective mass.
            let dl0 = -(k11 * vt[0] - k01 * vt[1]) / det;
            let dl1 = -(-k01 * vt[0] + k00 * vt[1]) / det;
            let cand = [p.lam_t[0] + dl0, p.lam_t[1] + dl1];
            let limit_s = p.mu_s * p.lam_n;
            let new_t = if (cand[0] * cand[0] + cand[1] * cand[1]).sqrt() <= limit_s {
                cand
            } else {
                // Sliding: the friction is μ_k λ_n against the slip direction.
                let slip = (vt[0] * vt[0] + vt[1] * vt[1]).sqrt();
                let mag = p.mu_k * p.lam_n;
                if slip > 1e-12 {
                    [-mag * vt[0] / slip, -mag * vt[1] / slip]
                } else {
                    let c = (cand[0] * cand[0] + cand[1] * cand[1]).sqrt();
                    [mag * cand[0] / c, mag * cand[1] / c]
                }
            };
            let d_t = [new_t[0] - p.lam_t[0], new_t[1] - p.lam_t[1]];
            p.lam_t = new_t;
            let j = add(scale(p.t[0], d_t[0]), scale(p.t[1], d_t[1]));
            apply(bodies, p, j);
        }
    }
}
