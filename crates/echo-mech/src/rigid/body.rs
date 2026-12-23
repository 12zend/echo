//! Rigid bodies: shape, mass, principal inertia, state, and the rotational integrator.
//!
//! Euler's equations in the body frame, with principal axes along the body axes
//! (`I = diag(I₁, I₂, I₃)`):
//!
//! `I ω̇_b + ω_b × (I ω_b) = τ_b`, with `q̇ = ½ q ⊗ (0, ω_b)`.
//!
//! The free-rotation step (`τ = 0`) is classical fourth-order Runge–Kutta on the seven
//! components `(q, ω_b)`, followed by renormalization of `q`. It is not symplectic: the
//! energy and the angular momentum drift at `O(h⁴)` per step, and the tests measure that drift.
//!
//! Terms: PH-03-002, PH-03-010, PH-03-050, PH-03-009

use echo_core::units::{AngularMomentum, Energy, Length, Mass, Velocity};

use super::inertia::{box_inertia, cylinder_inertia, sphere_inertia};
use super::quat::Quat;
use super::vec3::{V3, add, cross, dot, mat_t_vec, mat_vec, scale};
use super::{AngularVelocity, MomentOfInertia};

/// Collision shape. Cylinders have inertia but are not collidable in this step.
///
/// Terms: PH-03-020
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    /// Solid sphere of the given radius.
    Sphere {
        /// Radius.
        radius: Length,
    },
    /// Box with the given half-extents along the body axes.
    Box {
        /// Half-extents `[a, b, c]`.
        half_extents: [Length; 3],
    },
    /// Solid cylinder along the body z axis (inertia only).
    Cylinder {
        /// Radius.
        radius: Length,
        /// Half-height.
        half_height: Length,
    },
}

/// Surface material for one body. Contact coefficients of two bodies are combined in the
/// world: restitution by the minimum, friction by the geometric mean.
///
/// Terms: PH-03-021, PH-03-025, PH-03-026
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Material {
    /// Coefficient of restitution `e` in `[0, 1]`, dimensionless.
    pub restitution: f64,
    /// Static friction coefficient `μ_s`, dimensionless.
    pub mu_static: f64,
    /// Kinetic friction coefficient `μ_k` (`≤ μ_s`), dimensionless.
    pub mu_kinetic: f64,
}

/// A rigid body with a centre of mass, a velocity, and an orientation.
///
/// Terms: PH-03-002, PH-03-038
#[derive(Debug, Clone, PartialEq)]
pub struct RigidBody {
    pub(crate) shape: Shape,
    pub(crate) mass: f64,
    pub(crate) inertia: V3,
    pub(crate) material: Material,
    pub(crate) center: V3,
    pub(crate) velocity: V3,
    pub(crate) orientation: Quat,
    pub(crate) omega_body: V3,
}

impl RigidBody {
    /// Creates a body at rest at the origin with the identity orientation. The principal
    /// inertia follows from the shape and the mass.
    ///
    /// Terms: PH-03-038
    pub fn new(shape: Shape, mass: Mass, material: Material) -> Self {
        let inertia = match shape {
            Shape::Sphere { radius } => sphere_inertia(mass, radius),
            Shape::Box { half_extents } => box_inertia(mass, half_extents),
            Shape::Cylinder {
                radius,
                half_height,
            } => cylinder_inertia(mass, radius, half_height),
        };
        Self::with_inertia(shape, mass, inertia, material)
    }

    /// Creates a body at rest at the origin with the given principal moments of inertia about
    /// the body axes. Use this for inertia that does not come from a simple shape, such as a
    /// mesh integral ([`mesh_mass_properties`](super::inertia::mesh_mass_properties)); the
    /// tensor must be diagonal in the body frame.
    ///
    /// Terms: PH-03-038
    pub fn with_inertia(
        shape: Shape,
        mass: Mass,
        inertia: [MomentOfInertia; 3],
        material: Material,
    ) -> Self {
        Self {
            shape,
            mass: mass.value(),
            inertia: inertia.map(|i| i.value()),
            material,
            center: [0.0; 3],
            velocity: [0.0; 3],
            orientation: Quat::IDENTITY,
            omega_body: [0.0; 3],
        }
    }

    /// Sets the centre, the velocity, the orientation, and the angular velocity given in the
    /// world frame.
    ///
    /// Terms: PH-03-002
    pub fn set_state(
        &mut self,
        center: [Length; 3],
        velocity: [Velocity; 3],
        orientation: Quat,
        omega_world: [AngularVelocity; 3],
    ) {
        self.center = center.map(|x| x.value());
        self.velocity = velocity.map(|x| x.value());
        self.orientation = orientation.normalized();
        let w = omega_world.map(|x| x.value());
        self.omega_body = mat_t_vec(&self.orientation.to_matrix(), w);
    }

    /// Mass.
    pub fn mass(&self) -> Mass {
        Mass::new(self.mass)
    }

    /// Principal moments of inertia about the body axes.
    ///
    /// Terms: PH-03-038
    pub fn principal_inertia(&self) -> [MomentOfInertia; 3] {
        self.inertia.map(MomentOfInertia::new)
    }

    /// Shape of the body.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Material of the body.
    pub fn material(&self) -> Material {
        self.material
    }

    /// Centre of mass in the world frame.
    pub fn center(&self) -> [Length; 3] {
        self.center.map(Length::new)
    }

    /// Velocity of the centre of mass in the world frame.
    pub fn velocity(&self) -> [Velocity; 3] {
        self.velocity.map(Velocity::new)
    }

    /// Orientation (body to world).
    ///
    /// Terms: PH-03-002
    pub fn orientation(&self) -> Quat {
        self.orientation
    }

    /// Angular velocity in the world frame.
    ///
    /// Terms: PH-03-002
    pub fn angular_velocity(&self) -> [AngularVelocity; 3] {
        self.world_omega().map(AngularVelocity::new)
    }

    /// Angular velocity in the body frame (the variable that the free-rotation integrator
    /// advances).
    ///
    /// Terms: PH-03-002, PH-03-049
    pub fn angular_velocity_body(&self) -> [AngularVelocity; 3] {
        self.omega_body.map(AngularVelocity::new)
    }

    /// Angular momentum about the centre of mass, in the world frame: `R I ω_b`.
    ///
    /// Terms: PH-03-010, PH-03-050
    pub fn angular_momentum(&self) -> [AngularMomentum; 3] {
        self.world_angular_momentum().map(AngularMomentum::new)
    }

    /// Kinetic energy `½ m v² + ½ ω_b · (I ω_b)`.
    ///
    /// Terms: PH-03-002, PH-03-020
    pub fn kinetic_energy(&self) -> Energy {
        Energy::new(self.kinetic_energy_si())
    }

    /// Advances the orientation by `h` with free rotation (no torque).
    ///
    /// Terms: PH-03-002, PH-03-050
    pub fn advance_rotation(&mut self, h: f64) {
        let y = [
            self.orientation.w,
            self.orientation.x,
            self.orientation.y,
            self.orientation.z,
            self.omega_body[0],
            self.omega_body[1],
            self.omega_body[2],
        ];
        let f = |s: [f64; 7]| -> [f64; 7] {
            let q = Quat {
                w: s[0],
                x: s[1],
                y: s[2],
                z: s[3],
            };
            let w = [s[4], s[5], s[6]];
            let dq = q.derivative(w);
            let dw = euler_rhs(w, self.inertia);
            [dq.w, dq.x, dq.y, dq.z, dw[0], dw[1], dw[2]]
        };
        let k1 = f(y);
        let k2 = f(axpy(y, &k1, 0.5 * h));
        let k3 = f(axpy(y, &k2, 0.5 * h));
        let k4 = f(axpy(y, &k3, h));
        let mut next = [0.0_f64; 7];
        for (i, slot) in next.iter_mut().enumerate() {
            *slot = y[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        self.orientation = Quat {
            w: next[0],
            x: next[1],
            y: next[2],
            z: next[3],
        }
        .normalized();
        self.omega_body = [next[4], next[5], next[6]];
    }

    // ----- crate-internal accessors in SI, used by the contact solver ------------------

    /// Angular velocity in the world frame, SI.
    pub(crate) fn world_omega(&self) -> V3 {
        mat_vec(&self.orientation.to_matrix(), self.omega_body)
    }

    /// Angular momentum about the centre of mass in the world frame, SI.
    pub(crate) fn world_angular_momentum(&self) -> V3 {
        let r = self.orientation.to_matrix();
        let l_body = [
            self.inertia[0] * self.omega_body[0],
            self.inertia[1] * self.omega_body[1],
            self.inertia[2] * self.omega_body[2],
        ];
        mat_vec(&r, l_body)
    }

    /// Kinetic energy in SI.
    pub(crate) fn kinetic_energy_si(&self) -> f64 {
        let lin = 0.5 * self.mass * dot(self.velocity, self.velocity);
        let rot = 0.5
            * (self.inertia[0] * self.omega_body[0] * self.omega_body[0]
                + self.inertia[1] * self.omega_body[1] * self.omega_body[1]
                + self.inertia[2] * self.omega_body[2] * self.omega_body[2]);
        lin + rot
    }

    /// Inverse world-frame inertia applied to `x`: `R diag(1/I) Rᵀ x`.
    pub(crate) fn inv_inertia_world(&self, x: V3) -> V3 {
        let r = self.orientation.to_matrix();
        let xb = mat_t_vec(&r, x);
        let yb = [
            xb[0] / self.inertia[0],
            xb[1] / self.inertia[1],
            xb[2] / self.inertia[2],
        ];
        mat_vec(&r, yb)
    }

    /// Velocity of the material point at offset `r` from the centre of mass, world frame.
    pub(crate) fn point_velocity(&self, r: V3) -> V3 {
        add(self.velocity, cross(self.world_omega(), r))
    }

    /// Applies a linear and an angular impulse `(j, r × j)` at offset `r` from the centre.
    pub(crate) fn apply_impulse(&mut self, j: V3, r: V3) {
        let inv_m = 1.0 / self.mass;
        self.velocity = add(self.velocity, scale(j, inv_m));
        let dl = cross(r, j);
        let r_mat = self.orientation.to_matrix();
        let dl_body = mat_t_vec(&r_mat, dl);
        for ((w, dl), i) in self.omega_body.iter_mut().zip(dl_body).zip(self.inertia) {
            *w += dl / i;
        }
    }

    /// Adds a uniform acceleration `g` (SI) for a time step `h` to the velocity.
    pub(crate) fn add_gravity(&mut self, g: V3, h: f64) {
        self.velocity = add(self.velocity, scale(g, h));
    }

    /// Advances the centre of mass by `h` with the current velocity.
    pub(crate) fn advance_center(&mut self, h: f64) {
        self.center = add(self.center, scale(self.velocity, h));
    }
}

/// Combines two surface materials for one contact: restitution by the minimum, friction
/// coefficients by the geometric mean. The geometric mean is an assumption of this model.
pub(crate) fn combine(x: Material, y: Material) -> Material {
    Material {
        restitution: x.restitution.min(y.restitution),
        mu_static: (x.mu_static * y.mu_static).sqrt(),
        mu_kinetic: (x.mu_kinetic * y.mu_kinetic).sqrt(),
    }
}

/// Euler's rotational right-hand side in the body frame, `ω̇ = I⁻¹ (−ω × I ω)`.
fn euler_rhs(w: V3, inertia: V3) -> V3 {
    let iw = [inertia[0] * w[0], inertia[1] * w[1], inertia[2] * w[2]];
    let c = cross(w, iw);
    [-c[0] / inertia[0], -c[1] / inertia[1], -c[2] / inertia[2]]
}

/// `y + a k` for seven-component state arrays.
fn axpy(y: [f64; 7], k: &[f64; 7], a: f64) -> [f64; 7] {
    let mut out = [0.0_f64; 7];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = y[i] + a * k[i];
    }
    out
}
