//! Implicit cloth dynamics, static energy minimisation and contact response.
//!
//! The time integrator is implicit: backward Euler by default, with an
//! implicit-midpoint option for energy-conservation checks. Each nonlinear
//! step is solved by Newton's method; the sparse tangent system is solved by
//! Jacobi-preconditioned conjugate gradients, using a matrix-free membrane
//! tangent and the fixed quadratic bending operator.
//!
//! Terms: PH-04-062, PH-04-063, PH-04-064
#![allow(clippy::needless_range_loop)]

use std::path::Path;

use echo_core::math::Vec3;
use echo_core::units::{Acceleration, Dimensionless, Energy, Frequency, InverseLength, Time};

use crate::cloth::ClothError;
use crate::cloth::bending::BendingOperator;
use crate::cloth::contact::ContactSurface;
use crate::cloth::material::{LineTension, SheetMaterial};
use crate::cloth::membrane::triangle_terms;
use crate::cloth::mesh::TriangularMesh;

/// Time integration method.
///
/// Terms: PH-04-063
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Integrator {
    /// First-order implicit Euler (strongly damping, L-stable).
    BackwardEuler,
    /// Second-order implicit midpoint (time-reversible for conservative
    /// systems; used for energy-budget checks).
    ImplicitMidpoint,
}

/// Options for one implicit time step.
///
/// Terms: PH-04-063
#[derive(Debug, Clone)]
pub struct ImplicitOptions {
    /// Maximum Newton iterations per step.
    pub max_newton: usize,
    /// Maximum conjugate-gradient iterations per linear solve.
    pub max_cg_iterations: usize,
    /// Relative residual tolerance of the conjugate-gradient solve.
    pub cg_relative_tolerance: f64,
    /// Force residual tolerance in newtons.
    pub force_tolerance: f64,
    /// Fallback diagonal shift multiplier if the tangent is not positive
    /// definite during a CG solve.
    pub regularization: f64,
}

impl Default for ImplicitOptions {
    fn default() -> Self {
        Self {
            max_newton: 8,
            max_cg_iterations: 2000,
            cg_relative_tolerance: 1.0e-8,
            force_tolerance: 1.0e-7,
            regularization: 1.0e-10,
        }
    }
}

/// Result of one implicit step.
///
/// Terms: PH-04-063
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepStats {
    /// Newton iterations taken.
    pub iterations: usize,
    /// Final force residual (N).
    pub residual: f64,
    /// Total CG iterations over the step.
    pub cg_iterations: usize,
    /// Whether Newton met the tolerance.
    pub converged: bool,
}

/// Options for static energy minimisation.
///
/// Terms: PH-04-063
#[derive(Debug, Clone)]
pub struct MinimizeOptions {
    /// Maximum Newton iterations.
    pub max_iterations: usize,
    /// Maximum CG iterations per Newton solve.
    pub max_cg_iterations: usize,
    /// Relative CG tolerance.
    pub cg_relative_tolerance: f64,
    /// Gradient tolerance (N).
    pub force_tolerance: f64,
    /// Maximum backtracking line-search halvings.
    pub max_line_search: usize,
}

impl Default for MinimizeOptions {
    fn default() -> Self {
        Self {
            max_iterations: 60,
            max_cg_iterations: 3000,
            cg_relative_tolerance: 1.0e-10,
            force_tolerance: 1.0e-8,
            max_line_search: 20,
        }
    }
}

/// Result of static minimisation.
///
/// Terms: PH-04-063
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinimizeStats {
    /// Newton iterations taken.
    pub iterations: usize,
    /// Final gradient infinity norm (N).
    pub force_norm: f64,
    /// Final potential energy (J).
    pub energy: f64,
    /// Total CG iterations.
    pub cg_iterations: usize,
    /// Whether the force tolerance was met.
    pub converged: bool,
}

#[derive(Debug, Clone)]
struct ElasticTangent {
    mem_hess: Vec<[[f64; 9]; 9]>,
    mem_diag: Vec<f64>,
}

struct ElasticEval {
    energy: f64,
    grad: Vec<f64>,
    tangent: Option<ElasticTangent>,
}

#[derive(Debug, Clone)]
struct LinearPenalty {
    terms: Vec<(usize, f64)>,
    stiffness: f64,
}

struct DynamicModel {
    residual: Vec<f64>,
    tangent: ElasticTangent,
    elastic_scale: f64,
    mass_coeff: Vec<f64>,
    drag_coeff: Vec<f64>,
    diag: Vec<f64>,
}

/// A cloth or thin-sheet system on a triangular rest mesh.
///
/// Terms: PH-04-062, PH-04-063
#[derive(Debug, Clone)]
pub struct ClothSystem {
    mesh: TriangularMesh,
    material: SheetMaterial,
    bending: BendingOperator,
    bending_diag: Vec<f64>,
    positions: Vec<f64>,
    velocities: Vec<f64>,
    masses: Vec<f64>,
    fixed: Vec<bool>,
    gravity: [f64; 3],
    linear_drag: f64,
    quadratic_drag: f64,
    contacts: Vec<ContactSurface>,
    friction: f64,
    penalties: Vec<LinearPenalty>,
}

impl ClothSystem {
    /// Creates a system with the sheet initially flat in the xy plane at
    /// `z = 0`, at rest.
    ///
    /// Terms: PH-04-062, PH-04-063
    pub fn new(mesh: TriangularMesh, material: SheetMaterial) -> Result<Self, ClothError> {
        let n = mesh.vertex_count();
        let mut positions = vec![0.0; 3 * n];
        for (i, p) in mesh.rest.iter().enumerate() {
            positions[3 * i] = p[0];
            positions[3 * i + 1] = p[1];
            positions[3 * i + 2] = 0.0;
        }
        let velocities = vec![0.0; 3 * n];
        let masses: Vec<f64> = mesh
            .vertex_area
            .iter()
            .map(|a| material.areal_density * a)
            .collect();
        if masses.iter().any(|m| *m <= 0.0) {
            return Err(ClothError::DegenerateMesh(
                "every vertex needs a positive lumped mass".into(),
            ));
        }
        let bending = BendingOperator::new(&mesh)?;
        let bending_diag =
            bending.diagonal(material.bending_stiffness_scale(), material.bending_nu());
        Ok(Self {
            mesh,
            material,
            bending,
            bending_diag,
            positions,
            velocities,
            masses,
            fixed: vec![false; n],
            gravity: [0.0, 0.0, 0.0],
            linear_drag: 0.0,
            quadratic_drag: 0.0,
            contacts: Vec::new(),
            friction: 0.0,
            penalties: Vec::new(),
        })
    }

    /// Rest mesh.
    pub fn mesh(&self) -> &TriangularMesh {
        &self.mesh
    }

    /// Material.
    pub fn material(&self) -> &SheetMaterial {
        &self.material
    }

    /// Number of vertices.
    pub fn vertex_count(&self) -> usize {
        self.mesh.vertex_count()
    }

    /// Current vertex positions in metres.
    pub fn positions(&self) -> Vec<Vec3<f64>> {
        (0..self.vertex_count())
            .map(|i| {
                Vec3::new(
                    self.positions[3 * i],
                    self.positions[3 * i + 1],
                    self.positions[3 * i + 2],
                )
            })
            .collect()
    }

    /// Current vertex velocities in m s^-1.
    pub fn velocities(&self) -> Vec<Vec3<f64>> {
        (0..self.vertex_count())
            .map(|i| {
                Vec3::new(
                    self.velocities[3 * i],
                    self.velocities[3 * i + 1],
                    self.velocities[3 * i + 2],
                )
            })
            .collect()
    }

    /// Sets vertex positions. The length must match the mesh.
    ///
    /// Terms: PH-04-063
    pub fn set_positions(&mut self, positions: &[Vec3<f64>]) -> Result<(), ClothError> {
        if positions.len() != self.vertex_count() {
            return Err(ClothError::DimensionMismatch {
                expected: self.vertex_count(),
                found: positions.len(),
            });
        }
        for (i, p) in positions.iter().enumerate() {
            self.positions[3 * i] = p.x;
            self.positions[3 * i + 1] = p.y;
            self.positions[3 * i + 2] = p.z;
        }
        Ok(())
    }

    /// Sets vertex velocities in m s^-1.
    ///
    /// Terms: PH-04-063
    pub fn set_velocities(&mut self, velocities: &[Vec3<f64>]) -> Result<(), ClothError> {
        if velocities.len() != self.vertex_count() {
            return Err(ClothError::DimensionMismatch {
                expected: self.vertex_count(),
                found: velocities.len(),
            });
        }
        for (i, v) in velocities.iter().enumerate() {
            self.velocities[3 * i] = v.x;
            self.velocities[3 * i + 1] = v.y;
            self.velocities[3 * i + 2] = v.z;
        }
        Ok(())
    }

    /// Fixes or releases a vertex (Dirichlet boundary condition).
    ///
    /// Terms: PH-04-063
    pub fn fix_vertex(&mut self, i: usize, is_fixed: bool) -> Result<(), ClothError> {
        if i >= self.vertex_count() {
            return Err(ClothError::DimensionMismatch {
                expected: self.vertex_count(),
                found: i + 1,
            });
        }
        self.fixed[i] = is_fixed;
        Ok(())
    }

    /// Whether a vertex is fixed.
    pub fn is_fixed(&self, i: usize) -> bool {
        self.fixed[i]
    }

    /// Sets uniform gravity downward along -z from an acceleration
    /// magnitude.
    ///
    /// Terms: PH-04-063
    pub fn set_gravity(&mut self, gravity: Acceleration) {
        self.gravity = [0.0, 0.0, -gravity.value()];
    }

    /// Sets an explicit gravity acceleration vector in m s^-2 (for inclined
    /// or rotating frames tests).
    ///
    /// Terms: PH-04-063
    pub fn set_gravity_vector(&mut self, gravity: [f64; 3]) {
        self.gravity = gravity;
    }

    /// Sets air-drag coefficients per unit mass in the model
    /// `a_drag = -(c_linear + c_quadratic |v|) v`.
    ///
    /// Terms: PH-04-063
    pub fn set_drag(&mut self, linear: Frequency, quadratic: InverseLength) {
        self.linear_drag = linear.value();
        self.quadratic_drag = quadratic.value();
    }

    /// Sets contact solids and the Coulomb friction coefficient.
    ///
    /// Terms: PH-04-063
    pub fn set_contacts(&mut self, contacts: Vec<ContactSurface>, friction: Dimensionless) {
        self.contacts = contacts;
        self.friction = friction.value().max(0.0);
    }

    /// Adds a quadratic penalty constraint
    /// `(1/2) k |Σ_i c_i (X_i - X_rest_i)|²` on the vector displacement of
    /// the listed vertices. `terms` holds dimensionless coefficients `c_i`
    /// and `stiffness` is in N m^-1; the penalty energy is in joules. It can
    /// be used, for example, to enforce a clamped-edge slope with a
    /// one-sided finite-difference combination of neighbouring vertices.
    ///
    /// Terms: PH-04-063
    pub fn add_linear_penalty(
        &mut self,
        terms: &[(usize, f64)],
        stiffness: LineTension,
    ) -> Result<(), ClothError> {
        if terms.is_empty() {
            return Err(ClothError::InvalidMaterial(
                "penalty needs at least one term".into(),
            ));
        }
        let k = stiffness.value();
        if !k.is_finite() || k < 0.0 {
            return Err(ClothError::InvalidMaterial(
                "penalty stiffness must be finite and non-negative".into(),
            ));
        }
        for &(i, c) in terms {
            if i >= self.vertex_count() {
                return Err(ClothError::DimensionMismatch {
                    expected: self.vertex_count(),
                    found: i + 1,
                });
            }
            if !c.is_finite() {
                return Err(ClothError::InvalidMaterial(
                    "penalty coefficient must be finite".into(),
                ));
            }
        }
        self.penalties.push(LinearPenalty {
            terms: terms.to_vec(),
            stiffness: k,
        });
        Ok(())
    }

    /// Total mass (kg).
    pub fn total_mass(&self) -> f64 {
        self.masses.iter().sum()
    }

    /// Vertex lumped masses (kg).
    pub fn masses(&self) -> &[f64] {
        &self.masses
    }

    /// Linear momentum in kg m s^-1.
    pub fn linear_momentum(&self) -> Vec3<f64> {
        let mut p = Vec3::new(0.0, 0.0, 0.0);
        for i in 0..self.vertex_count() {
            let m = self.masses[i];
            p = p + Vec3::new(
                self.velocities[3 * i],
                self.velocities[3 * i + 1],
                self.velocities[3 * i + 2],
            ) * m;
        }
        p
    }

    /// Angular momentum about the origin in kg m^2 s^-1.
    pub fn angular_momentum(&self) -> Vec3<f64> {
        let mut l = Vec3::new(0.0, 0.0, 0.0);
        for i in 0..self.vertex_count() {
            let m = self.masses[i];
            let r = Vec3::new(
                self.positions[3 * i],
                self.positions[3 * i + 1],
                self.positions[3 * i + 2],
            );
            let v = Vec3::new(
                self.velocities[3 * i],
                self.velocities[3 * i + 1],
                self.velocities[3 * i + 2],
            );
            l = l + r.cross(v * m);
        }
        l
    }

    /// Potential energy of the membrane (J).
    pub fn membrane_energy(&self) -> Energy {
        let mut e = 0.0;
        for ti in 0..self.mesh.triangle_count() {
            let terms = triangle_terms(&self.mesh, &self.material, ti, &self.positions, false);
            e += terms.energy;
        }
        Energy::new(e)
    }

    /// Potential energy of the bending operator (J).
    pub fn bending_energy(&self) -> Energy {
        let d = self.material.bending_stiffness_scale();
        let nu = self.material.bending_nu();
        let e = self
            .bending
            .energy_and_grad(&self.positions, d, nu, None)
            .unwrap_or(f64::NAN);
        Energy::new(e)
    }

    /// Gravitational potential energy `-Σ m g·x` (J).
    pub fn gravity_potential(&self) -> Energy {
        let mut e = 0.0;
        for i in 0..self.vertex_count() {
            let m = self.masses[i];
            let dot = self.gravity[0] * self.positions[3 * i]
                + self.gravity[1] * self.positions[3 * i + 1]
                + self.gravity[2] * self.positions[3 * i + 2];
            e -= m * dot;
        }
        Energy::new(e)
    }

    /// Membrane + bending + gravity potential (J).
    pub fn potential_energy(&self) -> Energy {
        Energy::new(
            self.membrane_energy().value()
                + self.bending_energy().value()
                + self.gravity_potential().value(),
        )
    }

    /// Kinetic energy `½ Σ m |v|²` (J).
    pub fn kinetic_energy(&self) -> Energy {
        let mut e = 0.0;
        for i in 0..self.vertex_count() {
            let v = Vec3::new(
                self.velocities[3 * i],
                self.velocities[3 * i + 1],
                self.velocities[3 * i + 2],
            );
            e += 0.5 * self.masses[i] * v.norm_sq();
        }
        Energy::new(e)
    }

    /// Total mechanical energy (kinetic + potential; contacts and drag are
    /// external/non-conservative and are not included).
    pub fn total_energy(&self) -> Energy {
        Energy::new(self.kinetic_energy().value() + self.potential_energy().value())
    }

    /// Gradient of the membrane+bending+gravity potential with respect to
    /// vertex positions (N).
    ///
    /// Terms: PH-04-062, PH-04-063
    pub fn potential_gradient(&self) -> Vec<Vec3<f64>> {
        let eval = self
            .evaluate_elastic(&self.positions, false)
            .unwrap_or(ElasticEval {
                energy: f64::NAN,
                grad: vec![f64::NAN; 3 * self.vertex_count()],
                tangent: None,
            });
        (0..self.vertex_count())
            .map(|i| Vec3::new(eval.grad[3 * i], eval.grad[3 * i + 1], eval.grad[3 * i + 2]))
            .collect()
    }

    /// Internal elastic (membrane + bending) energy and gradient without
    /// gravity, used by tests of rigid-motion invariance.
    ///
    /// Terms: PH-04-062, PH-04-063
    pub fn elastic_energy_only(&self) -> Energy {
        let mut e = 0.0;
        for ti in 0..self.mesh.triangle_count() {
            e += triangle_terms(&self.mesh, &self.material, ti, &self.positions, false).energy;
        }
        let d = self.material.bending_stiffness_scale();
        let nu = self.material.bending_nu();
        let eb = self
            .bending
            .energy_and_grad(&self.positions, d, nu, None)
            .unwrap_or(f64::NAN);
        Energy::new(e + eb)
    }

    /// Writes the current mesh as a Wavefront OBJ file.
    ///
    /// Terms: PH-04-063
    pub fn write_obj(&self, path: impl AsRef<Path>) -> Result<(), ClothError> {
        use std::fmt::Write as _;
        let mut out = String::new();
        for i in 0..self.vertex_count() {
            let _ = writeln!(
                out,
                "v {:.9} {:.9} {:.9}",
                self.positions[3 * i],
                self.positions[3 * i + 1],
                self.positions[3 * i + 2]
            );
        }
        for tri in &self.mesh.triangles {
            let _ = writeln!(out, "f {} {} {}", tri[0] + 1, tri[1] + 1, tri[2] + 1);
        }
        std::fs::write(path, out).map_err(|e| ClothError::Io(e.to_string()))
    }

    fn evaluate_elastic(&self, x: &[f64], need_tangent: bool) -> Result<ElasticEval, ClothError> {
        let n = self.vertex_count();
        if x.len() != 3 * n {
            return Err(ClothError::DimensionMismatch {
                expected: 3 * n,
                found: x.len(),
            });
        }
        let mut grad = vec![0.0; 3 * n];
        let mut energy = 0.0;
        let mut tangent = if need_tangent {
            Some(ElasticTangent {
                mem_hess: Vec::with_capacity(self.mesh.triangle_count()),
                mem_diag: vec![0.0; 3 * n],
            })
        } else {
            None
        };
        for ti in 0..self.mesh.triangle_count() {
            let terms = triangle_terms(&self.mesh, &self.material, ti, x, need_tangent);
            energy += terms.energy;
            let tri = self.mesh.triangles[ti];
            for k in 0..3 {
                let gi = tri[k];
                for c in 0..3 {
                    grad[3 * gi + c] += terms.grad[3 * k + c];
                }
            }
            if let (Some(tan), Some(hess)) = (tangent.as_mut(), terms.hess) {
                for k in 0..3 {
                    let gi = tri[k];
                    for c in 0..3 {
                        tan.mem_diag[3 * gi + c] += hess[3 * k + c][3 * k + c];
                    }
                }
                tan.mem_hess.push(hess);
            }
        }
        let d = self.material.bending_stiffness_scale();
        let nu = self.material.bending_nu();
        let eb = self.bending.energy_and_grad(x, d, nu, Some(&mut grad))?;
        energy += eb;
        // Gravity potential energy and gradient.
        for i in 0..n {
            let m = self.masses[i];
            let gx = self.gravity[0];
            let gy = self.gravity[1];
            let gz = self.gravity[2];
            grad[3 * i] -= m * gx;
            grad[3 * i + 1] -= m * gy;
            grad[3 * i + 2] -= m * gz;
            energy -= m * (gx * x[3 * i] + gy * x[3 * i + 1] + gz * x[3 * i + 2]);
        }
        // Linear quadratic penalties on vector displacements.
        for penalty in &self.penalties {
            let mut r = [0.0; 3];
            for &(i, c) in &penalty.terms {
                let base = 3 * i;
                r[0] += c * (x[base] - self.mesh.rest[i][0]);
                r[1] += c * (x[base + 1] - self.mesh.rest[i][1]);
                r[2] += c * x[base + 2];
            }
            energy += 0.5 * penalty.stiffness * (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
            for &(i, c) in &penalty.terms {
                let base = 3 * i;
                let scale = penalty.stiffness * c;
                grad[base] += scale * r[0];
                grad[base + 1] += scale * r[1];
                grad[base + 2] += scale * r[2];
            }
            if let Some(tan) = tangent.as_mut() {
                for &(i, c) in &penalty.terms {
                    let diag = penalty.stiffness * c * c;
                    tan.mem_diag[3 * i] += diag;
                    tan.mem_diag[3 * i + 1] += diag;
                    tan.mem_diag[3 * i + 2] += diag;
                }
            }
        }
        Ok(ElasticEval {
            energy,
            grad,
            tangent,
        })
    }

    fn elastic_matvec(&self, tangent: &ElasticTangent, scale: f64, v: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        let d = self.material.bending_stiffness_scale();
        let nu = self.material.bending_nu();
        self.bending.matvec(v, d, nu, out);
        for (ti, hess) in tangent.mem_hess.iter().enumerate() {
            let tri = self.mesh.triangles[ti];
            let mut vloc = [0.0; 9];
            for k in 0..3 {
                for c in 0..3 {
                    vloc[3 * k + c] = v[3 * tri[k] + c];
                }
            }
            let mut oloc = [0.0; 9];
            for a in 0..9 {
                let mut s = 0.0;
                for b in 0..9 {
                    s += hess[a][b] * vloc[b];
                }
                oloc[a] = s;
            }
            for k in 0..3 {
                for c in 0..3 {
                    out[3 * tri[k] + c] += oloc[3 * k + c];
                }
            }
        }
        for penalty in &self.penalties {
            let mut s = [0.0; 3];
            for &(i, c) in &penalty.terms {
                let base = 3 * i;
                s[0] += c * v[base];
                s[1] += c * v[base + 1];
                s[2] += c * v[base + 2];
            }
            for &(i, c) in &penalty.terms {
                let base = 3 * i;
                let factor = penalty.stiffness * c;
                out[base] += factor * s[0];
                out[base + 1] += factor * s[1];
                out[base + 2] += factor * s[2];
            }
        }
        for value in out.iter_mut() {
            *value *= scale;
        }
    }

    fn mask_fixed(&self, v: &[f64], out: &mut [f64]) {
        let n = self.vertex_count();
        for i in 0..n {
            if self.fixed[i] {
                for c in 0..3 {
                    out[3 * i + c] = v[3 * i + c];
                }
            }
        }
    }

    fn eval_dynamic_model(
        &self,
        x: &[f64],
        x_old: &[f64],
        v_old: &[f64],
        dt: f64,
        integrator: Integrator,
    ) -> Result<DynamicModel, ClothError> {
        let n = self.vertex_count();
        let n_dof = 3 * n;
        if x.len() != n_dof || x_old.len() != n_dof || v_old.len() != n_dof {
            return Err(ClothError::DimensionMismatch {
                expected: n_dof,
                found: x.len(),
            });
        }
        let (mass_factor, elastic_scale) = match integrator {
            Integrator::BackwardEuler => (1.0, 1.0),
            Integrator::ImplicitMidpoint => (2.0, 0.5),
        };
        let x_force: Vec<f64> = if integrator == Integrator::BackwardEuler {
            x.to_vec()
        } else {
            x.iter()
                .zip(x_old.iter())
                .map(|(a, b)| 0.5 * (a + b))
                .collect()
        };
        let eval = self.evaluate_elastic(&x_force, true)?;
        let tangent = match eval.tangent {
            Some(t) => t,
            None => {
                return Err(ClothError::LinearSolve("missing elastic tangent".into()));
            }
        };
        let mut residual = vec![0.0; n_dof];
        let mut mass_coeff = vec![0.0; n];
        let mut drag_coeff = vec![0.0; n];
        let mut diag = vec![0.0; n_dof];
        let dt2 = dt * dt;
        for i in 0..n {
            let m = self.masses[i];
            let base = 3 * i;
            let dx0 = x[base] - x_old[base];
            let dx1 = x[base + 1] - x_old[base + 1];
            let dx2 = x[base + 2] - x_old[base + 2];
            let v0 = dx0 / dt;
            let v1 = dx1 / dt;
            let v2 = dx2 / dt;
            let v_norm = (v0 * v0 + v1 * v1 + v2 * v2).sqrt();
            let c_drag = m * (self.linear_drag + self.quadratic_drag * v_norm);
            let mc = mass_factor * m / dt2;
            let dc = if self.linear_drag != 0.0 || self.quadratic_drag != 0.0 {
                m * (self.linear_drag + 2.0 * self.quadratic_drag * v_norm) / dt
            } else {
                0.0
            };
            mass_coeff[i] = mc;
            drag_coeff[i] = dc;
            let r0 =
                mass_factor * m * (dx0 - dt * v_old[base]) / dt2 + eval.grad[base] + c_drag * v0;
            let r1 = mass_factor * m * (dx1 - dt * v_old[base + 1]) / dt2
                + eval.grad[base + 1]
                + c_drag * v1;
            let r2 = mass_factor * m * (dx2 - dt * v_old[base + 2]) / dt2
                + eval.grad[base + 2]
                + c_drag * v2;
            if self.fixed[i] {
                residual[base] = 0.0;
                residual[base + 1] = 0.0;
                residual[base + 2] = 0.0;
                for c in 0..3 {
                    diag[base + c] = 1.0;
                }
            } else {
                residual[base] = r0;
                residual[base + 1] = r1;
                residual[base + 2] = r2;
                for c in 0..3 {
                    diag[base + c] = mc
                        + dc
                        + elastic_scale * (self.bending_diag[i] + tangent.mem_diag[base + c]);
                }
            }
        }
        Ok(DynamicModel {
            residual,
            tangent,
            elastic_scale,
            mass_coeff,
            drag_coeff,
            diag,
        })
    }

    /// Advances the system by one implicit step of length `dt`.
    ///
    /// Terms: PH-04-063
    pub fn step(
        &mut self,
        dt: Time,
        integrator: Integrator,
        options: &ImplicitOptions,
    ) -> Result<StepStats, ClothError> {
        let h = dt.value();
        if !h.is_finite() || h <= 0.0 {
            return Err(ClothError::InvalidMaterial(
                "time step must be positive and finite".into(),
            ));
        }
        let x_old = self.positions.clone();
        let v_old = self.velocities.clone();
        let n_dof = 3 * self.vertex_count();
        let mut x = x_old.clone();
        let mut model = self.eval_dynamic_model(&x, &x_old, &v_old, h, integrator)?;
        let mut cg_total = 0;
        let mut converged = false;
        let mut iterations = 0;
        for iter in 0..=options.max_newton {
            let rnorm = max_abs(&model.residual);
            if rnorm <= options.force_tolerance {
                converged = true;
                iterations = iter;
                break;
            }
            if iter == options.max_newton {
                iterations = iter;
                break;
            }
            let rhs: Vec<f64> = model.residual.iter().map(|r| -r).collect();
            let (delta, cg_iters) = solve_linear_model(
                &model,
                self,
                &rhs,
                &model.diag,
                options.max_cg_iterations,
                options.cg_relative_tolerance,
                options.regularization,
            )?;
            cg_total += cg_iters;
            let mut alpha = 1.0;
            let mut accepted = false;
            let mut best_res = rnorm;
            for _ in 0..10 {
                let mut x_try = x.clone();
                for a in 0..n_dof {
                    x_try[a] += alpha * delta[a];
                }
                let trial = self.eval_dynamic_model(&x_try, &x_old, &v_old, h, integrator)?;
                let r_try = max_abs(&trial.residual);
                if r_try <= rnorm * (1.0 - 1.0e-4 * alpha) || r_try <= options.force_tolerance {
                    x = x_try;
                    model = trial;
                    best_res = r_try;
                    accepted = true;
                    iterations = iter + 1;
                    break;
                }
                if r_try < best_res {
                    best_res = r_try;
                }
                alpha *= 0.5;
            }
            if !accepted {
                return Err(ClothError::NotConverged {
                    iterations: iter + 1,
                    residual: best_res,
                });
            }
        }
        if !converged {
            return Err(ClothError::NotConverged {
                iterations,
                residual: max_abs(&model.residual),
            });
        }
        let residual = max_abs(&model.residual);
        let v_new: Vec<f64> = match integrator {
            Integrator::BackwardEuler => x
                .iter()
                .zip(x_old.iter())
                .map(|(a, b)| (a - b) / h)
                .collect(),
            Integrator::ImplicitMidpoint => x
                .iter()
                .enumerate()
                .map(|(a, val)| 2.0 * (val - x_old[a]) / h - v_old[a])
                .collect(),
        };
        self.positions = x;
        self.velocities = v_new;
        self.resolve_contacts(dt.value());
        Ok(StepStats {
            iterations,
            residual,
            cg_iterations: cg_total,
            converged,
        })
    }

    /// Finds a static equilibrium (minimum of the membrane+bending+gravity
    /// potential) by damped Newton minimisation. Fixed vertices act as
    /// Dirichlet constraints.
    ///
    /// Terms: PH-04-063
    pub fn minimize_energy(
        &mut self,
        options: &MinimizeOptions,
    ) -> Result<MinimizeStats, ClothError> {
        let n = self.vertex_count();
        let n_dof = 3 * n;
        let mut x = self.positions.clone();
        let mut cg_total = 0;
        let mut converged = false;
        let mut iterations = 0;
        let mut force_norm = f64::NAN;
        let mut energy = f64::NAN;
        for iter in 0..=options.max_iterations {
            let eval = self.evaluate_elastic(&x, true)?;
            energy = eval.energy;
            let mut grad = eval.grad;
            for i in 0..n {
                if self.fixed[i] {
                    grad[3 * i] = 0.0;
                    grad[3 * i + 1] = 0.0;
                    grad[3 * i + 2] = 0.0;
                }
            }
            force_norm = max_abs(&grad);
            if force_norm <= options.force_tolerance {
                converged = true;
                iterations = iter;
                break;
            }
            if iter == options.max_iterations {
                iterations = iter;
                break;
            }
            let tangent = match eval.tangent {
                Some(t) => t,
                None => {
                    return Err(ClothError::LinearSolve("missing elastic tangent".into()));
                }
            };
            let mut diag = vec![0.0; n_dof];
            for i in 0..n {
                for c in 0..3 {
                    let idx = 3 * i + c;
                    diag[idx] = if self.fixed[i] {
                        1.0
                    } else {
                        self.bending_diag[i] + tangent.mem_diag[idx]
                    };
                }
            }
            let rhs: Vec<f64> = grad.iter().map(|g| -g).collect();
            let max_diag = diag.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            let mut shift_base = 0.0;
            let mut delta = None;
            let mut best_err = None;
            for _attempt in 0..8 {
                let shift = shift_base;
                let mut matvec = |v: &[f64], out: &mut [f64]| {
                    self.elastic_matvec(&tangent, 1.0, v, out);
                    self.mask_fixed(v, out);
                    if shift > 0.0 {
                        for (o, vv) in out.iter_mut().zip(v.iter()) {
                            *o += shift * vv;
                        }
                        self.mask_fixed(v, out);
                    }
                };
                match solve_system(
                    self.vertex_count(),
                    &self.fixed,
                    &rhs,
                    &diag,
                    options.cg_relative_tolerance,
                    options.max_cg_iterations,
                    &mut matvec,
                ) {
                    Ok((sol, iters)) => {
                        cg_total += iters;
                        delta = Some(sol);
                        break;
                    }
                    Err(e) => {
                        shift_base = if shift_base == 0.0 {
                            (max_diag * 1.0e-6).max(1.0e-14)
                        } else {
                            shift_base * 10.0
                        };
                        best_err = Some(e);
                    }
                }
            }
            let delta = match delta {
                Some(v) => v,
                None => {
                    return Err(best_err.unwrap_or_else(|| {
                        ClothError::LinearSolve("static Newton linear solve failed".into())
                    }));
                }
            };
            let gd: f64 = grad.iter().zip(delta.iter()).map(|(a, b)| a * b).sum();
            if !gd.is_finite() || gd >= 0.0 {
                return Err(ClothError::LinearSolve(
                    "static Newton direction is not a descent direction".into(),
                ));
            }
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..options.max_line_search {
                let mut x_try = x.clone();
                for a in 0..n_dof {
                    x_try[a] += alpha * delta[a];
                }
                let trial = self.evaluate_elastic(&x_try, false)?;
                if trial.energy <= energy + 1.0e-4 * alpha * gd {
                    x = x_try;
                    accepted = true;
                    iterations = iter + 1;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                return Err(ClothError::NotConverged {
                    iterations: iter + 1,
                    residual: force_norm,
                });
            }
        }
        if !converged {
            return Err(ClothError::NotConverged {
                iterations,
                residual: force_norm,
            });
        }
        self.positions = x;
        self.velocities.fill(0.0);
        Ok(MinimizeStats {
            iterations,
            force_norm,
            energy,
            cg_iterations: cg_total,
            converged,
        })
    }

    /// Projects penetrating vertices to the surface and applies the contact and friction impulses.
    ///
    /// The step has already moved each vertex with its velocity before the impulses. The change of
    /// the tangential velocity by friction therefore also moves the vertex back by `dv dt`; without
    /// this a sheet that should stick creeps by `g sin(theta) dt^2` per step.
    fn resolve_contacts(&mut self, dt: f64) {
        if self.contacts.is_empty() {
            return;
        }
        let contacts = self.contacts.clone();
        let mu = self.friction;
        let n = self.vertex_count();
        for _pass in 0..4 {
            let mut any_changed = false;
            for i in 0..n {
                let base = 3 * i;
                let mut p = Vec3::new(
                    self.positions[base],
                    self.positions[base + 1],
                    self.positions[base + 2],
                );
                let mut v = Vec3::new(
                    self.velocities[base],
                    self.velocities[base + 1],
                    self.velocities[base + 2],
                );
                let m = self.masses[i];
                let mut changed = false;
                for surf in &contacts {
                    if let Some((projected, normal)) = surf.project(p) {
                        p = projected;
                        let vn = v.dot(normal);
                        if vn < 0.0 {
                            let jn = m * (-vn);
                            v = v - normal * vn;
                            if mu > 0.0 {
                                let before = v;
                                let vt_norm = v.norm();
                                if vt_norm > 0.0 {
                                    let max_dv = mu * jn / m;
                                    if vt_norm <= max_dv {
                                        v = Vec3::new(0.0, 0.0, 0.0);
                                    } else {
                                        v = v * (1.0 - max_dv / vt_norm);
                                    }
                                }
                                p = p + (v - before) * dt;
                            }
                        }
                        changed = true;
                        any_changed = true;
                    }
                }
                if changed {
                    self.positions[base] = p.x;
                    self.positions[base + 1] = p.y;
                    self.positions[base + 2] = p.z;
                    self.velocities[base] = v.x;
                    self.velocities[base + 1] = v.y;
                    self.velocities[base + 2] = v.z;
                }
            }
            if !any_changed {
                break;
            }
        }
    }
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()))
}

fn solve_linear_model(
    model: &DynamicModel,
    system: &ClothSystem,
    rhs: &[f64],
    diag: &[f64],
    max_iterations: usize,
    relative_tolerance: f64,
    regularization: f64,
) -> Result<(Vec<f64>, usize), ClothError> {
    let max_diag = diag.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let mut shift = 0.0;
    let mut last_err = None;
    for attempt in 0..10 {
        let mut matvec = |v: &[f64], out: &mut [f64]| {
            out.fill(0.0);
            system.elastic_matvec(&model.tangent, model.elastic_scale, v, out);
            for i in 0..system.vertex_count() {
                let c = model.mass_coeff[i] + model.drag_coeff[i];
                for cc in 0..3 {
                    let idx = 3 * i + cc;
                    out[idx] += c * v[idx];
                }
            }
            if shift > 0.0 {
                for (o, vv) in out.iter_mut().zip(v.iter()) {
                    *o += shift * vv;
                }
            }
            system.mask_fixed(v, out);
        };
        match solve_system(
            system.vertex_count(),
            &system.fixed,
            rhs,
            diag,
            relative_tolerance,
            max_iterations,
            &mut matvec,
        ) {
            Ok((sol, iters)) => return Ok((sol, iters)),
            Err(e) => {
                shift = if attempt == 0 {
                    (regularization.max(1.0e-8) * max_diag).max(1.0e-14)
                } else {
                    shift * 10.0
                };
                last_err = Some(e);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| ClothError::LinearSolve("CG failed".into())))
}

const DENSE_LIMIT: usize = 850;

fn solve_system<F>(
    vertex_count: usize,
    fixed: &[bool],
    rhs: &[f64],
    diag: &[f64],
    relative_tolerance: f64,
    max_iterations: usize,
    matvec: &mut F,
) -> Result<(Vec<f64>, usize), ClothError>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let n = 3 * vertex_count;
    if rhs.len() != n {
        return Err(ClothError::DimensionMismatch {
            expected: n,
            found: rhs.len(),
        });
    }
    let mut free = Vec::new();
    for i in 0..vertex_count {
        if !fixed[i] {
            free.push(3 * i);
            free.push(3 * i + 1);
            free.push(3 * i + 2);
        }
    }
    if free.len() <= DENSE_LIMIT {
        return solve_dense(&free, rhs, matvec);
    }
    pcg(rhs, diag, relative_tolerance, max_iterations, matvec)
}

fn solve_dense<F>(
    free: &[usize],
    rhs: &[f64],
    matvec: &mut F,
) -> Result<(Vec<f64>, usize), ClothError>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let m = free.len();
    let n = rhs.len();
    let mut a = vec![0.0_f64; m * m];
    let mut v = vec![0.0_f64; n];
    let mut out = vec![0.0_f64; n];
    for (j, &col) in free.iter().enumerate() {
        v[col] = 1.0;
        matvec(&v, &mut out);
        for (i, &row) in free.iter().enumerate() {
            a[i * m + j] = out[row];
        }
        v[col] = 0.0;
    }
    // Symmetrise for roundoff.
    for i in 0..m {
        for j in (i + 1)..m {
            let avg = 0.5 * (a[i * m + j] + a[j * m + i]);
            a[i * m + j] = avg;
            a[j * m + i] = avg;
        }
    }
    // In-place Cholesky (lower triangle in a).
    for j in 0..m {
        let mut sum = a[j * m + j];
        for k in 0..j {
            let l = a[j * m + k];
            sum -= l * l;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(ClothError::LinearSolve(
                "dense Cholesky encountered a non-positive pivot".into(),
            ));
        }
        let diag_val = sum.sqrt();
        a[j * m + j] = diag_val;
        for i in (j + 1)..m {
            let mut s = a[i * m + j];
            for k in 0..j {
                s -= a[i * m + k] * a[j * m + k];
            }
            a[i * m + j] = s / diag_val;
        }
    }
    let mut y = vec![0.0; m];
    for i in 0..m {
        let mut s = rhs[free[i]];
        for k in 0..i {
            s -= a[i * m + k] * y[k];
        }
        y[i] = s / a[i * m + i];
    }
    let mut x_free = vec![0.0; m];
    for i in (0..m).rev() {
        let mut s = y[i];
        for k in (i + 1)..m {
            s -= a[k * m + i] * x_free[k];
        }
        x_free[i] = s / a[i * m + i];
    }
    let mut x = vec![0.0; n];
    for (idx, &dof) in free.iter().enumerate() {
        x[dof] = x_free[idx];
    }
    Ok((x, m))
}

fn pcg<F>(
    b: &[f64],
    diag: &[f64],
    relative_tolerance: f64,
    max_iterations: usize,
    matvec: &mut F,
) -> Result<(Vec<f64>, usize), ClothError>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let n = b.len();
    let b_norm = dot(b, b).sqrt();
    let mut x = vec![0.0; n];
    if b_norm <= 1.0e-30 {
        return Ok((x, 0));
    }
    let mut r = b.to_vec();
    let mut z = vec![0.0; n];
    for i in 0..n {
        let d = diag[i];
        z[i] = if d.is_finite() && d > 0.0 {
            r[i] / d
        } else {
            r[i]
        };
    }
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![0.0; n];
    for k in 0..max_iterations {
        let iterations = k + 1;
        matvec(&p, &mut ap);
        let pap = dot(&p, &ap);
        if !pap.is_finite() || pap <= 0.0 {
            return Err(ClothError::LinearSolve(
                "conjugate gradient encountered a non-positive curvature".into(),
            ));
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let r_norm = dot(&r, &r).sqrt();
        if r_norm <= relative_tolerance * b_norm {
            return Ok((x, iterations));
        }
        for i in 0..n {
            let d = diag[i];
            z[i] = if d.is_finite() && d > 0.0 {
                r[i] / d
            } else {
                r[i]
            };
        }
        let rz_new = dot(&r, &z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(ClothError::LinearSolve(
                "conjugate gradient preconditioner lost positivity".into(),
            ));
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    Err(ClothError::LinearSolve(format!(
        "conjugate gradient did not converge in {max_iterations} iterations"
    )))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}
