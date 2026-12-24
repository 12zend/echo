//! Implicit enthalpy-method time stepping on a finite-volume mesh.
//!
//! Each backward-Euler step solves, for every cell `p`,
//!
//! `V_p (H_p − H_p⁰) = Δt · Σ_faces G (T_q − T_p) + Δt · Σ_boundary Q`,
//!
//! where `T(H)` and the conductance `G` depend on the state. The enthalpy is the
//! conserved variable, so the energy balance holds to the Newton tolerance.
//!
//! Terms: PH-06-002, PH-06-005, PH-06-009, PH-06-018

use core::fmt;

use echo_core::units::{Dimensionless, Energy, Temperature, Time};

use super::linalg::bicgstab_jacobi;
use super::material::{PhaseMaterial, PhaseValues};
use super::mesh::{Boundary, Mesh};

/// Iteration controls. The defaults are the ones the tests use.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolverSettings {
    /// Newton stop: `‖R‖₁ ≤ tol · scale`, with `scale` the sum of |enthalpy| and flux terms.
    pub newton_relative_tolerance: f64,
    /// BiCGSTAB stop: `‖r‖₂ ≤ tol · ‖b‖₂`.
    pub linear_relative_tolerance: f64,
    /// Maximum Newton iterations per step.
    pub max_newton_iterations: usize,
    /// Maximum BiCGSTAB iterations per Newton step.
    pub max_linear_iterations: usize,
}

impl Default for SolverSettings {
    fn default() -> Self {
        Self {
            newton_relative_tolerance: 1e-13,
            linear_relative_tolerance: 1e-14,
            max_newton_iterations: 60,
            max_linear_iterations: 20_000,
        }
    }
}

/// Errors from building the solver or stepping it.
#[derive(Clone, Debug, PartialEq)]
pub enum SolveError {
    /// Input arrays do not match the mesh, or a value is out of range.
    InvalidInput(String),
    /// Newton did not reach the tolerance in the allowed number of iterations.
    NewtonNotConverged {
        /// Iterations performed.
        iterations: usize,
        /// Last relative residual.
        relative_residual: f64,
    },
    /// The inner Krylov solve broke down or did not converge.
    LinearSolveFailed {
        /// Newton iteration in which the failure occurred.
        newton_iteration: usize,
    },
}

impl fmt::Display for SolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::NewtonNotConverged {
                iterations,
                relative_residual,
            } => write!(
                f,
                "Newton did not converge after {iterations} iterations (relative residual {relative_residual:e})"
            ),
            Self::LinearSolveFailed { newton_iteration } => {
                write!(
                    f,
                    "inner linear solve failed at Newton iteration {newton_iteration}"
                )
            }
        }
    }
}

impl std::error::Error for SolveError {}

/// Diagnostics of one time step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepReport {
    /// Newton iterations performed.
    pub newton_iterations: usize,
    /// Total BiCGSTAB iterations over all Newton iterations.
    pub linear_iterations: usize,
    /// Final relative residual of the energy equation.
    pub relative_residual: f64,
    /// Energy that entered the domain through the boundaries during the step.
    pub boundary_inflow: Energy,
}

/// Implicit enthalpy-method solver.
///
/// Terms: PH-06-002, PH-06-005, PH-06-009, PH-06-018
#[derive(Clone, Debug)]
pub struct EnthalpySolver {
    mesh: Mesh,
    props: Vec<PhaseValues>,
    enthalpy: Vec<f64>,
    initial_enthalpy: Vec<f64>,
    time: f64,
    supplied: f64,
    settings: SolverSettings,
}

/// State derived from an enthalpy vector.
struct Evaluated {
    temperature: Vec<f64>,
    d_t_d_h: Vec<f64>,
    face_g: Vec<f64>,
    boundary_g: Vec<f64>,
    boundary_q: Vec<f64>,
}

impl EnthalpySolver {
    /// Creates a solver from a mesh, the materials, the material index of each cell, and the
    /// initial temperature of each cell.
    ///
    /// Terms: PH-06-009, PH-06-018
    pub fn new<M: PhaseMaterial>(
        mesh: Mesh,
        materials: &[M],
        cell_material: &[usize],
        initial: &[Temperature],
    ) -> Result<Self, SolveError> {
        let n = mesh.cell_count();
        if cell_material.len() != n || initial.len() != n {
            return Err(SolveError::InvalidInput(format!(
                "mesh has {n} cells, but cell_material has {} and initial has {}",
                cell_material.len(),
                initial.len()
            )));
        }
        let values: Vec<PhaseValues> = materials.iter().map(PhaseValues::from_material).collect();
        let mut props = Vec::with_capacity(n);
        for &m in cell_material {
            let v = values.get(m).ok_or_else(|| {
                SolveError::InvalidInput(format!("material index {m} out of range"))
            })?;
            props.push(v.clone());
        }
        for (c, v) in props.iter().enumerate() {
            if !(v.rho > 0.0 && v.cs > 0.0 && v.cl > 0.0 && v.ks > 0.0 && v.kl > 0.0 && v.lh >= 0.0)
            {
                return Err(SolveError::InvalidInput(format!(
                    "cell {c} has a non-physical property"
                )));
            }
        }
        let enthalpy: Vec<f64> = (0..n)
            .map(|c| props[c].enthalpy(initial[c].value()))
            .collect();
        Ok(Self {
            mesh,
            props,
            initial_enthalpy: enthalpy.clone(),
            enthalpy,
            time: 0.0,
            supplied: 0.0,
            settings: SolverSettings::default(),
        })
    }

    /// Replaces the iteration settings.
    pub fn with_settings(mut self, settings: SolverSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Advances the solution by `dt` (backward Euler, Newton inside).
    ///
    /// Terms: PH-06-005
    pub fn step(&mut self, dt: Time) -> Result<StepReport, SolveError> {
        let dt = dt.value();
        if !(dt > 0.0 && dt.is_finite()) {
            return Err(SolveError::InvalidInput(
                "time step must be positive and finite".into(),
            ));
        }
        let n = self.enthalpy.len();
        let vol: Vec<f64> = self.mesh.volumes.clone();
        let h_old = self.enthalpy.clone();
        let mut h = h_old.clone();
        let mut newton = 0;
        let mut linear = 0;
        let mut rel;
        let mut ev;
        loop {
            ev = self.evaluate(&h);
            let (res, contrib_abs, floor) = self.residual(&h, &h_old, &ev, dt);
            let norm1: f64 = res.iter().map(|r| r.abs()).sum();
            // Scale by the size of the balance terms (stored change and gross flux), not by the
            // absolute enthalpy, which carries the 0 K reference and can be far larger.
            let scale = vol
                .iter()
                .zip(h.iter().zip(&h_old))
                .map(|(v, (x, o))| v * (x - o).abs())
                .sum::<f64>()
                + dt * contrib_abs;
            rel = norm1 / scale.max(f64::MIN_POSITIVE);
            // Converged if the relative residual is small, or if it is at the roundoff floor.
            if rel <= self.settings.newton_relative_tolerance
                || norm1 <= 64.0 * f64::EPSILON * floor
            {
                break;
            }
            if newton >= self.settings.max_newton_iterations {
                return Err(SolveError::NewtonNotConverged {
                    iterations: newton,
                    relative_residual: rel,
                });
            }
            newton += 1;

            // Jacobian J = V + dt · L · diag(dT/dH). L is the weighted graph Laplacian.
            let mut diag = vol.clone();
            let mut lap_diag = vec![0.0; n];
            for (f, face) in self.mesh.faces.iter().enumerate() {
                let g = ev.face_g[f];
                lap_diag[face.a] += g;
                lap_diag[face.b] += g;
            }
            for (b, bf) in self.mesh.boundaries.iter().enumerate() {
                lap_diag[bf.cell] += ev.boundary_g[b];
            }
            for p in 0..n {
                diag[p] += dt * lap_diag[p] * ev.d_t_d_h[p];
            }
            let diag_inv: Vec<f64> = diag.iter().map(|d| 1.0 / d).collect();
            let d_t = ev.d_t_d_h.clone();
            let faces = &self.mesh.faces;
            let boundaries = &self.mesh.boundaries;
            let face_g = &ev.face_g;
            let boundary_g = &ev.boundary_g;
            let vol_ref = &vol;
            let mut apply = |x: &[f64], y: &mut [f64]| {
                let dx: Vec<f64> = (0..n).map(|p| d_t[p] * x[p]).collect();
                for p in 0..n {
                    y[p] = vol_ref[p] * x[p];
                }
                for (f, face) in faces.iter().enumerate() {
                    let flow = dt * face_g[f] * (dx[face.a] - dx[face.b]);
                    y[face.a] += flow;
                    y[face.b] -= flow;
                }
                for (b, bf) in boundaries.iter().enumerate() {
                    y[bf.cell] += dt * boundary_g[b] * dx[bf.cell];
                }
            };
            let rhs: Vec<f64> = res.iter().map(|r| -r).collect();
            let mut delta = vec![0.0; n];
            let iters = bicgstab_jacobi(
                &mut apply,
                &diag_inv,
                &rhs,
                &mut delta,
                self.settings.linear_relative_tolerance,
                self.settings.max_linear_iterations,
            )
            .ok_or(SolveError::LinearSolveFailed {
                newton_iteration: newton,
            })?;
            linear += iters;
            for p in 0..n {
                h[p] += delta[p];
            }
        }
        let inflow: f64 = ev.boundary_q.iter().sum();
        self.enthalpy = h;
        self.time += dt;
        self.supplied += dt * inflow;
        Ok(StepReport {
            newton_iterations: newton,
            linear_iterations: linear,
            relative_residual: rel,
            boundary_inflow: Energy::new(dt * inflow),
        })
    }

    /// Current time since construction.
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }

    /// Temperature of every cell.
    pub fn temperatures(&self) -> Vec<Temperature> {
        self.enthalpy
            .iter()
            .zip(&self.props)
            .map(|(&h, p)| Temperature::new(p.state(h).0))
            .collect()
    }

    /// Liquid fraction of every cell (0 solid, 1 liquid).
    pub fn liquid_fraction(&self) -> Vec<Dimensionless> {
        self.enthalpy
            .iter()
            .zip(&self.props)
            .map(|(&h, p)| Dimensionless::new(p.state(h).1))
            .collect()
    }

    /// Total thermal energy of the domain, relative to 0 K for the solid.
    pub fn stored_energy(&self) -> Energy {
        let e: f64 = self
            .enthalpy
            .iter()
            .zip(&self.mesh.volumes)
            .map(|(h, v)| h * v)
            .sum();
        Energy::new(e)
    }

    /// Change of the stored energy since construction, summed as `Σ V (H − H₀)` cell by cell.
    /// Use this for balance checks: differences of the absolute energy lose digits to the 0 K reference.
    pub fn stored_energy_change(&self) -> Energy {
        let e: f64 = self
            .enthalpy
            .iter()
            .zip(&self.initial_enthalpy)
            .zip(&self.mesh.volumes)
            .map(|((h, h0), v)| v * (h - h0))
            .sum();
        Energy::new(e)
    }

    /// Cumulative energy that has entered through the boundaries since construction.
    pub fn supplied_energy(&self) -> Energy {
        Energy::new(self.supplied)
    }

    /// Mesh used by the solver.
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// Evaluates temperature, dT/dH and conductances for the enthalpy vector `h`.
    fn evaluate(&self, h: &[f64]) -> Evaluated {
        let n = h.len();
        let mut temperature = vec![0.0; n];
        let mut d_t_d_h = vec![0.0; n];
        let mut cond = vec![0.0; n];
        for c in 0..n {
            let p = &self.props[c];
            let (t, phi, d) = p.state(h[c]);
            temperature[c] = t;
            d_t_d_h[c] = d;
            cond[c] = p.conductivity(t, phi);
        }
        // Harmonic mean of conductivities across the face, times the geometric factor.
        let face_g = self
            .mesh
            .faces
            .iter()
            .map(|f| {
                let (ka, kb) = (cond[f.a], cond[f.b]);
                2.0 * ka * kb / (ka + kb) * f.geometry
            })
            .collect();
        let mut boundary_g = Vec::with_capacity(self.mesh.boundaries.len());
        let mut boundary_q = Vec::with_capacity(self.mesh.boundaries.len());
        for bf in &self.mesh.boundaries {
            let k = cond[bf.cell];
            let t = temperature[bf.cell];
            let cond_resistance = bf.half_distance / (k * bf.area);
            let (g, q) = match bf.condition {
                Boundary::Insulated => (0.0, 0.0),
                Boundary::Temperature(tb) => {
                    let g = 1.0 / cond_resistance;
                    (g, g * (tb.value() - t))
                }
                Boundary::HeatFlux(qf) => (0.0, qf.value() * bf.area),
                Boundary::Convection {
                    coefficient,
                    ambient,
                } => {
                    let g = 1.0 / (cond_resistance + 1.0 / (coefficient.value() * bf.area));
                    (g, g * (ambient.value() - t))
                }
            };
            boundary_g.push(g);
            boundary_q.push(q);
        }
        Evaluated {
            temperature,
            d_t_d_h,
            face_g,
            boundary_g,
            boundary_q,
        }
    }

    /// Residual of the energy equation. Also returns the gross flux magnitude `Σ |G ΔT|`
    /// over all faces and boundaries. The residual is measured against that scale, because
    /// the net flux vanishes at steady state while its roundoff does not.
    ///
    /// Returns the residual, the gross flux `Σ |G ΔT|`, and the roundoff floor `Σ G (|T_a| + |T_b|)`
    /// (absolute temperatures enter the flux sums, so their rounding sets the smallest residual that
    /// can be resolved).
    fn residual(&self, h: &[f64], h_old: &[f64], ev: &Evaluated, dt: f64) -> (Vec<f64>, f64, f64) {
        let n = h.len();
        let mut contrib = vec![0.0; n];
        let mut gross = 0.0;
        let mut floor = 0.0;
        for (f, face) in self.mesh.faces.iter().enumerate() {
            let g = ev.face_g[f];
            let (ta, tb) = (ev.temperature[face.a], ev.temperature[face.b]);
            contrib[face.a] += g * (tb - ta);
            contrib[face.b] += g * (ta - tb);
            gross += g * (tb - ta).abs();
            floor += g * (ta.abs() + tb.abs());
        }
        for (b, bf) in self.mesh.boundaries.iter().enumerate() {
            contrib[bf.cell] += ev.boundary_q[b];
            gross += ev.boundary_q[b].abs();
            floor += ev.boundary_q[b].abs() + ev.boundary_g[b] * ev.temperature[bf.cell].abs();
        }
        let res = (0..n)
            .map(|p| self.mesh.volumes[p] * (h[p] - h_old[p]) - dt * contrib[p])
            .collect();
        (res, gross, dt * floor)
    }
}
