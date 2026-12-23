//! Finite-deformation hyperelasticity: compressible Neo-Hookean model on the
//! same tetrahedral mesh as the linear solver.
//!
//! The strain energy density per unit reference volume is
//!
//! ```text
//! W(F) = (μ/2)(tr(FᵀF) − 3) − μ ln J + (λ/2)(ln J)²,   J = det F,
//! ```
//!
//! with first Piola–Kirchhoff stress
//!
//! ```text
//! P = μ F + (λ ln J − μ) F⁻ᵀ.
//! ```
//!
//! In the incompressible limit (`J = 1`) this reduces to the Gaussian-network
//! rubber result `P_uniaxial = μ(λ − λ⁻²)` (PH-04-044). The displacement
//! formulation uses a total-Lagrangian Newton iteration with the consistent
//! tangent and a Jacobi-preconditioned CG solve at each Newton step.
//!
//! Terms: PH-04-044, PH-04-043, PH-04-013, PH-04-001

#![allow(clippy::needless_range_loop)]

use echo_core::math::Vec3;
use echo_core::units::{Energy, Force, Pressure};

use super::fem::{SolveOptions, SparseMatrix, TetMesh, preconditioned_conjugate_gradient};
use super::material::ElasticError;

/// Fourth-order spatial/material tangent `A_{aA bB}`.
type Tangent = [[[[f64; 3]; 3]; 3]; 3];

/// Compressible Neo-Hookean material parameters.
///
/// Terms: PH-04-044
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeoHookean {
    shear: Pressure,
    lambda: Pressure,
}

/// State of an incompressible Neo-Hookean uniaxial stretch.
///
/// Terms: PH-04-044, PH-04-043
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UniaxialState {
    /// Axial stretch ratio `λ`.
    pub stretch: f64,
    /// Transverse stretch ratio `λ_t = λ⁻¹ᐟ²`.
    pub transverse_stretch: f64,
    /// Nominal (engineering) stress `P = μ(λ − λ⁻²)` referenced to the
    /// undeformed area (Pa).
    pub nominal_stress: Pressure,
    /// Strain energy density per unit reference volume (Pa = J m⁻³).
    pub energy_density: Pressure,
}

impl NeoHookean {
    /// Creates a compressible Neo-Hookean material from the shear modulus `μ`
    /// and first Lamé parameter `λ`.
    ///
    /// Requires `μ > 0` and positive bulk modulus `K = λ + 2μ/3 > 0`.
    ///
    /// Terms: PH-04-044
    pub fn new(shear: Pressure, lambda: Pressure) -> Result<Self, ElasticError> {
        let mu = shear.value();
        let lam = lambda.value();
        if !mu.is_finite() || mu <= 0.0 {
            return Err(ElasticError::InvalidMaterial(
                "shear modulus must be positive and finite".into(),
            ));
        }
        if !lam.is_finite() {
            return Err(ElasticError::InvalidMaterial(
                "Lamé parameter must be finite".into(),
            ));
        }
        if lam + 2.0 * mu / 3.0 <= 0.0 {
            return Err(ElasticError::InvalidMaterial(
                "bulk modulus must be positive".into(),
            ));
        }
        Ok(Self {
            shear: Pressure::new(mu),
            lambda: Pressure::new(lam),
        })
    }

    /// Creates a Neo-Hookean material with the small-strain constants
    /// `E` and `ν` of an isotropic elastic body.
    ///
    /// Terms: PH-04-044, PH-04-043
    pub fn from_young_poisson(young: Pressure, poisson: f64) -> Result<Self, ElasticError> {
        let e = young.value();
        if !e.is_finite() || e <= 0.0 {
            return Err(ElasticError::InvalidMaterial(
                "Young's modulus must be positive and finite".into(),
            ));
        }
        if !poisson.is_finite() || poisson <= -1.0 || poisson >= 0.5 {
            return Err(ElasticError::InvalidMaterial(format!(
                "Poisson's ratio must lie in (-1, 0.5), got {poisson}"
            )));
        }
        let mu = e / (2.0 * (1.0 + poisson));
        let lambda = e * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
        Self::new(Pressure::new(mu), Pressure::new(lambda))
    }

    /// Shear modulus `μ` (Pa).
    ///
    /// Terms: PH-04-044
    pub fn shear(&self) -> Pressure {
        self.shear
    }

    /// First Lamé parameter `λ` (Pa).
    ///
    /// Terms: PH-04-044
    pub fn lambda(&self) -> Pressure {
        self.lambda
    }

    /// Strain energy density per unit reference volume `W(F)` (Pa).
    ///
    /// Terms: PH-04-044
    pub fn strain_energy(&self, f: [[f64; 3]; 3]) -> Result<Pressure, ElasticError> {
        let j = det3(f);
        if !j.is_finite() || j <= 0.0 {
            return Err(ElasticError::InvalidInput(
                "deformation gradient must have positive determinant".into(),
            ));
        }
        let mu = self.shear.value();
        let lambda = self.lambda.value();
        let i1 = i1_of(&f);
        let ln_j = j.ln();
        Ok(Pressure::new(
            0.5 * mu * (i1 - 3.0) - mu * ln_j + 0.5 * lambda * ln_j * ln_j,
        ))
    }

    /// First Piola–Kirchhoff stress `P = ∂W/∂F` (Pa).
    ///
    /// Terms: PH-04-044
    pub fn first_piola(&self, f: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], ElasticError> {
        let j = det3(f);
        if !j.is_finite() || j <= 0.0 {
            return Err(ElasticError::InvalidInput(
                "deformation gradient must have positive determinant".into(),
            ));
        }
        let fit = inverse_transpose(&f, j);
        let mu = self.shear.value();
        let lambda = self.lambda.value();
        let ln_j = j.ln();
        let coeff = lambda * ln_j - mu;
        let mut p = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for big_a in 0..3 {
                p[a][big_a] = mu * f[a][big_a] + coeff * fit[a][big_a];
            }
        }
        Ok(p)
    }

    /// Lateral stretch `λ_t` of a compressible Neo-Hookean cube under uniaxial
    /// nominal traction with zero lateral tractions.
    ///
    /// Solves `μ λ_t² + λ ln(λ λ_t²) − μ = 0` for `λ_t > 0`.
    ///
    /// Terms: PH-04-044, PH-04-043
    pub fn uniaxial_lateral_stretch(&self, stretch: f64) -> Result<f64, ElasticError> {
        if !stretch.is_finite() || stretch <= 0.0 {
            return Err(ElasticError::InvalidInput(
                "stretch must be positive and finite".into(),
            ));
        }
        let mu = self.shear.value();
        let lambda = self.lambda.value();
        if lambda == 0.0 {
            return Ok(1.0);
        }
        let f = |lt: f64| mu * lt * lt + lambda * (stretch * lt * lt).ln() - mu;
        let mut lo = 1e-12f64;
        let mut hi = 1.0f64;
        while f(hi) < 0.0 {
            hi *= 2.0;
            if hi > 1e12 {
                return Err(ElasticError::InvalidInput(
                    "could not bracket lateral stretch".into(),
                ));
            }
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if f(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo <= 1e-15 * hi.max(1.0) {
                break;
            }
        }
        Ok(0.5 * (lo + hi))
    }

    /// Nominal axial stress `P₁₁` under uniaxial traction for a compressible
    /// Neo-Hookean material at axial stretch `λ`.
    ///
    /// Terms: PH-04-044
    pub fn uniaxial_nominal_stress(&self, stretch: f64) -> Result<Pressure, ElasticError> {
        if !stretch.is_finite() || stretch <= 0.0 {
            return Err(ElasticError::InvalidInput(
                "stretch must be positive and finite".into(),
            ));
        }
        let mu = self.shear.value();
        let lambda = self.lambda.value();
        let lt = self.uniaxial_lateral_stretch(stretch)?;
        let ln_j = (stretch * lt * lt).ln();
        Ok(Pressure::new(mu * stretch + (lambda * ln_j - mu) / stretch))
    }
}

/// Incompressible Gaussian-network (Neo-Hookean) uniaxial tension state.
///
/// `P = μ (λ − λ⁻²)`, `λ_t = λ⁻¹ᐟ²`,
/// `W = (μ/2)(λ² + 2/λ − 3)`.
///
/// Terms: PH-04-044, PH-04-043
pub fn uniaxial_incompressible(
    shear: Pressure,
    stretch: f64,
) -> Result<UniaxialState, ElasticError> {
    let mu = shear.value();
    if !mu.is_finite() || mu <= 0.0 {
        return Err(ElasticError::InvalidMaterial(
            "shear modulus must be positive and finite".into(),
        ));
    }
    if !stretch.is_finite() || stretch <= 0.0 {
        return Err(ElasticError::InvalidInput(
            "stretch must be positive and finite".into(),
        ));
    }
    let inv2 = 1.0 / (stretch * stretch);
    Ok(UniaxialState {
        stretch,
        transverse_stretch: 1.0 / stretch.sqrt(),
        nominal_stress: Pressure::new(mu * (stretch - inv2)),
        energy_density: Pressure::new(0.5 * mu * (stretch * stretch + 2.0 / stretch - 3.0)),
    })
}

/// Options for the hyperelastic Newton–PCG solver.
///
/// Terms: PH-04-044
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyperelasticOptions {
    /// Relative residual tolerance for the Newton iteration.
    pub newton_tolerance: f64,
    /// Maximum Newton iterations per load step.
    pub max_newton_iterations: usize,
    /// Number of load steps used to reach the prescribed boundary state.
    ///
    /// Near-incompressible materials (for example `ν = 0.495`) may require
    /// many more steps, such as 200, to keep every trial state on a
    /// positive-definite branch of the tangent.
    pub load_steps: usize,
    /// PCG options for each tangent solve.
    pub pcg: SolveOptions,
}

impl Default for HyperelasticOptions {
    fn default() -> Self {
        Self {
            newton_tolerance: 1e-9,
            max_newton_iterations: 30,
            load_steps: 4,
            pcg: SolveOptions::default(),
        }
    }
}

/// Converged finite-deformation Neo-Hookean solution.
///
/// Terms: PH-04-044
#[derive(Clone, Debug)]
pub struct HyperelasticSolution {
    mesh: TetMesh,
    material: NeoHookean,
    displacement: Vec<Vec3<f64>>,
    loads: Vec<Vec3<f64>>,
    reactions: Vec<Vec3<f64>>,
    total_energy: Energy,
    newton_iterations: usize,
    residual_norm: f64,
}

/// Solves a static finite-deformation Neo-Hookean boundary value problem on a
/// tetrahedral mesh.
///
/// `prescribed[i][c]` gives fixed displacement components in metres for node
/// `i` (`0 = x`, `1 = y`, `2 = z`); `None` leaves the component free.
/// `loads[i]` are dead nodal forces in newtons. Load stepping ramps both from
/// zero to the target before Newton convergence at the final step.
///
/// Terms: PH-04-044, PH-04-001
pub fn solve_neo_hookean(
    mesh: &TetMesh,
    material: &NeoHookean,
    prescribed: &[[Option<f64>; 3]],
    loads: &[Vec3<f64>],
    options: &HyperelasticOptions,
) -> Result<HyperelasticSolution, ElasticError> {
    let n_nodes = mesh.node_count();
    if prescribed.len() != n_nodes || loads.len() != n_nodes {
        return Err(ElasticError::InvalidInput(
            "boundary and load arrays must have one entry per node".into(),
        ));
    }
    if options.load_steps == 0 {
        return Err(ElasticError::InvalidInput(
            "load_steps must be at least 1".into(),
        ));
    }
    let ndof = 3 * n_nodes;
    let fixed: Vec<bool> = (0..ndof)
        .map(|d| prescribed[d / 3][d % 3].is_some())
        .collect();
    let free: Vec<usize> = (0..ndof).filter(|&d| !fixed[d]).collect();
    let mut free_map = vec![usize::MAX; ndof];
    for (k, &d) in free.iter().enumerate() {
        free_map[d] = k;
    }
    let mut u = vec![0.0f64; ndof];
    let mut total_newton = 0usize;
    let mut final_residual = 0.0f64;

    for step in 1..=options.load_steps {
        let scale = step as f64 / options.load_steps as f64;
        let loads_step: Vec<Vec3<f64>> = loads.iter().map(|f| *f * scale).collect();
        let f_ext = expand_loads(&loads_step);
        // Set the prescribed degrees of freedom exactly for this load step.
        for d in 0..ndof {
            if let Some(value) = prescribed[d / 3][d % 3] {
                u[d] = value * scale;
            }
        }
        let mut converged = false;
        let mut residual_norm = f64::INFINITY;
        for _ in 0..options.max_newton_iterations {
            total_newton += 1;
            let assembled = assemble_hyperelastic(mesh, material, &u)?;
            let mut residual = vec![0.0f64; free.len()];
            for (k, &d) in free.iter().enumerate() {
                residual[k] = f_ext[d] - assembled.internal[d];
            }
            residual_norm = norm(&residual);
            let force_scale = norm(&f_ext).max(norm(&assembled.internal)).max(1.0);
            if residual_norm <= options.newton_tolerance * force_scale {
                converged = true;
                break;
            }
            let mut triplets = Vec::with_capacity(assembled.tangent.len());
            for (row, col, val) in assembled.tangent {
                let r = free_map[row];
                let c = free_map[col];
                if r != usize::MAX && c != usize::MAX {
                    triplets.push((r, c, val));
                }
            }
            if free.is_empty() {
                converged = residual_norm == 0.0;
                break;
            }
            let k_ff = SparseMatrix::from_triplets(free.len(), &triplets);
            let mut delta = vec![0.0f64; free.len()];
            let report = preconditioned_conjugate_gradient(
                &k_ff,
                &residual,
                &mut delta,
                options.pcg.tolerance,
                options.pcg.max_iterations,
            )?;
            if !report.converged {
                return Err(ElasticError::SolveNotConverged {
                    iterations: report.iterations,
                    residual: report.residual_norm,
                });
            }
            for (k, &d) in free.iter().enumerate() {
                u[d] += delta[k];
            }
        }
        if !converged {
            return Err(ElasticError::SolveNotConverged {
                iterations: total_newton,
                residual: residual_norm,
            });
        }
        if step == options.load_steps {
            final_residual = residual_norm;
        }
    }

    let assembled = assemble_hyperelastic(mesh, material, &u)?;
    let r_int = assembled.internal;
    let energy = assembled.energy;
    let f_ext = expand_loads(loads);
    let reactions: Vec<Vec3<f64>> = (0..n_nodes)
        .map(|i| {
            Vec3::new(
                r_int[3 * i] - f_ext[3 * i],
                r_int[3 * i + 1] - f_ext[3 * i + 1],
                r_int[3 * i + 2] - f_ext[3 * i + 2],
            )
        })
        .collect();
    let displacement: Vec<Vec3<f64>> = (0..n_nodes)
        .map(|i| Vec3::new(u[3 * i], u[3 * i + 1], u[3 * i + 2]))
        .collect();
    Ok(HyperelasticSolution {
        mesh: mesh.clone(),
        material: *material,
        displacement,
        loads: loads.to_vec(),
        reactions,
        total_energy: Energy::new(energy),
        newton_iterations: total_newton,
        residual_norm: final_residual,
    })
}

/// Element-assembled internal forces, tangent triplets and total energy.
struct Assembled {
    internal: Vec<f64>,
    tangent: Vec<(usize, usize, f64)>,
    energy: f64,
}

/// Assembles internal nodal forces, consistent tangent triplets and total
/// strain energy for a displacement vector.
fn assemble_hyperelastic(
    mesh: &TetMesh,
    material: &NeoHookean,
    u: &[f64],
) -> Result<Assembled, ElasticError> {
    let ndof = u.len();
    let mut internal = vec![0.0f64; ndof];
    let mu = material.shear().value();
    let lambda = material.lambda().value();
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(mesh.element_count() * 144);
    let mut energy = 0.0f64;
    for e in 0..mesh.element_count() {
        let (grad, volume) = tet_geometry(mesh, e);
        let t = mesh.tets()[e];
        let mut fe = [[0.0f64; 3]; 3]; // F = I + Σ_i u_i ⊗ ∇N_i
        for a in 0..3 {
            fe[a][a] = 1.0;
        }
        for (i, &node) in t.iter().enumerate() {
            let ux = u[3 * node];
            let uy = u[3 * node + 1];
            let uz = u[3 * node + 2];
            let g = grad[i];
            for big_a in 0..3 {
                fe[0][big_a] += ux * g[big_a];
                fe[1][big_a] += uy * g[big_a];
                fe[2][big_a] += uz * g[big_a];
            }
        }
        let j = det3(fe);
        if !j.is_finite() || j <= 0.0 {
            return Err(ElasticError::InvertedElement { element: e });
        }
        let fit = inverse_transpose(&fe, j);
        let ln_j = j.ln();
        let coeff = lambda * ln_j - mu;
        let mut p = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for big_a in 0..3 {
                p[a][big_a] = mu * fe[a][big_a] + coeff * fit[a][big_a];
            }
        }
        let i1 = i1_of(&fe);
        energy += volume * (0.5 * mu * (i1 - 3.0) - mu * ln_j + 0.5 * lambda * ln_j * ln_j);

        // Internal nodal forces: f_{i,a} = V P_{aA} ∂N_i/∂X_A.
        for (i, &node) in t.iter().enumerate() {
            let g = grad[i];
            for a in 0..3 {
                let mut sum = 0.0;
                for big_a in 0..3 {
                    sum += p[a][big_a] * g[big_a];
                }
                internal[3 * node + a] += volume * sum;
            }
        }

        // Consistent tangent A_{aA bB}.
        let mut a_tensor: Tangent = [[[[0.0f64; 3]; 3]; 3]; 3];
        for a in 0..3 {
            for big_a in 0..3 {
                for b in 0..3 {
                    for big_b in 0..3 {
                        let delta_ab = if a == b { 1.0 } else { 0.0 };
                        let delta_ab_upper = if big_a == big_b { 1.0 } else { 0.0 };
                        let mut val = mu * delta_ab * delta_ab_upper
                            + lambda * fit[a][big_a] * fit[b][big_b]
                            - coeff * fit[a][big_b] * fit[b][big_a];
                        if val == 0.0 {
                            val = 0.0;
                        }
                        a_tensor[a][big_a][b][big_b] = val;
                    }
                }
            }
        }
        for i in 0..4 {
            let gi = grad[i];
            let ni = t[i];
            for j in 0..4 {
                let gj = grad[j];
                let nj = t[j];
                for a in 0..3 {
                    for b in 0..3 {
                        let mut sum = 0.0;
                        for big_a in 0..3 {
                            for big_b in 0..3 {
                                sum += gi[big_a] * a_tensor[a][big_a][b][big_b] * gj[big_b];
                            }
                        }
                        let val = volume * sum;
                        if val != 0.0 {
                            triplets.push((3 * ni + a, 3 * nj + b, val));
                        }
                    }
                }
            }
        }
    }
    Ok(Assembled {
        internal,
        tangent: triplets,
        energy,
    })
}

fn tet_geometry(mesh: &TetMesh, element: usize) -> ([[f64; 3]; 4], f64) {
    let t = mesh.tets()[element];
    let p0 = mesh.nodes()[t[0]];
    let a = mesh.nodes()[t[1]] - p0;
    let b = mesh.nodes()[t[2]] - p0;
    let c = mesh.nodes()[t[3]] - p0;
    let det = a.dot(b.cross(c));
    let volume = det / 6.0;
    let g1 = b.cross(c) * (1.0 / det);
    let g2 = c.cross(a) * (1.0 / det);
    let g3 = a.cross(b) * (1.0 / det);
    let g0 = -(g1 + g2 + g3);
    (
        [
            [g0.x, g0.y, g0.z],
            [g1.x, g1.y, g1.z],
            [g2.x, g2.y, g2.z],
            [g3.x, g3.y, g3.z],
        ],
        volume,
    )
}

fn det3(f: [[f64; 3]; 3]) -> f64 {
    f[0][0] * (f[1][1] * f[2][2] - f[1][2] * f[2][1])
        - f[0][1] * (f[1][0] * f[2][2] - f[1][2] * f[2][0])
        + f[0][2] * (f[1][0] * f[2][1] - f[1][1] * f[2][0])
}

fn i1_of(f: &[[f64; 3]; 3]) -> f64 {
    let mut sum = 0.0;
    for row in f {
        for v in row {
            sum += v * v;
        }
    }
    sum
}

/// Returns `F⁻ᵀ` (rows spatial, columns material) given `F` and `det F`.
fn inverse_transpose(f: &[[f64; 3]; 3], det: f64) -> [[f64; 3]; 3] {
    let c00 = f[1][1] * f[2][2] - f[1][2] * f[2][1];
    let c01 = -(f[1][0] * f[2][2] - f[1][2] * f[2][0]);
    let c02 = f[1][0] * f[2][1] - f[1][1] * f[2][0];
    let c10 = -(f[0][1] * f[2][2] - f[0][2] * f[2][1]);
    let c11 = f[0][0] * f[2][2] - f[0][2] * f[2][0];
    let c12 = -(f[0][0] * f[2][1] - f[0][1] * f[2][0]);
    let c20 = f[0][1] * f[1][2] - f[0][2] * f[1][1];
    let c21 = -(f[0][0] * f[1][2] - f[0][2] * f[1][0]);
    let c22 = f[0][0] * f[1][1] - f[0][1] * f[1][0];
    let inv = 1.0 / det;
    [
        [c00 * inv, c01 * inv, c02 * inv],
        [c10 * inv, c11 * inv, c12 * inv],
        [c20 * inv, c21 * inv, c22 * inv],
    ]
}

fn expand_loads(loads: &[Vec3<f64>]) -> Vec<f64> {
    let mut out = vec![0.0f64; 3 * loads.len()];
    for (i, f) in loads.iter().enumerate() {
        out[3 * i] = f.x;
        out[3 * i + 1] = f.y;
        out[3 * i + 2] = f.z;
    }
    out
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

impl HyperelasticSolution {
    /// Nodal displacements in metres.
    ///
    /// Terms: PH-04-044
    pub fn displacement(&self) -> &[Vec3<f64>] {
        &self.displacement
    }

    /// Total strain energy `∫ W dV` (J).
    ///
    /// Terms: PH-04-044
    pub fn total_energy(&self) -> Energy {
        self.total_energy
    }

    /// Applied nodal loads in newtons.
    ///
    /// Terms: PH-04-044
    pub fn loads(&self) -> &[Vec3<f64>] {
        &self.loads
    }

    /// Constraint reactions `R = f_int − f_ext` (N).
    ///
    /// Terms: PH-04-044
    pub fn reactions(&self) -> &[Vec3<f64>] {
        &self.reactions
    }

    /// Total Newton iterations over all load steps.
    ///
    /// Terms: PH-04-044
    pub fn newton_iterations(&self) -> usize {
        self.newton_iterations
    }

    /// Final residual norm (N).
    ///
    /// Terms: PH-04-044
    pub fn residual_norm(&self) -> f64 {
        self.residual_norm
    }

    /// Mesh used by the solution.
    ///
    /// Terms: PH-04-044
    pub fn mesh(&self) -> &TetMesh {
        &self.mesh
    }

    /// Material used by the solution.
    ///
    /// Terms: PH-04-044
    pub fn material(&self) -> &NeoHookean {
        &self.material
    }

    /// Resultant reaction force on nodes lying on a coordinate plane.
    ///
    /// Terms: PH-04-044
    pub fn reaction_resultant_on_plane(
        &self,
        axis: usize,
        coordinate: f64,
        tolerance: f64,
    ) -> Force {
        let mut sum = 0.0;
        for (i, p) in self.mesh.nodes().iter().enumerate() {
            let c = match axis {
                0 => p.x,
                1 => p.y,
                _ => p.z,
            };
            if (c - coordinate).abs() <= tolerance {
                sum += match axis {
                    0 => self.reactions[i].x,
                    1 => self.reactions[i].y,
                    _ => self.reactions[i].z,
                };
            }
        }
        Force::new(sum)
    }

    /// Average axial stretch of the nodes on a coordinate plane, referenced to
    /// their initial coordinate.
    ///
    /// Terms: PH-04-044
    pub fn plane_stretch(
        &self,
        axis: usize,
        coordinate: f64,
        tolerance: f64,
    ) -> Result<f64, ElasticError> {
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for (i, p) in self.mesh.nodes().iter().enumerate() {
            let c = match axis {
                0 => p.x,
                1 => p.y,
                _ => p.z,
            };
            if (c - coordinate).abs() <= tolerance && c.abs() > 0.0 {
                let u = match axis {
                    0 => self.displacement[i].x,
                    1 => self.displacement[i].y,
                    _ => self.displacement[i].z,
                };
                numerator += c + u;
                denominator += c;
            }
        }
        if denominator == 0.0 {
            return Err(ElasticError::InvalidInput(
                "no nodes on the requested plane with non-zero coordinate".into(),
            ));
        }
        Ok(numerator / denominator)
    }
}

// Pressure is part of the public stress API through NeoHookean methods.
#[allow(dead_code)]
fn _pressure_marker(_: Pressure) {}
