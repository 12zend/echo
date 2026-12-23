//! Three-dimensional linear tetrahedral finite elements and a Jacobi
//! preconditioned conjugate gradient solver.
//!
//! Each element is a 4-node linear tetrahedron (constant strain). The
//! formulation follows the standard displacement-based virtual work:
//!
//! ```text
//! K = Σ_e ∫_{Ω_e} Bᵀ C B dV,    K u = f
//! ```
//!
//! The mesh is shared with [`crate::elastic::hyperelastic`] for the finite
//! deformation Neo-Hookean formulation.
//!
//! Terms: PH-04-001, PH-04-016, PH-04-018

use core::f64;

use echo_core::math::Vec3;
use echo_core::units::{Energy, Force, Length, Pressure};

use super::material::{ElasticError, Stiffness, Strain, Stress};

/// Sparse row-major matrix in compressed sparse row (CSR) format.
///
/// Terms: PH-04-001
#[derive(Clone, Debug)]
pub struct SparseMatrix {
    n: usize,
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
}

impl SparseMatrix {
    /// Builds a square sparse matrix from `(row, col, value)` triplets.
    /// Duplicate entries are summed and exact zeros are dropped.
    ///
    /// Terms: PH-04-001
    pub fn from_triplets(n: usize, triplets: &[(usize, usize, f64)]) -> Self {
        let mut entries: Vec<(usize, usize, f64)> = triplets
            .iter()
            .copied()
            .filter(|&(r, c, v)| {
                debug_assert!(r < n && c < n);
                r < n && c < n && v != 0.0
            })
            .collect();
        entries.sort_by_key(|&(r, c, _)| (r, c));
        let mut row_ptr = vec![0usize; n + 1];
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        let mut i = 0;
        while i < entries.len() {
            let (r, c, mut v) = entries[i];
            i += 1;
            while i < entries.len() && entries[i].0 == r && entries[i].1 == c {
                v += entries[i].2;
                i += 1;
            }
            cols.push(c);
            vals.push(v);
            row_ptr[r + 1] += 1;
        }
        for r in 0..n {
            row_ptr[r + 1] += row_ptr[r];
        }
        Self {
            n,
            row_ptr,
            cols,
            vals,
        }
    }

    /// Matrix dimension (rows = columns).
    ///
    /// Terms: PH-04-001
    pub fn dimension(&self) -> usize {
        self.n
    }

    /// Number of stored entries.
    ///
    /// Terms: PH-04-001
    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    /// Value at `(row, col)`, or zero if not stored.
    ///
    /// Terms: PH-04-001
    pub fn get(&self, row: usize, col: usize) -> f64 {
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        match self.cols[start..end].binary_search(&col) {
            Ok(pos) => self.vals[start + pos],
            Err(_) => 0.0,
        }
    }

    /// Computes `y = A x`.
    ///
    /// Terms: PH-04-001
    pub fn mul_vec(&self, x: &[f64], y: &mut [f64]) {
        debug_assert_eq!(x.len(), self.n);
        debug_assert_eq!(y.len(), self.n);
        for (row, out) in y.iter_mut().enumerate() {
            let mut sum = 0.0;
            for k in self.row_ptr[row]..self.row_ptr[row + 1] {
                sum += self.vals[k] * x[self.cols[k]];
            }
            *out = sum;
        }
    }

    /// Diagonal entries.
    ///
    /// Terms: PH-04-001
    pub fn diagonal(&self) -> Vec<f64> {
        let mut d = vec![0.0f64; self.n];
        for (row, value) in d.iter_mut().enumerate() {
            for k in self.row_ptr[row]..self.row_ptr[row + 1] {
                if self.cols[k] == row {
                    *value = self.vals[k];
                }
            }
        }
        d
    }

    /// Returns the observed entries as `(row, col, value)` triplets.
    pub(crate) fn to_triplets(&self) -> Vec<(usize, usize, f64)> {
        let mut out = Vec::with_capacity(self.vals.len());
        for row in 0..self.n {
            for k in self.row_ptr[row]..self.row_ptr[row + 1] {
                out.push((row, self.cols[k], self.vals[k]));
            }
        }
        out
    }

    /// Extracts the principal submatrix on `dofs`, preserving their order.
    pub(crate) fn submatrix(&self, dofs: &[usize]) -> Self {
        let mut map = vec![usize::MAX; self.n];
        for (new, &old) in dofs.iter().enumerate() {
            if old < self.n {
                map[old] = new;
            }
        }
        let mut triplets = Vec::new();
        for (new_row, &old_row) in dofs.iter().enumerate() {
            if old_row >= self.n {
                continue;
            }
            for k in self.row_ptr[old_row]..self.row_ptr[old_row + 1] {
                let old_col = self.cols[k];
                let new_col = if old_col < map.len() {
                    map[old_col]
                } else {
                    usize::MAX
                };
                if new_col != usize::MAX {
                    triplets.push((new_row, new_col, self.vals[k]));
                }
            }
        }
        Self::from_triplets(dofs.len(), &triplets)
    }

    /// Returns the submatrix and right-hand side after imposing Dirichlet
    /// values `fixed[i] = Some(u_i)` on the full system.
    pub(crate) fn impose_dirichlet(
        &self,
        rhs: &[f64],
        fixed: &[Option<f64>],
    ) -> (Self, Vec<f64>, Vec<usize>, Vec<f64>) {
        debug_assert_eq!(rhs.len(), self.n);
        debug_assert_eq!(fixed.len(), self.n);
        let free: Vec<usize> = (0..self.n).filter(|&i| fixed[i].is_none()).collect();
        let mut map = vec![usize::MAX; self.n];
        for (k, &i) in free.iter().enumerate() {
            map[i] = k;
        }
        let mut u = vec![0.0f64; self.n];
        for i in 0..self.n {
            if let Some(v) = fixed[i] {
                u[i] = v;
            }
        }
        let mut reduced_rhs = vec![0.0f64; free.len()];
        let mut triplets = Vec::new();
        for (row_free, &row_full) in free.iter().enumerate() {
            let mut sum = rhs[row_full];
            for k in self.row_ptr[row_full]..self.row_ptr[row_full + 1] {
                let col_full = self.cols[k];
                let v = self.vals[k];
                if fixed[col_full].is_some() {
                    sum -= v * u[col_full];
                } else {
                    triplets.push((row_free, map[col_full], v));
                }
            }
            reduced_rhs[row_free] = sum;
        }
        let reduced = SparseMatrix::from_triplets(free.len(), &triplets);
        (reduced, reduced_rhs, free, u)
    }
}

/// Result of a preconditioned conjugate gradient solve.
///
/// Terms: PH-04-001
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcgReport {
    /// Number of iterations performed.
    pub iterations: usize,
    /// Euclidean norm of the final residual `‖b − A x‖`.
    pub residual_norm: f64,
    /// Whether the relative tolerance was reached.
    pub converged: bool,
}

/// Solves `A x = b` with Jacobi-preconditioned conjugate gradients.
///
/// `x` supplies the initial guess and receives the solution. Convergence is
/// declared when `‖b − A x‖ ≤ tolerance · max(‖b‖, 1e-300)`.
///
/// Terms: PH-04-001
pub fn preconditioned_conjugate_gradient(
    a: &SparseMatrix,
    b: &[f64],
    x: &mut [f64],
    tolerance: f64,
    max_iterations: usize,
) -> Result<PcgReport, ElasticError> {
    let n = a.dimension();
    if b.len() != n || x.len() != n {
        return Err(ElasticError::InvalidInput(
            "matrix and vector dimensions do not match".into(),
        ));
    }
    if !(tolerance > 0.0 && tolerance.is_finite()) {
        return Err(ElasticError::InvalidInput(
            "tolerance must be positive and finite".into(),
        ));
    }
    let diag = a.diagonal();
    for (i, &d) in diag.iter().enumerate() {
        if !d.is_finite() || d <= 0.0 {
            return Err(ElasticError::InvalidMaterial(format!(
                "matrix diagonal entry {i} is not positive"
            )));
        }
    }
    let mut ap = vec![0.0f64; n];
    a.mul_vec(x, &mut ap);
    let mut r: Vec<f64> = (0..n).map(|i| b[i] - ap[i]).collect();
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    let threshold = tolerance * b_norm.max(1e-300);
    let initial_residual = r.iter().map(|v| v * v).sum::<f64>().sqrt();
    if initial_residual <= threshold {
        return Ok(PcgReport {
            iterations: 0,
            residual_norm: initial_residual,
            converged: true,
        });
    }
    let mut z: Vec<f64> = (0..n).map(|i| r[i] / diag[i]).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    if !rz.is_finite() || rz <= 0.0 {
        return Err(ElasticError::InvalidInput(
            "non-positive preconditioned residual".into(),
        ));
    }
    let mut residual_norm = initial_residual;
    let mut converged = false;
    let mut iterations = 0usize;
    while iterations < max_iterations {
        iterations += 1;
        a.mul_vec(&p, &mut ap);
        let pap = dot(&p, &ap);
        if !pap.is_finite() || pap <= 0.0 {
            return Err(ElasticError::InvalidMaterial(format!(
                "matrix is not positive definite in PCG at iteration {iterations}: pAp={pap:e}, rz={rz:e}"
            )));
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        residual_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if residual_norm <= threshold {
            converged = true;
            break;
        }
        for i in 0..n {
            z[i] = r[i] / diag[i];
        }
        let rz_new = dot(&r, &z);
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Err(ElasticError::InvalidInput(
                "non-positive preconditioned residual in PCG".into(),
            ));
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    Ok(PcgReport {
        iterations,
        residual_norm,
        converged,
    })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Linear tetrahedral mesh with node coordinates in metres.
///
/// Terms: PH-04-001, PH-04-016
#[derive(Clone, Debug, PartialEq)]
pub struct TetMesh {
    nodes: Vec<Vec3<f64>>,
    tets: Vec<[usize; 4]>,
}

impl TetMesh {
    /// Creates a mesh. Tets with negative signed volume are reoriented by
    /// swapping their last two vertices; degenerate tets are rejected.
    ///
    /// Terms: PH-04-001
    pub fn new(nodes: Vec<Vec3<f64>>, tets: Vec<[usize; 4]>) -> Result<Self, ElasticError> {
        if nodes.len() < 4 {
            return Err(ElasticError::InvalidMesh(
                "a tetrahedral mesh needs at least four nodes".into(),
            ));
        }
        if tets.is_empty() {
            return Err(ElasticError::InvalidMesh(
                "a tetrahedral mesh needs at least one element".into(),
            ));
        }
        for (i, p) in nodes.iter().enumerate() {
            if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
                return Err(ElasticError::InvalidMesh(format!(
                    "node {i} has a non-finite coordinate"
                )));
            }
        }
        let n = nodes.len();
        let mut oriented = Vec::with_capacity(tets.len());
        for (e, tet) in tets.iter().enumerate() {
            let mut t = *tet;
            for &idx in &t {
                if idx >= n {
                    return Err(ElasticError::InvalidMesh(format!(
                        "element {e} references missing node {idx}"
                    )));
                }
            }
            if t[0] == t[1]
                || t[0] == t[2]
                || t[0] == t[3]
                || t[1] == t[2]
                || t[1] == t[3]
                || t[2] == t[3]
            {
                return Err(ElasticError::InvalidMesh(format!(
                    "element {e} repeats a node"
                )));
            }
            let p0 = nodes[t[0]];
            let a = nodes[t[1]] - p0;
            let b = nodes[t[2]] - p0;
            let c = nodes[t[3]] - p0;
            let det = a.dot(b.cross(c));
            let scale = a.norm() * b.norm() * c.norm();
            if scale == 0.0 || det.abs() <= 1e-14 * scale {
                return Err(ElasticError::InvalidMesh(format!(
                    "element {e} is degenerate"
                )));
            }
            if det < 0.0 {
                t.swap(2, 3);
            }
            oriented.push(t);
        }
        Ok(Self {
            nodes,
            tets: oriented,
        })
    }

    /// Number of nodes.
    ///
    /// Terms: PH-04-001
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of tetrahedral elements.
    ///
    /// Terms: PH-04-001
    pub fn element_count(&self) -> usize {
        self.tets.len()
    }

    /// Node coordinates in metres.
    ///
    /// Terms: PH-04-001
    pub fn nodes(&self) -> &[Vec3<f64>] {
        &self.nodes
    }

    /// Element node indices.
    ///
    /// Terms: PH-04-001
    pub fn tets(&self) -> &[[usize; 4]] {
        &self.tets
    }

    /// Builds a structured mesh of a rectangular box `[0, sx] × [0, sy] × [0, sz]`
    /// with `nx × ny × nz` hexahedra, each split into six tetrahedra.
    ///
    /// Terms: PH-04-001
    pub fn box_grid(
        nx: usize,
        ny: usize,
        nz: usize,
        size: Vec3<f64>,
    ) -> Result<Self, ElasticError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(ElasticError::InvalidMesh(
                "box grid dimensions must be positive".into(),
            ));
        }
        if size.x <= 0.0 || size.y <= 0.0 || size.z <= 0.0 {
            return Err(ElasticError::InvalidMesh(
                "box dimensions must be positive".into(),
            ));
        }
        let (px, py, pz) = (nx + 1, ny + 1, nz + 1);
        let node_index = |i: usize, j: usize, k: usize| -> usize { (i * py + j) * pz + k };
        let mut nodes = Vec::with_capacity(px * py * pz);
        for i in 0..px {
            for j in 0..py {
                for k in 0..pz {
                    nodes.push(Vec3::new(
                        size.x * i as f64 / nx as f64,
                        size.y * j as f64 / ny as f64,
                        size.z * k as f64 / nz as f64,
                    ));
                }
            }
        }
        // Local hexahedron vertex order:
        // 0:(0,0,0), 1:(1,0,0), 2:(0,1,0), 3:(1,1,0),
        // 4:(0,0,1), 5:(1,0,1), 6:(0,1,1), 7:(1,1,1).
        let local = [
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (1, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (0, 1, 1),
            (1, 1, 1),
        ];
        // Kuhn decomposition of the cube along the 0–7 main diagonal.
        let tet_pattern: [[usize; 4]; 6] = [
            [0, 1, 3, 7],
            [0, 2, 3, 7],
            [0, 1, 5, 7],
            [0, 2, 6, 7],
            [0, 4, 5, 7],
            [0, 4, 6, 7],
        ];
        let mut tets = Vec::with_capacity(nx * ny * nz * 6);
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let mut hex = [0usize; 8];
                    for (v, &(di, dj, dk)) in local.iter().enumerate() {
                        hex[v] = node_index(i + di, j + dj, k + dk);
                    }
                    for pattern in &tet_pattern {
                        tets.push([
                            hex[pattern[0]],
                            hex[pattern[1]],
                            hex[pattern[2]],
                            hex[pattern[3]],
                        ]);
                    }
                }
            }
        }
        Self::new(nodes, tets)
    }

    fn geometry(&self, element: usize) -> ([[f64; 3]; 4], f64) {
        let t = self.tets[element];
        let p0 = self.nodes[t[0]];
        let a = self.nodes[t[1]] - p0;
        let b = self.nodes[t[2]] - p0;
        let c = self.nodes[t[3]] - p0;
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

    /// Builds the 6×12 strain-displacement matrix for an element.
    fn b_matrix(grad: &[[f64; 3]; 4]) -> [[f64; 12]; 6] {
        let mut b = [[0.0f64; 12]; 6];
        for (i, g) in grad.iter().enumerate() {
            let c = 3 * i;
            // Normal strains.
            b[0][c] = g[0];
            b[1][c + 1] = g[1];
            b[2][c + 2] = g[2];
            // Engineering shear strains γ_yz, γ_zx, γ_xy.
            b[3][c + 1] = g[2];
            b[3][c + 2] = g[1];
            b[4][c + 2] = g[0];
            b[4][c] = g[2];
            b[5][c] = g[1];
            b[5][c + 1] = g[0];
        }
        b
    }

    fn element_dofs(&self, element: usize) -> [usize; 12] {
        let t = self.tets[element];
        let mut dofs = [0usize; 12];
        for (i, &node) in t.iter().enumerate() {
            dofs[3 * i] = 3 * node;
            dofs[3 * i + 1] = 3 * node + 1;
            dofs[3 * i + 2] = 3 * node + 2;
        }
        dofs
    }

    /// Consistent elastic strain energy for a displacement vector.
    ///
    /// Terms: PH-04-001
    pub fn strain_energy(
        &self,
        material: &Stiffness,
        displacement: &[Vec3<f64>],
    ) -> Result<Energy, ElasticError> {
        if displacement.len() != self.nodes.len() {
            return Err(ElasticError::InvalidInput(
                "displacement length does not match the mesh".into(),
            ));
        }
        let mut total = 0.0;
        for e in 0..self.tets.len() {
            let (grad, volume) = self.geometry(e);
            let b = Self::b_matrix(&grad);
            let t = self.tets[e];
            let mut ue = [0.0f64; 12];
            for (i, &node) in t.iter().enumerate() {
                let u = displacement[node];
                ue[3 * i] = u.x;
                ue[3 * i + 1] = u.y;
                ue[3 * i + 2] = u.z;
            }
            let mut eps = [0.0f64; 6];
            for (r, row) in b.iter().enumerate() {
                let mut sum = 0.0;
                for (c, &bv) in row.iter().enumerate() {
                    sum += bv * ue[c];
                }
                eps[r] = sum;
            }
            let sigma = material.stress_voigt(eps);
            let mut dens = 0.0;
            for i in 0..6 {
                dens += eps[i] * sigma[i];
            }
            total += 0.5 * dens * volume;
        }
        Ok(Energy::new(total))
    }
}

/// Options for iterative linear solves.
///
/// Terms: PH-04-001
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveOptions {
    /// Relative residual tolerance.
    pub tolerance: f64,
    /// Maximum number of PCG iterations.
    pub max_iterations: usize,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-10,
            max_iterations: 20_000,
        }
    }
}

/// Linear elastic solution on a tetrahedral mesh.
///
/// Terms: PH-04-001
#[derive(Clone, Debug)]
pub struct LinearSolution {
    mesh: TetMesh,
    material: Stiffness,
    displacement: Vec<Vec3<f64>>,
    prescribed: Vec<[Option<f64>; 3]>,
    loads: Vec<Vec3<f64>>,
    stiffness: SparseMatrix,
    ku: Vec<f64>,
    pcg: PcgReport,
}

/// Solves the small-strain static linear elasticity problem `K u = f` with
/// prescribed displacement components and nodal forces.
///
/// `prescribed[i][c]` gives a prescribed displacement in metres for node `i`,
/// component `c` (`0 = x`, `1 = y`, `2 = z`); `None` leaves that component
/// free. `loads[i]` is the nodal force vector in newtons.
///
/// Terms: PH-04-001, PH-04-016
pub fn solve_linear_elasticity(
    mesh: &TetMesh,
    material: &Stiffness,
    prescribed: &[[Option<f64>; 3]],
    loads: &[Vec3<f64>],
    options: &SolveOptions,
) -> Result<LinearSolution, ElasticError> {
    let n_nodes = mesh.node_count();
    if prescribed.len() != n_nodes || loads.len() != n_nodes {
        return Err(ElasticError::InvalidInput(
            "boundary and load arrays must have one entry per node".into(),
        ));
    }
    let ndof = 3 * n_nodes;
    let c = material.raw();
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(mesh.element_count() * 144);
    for e in 0..mesh.element_count() {
        let (grad, volume) = mesh.geometry(e);
        let b = TetMesh::b_matrix(&grad);
        let dofs = mesh.element_dofs(e);
        // CB = C * B (6×12).
        let mut cb = [[0.0f64; 12]; 6];
        for r in 0..6 {
            for col in 0..12 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += c[r][k] * b[k][col];
                }
                cb[r][col] = sum;
            }
        }
        // Ke = V * Bᵀ (C B) (12×12).
        for a in 0..12 {
            for bb in 0..12 {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += b[r][a] * cb[r][bb];
                }
                let val = volume * sum;
                if val != 0.0 {
                    triplets.push((dofs[a], dofs[bb], val));
                }
            }
        }
    }
    let stiffness = SparseMatrix::from_triplets(ndof, &triplets);

    let mut rhs = vec![0.0f64; ndof];
    for (i, f) in loads.iter().enumerate() {
        rhs[3 * i] = f.x;
        rhs[3 * i + 1] = f.y;
        rhs[3 * i + 2] = f.z;
    }
    let fixed: Vec<Option<f64>> = (0..ndof).map(|d| prescribed[d / 3][d % 3]).collect();
    let (reduced, reduced_rhs, free, mut u_full) = stiffness.impose_dirichlet(&rhs, &fixed);
    let mut x = vec![0.0f64; free.len()];
    let report = preconditioned_conjugate_gradient(
        &reduced,
        &reduced_rhs,
        &mut x,
        options.tolerance,
        options.max_iterations,
    )?;
    if !report.converged {
        return Err(ElasticError::SolveNotConverged {
            iterations: report.iterations,
            residual: report.residual_norm,
        });
    }
    for (k, &dof) in free.iter().enumerate() {
        u_full[dof] = x[k];
    }
    let mut displacement = vec![Vec3::zero(); n_nodes];
    for (i, value) in displacement.iter_mut().enumerate() {
        *value = Vec3::new(u_full[3 * i], u_full[3 * i + 1], u_full[3 * i + 2]);
    }
    let mut ku = vec![0.0f64; ndof];
    stiffness.mul_vec(&u_full, &mut ku);
    Ok(LinearSolution {
        mesh: mesh.clone(),
        material: *material,
        displacement,
        prescribed: prescribed.to_vec(),
        loads: loads.to_vec(),
        stiffness,
        ku,
        pcg: report,
    })
}

impl LinearSolution {
    /// Nodal displacements (metres).
    ///
    /// Terms: PH-04-001
    pub fn displacement(&self) -> &[Vec3<f64>] {
        &self.displacement
    }

    /// Prescribed displacement components at `node` (metres; `None` = free).
    ///
    /// Terms: PH-04-001
    pub fn prescribed(&self, node: usize) -> [Option<f64>; 3] {
        self.prescribed
            .get(node)
            .copied()
            .unwrap_or([None, None, None])
    }

    /// Displacement of `node` as a typed length vector `[Length; 3]`.
    ///
    /// Terms: PH-04-001
    pub fn displacement_typed(&self, node: usize) -> [Length; 3] {
        let u = self.displacement[node];
        [Length::new(u.x), Length::new(u.y), Length::new(u.z)]
    }

    /// PCG report of the linear solve.
    ///
    /// Terms: PH-04-001
    pub fn pcg_report(&self) -> PcgReport {
        self.pcg
    }

    /// Iterations performed by PCG.
    ///
    /// Terms: PH-04-001
    pub fn iterations(&self) -> usize {
        self.pcg.iterations
    }

    /// Global stiffness matrix used in the solve.
    ///
    /// Terms: PH-04-001
    pub fn stiffness_matrix(&self) -> &SparseMatrix {
        &self.stiffness
    }

    /// Element strain tensor.
    ///
    /// Terms: PH-04-001
    pub fn element_strain(&self, element: usize) -> Result<Strain, ElasticError> {
        if element >= self.mesh.element_count() {
            return Err(ElasticError::InvalidInput(format!(
                "element index {element} out of range"
            )));
        }
        let (grad, _) = self.mesh.geometry(element);
        let b = TetMesh::b_matrix(&grad);
        let t = self.mesh.tets[element];
        let mut ue = [0.0f64; 12];
        for (i, &node) in t.iter().enumerate() {
            let u = self.displacement[node];
            ue[3 * i] = u.x;
            ue[3 * i + 1] = u.y;
            ue[3 * i + 2] = u.z;
        }
        let mut eps = [0.0f64; 6];
        for (r, row) in b.iter().enumerate() {
            let mut sum = 0.0;
            for (c, &bv) in row.iter().enumerate() {
                sum += bv * ue[c];
            }
            eps[r] = sum;
        }
        Ok(Strain::from_engineering(eps))
    }

    /// Element stress tensor (Pa).
    ///
    /// Terms: PH-04-001
    pub fn element_stress(&self, element: usize) -> Result<Stress, ElasticError> {
        let strain = self.element_strain(element)?;
        Ok(self.material.stress(&strain))
    }

    /// Element volume (m³).
    ///
    /// Terms: PH-04-001
    pub fn element_volume(&self, element: usize) -> Result<f64, ElasticError> {
        if element >= self.mesh.element_count() {
            return Err(ElasticError::InvalidInput(format!(
                "element index {element} out of range"
            )));
        }
        Ok(self.mesh.geometry(element).1)
    }

    /// Elastic energy `½ uᵀ K u` (J).
    ///
    /// Terms: PH-04-001
    pub fn elastic_energy(&self) -> Energy {
        let mut sum = 0.0;
        for i in 0..self.displacement.len() {
            let u = self.displacement[i];
            sum += u.x * self.ku[3 * i] + u.y * self.ku[3 * i + 1] + u.z * self.ku[3 * i + 2];
        }
        Energy::new(0.5 * sum)
    }

    /// Elastic energy summed independently over element strain densities.
    ///
    /// Terms: PH-04-001
    pub fn strain_energy(&self) -> Result<Energy, ElasticError> {
        self.mesh.strain_energy(&self.material, &self.displacement)
    }

    /// Nodal reaction forces `R = K u − f` (N) at constrained and free nodes.
    ///
    /// Terms: PH-04-001
    pub fn reactions(&self) -> Vec<Vec3<f64>> {
        (0..self.displacement.len())
            .map(|i| {
                Vec3::new(
                    self.ku[3 * i] - self.loads[i].x,
                    self.ku[3 * i + 1] - self.loads[i].y,
                    self.ku[3 * i + 2] - self.loads[i].z,
                )
            })
            .collect()
    }

    /// Work done by the applied nodal loads, `½ f · u` (J).
    ///
    /// Terms: PH-04-001
    pub fn applied_work(&self) -> Energy {
        let w = self
            .displacement
            .iter()
            .zip(self.loads.iter())
            .map(|(u, f)| u.dot(*f))
            .sum::<f64>();
        Energy::new(0.5 * w)
    }

    /// Work done by the constraint reactions, `½ R · u` (J).
    ///
    /// Terms: PH-04-001
    pub fn support_work(&self) -> Energy {
        let reactions = self.reactions();
        let w = self
            .displacement
            .iter()
            .zip(reactions.iter())
            .map(|(u, r)| u.dot(*r))
            .sum::<f64>();
        Energy::new(0.5 * w)
    }

    /// Total external work `½ u · (f + R) = ½ uᵀ K u` (J).
    ///
    /// Terms: PH-04-001
    pub fn external_work(&self) -> Energy {
        Energy::new(self.applied_work().value() + self.support_work().value())
    }

    /// Maximum displacement magnitude (m).
    ///
    /// Terms: PH-04-001
    pub fn max_displacement(&self) -> Length {
        let m = self
            .displacement
            .iter()
            .map(|u| u.norm())
            .fold(0.0f64, f64::max);
        Length::new(m)
    }

    /// Maximum von Mises stress over elements (Pa).
    ///
    /// Terms: PH-04-001, PH-04-006
    pub fn max_von_mises(&self) -> Result<Pressure, ElasticError> {
        let mut max = 0.0f64;
        for e in 0..self.mesh.element_count() {
            let s = self.element_stress(e)?.von_mises().value();
            if s > max {
                max = s;
            }
        }
        Ok(Pressure::new(max))
    }

    /// Total nodal force on the nodes belonging to a coordinate plane
    /// (`axis` in 0..3, `coordinate` the plane value within `tolerance`).
    ///
    /// This is a convenience for checking the resultant reaction force.
    ///
    /// Terms: PH-04-001
    pub fn reaction_resultant_on_plane(
        &self,
        axis: usize,
        coordinate: f64,
        tolerance: f64,
    ) -> Force {
        let reactions = self.reactions();
        let mut sum = 0.0;
        for (i, p) in self.mesh.nodes.iter().enumerate() {
            let c = match axis {
                0 => p.x,
                1 => p.y,
                _ => p.z,
            };
            if (c - coordinate).abs() <= tolerance {
                sum += match axis {
                    0 => reactions[i].x,
                    1 => reactions[i].y,
                    _ => reactions[i].z,
                };
            }
        }
        Force::new(sum)
    }
}
