//! Ten-node quadratic tetrahedral elements, consistent and lumped mass
//! matrices, Newmark time integration, Rayleigh damping and modal analysis.
//!
//! The 10-node tetrahedron is obtained from an existing linear tetrahedral
//! mesh by inserting one node at every unique edge midpoint. The local node
//! ordering is:
//!
//! ```text
//! 0,1,2,3         vertices (same order as the linear tetrahedron)
//! 4,5,6,7,8,9     edge midpoints (0,1), (0,2), (0,3), (1,2), (1,3), (2,3)
//! ```
//!
//! On the reference tetrahedron with barycentric coordinates `L_a`, the shape
//! functions are
//!
//! ```text
//! N_a = L_a (2 L_a - 1)      (vertices)
//! N_ab = 4 L_a L_b           (edge midpoints)
//! ```
//!
//! For straight-sided elements (edge midpoints at the average of their
//! vertices) the geometric mapping is linear and `B` is linear in the
//! barycentric coordinates. The stiffness integrand `Bᵀ C B` is therefore
//! quadratic and is integrated exactly by the four-point degree-2 tetrahedron
//! rule (weights `1/4` each; barycentric coordinates were generated from
//! `(a,b,b,b)` with `a = (5 + 3√5)/20`, `b = (5 − √5)/20`). The consistent
//! mass integrand `N_i N_j` is quartic and is integrated analytically over the
//! reference tetrahedron using the exact formula
//! `∫ L_a^p L_b^q L_c^r L_d^s dV = 6 V p! q! r! s! / (p+q+r+s+3)!`.
//!
//! The lumped mass uses diagonal (HRZ) scaling of the consistent mass, which
//! keeps every entry positive and preserves the element mass. Simple row-sum
//! lumping of a 10-node tetrahedron would give negative vertex masses
//! (`−ρV/20`).
//!
//! Terms: PH-04-001, PH-04-028, PH-04-042

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use core::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Energy, Frequency, Length, Pressure, Time, Volume};

use super::fem::{
    PcgReport, SolveOptions, SparseMatrix, TetMesh, preconditioned_conjugate_gradient,
};
use super::material::{ElasticError, Stiffness, Strain, Stress};

const EDGE_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

/// Four-point degree-2 tetrahedron quadrature in barycentric coordinates.
/// Exact for polynomials up to total degree 2, hence exact for the quadratic
/// element stiffness integrand `Bᵀ C B` in straight-sided geometry.
const TET_DEG2_POINTS: [[f64; 4]; 4] = [
    [
        0.585_410_196_624_968_5,
        0.138_196_601_125_010_5,
        0.138_196_601_125_010_5,
        0.138_196_601_125_010_5,
    ],
    [
        0.138_196_601_125_010_5,
        0.585_410_196_624_968_5,
        0.138_196_601_125_010_5,
        0.138_196_601_125_010_5,
    ],
    [
        0.138_196_601_125_010_5,
        0.138_196_601_125_010_5,
        0.585_410_196_624_968_5,
        0.138_196_601_125_010_5,
    ],
    [
        0.138_196_601_125_010_5,
        0.138_196_601_125_010_5,
        0.138_196_601_125_010_5,
        0.585_410_196_624_968_5,
    ],
];
const TET_DEG2_WEIGHT: f64 = 0.25;

/// A six-node triangular boundary face of a quadratic tetrahedral mesh.
///
/// The node ordering is three corners followed by the edge midpoints
/// `(0,1), (1,2), (2,0)`. Faces returned by [`QuadMesh::boundary_faces`] are
/// oriented with their normal pointing out of the solid.
///
/// Terms: PH-04-001
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuadFace {
    /// Global node indices `[c0, c1, c2, m01, m12, m20]`.
    pub nodes: [usize; 6],
}

/// Ten-node quadratic tetrahedral mesh in metres.
///
/// The first indices are the original linear mesh nodes; the remaining nodes
/// are the edge midpoints inserted by [`QuadMesh::from_linear`].
///
/// Terms: PH-04-001, PH-04-016
#[derive(Clone, Debug, PartialEq)]
pub struct QuadMesh {
    nodes: Vec<Vec3<f64>>,
    tets: Vec<[usize; 10]>,
    linear_nodes: usize,
    volumes: Vec<f64>,
    bary_grad: Vec<[[f64; 3]; 4]>,
}

impl QuadMesh {
    /// Builds a quadratic mesh from a linear tetrahedral mesh by inserting a
    /// unique node at every edge midpoint.
    ///
    /// Terms: PH-04-001
    pub fn from_linear(mesh: &TetMesh) -> Result<Self, ElasticError> {
        let tets_linear = mesh.tets();
        let mut edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        for tet in tets_linear {
            for &(a, b) in &EDGE_PAIRS {
                let i = tet[a];
                let j = tet[b];
                let key = if i < j { (i, j) } else { (j, i) };
                edges.entry(key).or_insert(0);
            }
        }
        let linear_nodes = mesh.node_count();
        let mut nodes = mesh.nodes().to_vec();
        nodes.reserve(edges.len());
        let edge_keys: Vec<(usize, usize)> = edges.keys().copied().collect();
        for (offset, key) in edge_keys.into_iter().enumerate() {
            let next = linear_nodes + offset;
            let (i, j) = key;
            let pi = mesh.nodes()[i];
            let pj = mesh.nodes()[j];
            nodes.push((pi + pj) * 0.5);
            edges.insert(key, next);
        }
        let mut tets = Vec::with_capacity(tets_linear.len());
        for tet in tets_linear {
            let mut q = [0usize; 10];
            q[..4].copy_from_slice(tet);
            for (k, &(a, b)) in EDGE_PAIRS.iter().enumerate() {
                let i = tet[a];
                let j = tet[b];
                let key = if i < j { (i, j) } else { (j, i) };
                q[4 + k] = edges[&key];
            }
            tets.push(q);
        }
        Self::new_with_linear_nodes(nodes, tets, linear_nodes)
    }

    fn new_with_linear_nodes(
        nodes: Vec<Vec3<f64>>,
        tets: Vec<[usize; 10]>,
        linear_nodes: usize,
    ) -> Result<Self, ElasticError> {
        if nodes.len() < 4 || tets.is_empty() {
            return Err(ElasticError::InvalidMesh(
                "a quadratic tetrahedral mesh needs nodes and elements".into(),
            ));
        }
        if linear_nodes > nodes.len() {
            return Err(ElasticError::InvalidMesh(
                "linear node count exceeds total node count".into(),
            ));
        }
        for (i, p) in nodes.iter().enumerate() {
            if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
                return Err(ElasticError::InvalidMesh(format!(
                    "node {i} has a non-finite coordinate"
                )));
            }
        }
        let mut volumes = Vec::with_capacity(tets.len());
        let mut bary_grad = Vec::with_capacity(tets.len());
        for (e, tet) in tets.iter().enumerate() {
            for &node in tet.iter() {
                if node >= nodes.len() {
                    return Err(ElasticError::InvalidMesh(format!(
                        "element {e} references missing node {node}"
                    )));
                }
            }
            if tet[..4]
                .iter()
                .enumerate()
                .any(|(i, &a)| tet[..4].iter().enumerate().any(|(j, &b)| i != j && a == b))
            {
                return Err(ElasticError::InvalidMesh(format!(
                    "element {e} repeats a corner node"
                )));
            }
            let p0 = nodes[tet[0]];
            let a = nodes[tet[1]] - p0;
            let b = nodes[tet[2]] - p0;
            let c = nodes[tet[3]] - p0;
            let det = a.dot(b.cross(c));
            let scale = a.norm() * b.norm() * c.norm();
            if !det.is_finite() || scale == 0.0 || det.abs() <= 1e-14 * scale {
                return Err(ElasticError::InvalidMesh(format!(
                    "element {e} is degenerate"
                )));
            }
            if det < 0.0 {
                return Err(ElasticError::InvalidMesh(format!(
                    "element {e} is inverted in the quadratic mesh"
                )));
            }
            let g1 = b.cross(c) * (1.0 / det);
            let g2 = c.cross(a) * (1.0 / det);
            let g3 = a.cross(b) * (1.0 / det);
            let g0 = -(g1 + g2 + g3);
            volumes.push(det / 6.0);
            bary_grad.push([
                [g0.x, g0.y, g0.z],
                [g1.x, g1.y, g1.z],
                [g2.x, g2.y, g2.z],
                [g3.x, g3.y, g3.z],
            ]);
        }
        Ok(Self {
            nodes,
            tets,
            linear_nodes,
            volumes,
            bary_grad,
        })
    }

    /// Total number of nodes, including edge midpoints.
    ///
    /// Terms: PH-04-001
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of nodes belonging to the original linear mesh.
    ///
    /// Terms: PH-04-001
    pub fn linear_node_count(&self) -> usize {
        self.linear_nodes
    }

    /// Number of quadratic tetrahedral elements.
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

    /// Element connectivity with 10 local nodes per element.
    ///
    /// Terms: PH-04-001
    pub fn tets(&self) -> &[[usize; 10]] {
        &self.tets
    }

    /// Volume of element `element` in m³.
    ///
    /// Terms: PH-04-001
    pub fn element_volume(&self, element: usize) -> Result<Volume, ElasticError> {
        if element >= self.tets.len() {
            return Err(ElasticError::InvalidInput(format!(
                "element index {element} out of range"
            )));
        }
        Ok(Volume::new(self.volumes[element]))
    }

    /// Total mesh volume in m³.
    ///
    /// Terms: PH-04-001
    pub fn volume(&self) -> Volume {
        Volume::new(self.volumes.iter().sum())
    }

    /// Finds boundary triangular faces with outward normals.
    ///
    /// A face is a boundary face when its sorted corner-node triple occurs in
    /// exactly one element.
    ///
    /// Terms: PH-04-001
    pub fn boundary_faces(&self) -> Vec<QuadFace> {
        let mut counts: BTreeMap<[usize; 3], (usize, QuadFace)> = BTreeMap::new();
        for &tet in &self.tets {
            let face_locals: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
            for (k, &corners) in face_locals.iter().enumerate() {
                let mut leaves = [corners[0], corners[1], corners[2]];
                let opposite = tet[k];
                let pa = self.nodes[tet[leaves[0]]];
                let pb = self.nodes[tet[leaves[1]]];
                let pc = self.nodes[tet[leaves[2]]];
                let po = self.nodes[opposite];
                let n = (pb - pa).cross(pc - pa);
                let centroid = (pa + pb + pc) * (1.0 / 3.0);
                if n.dot(centroid - po) < 0.0 {
                    leaves.swap(1, 2);
                }
                let [la, lb, lc] = leaves;
                let m01 = 4 + edge_pair_index(la, lb);
                let m12 = 4 + edge_pair_index(lb, lc);
                let m20 = 4 + edge_pair_index(lc, la);
                let face = QuadFace {
                    nodes: [tet[la], tet[lb], tet[lc], tet[m01], tet[m12], tet[m20]],
                };
                let mut key = [face.nodes[0], face.nodes[1], face.nodes[2]];
                key.sort_unstable();
                counts
                    .entry(key)
                    .and_modify(|entry| entry.0 += 1)
                    .or_insert((1, face));
            }
        }
        counts
            .into_values()
            .filter_map(|(count, face)| (count == 1).then_some(face))
            .collect()
    }

    /// Consistent elastic strain energy summed over elements.
    ///
    /// Terms: PH-04-001
    pub fn strain_energy(
        &self,
        material: &Stiffness,
        displacement: &[Vec3<f64>],
    ) -> Result<Energy, ElasticError> {
        if displacement.len() != self.nodes.len() {
            return Err(ElasticError::InvalidInput(
                "displacement length does not match the quadratic mesh".into(),
            ));
        }
        let mut total = 0.0;
        for e in 0..self.tets.len() {
            let tet = self.tets[e];
            let mut ue = [0.0f64; 30];
            for (i, &node) in tet.iter().enumerate() {
                let u = displacement[node];
                ue[3 * i] = u.x;
                ue[3 * i + 1] = u.y;
                ue[3 * i + 2] = u.z;
            }
            for point in TET_DEG2_POINTS {
                let grads = shape_gradients(point, &self.bary_grad[e]);
                let b = strain_displacement_matrix(&grads);
                let mut eps = [0.0f64; 6];
                for r in 0..6 {
                    let mut sum = 0.0;
                    for c in 0..30 {
                        sum += b[r][c] * ue[c];
                    }
                    eps[r] = sum;
                }
                let sigma = material.stress_voigt(eps);
                let mut density = 0.0;
                for i in 0..6 {
                    density += eps[i] * sigma[i];
                }
                total += TET_DEG2_WEIGHT * self.volumes[e] * 0.5 * density;
            }
        }
        Ok(Energy::new(total))
    }
}

fn edge_pair_index(a: usize, b: usize) -> usize {
    match (a.min(b), a.max(b)) {
        (0, 1) => 0,
        (0, 2) => 1,
        (0, 3) => 2,
        (1, 2) => 3,
        (1, 3) => 4,
        _ => 5,
    }
}

fn shape_values(l: [f64; 4]) -> [f64; 10] {
    let mut n = [0.0f64; 10];
    for i in 0..4 {
        n[i] = l[i] * (2.0 * l[i] - 1.0);
    }
    for (k, &(a, b)) in EDGE_PAIRS.iter().enumerate() {
        n[4 + k] = 4.0 * l[a] * l[b];
    }
    n
}

fn shape_gradients(l: [f64; 4], grad_l: &[[f64; 3]; 4]) -> [[f64; 3]; 10] {
    let mut g = [[0.0f64; 3]; 10];
    for i in 0..4 {
        let factor = 4.0 * l[i] - 1.0;
        g[i] = [
            factor * grad_l[i][0],
            factor * grad_l[i][1],
            factor * grad_l[i][2],
        ];
    }
    for (k, &(a, b)) in EDGE_PAIRS.iter().enumerate() {
        for c in 0..3 {
            g[4 + k][c] = 4.0 * (l[a] * grad_l[b][c] + l[b] * grad_l[a][c]);
        }
    }
    g
}

fn strain_displacement_matrix(grad: &[[f64; 3]; 10]) -> [[f64; 30]; 6] {
    let mut b = [[0.0f64; 30]; 6];
    for (i, g) in grad.iter().enumerate() {
        let c = 3 * i;
        b[0][c] = g[0];
        b[1][c + 1] = g[1];
        b[2][c + 2] = g[2];
        b[3][c + 1] = g[2];
        b[3][c + 2] = g[1];
        b[4][c + 2] = g[0];
        b[4][c] = g[2];
        b[5][c] = g[1];
        b[5][c + 1] = g[0];
    }
    b
}

fn element_dofs(tet: &[usize; 10]) -> [usize; 30] {
    let mut dofs = [0usize; 30];
    for (i, &node) in tet.iter().enumerate() {
        dofs[3 * i] = 3 * node;
        dofs[3 * i + 1] = 3 * node + 1;
        dofs[3 * i + 2] = 3 * node + 2;
    }
    dofs
}

fn local_barycentric(local: usize) -> [f64; 4] {
    if local < 4 {
        let mut l = [0.0f64; 4];
        l[local] = 1.0;
        l
    } else {
        let (a, b) = EDGE_PAIRS[local - 4];
        let mut l = [0.0f64; 4];
        l[a] = 0.5;
        l[b] = 0.5;
        l
    }
}

/// Assembles the global quadratic stiffness matrix `K` (N m⁻¹).
///
/// Terms: PH-04-001, PH-04-042
pub fn assemble_quadratic_stiffness(
    mesh: &QuadMesh,
    material: &Stiffness,
) -> Result<SparseMatrix, ElasticError> {
    let ndof = 3 * mesh.node_count();
    let c = material.raw();
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(mesh.element_count() * 400);
    for e in 0..mesh.tets.len() {
        let tet = mesh.tets[e];
        let dofs = element_dofs(&tet);
        for point in TET_DEG2_POINTS {
            let grads = shape_gradients(point, &mesh.bary_grad[e]);
            let b = strain_displacement_matrix(&grads);
            let mut cb = [[0.0f64; 30]; 6];
            for r in 0..6 {
                for col in 0..30 {
                    let mut sum = 0.0;
                    for k in 0..6 {
                        sum += c[r][k] * b[k][col];
                    }
                    cb[r][col] = sum;
                }
            }
            let weight = TET_DEG2_WEIGHT * mesh.volumes[e];
            for a in 0..30 {
                for bb in a..30 {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += b[r][a] * cb[r][bb];
                    }
                    let val = weight * sum;
                    if val != 0.0 {
                        triplets.push((dofs[a], dofs[bb], val));
                        if a != bb {
                            triplets.push((dofs[bb], dofs[a], val));
                        }
                    }
                }
            }
        }
    }
    Ok(SparseMatrix::from_triplets(ndof, &triplets))
}

fn shape_terms(index: usize) -> [([u8; 4], f64); 2] {
    let mut terms = [([0u8; 4], 0.0f64); 2];
    if index < 4 {
        let mut e1 = [0u8; 4];
        e1[index] = 1;
        let mut e2 = [0u8; 4];
        e2[index] = 2;
        terms[0] = (e2, 2.0);
        terms[1] = (e1, -1.0);
    } else {
        let (a, b) = EDGE_PAIRS[index - 4];
        let mut e = [0u8; 4];
        e[a] = 1;
        e[b] = 1;
        terms[0] = (e, 4.0);
    }
    terms
}

fn factorial(n: u32) -> f64 {
    let mut value = 1.0;
    for k in 2..=n {
        value *= f64::from(k);
    }
    value
}

fn bary_monomial_integral(exp: [u8; 4], volume: f64) -> f64 {
    let total: u32 = exp.iter().map(|&e| u32::from(e)).sum();
    let mut numerator = 6.0 * volume;
    for &e in &exp {
        numerator *= factorial(u32::from(e));
    }
    numerator / factorial(total + 3)
}

/// Assembles the consistent mass matrix `M` (kg) for a material density.
///
/// Terms: PH-04-001
pub fn assemble_consistent_mass(
    mesh: &QuadMesh,
    density: Density,
) -> Result<SparseMatrix, ElasticError> {
    let rho = density.value();
    if !rho.is_finite() || rho <= 0.0 {
        return Err(ElasticError::InvalidMaterial(
            "density must be positive and finite".into(),
        ));
    }
    let ndof = 3 * mesh.node_count();
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(mesh.element_count() * 300);
    for e in 0..mesh.tets.len() {
        let tet = mesh.tets[e];
        let volume = mesh.volumes[e];
        let mut scalar = [[0.0f64; 10]; 10];
        for i in 0..10 {
            let ti = shape_terms(i);
            for j in 0..10 {
                let tj = shape_terms(j);
                let mut sum = 0.0;
                for &(ei, ci) in &ti {
                    if ci == 0.0 {
                        continue;
                    }
                    for &(ej, cj) in &tj {
                        if cj == 0.0 {
                            continue;
                        }
                        let mut exp = [0u8; 4];
                        for k in 0..4 {
                            exp[k] = ei[k] + ej[k];
                        }
                        sum += ci * cj * bary_monomial_integral(exp, volume);
                    }
                }
                scalar[i][j] = rho * sum;
            }
        }
        for i in 0..10 {
            for j in i..10 {
                let val = scalar[i][j];
                if val == 0.0 {
                    continue;
                }
                for c in 0..3 {
                    let r = 3 * tet[i] + c;
                    let col = 3 * tet[j] + c;
                    triplets.push((r, col, val));
                    if i != j {
                        triplets.push((col, r, val));
                    }
                }
            }
        }
    }
    Ok(SparseMatrix::from_triplets(ndof, &triplets))
}

/// Diagonal entries of the HRZ-lumped mass matrix in kg, with three
/// translational components per node.
///
/// Per element, the diagonal of the consistent mass matrix is scaled so that
/// the element's lumped masses sum to `ρV` for each translational component.
/// For the 10-node tetrahedron this gives `ρV/36` at each vertex and `4ρV/27`
/// at each edge midpoint (all positive).
///
/// Terms: PH-04-001
pub fn assemble_lumped_mass(mesh: &QuadMesh, density: Density) -> Result<Vec<f64>, ElasticError> {
    let rho = density.value();
    if !rho.is_finite() || rho <= 0.0 {
        return Err(ElasticError::InvalidMaterial(
            "density must be positive and finite".into(),
        ));
    }
    let mut diag = vec![0.0f64; 3 * mesh.node_count()];
    for e in 0..mesh.tets.len() {
        let tet = mesh.tets[e];
        let element_mass = rho * mesh.volumes[e];
        for (local, &node) in tet.iter().enumerate() {
            let share = if local < 4 { 1.0 / 36.0 } else { 4.0 / 27.0 };
            let m = element_mass * share;
            diag[3 * node] += m;
            diag[3 * node + 1] += m;
            diag[3 * node + 2] += m;
        }
    }
    Ok(diag)
}

fn diagonal_matrix(diag: &[f64]) -> SparseMatrix {
    let triplets: Vec<(usize, usize, f64)> = diag
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v != 0.0)
        .map(|(i, &v)| (i, i, v))
        .collect();
    SparseMatrix::from_triplets(diag.len(), &triplets)
}

/// Consistent nodal loads (N) from a uniform body acceleration.
///
/// `ρ N_i a` is integrated with the degree-2 tetrahedron rule. Corner nodes can
/// receive negative consistent loads because the vertex shape function changes
/// sign; the resultant equals the total mass times acceleration.
///
/// Terms: PH-04-001
pub fn body_force_loads(
    mesh: &QuadMesh,
    density: Density,
    acceleration: [Acceleration; 3],
) -> Result<Vec<Vec3<f64>>, ElasticError> {
    let rho = density.value();
    if !rho.is_finite() || rho <= 0.0 {
        return Err(ElasticError::InvalidMaterial(
            "density must be positive and finite".into(),
        ));
    }
    let a = [
        acceleration[0].value(),
        acceleration[1].value(),
        acceleration[2].value(),
    ];
    if a.iter().any(|v| !v.is_finite()) {
        return Err(ElasticError::InvalidInput(
            "acceleration must be finite".into(),
        ));
    }
    let mut loads = vec![Vec3::new(0.0f64, 0.0f64, 0.0f64); mesh.node_count()];
    for e in 0..mesh.tets.len() {
        let tet = mesh.tets[e];
        let weight = rho * mesh.volumes[e] * TET_DEG2_WEIGHT;
        for point in TET_DEG2_POINTS {
            let n = shape_values(point);
            for (i, &node) in tet.iter().enumerate() {
                let w = weight * n[i];
                loads[node].x += w * a[0];
                loads[node].y += w * a[1];
                loads[node].z += w * a[2];
            }
        }
    }
    Ok(loads)
}

/// Consistent nodal loads (N) from a uniform surface traction (N m⁻²)
/// applied to the selected faces.
///
/// For a straight six-node triangle, the exact integrals of the shape
/// functions are zero at the three corners and `A/3` at each edge midpoint.
///
/// Terms: PH-04-001
pub fn surface_traction_loads(
    mesh: &QuadMesh,
    faces: &[QuadFace],
    traction: [Pressure; 3],
) -> Result<Vec<Vec3<f64>>, ElasticError> {
    let t = [
        traction[0].value(),
        traction[1].value(),
        traction[2].value(),
    ];
    if t.iter().any(|v| !v.is_finite()) {
        return Err(ElasticError::InvalidInput(
            "surface traction must be finite".into(),
        ));
    }
    let mut loads = vec![Vec3::new(0.0f64, 0.0f64, 0.0f64); mesh.node_count()];
    for face in faces {
        for &node in &face.nodes {
            if node >= mesh.node_count() {
                return Err(ElasticError::InvalidInput(format!(
                    "face references missing node {node}"
                )));
            }
        }
        let pa = mesh.nodes[face.nodes[0]];
        let pb = mesh.nodes[face.nodes[1]];
        let pc = mesh.nodes[face.nodes[2]];
        let cross = (pb - pa).cross(pc - pa);
        let area = 0.5 * cross.norm();
        let per_edge = area / 3.0;
        for &node in &face.nodes[3..6] {
            loads[node].x += per_edge * t[0];
            loads[node].y += per_edge * t[1];
            loads[node].z += per_edge * t[2];
        }
    }
    Ok(loads)
}

/// Consistent nodal loads (N) from a uniform pressure on oriented faces.
///
/// Positive pressure acts inward against the outward normal (`t = −p n`), as
/// for fluid pressure on the inside of a cavity. A negative value gives an
/// outward suction/tension.
///
/// Terms: PH-04-001
pub fn surface_pressure_loads(
    mesh: &QuadMesh,
    faces: &[QuadFace],
    pressure: Pressure,
) -> Result<Vec<Vec3<f64>>, ElasticError> {
    let p = pressure.value();
    if !p.is_finite() {
        return Err(ElasticError::InvalidInput("pressure must be finite".into()));
    }
    let mut loads = vec![Vec3::new(0.0f64, 0.0f64, 0.0f64); mesh.node_count()];
    for face in faces {
        for &node in &face.nodes {
            if node >= mesh.node_count() {
                return Err(ElasticError::InvalidInput(format!(
                    "face references missing node {node}"
                )));
            }
        }
        let pa = mesh.nodes[face.nodes[0]];
        let pb = mesh.nodes[face.nodes[1]];
        let pc = mesh.nodes[face.nodes[2]];
        let cross = (pb - pa).cross(pc - pa);
        // A * n = cross / 2; each edge midpoint carries A n / 3 = cross / 6.
        let factor = -p / 6.0;
        for &node in &face.nodes[3..6] {
            loads[node].x += factor * cross.x;
            loads[node].y += factor * cross.y;
            loads[node].z += factor * cross.z;
        }
    }
    Ok(loads)
}

impl QuadMesh {
    fn element_strain_internal(
        &self,
        displacement: &[Vec3<f64>],
        element: usize,
        barycentric: [f64; 4],
    ) -> Result<Strain, ElasticError> {
        if element >= self.tets.len() {
            return Err(ElasticError::InvalidInput(format!(
                "element index {element} out of range"
            )));
        }
        if displacement.len() != self.nodes.len() {
            return Err(ElasticError::InvalidInput(
                "displacement length does not match the quadratic mesh".into(),
            ));
        }
        if barycentric.iter().any(|v| !v.is_finite()) {
            return Err(ElasticError::InvalidInput(
                "barycentric coordinates must be finite".into(),
            ));
        }
        let grads = shape_gradients(barycentric, &self.bary_grad[element]);
        let b = strain_displacement_matrix(&grads);
        let tet = self.tets[element];
        let mut ue = [0.0f64; 30];
        for (i, &node) in tet.iter().enumerate() {
            let u = displacement[node];
            ue[3 * i] = u.x;
            ue[3 * i + 1] = u.y;
            ue[3 * i + 2] = u.z;
        }
        let mut eps = [0.0f64; 6];
        for r in 0..6 {
            let mut sum = 0.0;
            for c in 0..30 {
                sum += b[r][c] * ue[c];
            }
            eps[r] = sum;
        }
        Ok(Strain::from_engineering(eps))
    }
}

/// Static quadratic-elasticity solution.
///
/// Terms: PH-04-001
#[derive(Clone, Debug)]
pub struct QuadraticSolution {
    mesh: QuadMesh,
    material: Stiffness,
    displacement: Vec<Vec3<f64>>,
    prescribed: Vec<[Option<f64>; 3]>,
    loads: Vec<Vec3<f64>>,
    stiffness: SparseMatrix,
    ku: Vec<f64>,
    pcg: PcgReport,
}

/// Solves the small-strain static quadratic finite element problem `K u = f`.
///
/// `prescribed[i][c]` gives a fixed displacement in metres. `loads[i]` is the
/// nodal force vector in newtons.
///
/// Terms: PH-04-001, PH-04-028
pub fn solve_quadratic_elasticity(
    mesh: &QuadMesh,
    material: &Stiffness,
    prescribed: &[[Option<f64>; 3]],
    loads: &[Vec3<f64>],
    options: &SolveOptions,
) -> Result<QuadraticSolution, ElasticError> {
    let n_nodes = mesh.node_count();
    if prescribed.len() != n_nodes || loads.len() != n_nodes {
        return Err(ElasticError::InvalidInput(
            "boundary and load arrays must have one entry per node".into(),
        ));
    }
    let ndof = 3 * n_nodes;
    let stiffness = assemble_quadratic_stiffness(mesh, material)?;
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
    let mut displacement = vec![Vec3::new(0.0f64, 0.0f64, 0.0f64); n_nodes];
    for (i, value) in displacement.iter_mut().enumerate() {
        *value = Vec3::new(u_full[3 * i], u_full[3 * i + 1], u_full[3 * i + 2]);
    }
    let mut ku = vec![0.0f64; ndof];
    stiffness.mul_vec(&u_full, &mut ku);
    Ok(QuadraticSolution {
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

impl QuadraticSolution {
    /// Mesh used in the solve.
    ///
    /// Terms: PH-04-001
    pub fn mesh(&self) -> &QuadMesh {
        &self.mesh
    }

    /// Nodal displacements in metres.
    ///
    /// Terms: PH-04-001
    pub fn displacement(&self) -> &[Vec3<f64>] {
        &self.displacement
    }

    /// Displacement of `node` as a typed length vector.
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

    /// Global stiffness matrix.
    ///
    /// Terms: PH-04-001
    pub fn stiffness_matrix(&self) -> &SparseMatrix {
        &self.stiffness
    }

    /// Element strain tensor at barycentric coordinates `[L0, L1, L2, L3]`.
    ///
    /// Terms: PH-04-001
    pub fn element_strain(
        &self,
        element: usize,
        barycentric: [f64; 4],
    ) -> Result<Strain, ElasticError> {
        self.mesh
            .element_strain_internal(&self.displacement, element, barycentric)
    }

    /// Element stress tensor at barycentric coordinates `[L0, L1, L2, L3]`.
    ///
    /// Terms: PH-04-001
    pub fn element_stress(
        &self,
        element: usize,
        barycentric: [f64; 4],
    ) -> Result<Stress, ElasticError> {
        let strain = self.element_strain(element, barycentric)?;
        Ok(self.material.stress(&strain))
    }

    /// Averaged stress at a mesh node, evaluated from incident elements at
    /// the node's reference barycentric coordinates.
    ///
    /// Terms: PH-04-001, PH-04-028
    pub fn nodal_stress(&self, node: usize) -> Result<Stress, ElasticError> {
        if node >= self.mesh.node_count() {
            return Err(ElasticError::InvalidInput(format!(
                "node index {node} out of range"
            )));
        }
        let mut sum = [0.0f64; 6];
        let mut count = 0usize;
        for (e, tet) in self.mesh.tets.iter().enumerate() {
            if let Some(local) = tet.iter().position(|&n| n == node) {
                let bary = local_barycentric(local);
                let s = self.element_stress(e, bary)?;
                let v = [
                    s.xx.value(),
                    s.yy.value(),
                    s.zz.value(),
                    s.yz.value(),
                    s.zx.value(),
                    s.xy.value(),
                ];
                for k in 0..6 {
                    sum[k] += v[k];
                }
                count += 1;
            }
        }
        if count == 0 {
            return Err(ElasticError::InvalidInput(
                "node does not belong to any element".into(),
            ));
        }
        let inv = 1.0 / count as f64;
        Ok(Stress::new(
            Pressure::new(sum[0] * inv),
            Pressure::new(sum[1] * inv),
            Pressure::new(sum[2] * inv),
            Pressure::new(sum[3] * inv),
            Pressure::new(sum[4] * inv),
            Pressure::new(sum[5] * inv),
        ))
    }

    /// Elastic energy `½ uᵀ K u` in joules.
    ///
    /// Terms: PH-04-001
    pub fn elastic_energy(&self) -> Energy {
        let mut sum = 0.0;
        for (i, u) in self.displacement.iter().enumerate() {
            sum += u.x * self.ku[3 * i] + u.y * self.ku[3 * i + 1] + u.z * self.ku[3 * i + 2];
        }
        Energy::new(0.5 * sum)
    }

    /// Element-integrated strain energy in joules.
    ///
    /// Terms: PH-04-001
    pub fn strain_energy(&self) -> Result<Energy, ElasticError> {
        self.mesh.strain_energy(&self.material, &self.displacement)
    }

    /// Reaction forces `R = K u − f` in newtons at all nodes.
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

    /// Applied nodal-load work `½ f · u` in joules.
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

    /// Prescribed displacement components at `node`.
    ///
    /// Terms: PH-04-001
    pub fn prescribed(&self, node: usize) -> [Option<f64>; 3] {
        self.prescribed
            .get(node)
            .copied()
            .unwrap_or([None, None, None])
    }
}

fn allocate_interval_counts(n: usize, gaps: &[f64]) -> Vec<usize> {
    let total: f64 = gaps.iter().sum();
    let mut counts = vec![0usize; gaps.len()];
    let mut fractions = Vec::with_capacity(gaps.len());
    let mut assigned = 0usize;
    for (i, &gap) in gaps.iter().enumerate() {
        let raw = n as f64 * gap / total;
        let base = raw.floor().max(1.0) as usize;
        counts[i] = base;
        assigned += base;
        fractions.push((raw - raw.floor(), i));
    }
    while assigned < n {
        let mut best = 0usize;
        for i in 1..fractions.len() {
            if fractions[i].0 > fractions[best].0 {
                best = i;
            }
        }
        counts[best] += 1;
        assigned += 1;
        fractions[best].0 = -1.0;
    }
    while assigned > n {
        // Remove from the largest interval that still has more than one
        // segment (deterministic order).
        let mut best = usize::MAX;
        for i in 0..counts.len() {
            if counts[i] > 1 && (best == usize::MAX || counts[i] > counts[best]) {
                best = i;
            }
        }
        if best == usize::MAX {
            break;
        }
        counts[best] -= 1;
        assigned -= 1;
    }
    counts
}

#[allow(clippy::too_many_arguments)]
fn plate_with_hole_internal(
    width: Length,
    height: Length,
    thickness: Length,
    hole_radius: Length,
    n_angular: usize,
    n_radial: usize,
    n_thickness: usize,
    quarter: bool,
) -> Result<TetMesh, ElasticError> {
    let w = width.value();
    let h = height.value();
    let t = thickness.value();
    let r = hole_radius.value();
    if !(w.is_finite() && h.is_finite() && t.is_finite() && r.is_finite())
        || w <= 0.0
        || h <= 0.0
        || t <= 0.0
        || r <= 0.0
    {
        return Err(ElasticError::InvalidInput(
            "plate dimensions must be positive and finite".into(),
        ));
    }
    if r >= 0.5 * w.min(h) * (1.0 - 1e-12) {
        return Err(ElasticError::InvalidInput(
            "hole radius must be smaller than both plate half-dimensions".into(),
        ));
    }
    if n_angular < 2 || n_radial == 0 || n_thickness == 0 {
        return Err(ElasticError::InvalidInput(
            "mesh divisions must be positive (angular at least 2)".into(),
        ));
    }
    let half_w = 0.5 * w;
    let half_h = 0.5 * h;
    let angular_nodes = if quarter { n_angular + 1 } else { n_angular };
    let n_s = n_radial;
    let n_z = n_thickness;
    let idx = |k: usize, s: usize, z: usize| -> usize { (k * (n_s + 1) + s) * (n_z + 1) + z };
    let alpha = half_h.atan2(half_w);
    let theta_nodes: Vec<f64> = if quarter {
        if n_angular < 2 {
            return Err(ElasticError::InvalidInput(
                "quarter mesh needs at least two angular divisions".into(),
            ));
        }
        // Put a grid line exactly on the outer rectangle corner so the grid
        // follows the two straight edges rather than cutting the corner.
        let gaps = [alpha, 0.5 * PI - alpha];
        let counts = allocate_interval_counts(n_angular, &gaps);
        let mut angles = Vec::with_capacity(n_angular + 1);
        angles.push(0.0);
        for gap_idx in 0..gaps.len() {
            let count = counts[gap_idx];
            for j in 1..=count {
                let theta = if gap_idx == 0 {
                    alpha * j as f64 / count as f64
                } else {
                    alpha + (0.5 * PI - alpha) * j as f64 / count as f64
                };
                angles.push(theta);
            }
        }
        angles
    } else {
        if n_angular < 4 {
            return Err(ElasticError::InvalidInput(
                "full plate mesh needs at least four angular divisions".into(),
            ));
        }
        let corners = [
            alpha,
            PI - alpha,
            PI + alpha,
            2.0 * PI - alpha,
            2.0 * PI + alpha,
        ];
        let gaps = [
            corners[1] - corners[0],
            corners[2] - corners[1],
            corners[3] - corners[2],
            corners[4] - corners[3],
        ];
        let counts = allocate_interval_counts(n_angular, &gaps);
        let mut angles = Vec::with_capacity(n_angular);
        angles.push(corners[0]);
        'outer: for (gap_idx, &gap) in gaps.iter().enumerate() {
            let count = counts[gap_idx];
            for j in 1..=count {
                if angles.len() == n_angular {
                    break 'outer;
                }
                angles.push(corners[gap_idx] + gap * j as f64 / count as f64);
            }
        }
        angles
    };
    let mut nodes = Vec::with_capacity(angular_nodes * (n_s + 1) * (n_z + 1));
    for &theta in &theta_nodes {
        let c = theta.cos();
        let s = theta.sin();
        let c_abs = c.abs();
        let s_abs = s.abs();
        let r_outer = if c_abs < 1e-14 {
            half_h / s_abs
        } else if s_abs < 1e-14 {
            half_w / c_abs
        } else {
            (half_w / c_abs).min(half_h / s_abs)
        };
        let inner = Vec3::new(r * c, r * s, 0.0);
        let outer = Vec3::new(r_outer * c, r_outer * s, 0.0);
        for s_idx in 0..=n_s {
            // Geometric radial grading towards the hole: the first ring is
            // thin where the hoop stress gradient is largest, outer layers grow
            // with ratio 1.3 per layer.
            let growth = 1.3f64;
            let frac = if n_s == 0 {
                0.0
            } else {
                let numerator = growth.powi(s_idx as i32) - 1.0;
                let denominator = growth.powi(n_s as i32) - 1.0;
                numerator / denominator
            };
            let xy = inner * (1.0 - frac) + outer * frac;
            for z_idx in 0..=n_z {
                let zf = z_idx as f64 / n_z as f64;
                let z = if quarter {
                    0.5 * t * zf
                } else {
                    -0.5 * t + t * zf
                };
                nodes.push(Vec3::new(xy.x, xy.y, z));
            }
        }
    }
    let hex_tets: [[usize; 4]; 6] = [
        [0, 1, 3, 7],
        [0, 2, 3, 7],
        [0, 1, 5, 7],
        [0, 2, 6, 7],
        [0, 4, 5, 7],
        [0, 4, 6, 7],
    ];
    let mut tets = Vec::with_capacity(n_angular * n_s * n_z * 6);
    for k in 0..n_angular {
        let k_next = if quarter { k + 1 } else { (k + 1) % n_angular };
        for s_idx in 0..n_s {
            for z_idx in 0..n_z {
                let hex = [
                    idx(k, s_idx, z_idx),
                    idx(k_next, s_idx, z_idx),
                    idx(k, s_idx + 1, z_idx),
                    idx(k_next, s_idx + 1, z_idx),
                    idx(k, s_idx, z_idx + 1),
                    idx(k_next, s_idx, z_idx + 1),
                    idx(k, s_idx + 1, z_idx + 1),
                    idx(k_next, s_idx + 1, z_idx + 1),
                ];
                for pattern in &hex_tets {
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
    TetMesh::new(nodes, tets)
}

/// Builds a linear tetrahedral mesh of a rectangular plate with a central
/// circular hole, extruded through its full thickness.
///
/// The planar mesh is an O-grid: `n_angular` segments around the circular
/// boundary and `n_radial` layers from the hole to the outer rectangle. The
/// plate lies in `z ∈ [-t/2, t/2]`.
///
/// Terms: PH-04-028
pub fn plate_with_hole_mesh(
    width: Length,
    height: Length,
    thickness: Length,
    hole_radius: Length,
    n_angular: usize,
    n_radial: usize,
    n_thickness: usize,
) -> Result<TetMesh, ElasticError> {
    plate_with_hole_internal(
        width,
        height,
        thickness,
        hole_radius,
        n_angular,
        n_radial,
        n_thickness,
        false,
    )
}

/// Builds a quarter-symmetry mesh (`x ≥ 0`, `y ≥ 0`, `z ∈ [0, t/2]`) of a
/// rectangular plate with a central circular hole.
///
/// The supplied dimensions are those of the full plate; the hole arc runs
/// from `(R, 0)` to `(0, R)`. The planes `x = 0`, `y = 0`, and `z = 0` are
/// intended as symmetry planes.
///
/// Terms: PH-04-028
pub fn quarter_plate_with_hole_mesh(
    width: Length,
    height: Length,
    thickness: Length,
    hole_radius: Length,
    n_angular: usize,
    n_radial: usize,
    n_thickness: usize,
) -> Result<TetMesh, ElasticError> {
    plate_with_hole_internal(
        width,
        height,
        thickness,
        hole_radius,
        n_angular,
        n_radial,
        n_thickness,
        true,
    )
}

/// Mass matrix formulation.
///
/// Terms: PH-04-001
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MassKind {
    /// Consistent mass matrix (exact quartic integration).
    Consistent,
    /// Positive HRZ diagonal lumped mass.
    Lumped,
}

/// Rayleigh damping parameters `C = α M + β K`.
///
/// Terms: PH-04-001
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayleighDamping {
    /// Mass-proportional coefficient `α` in s⁻¹.
    pub mass_proportional: Frequency,
    /// Stiffness-proportional coefficient `β` in seconds.
    pub stiffness_proportional: Time,
}

impl RayleighDamping {
    /// No damping.
    ///
    /// Terms: PH-04-001
    pub const fn none() -> Self {
        Self {
            mass_proportional: Frequency::new(0.0),
            stiffness_proportional: Time::new(0.0),
        }
    }

    /// Creates validated non-negative Rayleigh coefficients.
    ///
    /// Terms: PH-04-001
    pub fn new(alpha: Frequency, beta: Time) -> Result<Self, ElasticError> {
        let a = alpha.value();
        let b = beta.value();
        if !a.is_finite() || !b.is_finite() || a < 0.0 || b < 0.0 {
            return Err(ElasticError::InvalidInput(
                "Rayleigh damping coefficients must be finite and non-negative".into(),
            ));
        }
        Ok(Self {
            mass_proportional: alpha,
            stiffness_proportional: beta,
        })
    }
}

/// Options for the implicit average-acceleration Newmark integrator.
///
/// Terms: PH-04-001
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewmarkOptions {
    /// Time step in seconds.
    pub time_step: Time,
    /// Mass formulation.
    pub mass_kind: MassKind,
    /// Rayleigh damping.
    pub damping: RayleighDamping,
    /// Relative PCG tolerance for each step.
    pub tolerance: f64,
    /// Maximum PCG iterations per step.
    pub max_iterations: usize,
}

impl NewmarkOptions {
    /// Creates default-tolerance options (1e-10 relative PCG residual, 5000
    /// iterations) with the given time step and mass kind.
    ///
    /// Terms: PH-04-001
    pub fn new(time_step: Time, mass_kind: MassKind) -> Result<Self, ElasticError> {
        let dt = time_step.value();
        if !dt.is_finite() || dt <= 0.0 {
            return Err(ElasticError::InvalidInput(
                "time step must be positive and finite".into(),
            ));
        }
        Ok(Self {
            time_step,
            mass_kind,
            damping: RayleighDamping::none(),
            tolerance: 1e-10,
            max_iterations: 5000,
        })
    }
}

/// Dynamic state of a quadratic mesh: nodal displacement, velocity and
/// acceleration arrays in SI units (m, m s⁻¹, m s⁻²).
///
/// Terms: PH-04-001
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicState {
    displacement: Vec<Vec3<f64>>,
    velocity: Vec<Vec3<f64>>,
    acceleration: Vec<Vec3<f64>>,
}

impl DynamicState {
    /// Creates a state and validates that all three vectors have equal length
    /// and finite entries.
    ///
    /// Terms: PH-04-001
    pub fn new(
        displacement: Vec<Vec3<f64>>,
        velocity: Vec<Vec3<f64>>,
        acceleration: Vec<Vec3<f64>>,
    ) -> Result<Self, ElasticError> {
        let n = displacement.len();
        if velocity.len() != n || acceleration.len() != n {
            return Err(ElasticError::InvalidInput(
                "displacement, velocity and acceleration arrays must have equal length".into(),
            ));
        }
        for (name, vec) in [
            ("displacement", &displacement),
            ("velocity", &velocity),
            ("acceleration", &acceleration),
        ] {
            if vec
                .iter()
                .any(|v| !(v.x.is_finite() && v.y.is_finite() && v.z.is_finite()))
            {
                return Err(ElasticError::InvalidInput(format!(
                    "{name} contains a non-finite value"
                )));
            }
        }
        Ok(Self {
            displacement,
            velocity,
            acceleration,
        })
    }

    /// State at rest with zero displacement, velocity and acceleration.
    ///
    /// Terms: PH-04-001
    pub fn at_rest(node_count: usize) -> Self {
        let zero = Vec3::new(0.0f64, 0.0f64, 0.0f64);
        Self {
            displacement: vec![zero; node_count],
            velocity: vec![zero; node_count],
            acceleration: vec![zero; node_count],
        }
    }

    /// Nodal displacements in metres.
    ///
    /// Terms: PH-04-001
    pub fn displacement(&self) -> &[Vec3<f64>] {
        &self.displacement
    }

    /// Nodal velocities in m s⁻¹.
    ///
    /// Terms: PH-04-001
    pub fn velocity(&self) -> &[Vec3<f64>] {
        &self.velocity
    }

    /// Nodal accelerations in m s⁻².
    ///
    /// Terms: PH-04-001
    pub fn acceleration(&self) -> &[Vec3<f64>] {
        &self.acceleration
    }
}

/// Implicit average-acceleration Newmark integrator (`β=1/4`, `γ=1/2`) for
/// linear quadratic finite elements with Rayleigh damping.
///
/// Terms: PH-04-001
#[derive(Clone, Debug)]
pub struct NewmarkIntegrator {
    mesh: QuadMesh,
    stiffness_free: SparseMatrix,
    mass_free: SparseMatrix,
    effective: SparseMatrix,
    full_to_free: Vec<usize>,
    prescribed_values: Vec<f64>,
    static_load: Vec<f64>,
    elastic_const: f64,
    static_cross: Vec<f64>,
    alpha: f64,
    beta_damp: f64,
    dt: f64,
    mass_kind: MassKind,
    u: Vec<f64>,
    v: Vec<f64>,
    a: Vec<f64>,
    tolerance: f64,
    max_iterations: usize,
    time: f64,
}

impl NewmarkIntegrator {
    /// Assembles the reduced system and prepares the integrator.
    ///
    /// Prescribed displacement components are held at their constant values;
    /// their velocities and accelerations are zero. `options.time_step` is
    /// validated positive.
    ///
    /// Terms: PH-04-001
    pub fn new(
        mesh: &QuadMesh,
        material: &Stiffness,
        density: Density,
        prescribed: &[[Option<f64>; 3]],
        options: &NewmarkOptions,
        initial: &DynamicState,
    ) -> Result<Self, ElasticError> {
        let n_nodes = mesh.node_count();
        if prescribed.len() != n_nodes {
            return Err(ElasticError::InvalidInput(
                "boundary array must have one entry per node".into(),
            ));
        }
        if initial.displacement.len() != n_nodes {
            return Err(ElasticError::InvalidInput(
                "initial state length does not match the mesh".into(),
            ));
        }
        let dt = options.time_step.value();
        if !dt.is_finite() || dt <= 0.0 {
            return Err(ElasticError::InvalidInput(
                "time step must be positive and finite".into(),
            ));
        }
        if !(options.tolerance > 0.0 && options.tolerance.is_finite()) {
            return Err(ElasticError::InvalidInput(
                "tolerance must be positive and finite".into(),
            ));
        }
        let alpha = options.damping.mass_proportional.value();
        let beta_damp = options.damping.stiffness_proportional.value();
        if !alpha.is_finite() || !beta_damp.is_finite() || alpha < 0.0 || beta_damp < 0.0 {
            return Err(ElasticError::InvalidInput(
                "Rayleigh damping coefficients must be finite and non-negative".into(),
            ));
        }
        let stiffness_full = assemble_quadratic_stiffness(mesh, material)?;
        let mass_full = match options.mass_kind {
            MassKind::Consistent => assemble_consistent_mass(mesh, density)?,
            MassKind::Lumped => {
                let diag = assemble_lumped_mass(mesh, density)?;
                diagonal_matrix(&diag)
            }
        };
        let ndof = 3 * n_nodes;
        let mut prescribed_values = vec![0.0f64; ndof];
        let mut is_fixed = vec![false; ndof];
        for (i, p) in prescribed.iter().enumerate() {
            for c in 0..3 {
                if let Some(value) = p[c] {
                    let dof = 3 * i + c;
                    is_fixed[dof] = true;
                    prescribed_values[dof] = value;
                }
            }
        }
        let free_dofs: Vec<usize> = (0..ndof).filter(|&d| !is_fixed[d]).collect();
        if free_dofs.is_empty() {
            return Err(ElasticError::InvalidInput(
                "all degrees of freedom are constrained".into(),
            ));
        }
        let mut full_to_free = vec![usize::MAX; ndof];
        for (k, &d) in free_dofs.iter().enumerate() {
            full_to_free[d] = k;
        }
        let stiffness_free = stiffness_full.submatrix(&free_dofs);
        let mass_free = mass_full.submatrix(&free_dofs);
        let mut k_u_c = vec![0.0f64; ndof];
        let has_fixed_u = prescribed_values.iter().any(|&v| v != 0.0);
        if has_fixed_u {
            stiffness_full.mul_vec(&prescribed_values, &mut k_u_c);
        }
        let static_load: Vec<f64> = free_dofs.iter().map(|&d| -k_u_c[d]).collect();
        let static_cross: Vec<f64> = free_dofs.iter().map(|&d| k_u_c[d]).collect();
        let mut elastic_const = 0.0;
        for d in 0..ndof {
            if is_fixed[d] {
                elastic_const += 0.5 * prescribed_values[d] * k_u_c[d];
            }
        }
        // Average acceleration: beta_N = 1/4, gamma_N = 1/2.
        let beta_n = 0.25;
        let gamma_n = 0.5;
        // Effective acceleration matrix:
        // (1 + gamma dt alpha) M + (beta dt^2 + gamma dt beta_damp) K.
        let m_scale = 1.0 + gamma_n * dt * alpha;
        let k_scale = beta_n * dt * dt + gamma_n * dt * beta_damp;
        let mut trips = Vec::new();
        let m_trips = mass_free.to_triplets();
        trips.reserve(m_trips.len() + stiffness_free.to_triplets().len());
        for (r, c, val) in m_trips {
            trips.push((r, c, m_scale * val));
        }
        for (r, c, val) in stiffness_free.to_triplets() {
            trips.push((r, c, k_scale * val));
        }
        let effective = SparseMatrix::from_triplets(free_dofs.len(), &trips);
        let n_free = free_dofs.len();
        let mut u = vec![0.0f64; n_free];
        let mut v = vec![0.0f64; n_free];
        let mut a = vec![0.0f64; n_free];
        for (node, state_vec) in initial.displacement.iter().enumerate() {
            for c in 0..3 {
                let dof = 3 * node + c;
                let val = match c {
                    0 => state_vec.x,
                    1 => state_vec.y,
                    _ => state_vec.z,
                };
                if full_to_free[dof] != usize::MAX {
                    u[full_to_free[dof]] = val;
                }
            }
        }
        for (node, state_vec) in initial.velocity.iter().enumerate() {
            for c in 0..3 {
                let dof = 3 * node + c;
                let val = match c {
                    0 => state_vec.x,
                    1 => state_vec.y,
                    _ => state_vec.z,
                };
                if full_to_free[dof] != usize::MAX {
                    v[full_to_free[dof]] = val;
                }
            }
        }
        for (node, state_vec) in initial.acceleration.iter().enumerate() {
            for c in 0..3 {
                let dof = 3 * node + c;
                let val = match c {
                    0 => state_vec.x,
                    1 => state_vec.y,
                    _ => state_vec.z,
                };
                if full_to_free[dof] != usize::MAX {
                    a[full_to_free[dof]] = val;
                }
            }
        }
        Ok(Self {
            mesh: mesh.clone(),
            stiffness_free,
            mass_free,
            effective,
            full_to_free,
            prescribed_values,
            static_load,
            elastic_const,
            static_cross,
            alpha,
            beta_damp,
            dt,
            mass_kind: options.mass_kind,
            u,
            v,
            a,
            tolerance: options.tolerance,
            max_iterations: options.max_iterations,
            time: 0.0,
        })
    }

    /// Recomputes the initial acceleration so that the equations of motion
    /// are satisfied at the initial time:
    /// `M a₀ + C v₀ + K u₀ = f₀`.
    ///
    /// Call this after construction when the initial displacement or velocity
    /// is non-zero (or when a non-zero initial load is applied at `t = 0`) so
    /// that the Newmark recurrence starts with a consistent acceleration.
    ///
    /// Terms: PH-04-001
    pub fn initialize_acceleration(&mut self, load_full: &[Vec3<f64>]) -> Result<(), ElasticError> {
        if load_full.len() != self.mesh.node_count() {
            return Err(ElasticError::InvalidInput(
                "load array length does not match the mesh".into(),
            ));
        }
        let n = self.u.len();
        let mut f = vec![0.0f64; n];
        for node in 0..self.mesh.node_count() {
            let force = load_full[node];
            let comps = [force.x, force.y, force.z];
            for c in 0..3 {
                let dof = 3 * node + c;
                let k = self.full_to_free[dof];
                if k != usize::MAX {
                    f[k] = comps[c] + self.static_load[k];
                }
            }
        }
        let mut ku = vec![0.0f64; n];
        self.stiffness_free.mul_vec(&self.u, &mut ku);
        let mut kv = vec![0.0f64; n];
        self.stiffness_free.mul_vec(&self.v, &mut kv);
        let mut mv = vec![0.0f64; n];
        self.mass_free.mul_vec(&self.v, &mut mv);
        let mut rhs = vec![0.0f64; n];
        for i in 0..n {
            rhs[i] = f[i] - ku[i] - self.alpha * mv[i] - self.beta_damp * kv[i];
        }
        let mut a = self.a.clone();
        let report = preconditioned_conjugate_gradient(
            &self.mass_free,
            &rhs,
            &mut a,
            self.tolerance,
            self.max_iterations,
        )?;
        if !report.converged {
            return Err(ElasticError::SolveNotConverged {
                iterations: report.iterations,
                residual: report.residual_norm,
            });
        }
        self.a = a;
        Ok(())
    }

    /// Advances the state by one step with external nodal forces `load_full`
    /// (N) acting at the end of the step.
    ///
    /// Terms: PH-04-001
    pub fn step(&mut self, load_full: &[Vec3<f64>]) -> Result<(), ElasticError> {
        if load_full.len() != self.mesh.node_count() {
            return Err(ElasticError::InvalidInput(
                "load array length does not match the mesh".into(),
            ));
        }
        let n = self.u.len();
        let dt = self.dt;
        let beta_n = 0.25;
        let gamma_n = 0.5;
        let mut f = vec![0.0f64; n];
        for node in 0..self.mesh.node_count() {
            let force = load_full[node];
            let comps = [force.x, force.y, force.z];
            for c in 0..3 {
                let dof = 3 * node + c;
                let k = self.full_to_free[dof];
                if k != usize::MAX {
                    f[k] = comps[c] + self.static_load[k];
                }
            }
        }
        let mut u_tilde = vec![0.0f64; n];
        let mut v_tilde = vec![0.0f64; n];
        for i in 0..n {
            u_tilde[i] = self.u[i] + dt * self.v[i] + dt * dt * (0.5 - beta_n) * self.a[i];
            v_tilde[i] = self.v[i] + dt * (1.0 - gamma_n) * self.a[i];
        }
        let mut k_utilde = vec![0.0f64; n];
        self.stiffness_free.mul_vec(&u_tilde, &mut k_utilde);
        let mut k_vtilde = vec![0.0f64; n];
        self.stiffness_free.mul_vec(&v_tilde, &mut k_vtilde);
        let mut m_vtilde = vec![0.0f64; n];
        self.mass_free.mul_vec(&v_tilde, &mut m_vtilde);
        let mut rhs = vec![0.0f64; n];
        for i in 0..n {
            rhs[i] = f[i] - k_utilde[i] - self.alpha * m_vtilde[i] - self.beta_damp * k_vtilde[i];
        }
        let mut a_new = self.a.clone();
        let report = preconditioned_conjugate_gradient(
            &self.effective,
            &rhs,
            &mut a_new,
            self.tolerance,
            self.max_iterations,
        )?;
        if !report.converged {
            return Err(ElasticError::SolveNotConverged {
                iterations: report.iterations,
                residual: report.residual_norm,
            });
        }
        for i in 0..n {
            self.u[i] = u_tilde[i] + beta_n * dt * dt * a_new[i];
            self.v[i] = v_tilde[i] + gamma_n * dt * a_new[i];
            self.a[i] = a_new[i];
        }
        self.time += dt;
        Ok(())
    }

    /// Current simulation time in seconds.
    ///
    /// Terms: PH-04-001
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }

    /// Full nodal displacement vector assembled from free and prescribed DOFs.
    ///
    /// Terms: PH-04-001
    pub fn displacement(&self) -> Vec<Vec3<f64>> {
        let n_nodes = self.mesh.node_count();
        let mut out = vec![Vec3::new(0.0f64, 0.0f64, 0.0f64); n_nodes];
        for node in 0..n_nodes {
            for c in 0..3 {
                let dof = 3 * node + c;
                let k = self.full_to_free[dof];
                let val = if k == usize::MAX {
                    self.prescribed_values[dof]
                } else {
                    self.u[k]
                };
                match c {
                    0 => out[node].x = val,
                    1 => out[node].y = val,
                    _ => out[node].z = val,
                }
            }
        }
        out
    }

    /// Displacement of one node in metres.
    ///
    /// Terms: PH-04-001
    pub fn displacement_at(&self, node: usize) -> Result<Vec3<f64>, ElasticError> {
        if node >= self.mesh.node_count() {
            return Err(ElasticError::InvalidInput(format!(
                "node index {node} out of range"
            )));
        }
        let mut v = Vec3::new(0.0f64, 0.0f64, 0.0f64);
        for c in 0..3 {
            let dof = 3 * node + c;
            let k = self.full_to_free[dof];
            let val = if k == usize::MAX {
                self.prescribed_values[dof]
            } else {
                self.u[k]
            };
            match c {
                0 => v.x = val,
                1 => v.y = val,
                _ => v.z = val,
            }
        }
        Ok(v)
    }

    /// Velocity of one node in m s⁻¹ (zero on constrained components).
    ///
    /// Terms: PH-04-001
    pub fn velocity_at(&self, node: usize) -> Result<Vec3<f64>, ElasticError> {
        if node >= self.mesh.node_count() {
            return Err(ElasticError::InvalidInput(format!(
                "node index {node} out of range"
            )));
        }
        let mut v = Vec3::new(0.0f64, 0.0f64, 0.0f64);
        for c in 0..3 {
            let dof = 3 * node + c;
            let k = self.full_to_free[dof];
            if k != usize::MAX {
                match c {
                    0 => v.x = self.v[k],
                    1 => v.y = self.v[k],
                    _ => v.z = self.v[k],
                }
            }
        }
        Ok(v)
    }

    /// Full dynamic state reconstructed at constrained DOFs.
    ///
    /// Terms: PH-04-001
    pub fn state(&self) -> DynamicState {
        let n_nodes = self.mesh.node_count();
        let displacement = self.displacement();
        let mut velocity = vec![Vec3::new(0.0f64, 0.0f64, 0.0f64); n_nodes];
        let mut acceleration = vec![Vec3::new(0.0f64, 0.0f64, 0.0f64); n_nodes];
        for node in 0..n_nodes {
            for c in 0..3 {
                let dof = 3 * node + c;
                let k = self.full_to_free[dof];
                if k != usize::MAX {
                    match c {
                        0 => {
                            velocity[node].x = self.v[k];
                            acceleration[node].x = self.a[k];
                        }
                        1 => {
                            velocity[node].y = self.v[k];
                            acceleration[node].y = self.a[k];
                        }
                        _ => {
                            velocity[node].z = self.v[k];
                            acceleration[node].z = self.a[k];
                        }
                    }
                }
            }
        }
        DynamicState {
            displacement,
            velocity,
            acceleration,
        }
    }

    /// Kinetic energy `½ vᵀ M v` in joules.
    ///
    /// Terms: PH-04-001
    pub fn kinetic_energy(&self) -> Energy {
        let mut mv = vec![0.0f64; self.v.len()];
        self.mass_free.mul_vec(&self.v, &mut mv);
        let sum: f64 = self.v.iter().zip(mv.iter()).map(|(a, b)| a * b).sum();
        Energy::new(0.5 * sum)
    }

    /// Elastic strain energy `½ uᵀ K u` in joules (including prescribed
    /// displacement work terms).
    ///
    /// Terms: PH-04-001
    pub fn elastic_energy(&self) -> Energy {
        let mut ku = vec![0.0f64; self.u.len()];
        self.stiffness_free.mul_vec(&self.u, &mut ku);
        let quad: f64 = self.u.iter().zip(ku.iter()).map(|(a, b)| a * b).sum();
        let cross: f64 = self
            .u
            .iter()
            .zip(self.static_cross.iter())
            .map(|(a, b)| a * b)
            .sum();
        Energy::new(0.5 * quad + cross + self.elastic_const)
    }

    /// Total mechanical energy (kinetic plus elastic) in joules.
    ///
    /// Terms: PH-04-001
    pub fn total_energy(&self) -> Energy {
        Energy::new(self.kinetic_energy().value() + self.elastic_energy().value())
    }

    /// Mass formulation used by this integrator.
    ///
    /// Terms: PH-04-001
    pub fn mass_kind(&self) -> MassKind {
        self.mass_kind
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn matvec(a: &SparseMatrix, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0f64; a.dimension()];
    a.mul_vec(x, &mut y);
    y
}

type Subspace = (Vec<Vec<f64>>, Vec<Vec<f64>>);

fn m_orthonormalize(columns: &[Vec<f64>], mass: &SparseMatrix) -> Result<Subspace, ElasticError> {
    let n = mass.dimension();
    let p = columns.len();
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(p);
    let mut mq: Vec<Vec<f64>> = Vec::with_capacity(p);
    for j in 0..p {
        let mut v = columns[j].clone();
        if v.len() != n {
            return Err(ElasticError::InvalidInput(
                "subspace vector length does not match the matrix".into(),
            ));
        }
        let mut mv = matvec(mass, &v);
        for _pass in 0..2 {
            for k in 0..q.len() {
                let r = dot(&v, &mq[k]);
                if r != 0.0 {
                    for i in 0..n {
                        v[i] -= r * q[k][i];
                        mv[i] -= r * mq[k][i];
                    }
                }
            }
        }
        let mut norm_sq = dot(&v, &mv);
        if !norm_sq.is_finite() {
            return Err(ElasticError::InvalidMaterial(
                "non-finite mass inner product".into(),
            ));
        }
        if norm_sq <= 1e-24 {
            // Rank-deficient subspace column: replace it with a deterministic
            // coordinate vector orthogonal to the existing columns.
            let mut replacement = vec![0.0f64; n];
            let mut placed = false;
            for idx in 0..n {
                let mut e = vec![0.0f64; n];
                e[idx] = 1.0;
                let mut me = matvec(mass, &e);
                for k in 0..q.len() {
                    let r = dot(&e, &mq[k]);
                    for i in 0..n {
                        e[i] -= r * q[k][i];
                        me[i] -= r * mq[k][i];
                    }
                }
                for k in 0..q.len() {
                    let r = dot(&e, &mq[k]);
                    for i in 0..n {
                        e[i] -= r * q[k][i];
                        me[i] -= r * mq[k][i];
                    }
                }
                let candidate = dot(&e, &me);
                if candidate > 1e-20 {
                    replacement = e;
                    mv = me;
                    norm_sq = candidate;
                    placed = true;
                    break;
                }
            }
            if !placed {
                return Err(ElasticError::InvalidMaterial(
                    "mass matrix is not positive definite on the subspace".into(),
                ));
            }
            let scale = 1.0 / norm_sq.sqrt();
            for i in 0..n {
                replacement[i] *= scale;
                mv[i] *= scale;
            }
            q.push(replacement);
            mq.push(mv);
            continue;
        }
        let scale = 1.0 / norm_sq.sqrt();
        for i in 0..n {
            v[i] *= scale;
            mv[i] *= scale;
        }
        q.push(v);
        mq.push(mv);
    }
    Ok((q, mq))
}

fn jacobi_eigen(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        v[i][i] = 1.0;
    }
    for _sweep in 0..80 {
        let mut off = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                off += a[p][q] * a[p][q];
            }
        }
        if off <= 1e-28 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() <= 1e-18 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let tau_rot = s / (1.0 + c);
                let h = t * apq;
                a[p][p] = app - h;
                a[q][q] = aqq + h;
                for k in 0..n {
                    if k != p && k != q {
                        let g = a[k][p];
                        let hk = a[k][q];
                        let new_kp = g - s * (hk + g * tau_rot);
                        let new_kq = hk + s * (g - hk * tau_rot);
                        a[k][p] = new_kp;
                        a[p][k] = new_kp;
                        a[k][q] = new_kq;
                        a[q][k] = new_kq;
                    }
                }
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..n {
                    let g = v[k][p];
                    let hk = v[k][q];
                    v[k][p] = g - s * (hk + g * tau_rot);
                    v[k][q] = hk + s * (g - hk * tau_rot);
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let values: Vec<f64> = order.iter().map(|&i| a[i][i]).collect();
    let mut vectors = vec![vec![0.0f64; n]; n];
    for (new_col, &old_col) in order.iter().enumerate() {
        for row in 0..n {
            vectors[row][new_col] = v[row][old_col];
        }
    }
    (values, vectors)
}

/// Options for the deterministic subspace-iteration eigen solver.
///
/// Terms: PH-04-001
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EigenOptions {
    /// Number of lowest modes requested.
    pub mode_count: usize,
    /// Mass formulation.
    pub mass_kind: MassKind,
    /// Relative eigenvalue convergence tolerance.
    pub tolerance: f64,
    /// Maximum subspace iterations.
    pub max_iterations: usize,
    /// Relative PCG tolerance for each shifted system solve.
    pub pcg_tolerance: f64,
    /// Maximum PCG iterations per solve.
    pub pcg_max_iterations: usize,
    /// Seed for the deterministic initial subspace.
    pub seed: u64,
}

impl Default for EigenOptions {
    fn default() -> Self {
        Self {
            mode_count: 5,
            mass_kind: MassKind::Consistent,
            tolerance: 1e-8,
            max_iterations: 60,
            pcg_tolerance: 1e-10,
            pcg_max_iterations: 20_000,
            seed: 0x0E_C0_40_01,
        }
    }
}

/// One natural mode of a quadratic finite element model.
///
/// The mode shape is normalized to unit generalized mass (`φᵀ M φ = 1`) and is
/// zero on prescribed degrees of freedom.
///
/// Terms: PH-04-001
#[derive(Clone, Debug, PartialEq)]
pub struct Eigenmode {
    /// Angular frequency `ω` in rad s⁻¹.
    pub angular_frequency: Frequency,
    /// Cyclic frequency `f = ω / (2π)` in Hz.
    pub frequency: Frequency,
    /// Mode shape at all mesh nodes.
    pub mode: Vec<Vec3<f64>>,
}

/// Computes the lowest natural modes of a constrained quadratic elasticity
/// model by subspace iteration with inverse (PCG) solves.
///
/// All prescribed displacement components must be zero (homogeneous essential
/// boundary conditions). The number of subspace columns is
/// `mode_count + 4` (capped by the number of free DOFs) so repeated bending
/// modes are resolved.
///
/// Terms: PH-04-001, PH-04-042
pub fn solve_quadratic_eigenmodes(
    mesh: &QuadMesh,
    material: &Stiffness,
    density: Density,
    prescribed: &[[Option<f64>; 3]],
    options: &EigenOptions,
) -> Result<Vec<Eigenmode>, ElasticError> {
    let n_nodes = mesh.node_count();
    if prescribed.len() != n_nodes {
        return Err(ElasticError::InvalidInput(
            "boundary array must have one entry per node".into(),
        ));
    }
    if options.mode_count == 0 {
        return Err(ElasticError::InvalidInput(
            "mode count must be positive".into(),
        ));
    }
    if !(options.tolerance > 0.0 && options.tolerance.is_finite()) {
        return Err(ElasticError::InvalidInput(
            "tolerance must be positive and finite".into(),
        ));
    }
    let ndof = 3 * n_nodes;
    let mut free_dofs = Vec::new();
    for node in 0..n_nodes {
        for c in 0..3 {
            match prescribed[node][c] {
                Some(v) if v != 0.0 => {
                    return Err(ElasticError::InvalidInput(
                        "eigenmodes require homogeneous prescribed displacements".into(),
                    ));
                }
                Some(_) => {}
                None => free_dofs.push(3 * node + c),
            }
        }
    }
    if options.mode_count > free_dofs.len() {
        return Err(ElasticError::InvalidInput(
            "requested mode count exceeds the number of free degrees of freedom".into(),
        ));
    }
    if free_dofs.is_empty() {
        return Err(ElasticError::InvalidInput(
            "all degrees of freedom are constrained".into(),
        ));
    }
    let mut full_to_free = vec![usize::MAX; ndof];
    for (pos, &dof) in free_dofs.iter().enumerate() {
        full_to_free[dof] = pos;
    }
    let stiffness_full = assemble_quadratic_stiffness(mesh, material)?;
    let mass_full = match options.mass_kind {
        MassKind::Consistent => assemble_consistent_mass(mesh, density)?,
        MassKind::Lumped => {
            let diag = assemble_lumped_mass(mesh, density)?;
            diagonal_matrix(&diag)
        }
    };
    let stiffness = stiffness_full.submatrix(&free_dofs);
    let mass = mass_full.submatrix(&free_dofs);
    let n = free_dofs.len();
    let p = (options.mode_count + 2).min(n);
    let rng = Rng::new(options.seed, 0);
    let mut columns = Vec::with_capacity(p);
    for j in 0..p {
        let mut col = vec![0.0f64; n];
        for (i, value) in col.iter_mut().enumerate() {
            *value = 2.0 * rng.uniform_f64(i as u32, j as u32, 0) - 1.0;
        }
        columns.push(col);
    }
    let (mut q, mut mq) = m_orthonormalize(&columns, &mass)?;
    let mut prev_values = vec![f64::INFINITY; options.mode_count];
    let mut last_x: Vec<Vec<f64>> = vec![vec![0.0f64; n]; p];
    let mut final_values = Vec::new();
    let mut final_vectors = vec![vec![0.0f64; p]; p];
    let mut converged = false;
    let mut iterations_done = 0usize;
    for iter in 0..options.max_iterations {
        iterations_done = iter + 1;
        let mut x_cols = Vec::with_capacity(p);
        for j in 0..p {
            let mut x = if iter == 0 {
                vec![0.0f64; n]
            } else {
                last_x[j].clone()
            };
            let report = preconditioned_conjugate_gradient(
                &stiffness,
                &mq[j],
                &mut x,
                options.pcg_tolerance,
                options.pcg_max_iterations,
            )?;
            if !report.converged {
                return Err(ElasticError::SolveNotConverged {
                    iterations: report.iterations,
                    residual: report.residual_norm,
                });
            }
            x_cols.push(x);
        }
        last_x = x_cols.clone();
        let (q_new, mq_new) = m_orthonormalize(&x_cols, &mass)?;
        q = q_new;
        mq = mq_new;
        let kq: Vec<Vec<f64>> = q.iter().map(|qj| matvec(&stiffness, qj)).collect();
        let mut kr = vec![vec![0.0f64; p]; p];
        for i in 0..p {
            for j in 0..p {
                kr[i][j] = dot(&q[i], &kq[j]);
            }
        }
        for i in 0..p {
            for j in (i + 1)..p {
                let avg = 0.5 * (kr[i][j] + kr[j][i]);
                kr[i][j] = avg;
                kr[j][i] = avg;
            }
        }
        let (values, vectors) = jacobi_eigen(kr);
        let mut max_rel = 0.0f64;
        for i in 0..options.mode_count {
            if iter > 0 {
                let denom = values[i].abs().max(1e-300);
                let rel = (values[i] - prev_values[i]).abs() / denom;
                if rel > max_rel {
                    max_rel = rel;
                }
            }
        }
        prev_values = values.clone();
        final_values = values;
        final_vectors = vectors;
        if iter > 0 && max_rel <= options.tolerance {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(ElasticError::SolveNotConverged {
            iterations: iterations_done,
            residual: options.tolerance,
        });
    }
    let mut modes = Vec::with_capacity(options.mode_count);
    for m in 0..options.mode_count {
        let lambda = final_values[m].max(0.0);
        let omega = lambda.sqrt();
        let mut free_mode = vec![0.0f64; n];
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..p {
                sum += q[j][i] * final_vectors[j][m];
            }
            free_mode[i] = sum;
        }
        let mut mode = vec![Vec3::new(0.0f64, 0.0f64, 0.0f64); n_nodes];
        for (node, value) in mode.iter_mut().enumerate() {
            for c in 0..3 {
                let dof = 3 * node + c;
                let pos = full_to_free[dof];
                if pos != usize::MAX {
                    let v = free_mode[pos];
                    match c {
                        0 => value.x = v,
                        1 => value.y = v,
                        _ => value.z = v,
                    }
                }
            }
        }
        modes.push(Eigenmode {
            angular_frequency: Frequency::new(omega),
            frequency: Frequency::new(omega / (2.0 * PI)),
            mode,
        });
    }
    Ok(modes)
}
