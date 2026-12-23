//! Dihedral-equivalent discrete shell bending from a material-coordinate
//! quadratic reconstruction of the surface Hessian.
//!
//! ## Continuum model and coefficient
//!
//! For a thin isotropic plate of bending rigidity `D` (N·m) and bending
//! Poisson ratio `ν`, the small-strain plate bending energy is
//!
//! ```text
//! U_b = (D / 2) ∫ [ κ_xx^2 + κ_yy^2 + 2 ν κ_xx κ_yy
//!                   + 2 (1 - ν) κ_xy^2 ] dx dy .
//! ```
//!
//! For an isometric (moderately bent, negligible membrane-strain-gradient)
//! deformation of the flat rest sheet, the curvature components are the
//! second derivatives of the current position vector `X(x, y)` with respect
//! to the material coordinates. The energy is therefore the quadratic form
//! above applied to the three vectors `X_xx`, `X_xy`, `X_yy` and integrated
//! over the rest area with `D`:
//!
//! ```text
//! U_b = (D / 2) Σ_i A_i [ |X_xx|^2 + |X_yy|^2 + 2 ν X_xx·X_yy
//!                         + 2 (1 - ν) |X_xy|^2 ]_i .
//! ```
//!
//! The factor comes directly from `D` (N·m), the second derivatives (m^-1)
//! and the vertex rest area `A_i` (m^2); no fitted or artistic coefficient is
//! used. For a cylinder of radius `R` (`κ = 1/R`) the energy per area is
//! `(D/2) κ^2`, independent of `ν` and of the mesh orientation.
//!
//! The derivatives at a vertex are reconstructed by a weighted least-squares
//! fit of a local quadratic polynomial to the positions of the one- or
//! two-ring stencil in the flat rest coordinates. This is the discrete
//! analogue of the dihedral-angle hinge: both measure the change of the
//! surface normal / tangent across the elements, but the quadratic fit
//! reconstructs the full curvature tensor instead of only the single
//! component normal to one edge. A plain hinge energy summed over a triangle
//! mesh depends on the triangulation direction (for a square grid rotated
//! by 45°, a row of hinges measures a different mix of the Hessian
//! components); the full quadratic reconstruction removes that dependence.
//!
//! ## Limits
//!
//! The model neglects the Gaussian-curvature/null-Lagrangian part of the
//! general plate energy that is not captured by `X_xx, X_yy` alone (the
//! `ν` term is included, but the nonlinear Gaussian term of a large
//! developable-to-double-curved deformation is outside the quadratic shell
//! approximation). It assumes the rest-to-current map is close to isometric
//! so that curvature is dominated by the normal component of the second
//! derivative; uniform strain is affine and contributes zero bending energy.
//!
//! Terms: PH-04-062, PH-04-063
#![allow(clippy::needless_range_loop)]

use crate::cloth::ClothError;
use crate::cloth::mesh::TriangularMesh;

/// One vertex's quadratic-fit derivative stencil.
#[derive(Debug, Clone)]
pub(crate) struct BendingRow {
    pub(crate) idx: Vec<usize>,
    pub(crate) wxx: Vec<f64>,
    pub(crate) wxy: Vec<f64>,
    pub(crate) wyy: Vec<f64>,
}

/// Discrete bending operator for the rest mesh.
///
/// The geometric weights are independent of the material; `D` and `ν_b` are
/// supplied at evaluation time.
///
/// Terms: PH-04-063
#[derive(Debug, Clone)]
pub struct BendingOperator {
    pub(crate) rows: Vec<BendingRow>,
    pub(crate) vertex_area: Vec<f64>,
}

impl BendingOperator {
    /// Builds the curvature-reconstruction operator from the rest mesh.
    ///
    /// Terms: PH-04-063
    pub fn new(mesh: &TriangularMesh) -> Result<Self, ClothError> {
        let n = mesh.vertex_count();
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let row = build_row(mesh, i)?;
            rows.push(row);
        }
        Ok(Self {
            rows,
            vertex_area: mesh.vertex_area.clone(),
        })
    }

    /// Computes bending energy and adds its position gradient to `grad`
    /// (flat `3 * n` array, derivative of energy with respect to positions).
    ///
    /// Terms: PH-04-063
    pub(crate) fn energy_and_grad(
        &self,
        x: &[f64],
        bending_deformation_rigidity: f64,
        nu: f64,
        grad: Option<&mut [f64]>,
    ) -> Result<f64, ClothError> {
        if x.len() != 3 * self.rows.len() {
            return Err(ClothError::DimensionMismatch {
                expected: 3 * self.rows.len(),
                found: x.len(),
            });
        }
        let mut grad_ref = grad;
        let mut energy = 0.0;
        for (i, row) in self.rows.iter().enumerate() {
            let (hxx, hxy, hyy) = row.hessian_vectors(x);
            let d = bending_deformation_rigidity;
            let ai = d * self.vertex_area[i];
            let dot_xx = dot3(hxx, hxx);
            let dot_yy = dot3(hyy, hyy);
            let dot_xy = dot3(hxx, hyy);
            let dot_mix = dot3(hxy, hxy);
            energy += 0.5 * ai * (dot_xx + dot_yy + 2.0 * nu * dot_xy + 2.0 * (1.0 - nu) * dot_mix);
            if let Some(g) = grad_ref.as_deref_mut() {
                let mut qxx = [0.0; 3];
                let mut qyy = [0.0; 3];
                let mut qxy = [0.0; 3];
                for c in 0..3 {
                    qxx[c] = ai * (hxx[c] + nu * hyy[c]);
                    qyy[c] = ai * (hyy[c] + nu * hxx[c]);
                    qxy[c] = ai * 2.0 * (1.0 - nu) * hxy[c];
                }
                for (k, &j) in row.idx.iter().enumerate() {
                    let base = 3 * j;
                    let (wx, wm, wy) = (row.wxx[k], row.wxy[k], row.wyy[k]);
                    for c in 0..3 {
                        g[base + c] += wx * qxx[c] + wm * qxy[c] + wy * qyy[c];
                    }
                }
            }
        }
        Ok(energy)
    }

    /// Applies the bending Hessian to a displacement vector.
    ///
    /// Because the energy is quadratic in `x`, the Hessian action is the same
    /// quadratic-form gradient evaluated on `v`.
    ///
    /// Terms: PH-04-063
    pub(crate) fn matvec(&self, v: &[f64], d: f64, nu: f64, out: &mut [f64]) {
        for (i, row) in self.rows.iter().enumerate() {
            let (hxx, hxy, hyy) = row.hessian_vectors(v);
            let ai = d * self.vertex_area[i];
            let mut qxx = [0.0; 3];
            let mut qyy = [0.0; 3];
            let mut qxy = [0.0; 3];
            for c in 0..3 {
                qxx[c] = ai * (hxx[c] + nu * hyy[c]);
                qyy[c] = ai * (hyy[c] + nu * hxx[c]);
                qxy[c] = ai * 2.0 * (1.0 - nu) * hxy[c];
            }
            for (k, &j) in row.idx.iter().enumerate() {
                let base = 3 * j;
                let (wx, wm, wy) = (row.wxx[k], row.wxy[k], row.wyy[k]);
                for c in 0..3 {
                    out[base + c] += wx * qxx[c] + wm * qxy[c] + wy * qyy[c];
                }
            }
        }
    }

    /// Diagonal of the bending Hessian per node (same for x, y, z), used as a
    /// Jacobi preconditioner.
    ///
    /// Terms: PH-04-063
    pub(crate) fn diagonal(&self, d: f64, nu: f64) -> Vec<f64> {
        let mut diag = vec![0.0; self.rows.len()];
        for (i, row) in self.rows.iter().enumerate() {
            let ai = d * self.vertex_area[i];
            for (k, &j) in row.idx.iter().enumerate() {
                let wx = row.wxx[k];
                let wm = row.wxy[k];
                let wy = row.wyy[k];
                let val = wx * wx + wy * wy + 2.0 * nu * wx * wy + 2.0 * (1.0 - nu) * wm * wm;
                diag[j] += ai * val;
            }
        }
        diag
    }
}

impl BendingRow {
    fn hessian_vectors(&self, x: &[f64]) -> ([f64; 3], [f64; 3], [f64; 3]) {
        let mut hxx = [0.0; 3];
        let mut hxy = [0.0; 3];
        let mut hyy = [0.0; 3];
        for (k, &j) in self.idx.iter().enumerate() {
            let base = 3 * j;
            let wx = self.wxx[k];
            let wm = self.wxy[k];
            let wy = self.wyy[k];
            for c in 0..3 {
                let val = x[base + c];
                hxx[c] += wx * val;
                hxy[c] += wm * val;
                hyy[c] += wy * val;
            }
        }
        (hxx, hxy, hyy)
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn build_row(mesh: &TriangularMesh, i: usize) -> Result<BendingRow, ClothError> {
    let n = mesh.vertex_count();
    let mut seen = vec![false; n];
    seen[i] = true;
    let mut frontier = vec![i];
    let mut candidates: Vec<usize> = vec![i];
    for ring in 1..=4 {
        let mut next = Vec::new();
        for &v in &frontier {
            for &w in &mesh.neighbors[v] {
                if !seen[w] {
                    seen[w] = true;
                    next.push(w);
                }
            }
        }
        candidates.extend(next.iter().copied());
        frontier = next;
        if ring == 1 && candidates.len() >= 7 {
            // Interior one-ring: quadratic reconstruction is already
            // second-order accurate.
            if let Some((wxx, wxy, wyy)) = fit_weights(mesh, i, &candidates, false) {
                return Ok(BendingRow {
                    idx: candidates,
                    wxx,
                    wxy,
                    wyy,
                });
            }
        }
        if candidates.len() >= 10 {
            // Boundary/near-boundary stencil: a cubic fit avoids the
            // first-order one-sided truncation error of a quadratic fit.
            if let Some((wxx, wxy, wyy)) = fit_weights(mesh, i, &candidates, true) {
                return Ok(BendingRow {
                    idx: candidates,
                    wxx,
                    wxy,
                    wyy,
                });
            }
        }
        if candidates.len() >= 7 {
            if let Some((wxx, wxy, wyy)) = fit_weights(mesh, i, &candidates, false) {
                return Ok(BendingRow {
                    idx: candidates,
                    wxx,
                    wxy,
                    wyy,
                });
            }
        }
    }
    Err(ClothError::DegenerateMesh(format!(
        "vertex {i}: not enough non-collinear neighbours for a curvature stencil"
    )))
}

fn fit_weights(
    mesh: &TriangularMesh,
    i: usize,
    candidates: &[usize],
    cubic: bool,
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let origin = mesh.rest[i];
    // Scale the two rest axes independently so elongated elements do not
    // make the least-squares normal matrix ill-conditioned.
    let mut sx2 = 0.0;
    let mut sy2 = 0.0;
    for &j in candidates {
        let dx = mesh.rest[j][0] - origin[0];
        let dy = mesh.rest[j][1] - origin[1];
        sx2 += dx * dx;
        sy2 += dy * dy;
    }
    let sx = (sx2 / candidates.len() as f64).sqrt();
    let sy = (sy2 / candidates.len() as f64).sqrt();
    if !sx.is_finite() || !sy.is_finite() || sx <= 0.0 || sy <= 0.0 {
        return None;
    }
    let ncoef = if cubic { 10usize } else { 6usize };
    // Basis: quadratic [1, x, y, x^2, xy, y^2], optionally followed by
    // cubic terms [x^3, x^2 y, x y^2, y^3]. First six entries retain the
    // Hessian coefficient slots 3, 4, 5.
    let mut m = [[0.0; 10]; 10];
    for &j in candidates {
        let dx = (mesh.rest[j][0] - origin[0]) / sx;
        let dy = (mesh.rest[j][1] - origin[1]) / sy;
        let b = basis(dx, dy, cubic);
        for a in 0..ncoef {
            for c in 0..ncoef {
                m[a][c] += b[a] * b[c];
            }
        }
    }
    let inv = invert_matrix(&m, ncoef)?;
    let mut wxx = Vec::with_capacity(candidates.len());
    let mut wxy = Vec::with_capacity(candidates.len());
    let mut wyy = Vec::with_capacity(candidates.len());
    for &j in candidates {
        let dx = (mesh.rest[j][0] - origin[0]) / sx;
        let dy = (mesh.rest[j][1] - origin[1]) / sy;
        let b = basis(dx, dy, cubic);
        let mut col = [0.0; 10];
        for a in 0..ncoef {
            let mut s = 0.0;
            for c in 0..ncoef {
                s += inv[a][c] * b[c];
            }
            col[a] = s;
        }
        // c3 corresponds to dx'^2 -> X_xx = 2 c3 / sx^2, etc.
        wxx.push(2.0 * col[3] / (sx * sx));
        wxy.push(col[4] / (sx * sy));
        wyy.push(2.0 * col[5] / (sy * sy));
    }
    Some((wxx, wxy, wyy))
}

fn basis(dx: f64, dy: f64, cubic: bool) -> [f64; 10] {
    let mut b = [0.0; 10];
    b[0] = 1.0;
    b[1] = dx;
    b[2] = dy;
    b[3] = dx * dx;
    b[4] = dx * dy;
    b[5] = dy * dy;
    if cubic {
        b[6] = dx * dx * dx;
        b[7] = dx * dx * dy;
        b[8] = dx * dy * dy;
        b[9] = dy * dy * dy;
    }
    b
}

fn invert_matrix(a: &[[f64; 10]; 10], n: usize) -> Option<[[f64; 10]; 10]> {
    let mut scale = 0.0_f64;
    for row in a.iter().take(n) {
        for value in row.iter().take(n) {
            scale = scale.max(value.abs());
        }
    }
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let mut aug = [[0.0; 20]; 10];
    for r in 0..n {
        for c in 0..n {
            aug[r][c] = a[r][c] / scale;
        }
        aug[r][n + r] = 1.0;
    }
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_val = aug[col][col].abs();
        for r in (col + 1)..n {
            if aug[r][col].abs() > pivot_val {
                pivot_val = aug[r][col].abs();
                pivot_row = r;
            }
        }
        if pivot_val <= 1.0e-11 {
            return None;
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let pivot = aug[col][col];
        for c in 0..(2 * n) {
            aug[col][c] /= pivot;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor != 0.0 {
                for c in 0..(2 * n) {
                    aug[r][c] -= factor * aug[col][c];
                }
            }
        }
    }
    let mut inv = [[0.0; 10]; 10];
    for r in 0..n {
        for c in 0..n {
            inv[r][c] = aug[r][n + c] / scale;
        }
    }
    Some(inv)
}
