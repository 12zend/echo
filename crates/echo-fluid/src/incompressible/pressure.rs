//! The pressure-Poisson operator on the cell grid, in a precomputed sparse form.
//!
//! For a fluid cell k the operator is y_k = Σ_open w_a (x_k − x_nb) with w_a = 1/h_a²; a face is
//! open when both neighbouring cells are fluid (no-flux otherwise). Solid cells are identities.
//! The operator has a constant null space when no Dirichlet cell exists (closed or periodic
//! domains). One fluid cell, the pin, is therefore fixed to φ = 0: its row becomes the identity
//! and its column is dropped from the other rows. The reduced operator is SPD, and the solution
//! is unique up to the mean, which the caller removes.
//! The preconditioner is one symmetric Gauss–Seidel sweep (forward, then backward in flat
//! cell order), which is symmetric positive definite and sequential, hence deterministic.
//!
//! Terms: PH-05-013

use super::Grid;

/// Neighbour marker for a closed face.
const NONE: usize = usize::MAX;

/// Sparse pressure operator: `nb[k][2a]` / `nb[k][2a+1]` are the lower / upper open neighbours along axis `a`.
#[derive(Debug, Clone)]
pub(crate) struct PressureOperator {
    nb: Vec<[usize; 6]>,
    w: [f64; 3],
    diag: Vec<f64>,
    /// Index of the pinned fluid cell (φ = 0 there), or `NONE` if there is no fluid.
    pub(crate) pin: usize,
}

impl PressureOperator {
    /// An operator with no cells (placeholder before the first mask is set).
    pub(crate) fn empty() -> Self {
        Self {
            nb: Vec::new(),
            w: [0.0; 3],
            diag: Vec::new(),
            pin: NONE,
        }
    }

    /// Build from the grid, the solid mask and the per-face unknown mask `open[a][face]`
    /// (indexed by `Grid::comp_index(a, ..)`).
    pub(crate) fn build(grid: &Grid, solid: &[bool], open: &[Vec<bool>; 3]) -> Self {
        let ncell = grid.cell_count();
        let mut nb = vec![[NONE; 6]; ncell];
        let mut diag = vec![1.0; ncell];
        let w = [
            1.0 / (grid.h[0] * grid.h[0]),
            1.0 / (grid.h[1] * grid.h[1]),
            1.0 / (grid.h[2] * grid.h[2]),
        ];
        for (k, (row, d)) in nb.iter_mut().zip(diag.iter_mut()).enumerate() {
            if solid[k] {
                continue;
            }
            let cell = grid.cell_coords(k);
            let mut dsum = 0.0;
            for a in 0..3 {
                // Lower face of this cell along a.
                if open[a][grid.comp_index(a, cell)] {
                    let mut q = [cell[0] as isize, cell[1] as isize, cell[2] as isize];
                    q[a] -= 1;
                    if let Some(c) = grid.wrap_cell(q) {
                        row[2 * a] = grid.cell_index(c);
                        dsum += w[a];
                    }
                }
                // Upper face: index cell+1 along a (wrapped on periodic axes).
                let mut f = cell;
                f[a] += 1;
                if grid.is_periodic(a) {
                    f[a] %= grid.cells_per_axis()[a];
                }
                if open[a][grid.comp_index(a, f)] {
                    row[2 * a + 1] = grid.cell_index(f);
                    dsum += w[a];
                }
            }
            if dsum > 0.0 {
                *d = dsum;
            }
        }
        // Pin the first fluid cell: identity row, and no entries that couple other rows to it.
        let pin = solid.iter().position(|&s| !s).unwrap_or(NONE);
        if pin != NONE {
            nb[pin] = [NONE; 6];
            diag[pin] = 1.0;
            for row in nb.iter_mut() {
                for slot in row.iter_mut() {
                    if *slot == pin {
                        *slot = NONE;
                    }
                }
            }
        }
        Self { nb, w, diag, pin }
    }

    /// y = A x.
    pub(crate) fn apply(&self, x: &[f64], y: &mut [f64]) {
        for (k, out) in y.iter_mut().enumerate() {
            let mut s = self.diag[k] * x[k];
            for (slot, &j) in self.nb[k].iter().enumerate() {
                if j != NONE {
                    s -= self.w[slot / 2] * x[j];
                }
            }
            *out = s;
        }
    }

    /// z = M⁻¹ r with M the symmetric Gauss–Seidel splitting of A.
    pub(crate) fn precondition(&self, r: &[f64], z: &mut [f64]) {
        let n = r.len();
        // Forward sweep: (D + L) y = r. Off-diagonal entries of A are -w.
        let mut y = vec![0.0; n];
        for k in 0..n {
            let mut s = r[k];
            for (slot, &j) in self.nb[k].iter().enumerate() {
                if j != NONE && j < k {
                    s += self.w[slot / 2] * y[j];
                }
            }
            y[k] = s / self.diag[k];
        }
        // Backward sweep: (D + U) z = D y.
        for k in (0..n).rev() {
            let mut s = self.diag[k] * y[k];
            for (slot, &j) in self.nb[k].iter().enumerate() {
                if j != NONE && j > k {
                    s += self.w[slot / 2] * z[j];
                }
            }
            z[k] = s / self.diag[k];
        }
    }
}
