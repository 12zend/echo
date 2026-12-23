//! The pressure-Poisson operator on the cell grid, in a precomputed sparse form.
//!
//! For a fluid cell k the operator is y_k = Σ_open β_f w_a (x_k − x_nb) with w_a = 1/h_a² and a
//! per-face coefficient β_f (1 for the plain Poisson operator; 1/(1 + dt K_f) for the projection
//! with a Darcy resistance). A face is open when both neighbouring cells are fluid (no-flux
//! otherwise). Solid cells are identities. The operator stays symmetric for any β_f > 0.
//!
//! The operator has a constant null space when no Dirichlet cell exists (closed or periodic
//! domains). One fluid cell, the pin, is fixed to φ = 0: its row becomes the identity and its
//! column is dropped from the other rows. The reduced operator is SPD, and the solution is unique
//! up to the mean, which the caller removes.
//!
//! Smoothing uses a greedy graph colouring of the fluid cells. Within one colour no two cells are
//! neighbours, so a colour sweep computed from a snapshot equals a Gauss–Seidel sweep in any
//! order: the result does not depend on the number of threads.
//!
//! Terms: PH-05-013

use rayon::prelude::*;

use super::Grid;

/// Below this many entries the loops run serially (the thread overhead would dominate).
pub(crate) const PAR_MIN: usize = 1 << 14;

/// Neighbour marker for a closed face.
pub(crate) const NONE: usize = usize::MAX;

/// Sparse pressure operator. `nb[k][2a]` / `nb[k][2a+1]` are the lower / upper open neighbours
/// along axis `a`.
#[derive(Debug, Clone)]
pub(crate) struct PressureOperator {
    nb: Vec<[usize; 6]>,
    /// Coefficient β_f w_a of the open neighbour in each slot (0 where there is none).
    coef: Vec<[f64; 6]>,
    diag: Vec<f64>,
    /// Index of the pinned fluid cell (φ = 0 there), or `NONE` if there is no fluid.
    pub(crate) pin: usize,
    /// Fluid cells grouped by colour; cells of one colour are never neighbours.
    pub(crate) colours: Vec<Vec<usize>>,
}

impl PressureOperator {
    /// Build from the grid, the solid mask, the per-face unknown mask `open[a][face]` and the
    /// per-face coefficient `beta[a][face]` (both indexed by `Grid::comp_index(a, ..)`).
    pub(crate) fn build(
        grid: &Grid,
        solid: &[bool],
        open: &[Vec<bool>; 3],
        beta: &[Vec<f64>; 3],
    ) -> Self {
        let ncell = grid.cell_count();
        let mut nb = vec![[NONE; 6]; ncell];
        let mut coef = vec![[0.0; 6]; ncell];
        let mut diag = vec![1.0; ncell];
        let w = [
            1.0 / (grid.h[0] * grid.h[0]),
            1.0 / (grid.h[1] * grid.h[1]),
            1.0 / (grid.h[2] * grid.h[2]),
        ];
        for (k, ((row, crow), d)) in nb
            .iter_mut()
            .zip(coef.iter_mut())
            .zip(diag.iter_mut())
            .enumerate()
        {
            if solid[k] {
                continue;
            }
            let cell = grid.cell_coords(k);
            let mut dsum = 0.0;
            for a in 0..3 {
                // Lower face of this cell along a. A neighbour equal to the cell itself (an
                // axis of length one) gives no coupling.
                let lo_face = grid.comp_index(a, cell);
                if open[a][lo_face] {
                    let mut q = [cell[0] as isize, cell[1] as isize, cell[2] as isize];
                    q[a] -= 1;
                    if let Some(c) = grid.wrap_cell(q) {
                        let j = grid.cell_index(c);
                        if j != k {
                            row[2 * a] = j;
                            crow[2 * a] = beta[a][lo_face] * w[a];
                            dsum += crow[2 * a];
                        }
                    }
                }
                // Upper face: index cell+1 along a (wrapped on periodic axes).
                let mut f = cell;
                f[a] += 1;
                if grid.is_periodic(a) {
                    f[a] %= grid.cells_per_axis()[a];
                }
                let hi_face = grid.comp_index(a, f);
                if open[a][hi_face] {
                    let j = grid.cell_index(f);
                    if j != k {
                        row[2 * a + 1] = j;
                        crow[2 * a + 1] = beta[a][hi_face] * w[a];
                        dsum += crow[2 * a + 1];
                    }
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
            coef[pin] = [0.0; 6];
            diag[pin] = 1.0;
            for (row, crow) in nb.iter_mut().zip(coef.iter_mut()) {
                for (slot, c) in row.iter_mut().zip(crow.iter_mut()) {
                    if *slot == pin {
                        *slot = NONE;
                        *c = 0.0;
                    }
                }
            }
        }
        let colours = greedy_colours(&nb, solid);
        Self {
            nb,
            coef,
            diag,
            pin,
            colours,
        }
    }

    /// Number of cells.
    pub(crate) fn len(&self) -> usize {
        self.diag.len()
    }

    /// y = A x (each output depends only on `x`; parallel for large grids, same values either way).
    pub(crate) fn apply(&self, x: &[f64], y: &mut [f64]) {
        let row = |k: usize| {
            let mut s = self.diag[k] * x[k];
            for (slot, &j) in self.nb[k].iter().enumerate() {
                if j != NONE {
                    s -= self.coef[k][slot] * x[j];
                }
            }
            s
        };
        if y.len() >= PAR_MIN {
            y.par_iter_mut()
                .enumerate()
                .for_each(|(k, out)| *out = row(k));
        } else {
            for (k, out) in y.iter_mut().enumerate() {
                *out = row(k);
            }
        }
    }

    /// One Gauss–Seidel sweep over the colours in `order`, solving A x = b approximately in place.
    /// Each colour is computed from a snapshot of `x` and written afterwards.
    pub(crate) fn colour_sweep(&self, order: &[usize], b: &[f64], x: &mut [f64]) {
        for &c in order {
            let cells = &self.colours[c];
            let update = |xs: &[f64], k: usize| {
                let mut s = b[k];
                for (slot, &j) in self.nb[k].iter().enumerate() {
                    if j != NONE {
                        s += self.coef[k][slot] * xs[j];
                    }
                }
                s / self.diag[k]
            };
            let updates: Vec<f64> = {
                let xs: &[f64] = x;
                if cells.len() >= PAR_MIN {
                    cells.par_iter().map(|&k| update(xs, k)).collect()
                } else {
                    cells.iter().map(|&k| update(xs, k)).collect()
                }
            };
            for (&k, v) in cells.iter().zip(updates) {
                x[k] = v;
            }
        }
    }

    /// Colour indices in forward order.
    pub(crate) fn forward_order(&self) -> Vec<usize> {
        (0..self.colours.len()).collect()
    }

    /// Colour indices in backward order.
    pub(crate) fn backward_order(&self) -> Vec<usize> {
        (0..self.colours.len()).rev().collect()
    }
}

/// Greedy colouring of the fluid cells in flat order. Colour c only contains cells whose already
/// coloured neighbours have colours other than c.
fn greedy_colours(nb: &[[usize; 6]], solid: &[bool]) -> Vec<Vec<usize>> {
    let mut colour = vec![usize::MAX; nb.len()];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for k in 0..nb.len() {
        if solid[k] {
            continue;
        }
        let mut used = [false; 64];
        let mut max_used = 0;
        for &j in &nb[k] {
            if j != NONE && j < k && colour[j] != usize::MAX {
                let c = colour[j];
                if c < used.len() {
                    used[c] = true;
                }
                max_used = max_used.max(c + 1);
            }
        }
        let c = (0..used.len()).find(|&c| !used[c]).unwrap_or(max_used);
        colour[k] = c;
        if groups.len() <= c {
            groups.resize(c + 1, Vec::new());
        }
        groups[c].push(k);
    }
    groups
}
