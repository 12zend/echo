//! Geometric multigrid preconditioner for the pressure operator.
//!
//! Each axis with an even length of at least 4 is coarsened by 2; other axes keep their size.
//! A coarse cell is fluid when any of its children is fluid. The interpolation is multilinear on
//! cell centres (weights 3/4 and 1/4 per axis), restricted to coarse fluid cells and renormalised.
//! The restriction is the transpose of the interpolation divided by the number of children
//! (the volume average of the fine residuals). Measured: the sum (no division) doubles the
//! iteration count on 16² and 24² grids; the average gives the fewest iterations.
//!
//! The V-cycle uses one symmetric Gauss–Seidel sweep before and after the coarse correction
//! (forward then backward over the colours). With Pᵀ as restriction the preconditioner is
//! symmetric positive definite, so it can be used inside conjugate gradients.
//!
//! With a per-face coefficient β (projection with a Darcy resistance), each coarse face takes the
//! mean of β over the open fine faces in its footprint. The coarse operators then approximate the
//! same variable-coefficient operator, which keeps the iteration count bounded when β varies by
//! orders of magnitude. The preconditioner stays symmetric; only the fine operator defines the
//! answer.
//!
//! Terms: PH-05-013, PH-05-047

use std::ops::Range;

use rayon::prelude::*;

use super::Grid;
use super::pressure::{PAR_MIN, PressureOperator};

/// Number of symmetric sweeps used on the coarsest level.
const COARSEST_SWEEPS: usize = 20;

/// One level of the hierarchy.
#[derive(Debug, Clone)]
pub(crate) struct Level {
    op: PressureOperator,
    /// Interpolation from this level's cells to the next coarser level: for each cell, the coarse
    /// cell indices and weights (weights sum to 1 on fluid cells, empty on solid cells).
    to_coarse: Vec<Vec<(usize, f64)>>,
    /// Scale of the restriction: 1 / (number of fine children per coarse cell).
    restrict_scale: f64,
}

/// Multigrid hierarchy built from the fine grid and the solid mask.
#[derive(Debug, Clone)]
pub(crate) struct Multigrid {
    levels: Vec<Level>,
}

/// Coarsening factor per axis.
fn factor(n: usize) -> usize {
    if n % 2 == 0 && n >= 4 { 2 } else { 1 }
}

/// All-ones face coefficients for `grid`.
fn unit_coefficients(grid: &Grid) -> [Vec<f64>; 3] {
    [0, 1, 2].map(|c| {
        let d = grid.dims(c);
        vec![1.0; d[0] * d[1] * d[2]]
    })
}

/// Coarse face coefficients: the mean of `beta` over the open fine faces in each coarse face's
/// footprint (the fine faces that lie in the same plane and inside its cross-section). A coarse
/// face with no open fine face gets 1.
fn coarsen_beta(
    fine: &Grid,
    open: &[Vec<bool>; 3],
    beta: &[Vec<f64>; 3],
    f: [usize; 3],
    coarse: &Grid,
) -> [Vec<f64>; 3] {
    [0, 1, 2].map(|c| {
        let dc = coarse.dims(c);
        let mut out = vec![1.0; dc[0] * dc[1] * dc[2]];
        for (flat, val) in out.iter_mut().enumerate() {
            let i = flat % dc[0];
            let rest = flat / dc[0];
            let p = [i, rest % dc[1], rest / dc[1]];
            // Fine indices covered by the coarse face: one along c, f[b] along each other axis.
            let range = |b: usize| -> Range<usize> {
                if b == c {
                    p[b] * f[b]..p[b] * f[b] + 1
                } else {
                    p[b] * f[b]..p[b] * f[b] + f[b]
                }
            };
            let (rx, ry, rz) = (range(0), range(1), range(2));
            let mut sum = 0.0;
            let mut count = 0usize;
            for z in rz {
                for y in ry.clone() {
                    for x in rx.clone() {
                        let idx = fine.comp_index(c, [x, y, z]);
                        if open[c][idx] {
                            sum += beta[c][idx];
                            count += 1;
                        }
                    }
                }
            }
            if count > 0 {
                *val = sum / count as f64;
            }
        }
        out
    })
}

/// Faces (per component) that are unknowns: both neighbouring cells exist and are fluid.
fn open_faces(grid: &Grid, solid: &[bool]) -> [Vec<bool>; 3] {
    let fluid = |q: [isize; 3]| match grid.wrap_cell(q) {
        Some(c) => !solid[grid.cell_index(c)],
        None => false,
    };
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    for (c, slot) in out.iter_mut().enumerate() {
        let d = grid.dims(c);
        let mut v = vec![false; d[0] * d[1] * d[2]];
        for (flat, val) in v.iter_mut().enumerate() {
            let i = flat % d[0];
            let rest = flat / d[0];
            let p = [i, rest % d[1], rest / d[1]];
            let mut lo = [p[0] as isize, p[1] as isize, p[2] as isize];
            let hi = lo;
            lo[c] -= 1;
            *val = fluid(lo) && fluid(hi);
        }
        *slot = v;
    }
    out
}

impl Multigrid {
    /// Build the hierarchy down to the coarsest level (no axis can be coarsened further).
    /// `beta` is the per-face coefficient of the finest level; `None` means all ones.
    pub(crate) fn build(grid: &Grid, solid: &[bool], beta: Option<&[Vec<f64>; 3]>) -> Self {
        let mut levels = Vec::new();
        let mut g = grid.clone();
        let mut s = solid.to_vec();
        let mut b: [Vec<f64>; 3] = match beta {
            Some(b) => b.clone(),
            None => unit_coefficients(grid),
        };
        loop {
            let open = open_faces(&g, &s);
            let op = PressureOperator::build(&g, &s, &open, &b);
            let f: [usize; 3] = {
                let n = g.cells_per_axis();
                [factor(n[0]), factor(n[1]), factor(n[2])]
            };
            let can_coarsen = f.iter().any(|&x| x > 1);
            if !can_coarsen {
                levels.push(Level {
                    op,
                    to_coarse: Vec::new(),
                    restrict_scale: 1.0,
                });
                break;
            }
            let (cg, cs, to_coarse) = coarsen(&g, &s, f);
            levels.push(Level {
                op,
                to_coarse,
                restrict_scale: f.iter().map(|&x| 1.0 / x as f64).product(),
            });
            b = coarsen_beta(&g, &open, &b, f, &cg);
            g = cg;
            s = cs;
        }
        Self { levels }
    }

    /// The finest-level operator, A.
    pub(crate) fn fine_op(&self) -> &PressureOperator {
        &self.levels[0].op
    }

    /// z = M⁻¹ r, one V-cycle starting from zero.
    pub(crate) fn precondition(&self, r: &[f64], z: &mut [f64]) {
        z.iter_mut().for_each(|v| *v = 0.0);
        self.vcycle(0, r, z);
    }

    fn vcycle(&self, l: usize, b: &[f64], x: &mut [f64]) {
        let level = &self.levels[l];
        let op = &level.op;
        if l + 1 == self.levels.len() {
            for _ in 0..COARSEST_SWEEPS {
                sym_sweep(op, b, x);
            }
            return;
        }
        // Pre-smoothing.
        sym_sweep(op, b, x);
        // Coarse-grid correction.
        let mut ax = vec![0.0; x.len()];
        op.apply(x, &mut ax);
        let resid: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
        let ncoarse = self.levels[l + 1].op.len();
        let mut rc = vec![0.0; ncoarse];
        // Restriction: rc = scale · Pᵀ resid, a sequential scatter in fixed order.
        for (k, targets) in level.to_coarse.iter().enumerate() {
            let rk = resid[k];
            if rk == 0.0 {
                continue;
            }
            for &(c, w) in targets {
                rc[c] += level.restrict_scale * w * rk;
            }
        }
        let mut ec = vec![0.0; ncoarse];
        self.vcycle(l + 1, &rc, &mut ec);
        // Prolongation: x += P ec. Each fine cell reads only the coarse vector.
        let interp =
            |targets: &Vec<(usize, f64)>| targets.iter().map(|&(c, w)| w * ec[c]).sum::<f64>();
        let corr: Vec<f64> = if level.to_coarse.len() >= PAR_MIN {
            level.to_coarse.par_iter().map(interp).collect()
        } else {
            level.to_coarse.iter().map(interp).collect()
        };
        for (xk, ck) in x.iter_mut().zip(&corr) {
            *xk += ck;
        }
        // Post-smoothing.
        sym_sweep(op, b, x);
    }
}

/// Forward then backward colour sweep: a symmetric Gauss–Seidel step.
fn sym_sweep(op: &PressureOperator, b: &[f64], x: &mut [f64]) {
    op.colour_sweep(&op.forward_order(), b, x);
    op.colour_sweep(&op.backward_order(), b, x);
}

/// Build the coarse grid, its solid mask, and the interpolation weights of the fine cells.
#[allow(clippy::type_complexity)]
fn coarsen(
    grid: &Grid,
    solid: &[bool],
    f: [usize; 3],
) -> (Grid, Vec<bool>, Vec<Vec<(usize, f64)>>) {
    let n = grid.cells_per_axis();
    let nc = [n[0] / f[0], n[1] / f[1], n[2] / f[2]];
    let hc = [
        grid.h[0] * f[0] as f64,
        grid.h[1] * f[1] as f64,
        grid.h[2] * f[2] as f64,
    ];
    let coarse_grid = Grid::from_raw(
        nc,
        hc,
        [
            grid.is_periodic(0),
            grid.is_periodic(1),
            grid.is_periodic(2),
        ],
    );
    let ncell_c = nc[0] * nc[1] * nc[2];
    // Coarse fluid if any child is fluid.
    let mut coarse_fluid = vec![false; ncell_c];
    for (k, &s) in solid.iter().enumerate() {
        if s {
            continue;
        }
        let p = grid.cell_coords(k);
        let c = [p[0] / f[0], p[1] / f[1], p[2] / f[2]];
        coarse_fluid[coarse_grid.cell_index(c)] = true;
    }
    let coarse_solid: Vec<bool> = coarse_fluid.iter().map(|&f| !f).collect();
    // Interpolation candidates per axis: (coarse index, weight).
    let mut to_coarse = Vec::with_capacity(solid.len());
    for (k, &is_solid) in solid.iter().enumerate() {
        if is_solid {
            to_coarse.push(Vec::new());
            continue;
        }
        let p = grid.cell_coords(k);
        let mut per_axis: [Vec<(usize, f64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for a in 0..3 {
            per_axis[a] = axis_candidates(p[a], f[a], nc[a], grid.is_periodic(a));
        }
        let mut kept: Vec<(usize, f64)> = Vec::new();
        for &(ci, wi) in &per_axis[0] {
            for &(cj, wj) in &per_axis[1] {
                for &(ck, wk) in &per_axis[2] {
                    let idx = coarse_grid.cell_index([ci, cj, ck]);
                    if !coarse_solid[idx] {
                        kept.push((idx, wi * wj * wk));
                    }
                }
            }
        }
        let total: f64 = kept.iter().map(|x| x.1).sum();
        if total > 0.0 {
            for x in kept.iter_mut() {
                x.1 /= total;
            }
        } else {
            // No fluid coarse neighbour: use the parent cell (it may be solid, which is then an identity row).
            let parent = [p[0] / f[0], p[1] / f[1], p[2] / f[2]];
            kept.push((coarse_grid.cell_index(parent), 1.0));
        }
        to_coarse.push(kept);
    }
    (coarse_grid, coarse_solid, to_coarse)
}

/// Candidate coarse indices and weights along one axis for fine index `p`.
fn axis_candidates(p: usize, f: usize, nc: usize, periodic: bool) -> Vec<(usize, f64)> {
    if f == 1 {
        return vec![(p, 1.0)];
    }
    let c = p / 2;
    let other: isize = if p % 2 == 0 {
        c as isize - 1
    } else {
        c as isize + 1
    };
    let mut out = vec![(c, 0.75)];
    let wrapped = if periodic {
        Some(other.rem_euclid(nc as isize) as usize)
    } else if (0..nc as isize).contains(&other) {
        Some(other as usize)
    } else {
        None
    };
    if let Some(o) = wrapped {
        if o != c {
            out.push((o, 0.25));
        }
    }
    out
}
