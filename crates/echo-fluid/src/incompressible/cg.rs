//! Preconditioned conjugate gradient with deterministic parallel reductions.
//!
//! Inner products are summed over fixed chunks of `CHUNK` entries (each chunk in index order),
//! and the chunk sums are then added in chunk order. The result is therefore independent of the
//! number of threads. Vector updates are element-wise, so they are exact per entry.
//!
//! Terms: PH-05-013

use rayon::prelude::*;

/// Fixed chunk length for reductions. Changing it changes the rounding, not the thread-independence.
const CHUNK: usize = 2048;

use super::pressure::PAR_MIN;

/// Outcome of a successful solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CgOutcome {
    pub iterations: usize,
    pub relative_residual: f64,
}

/// Solve `A x = b` for symmetric positive definite `A` given as `apply`, with the SPD
/// preconditioner `precond` (z = M⁻¹ r).
///
/// `x` is the initial guess and the output. Returns `Err` with the reached relative residual
/// if `max_iter` is exhausted.
pub(crate) fn pcg<F, M>(
    apply: F,
    precond: M,
    b: &[f64],
    x: &mut [f64],
    rtol: f64,
    max_iter: usize,
) -> Result<CgOutcome, CgOutcome>
where
    F: Fn(&[f64], &mut [f64]),
    M: Fn(&[f64], &mut [f64]),
{
    let n = b.len();
    let norm_b = dot(b, b).sqrt();
    if norm_b == 0.0 {
        x.iter_mut().for_each(|v| *v = 0.0);
        return Ok(CgOutcome {
            iterations: 0,
            relative_residual: 0.0,
        });
    }
    let mut ax = vec![0.0; n];
    apply(x, &mut ax);
    let mut r: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
    let mut z = vec![0.0; n];
    precond(&r, &mut z);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![0.0; n];
    let mut rel = dot(&r, &r).sqrt() / norm_b;
    if rel <= rtol {
        return Ok(CgOutcome {
            iterations: 0,
            relative_residual: rel,
        });
    }
    for it in 1..=max_iter {
        apply(&p, &mut ap);
        let pap = dot(&p, &ap);
        if pap <= 0.0 || !pap.is_finite() {
            return Err(CgOutcome {
                iterations: it,
                relative_residual: rel,
            });
        }
        let alpha = rz / pap;
        let update = |((xi, ri), (pi, api)): ((&mut f64, &mut f64), (&f64, &f64))| {
            *xi += alpha * pi;
            *ri -= alpha * api;
        };
        if n >= PAR_MIN {
            x.par_iter_mut()
                .zip(r.par_iter_mut())
                .zip(p.par_iter().zip(ap.par_iter()))
                .for_each(update);
        } else {
            x.iter_mut()
                .zip(r.iter_mut())
                .zip(p.iter().zip(ap.iter()))
                .for_each(update);
        }
        rel = dot(&r, &r).sqrt() / norm_b;
        if rel <= rtol {
            return Ok(CgOutcome {
                iterations: it,
                relative_residual: rel,
            });
        }
        precond(&r, &mut z);
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        rz = rz_new;
        if n >= PAR_MIN {
            p.par_iter_mut()
                .zip(z.par_iter())
                .for_each(|(pi, zi)| *pi = zi + beta * *pi);
        } else {
            p.iter_mut()
                .zip(z.iter())
                .for_each(|(pi, zi)| *pi = zi + beta * *pi);
        }
    }
    Err(CgOutcome {
        iterations: max_iter,
        relative_residual: rel,
    })
}

/// Deterministic inner product: fixed chunks, summed in chunk order.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let chunk_sum = |(ca, cb): (&[f64], &[f64])| ca.iter().zip(cb).map(|(x, y)| x * y).sum::<f64>();
    let partial: Vec<f64> = if a.len() >= PAR_MIN {
        a.par_chunks(CHUNK)
            .zip(b.par_chunks(CHUNK))
            .map(chunk_sum)
            .collect()
    } else {
        a.chunks(CHUNK)
            .zip(b.chunks(CHUNK))
            .map(chunk_sum)
            .collect()
    };
    partial.iter().sum()
}
