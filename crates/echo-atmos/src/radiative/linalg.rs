//! Small dense linear algebra helpers for the radiative solvers.

use super::RadiativeError;

/// Solves `A x = b` by Gaussian elimination with partial pivoting.
///
/// `a` is modified in place. Returns an error if the matrix is singular,
/// non-square, or produces non-finite values.
#[allow(clippy::needless_range_loop)]
pub(crate) fn solve_linear(a: &mut [Vec<f64>], b: &mut [f64]) -> Result<Vec<f64>, RadiativeError> {
    let n = b.len();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        return Err(RadiativeError::InvalidInput(format!(
            "linear system dimensions do not match ({} rows, {n} rhs)",
            a.len()
        )));
    }
    for k in 0..n {
        let mut pivot = k;
        let mut max = a[k][k].abs();
        for i in (k + 1)..n {
            let v = a[i][k].abs();
            if v > max {
                max = v;
                pivot = i;
            }
        }
        if !max.is_finite() || max < 1.0e-300 {
            return Err(RadiativeError::SingularMatrix(format!(
                "zero or non-finite pivot in column {k}"
            )));
        }
        if pivot != k {
            a.swap(k, pivot);
            b.swap(k, pivot);
        }
        let diag = a[k][k];
        for i in (k + 1)..n {
            let factor = a[i][k] / diag;
            if factor != 0.0 {
                for j in (k + 1)..n {
                    let v = a[k][j];
                    a[i][j] -= factor * v;
                }
                b[i] -= factor * b[k];
            }
            a[i][k] = 0.0;
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i][j] * x[j];
        }
        let value = sum / a[i][i];
        if !value.is_finite() {
            return Err(RadiativeError::NoConvergence(format!(
                "non-finite solution component {i}"
            )));
        }
        x[i] = value;
    }
    Ok(x)
}
