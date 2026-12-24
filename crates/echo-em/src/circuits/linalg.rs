//! Dense complex linear solver (Gaussian elimination with partial pivoting).
//!
//! The circuit matrices are small (tens of unknowns), so a dense solver is used.
//!
//! Terms: PH-07-066

use super::CircuitError;
use super::complex::Complex;

/// A square dense matrix of complex numbers, stored row-major.
#[derive(Debug, Clone)]
pub struct Matrix {
    n: usize,
    data: Vec<Complex>,
}

impl Matrix {
    /// Creates an `n × n` zero matrix.
    ///
    /// Terms: PH-07-066
    #[must_use]
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![Complex::ZERO; n * n],
        }
    }

    /// Dimension `n`.
    #[must_use]
    pub fn size(&self) -> usize {
        self.n
    }

    /// Adds `v` to the entry `(row, col)`.
    ///
    /// Terms: PH-07-066
    pub fn add(&mut self, row: usize, col: usize, v: Complex) {
        let idx = row * self.n + col;
        self.data[idx] = self.data[idx] + v;
    }

    /// Entry `(row, col)`.
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Complex {
        self.data[row * self.n + col]
    }

    /// Solves `A x = b` and returns `x`. Consumes the matrix.
    ///
    /// Returns [`CircuitError::Singular`] when a pivot is negligible
    /// compared with the largest entry of the matrix.
    ///
    /// Terms: PH-07-066
    pub fn solve(mut self, mut rhs: Vec<Complex>) -> Result<Vec<Complex>, CircuitError> {
        let n = self.n;
        if rhs.len() != n {
            return Err(CircuitError::InvalidParameter("right-hand side length"));
        }
        let scale = self.data.iter().map(|z| z.abs()).fold(0.0_f64, f64::max);
        if scale == 0.0 {
            return Err(CircuitError::Singular);
        }
        for col in 0..n {
            // Partial pivoting: largest modulus in this column at or below the diagonal.
            let mut piv = col;
            let mut best = self.get(col, col).abs();
            for row in col + 1..n {
                let m = self.get(row, col).abs();
                if m > best {
                    best = m;
                    piv = row;
                }
            }
            if best <= 1e-13 * scale {
                return Err(CircuitError::Singular);
            }
            if piv != col {
                for k in 0..n {
                    self.data.swap(col * n + k, piv * n + k);
                }
                rhs.swap(col, piv);
            }
            let pivot = self.get(col, col);
            for row in col + 1..n {
                let factor = self.get(row, col) / pivot;
                if factor == Complex::ZERO {
                    continue;
                }
                for k in col..n {
                    let v = self.get(col, k);
                    self.data[row * n + k] = self.data[row * n + k] - factor * v;
                }
                rhs[row] = rhs[row] - factor * rhs[col];
            }
        }
        let mut x = vec![Complex::ZERO; n];
        for row in (0..n).rev() {
            let mut acc = rhs[row];
            for (k, &xk) in x.iter().enumerate().skip(row + 1) {
                acc = acc - self.get(row, k) * xk;
            }
            x[row] = acc / self.get(row, row);
        }
        Ok(x)
    }
}
