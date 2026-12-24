//! Electronic properties of solids: bands, doping, excitons, confinement,
//! ferroelectrics, correlated electrons, topological insulators and polarons
//! (§22, PH-22-003 to PH-22-005, PH-22-008 to PH-22-014, PH-22-017).
//!
//! Terms: PH-22-003, PH-22-004, PH-22-005, PH-22-008, PH-22-009, PH-22-010,
//! PH-22-011, PH-22-012, PH-22-013, PH-22-014, PH-22-017

use std::fmt;

pub mod band;
pub mod correlated;
pub mod exciton;
pub mod ferro;
pub mod polaron;
pub mod topological;

/// Error returned for non-physical inputs or inputs outside a model's range.
///
/// Terms: PH-22-003
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElectronError(pub String);

impl fmt::Display for ElectronError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ElectronError {}

/// Result type of the electrons module.
///
/// Terms: PH-22-003
pub type ElectronResult<T> = Result<T, ElectronError>;

pub(crate) fn require_positive(value: f64, name: &str) -> ElectronResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(ElectronError(format!("{name} must be finite and > 0")))
    }
}

pub(crate) fn require_non_negative(value: f64, name: &str) -> ElectronResult<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(ElectronError(format!("{name} must be finite and >= 0")))
    }
}

pub(crate) fn require_finite(value: f64, name: &str) -> ElectronResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ElectronError(format!("{name} must be finite")))
    }
}

/// Eigenvalues of a real symmetric matrix by cyclic Jacobi rotations.
///
/// Terms: PH-22-003
#[allow(clippy::needless_range_loop)] // rows and columns are addressed together
pub(crate) fn symmetric_eigenvalues(matrix: &mut [Vec<f64>]) -> Vec<f64> {
    let n = matrix.len();
    for _sweep in 0..100 {
        let mut off = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                off += matrix[i][j] * matrix[i][j];
            }
        }
        if off < 1e-28 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = matrix[p][q];
                if apq.abs() < 1e-18 {
                    continue;
                }
                let theta = (matrix[q][q] - matrix[p][p]) / (2.0 * apq);
                let t = if theta >= 0.0 {
                    1.0 / (theta + (theta * theta + 1.0).sqrt())
                } else {
                    -1.0 / (-theta + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = matrix[k][p];
                    let akq = matrix[k][q];
                    matrix[k][p] = c * akp - s * akq;
                    matrix[k][q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = matrix[p][k];
                    let aqk = matrix[q][k];
                    matrix[p][k] = c * apk - s * aqk;
                    matrix[q][k] = s * apk + c * aqk;
                }
            }
        }
    }
    let mut vals: Vec<f64> = (0..n).map(|i| matrix[i][i]).collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    vals
}
