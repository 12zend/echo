//! Golden arrays: stored reference results, saved and loaded as JSON, compared under a tolerance.
//!
//! Only plain `f64` arrays with a row-major shape are supported for now (EXR is deferred).

use std::path::Path;

use crate::compare::{Comparison, compare};
use crate::error::ValidateError;
use crate::tolerance::Tolerance;

/// A reference array with a row-major shape, e.g. `[n]` or `[rows, cols]`.
///
/// Terms: PH-30-015
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Golden {
    /// Identifier of the golden result (e.g. `"oscillator_verlet_t10"`).
    pub name: String,
    /// Row-major shape. The product of the entries must equal `data.len()`.
    pub shape: Vec<usize>,
    /// Flat values in row-major order.
    pub data: Vec<f64>,
}

fn product(shape: &[usize]) -> usize {
    shape.iter().product()
}

impl Golden {
    /// Creates a golden array, checking that `shape` matches `data.len()`.
    ///
    /// Terms: PH-30-015
    pub fn new(
        name: impl Into<String>,
        shape: Vec<usize>,
        data: Vec<f64>,
    ) -> Result<Self, ValidateError> {
        let expected = product(&shape);
        if expected != data.len() {
            return Err(ValidateError::ShapeDataMismatch {
                shape,
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            name: name.into(),
            shape,
            data,
        })
    }

    /// One-dimensional golden array.
    ///
    /// Terms: PH-30-015
    pub fn vector(name: impl Into<String>, data: Vec<f64>) -> Self {
        Self {
            name: name.into(),
            shape: vec![data.len()],
            data,
        }
    }

    /// Two-dimensional golden array with `rows * cols` row-major values.
    ///
    /// Terms: PH-30-015
    pub fn matrix(
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    ) -> Result<Self, ValidateError> {
        Self::new(name, vec![rows, cols], data)
    }
}

/// Writes a golden array as pretty-printed JSON.
///
/// Non-finite values are rejected because JSON cannot represent them.
///
/// Terms: PH-30-015
pub fn save_golden(path: &Path, golden: &Golden) -> Result<(), ValidateError> {
    if let Some(index) = golden.data.iter().position(|v| !v.is_finite()) {
        return Err(ValidateError::NonFiniteValue { index });
    }
    let mut text = serde_json::to_string_pretty(golden)?;
    text.push('\n');
    std::fs::write(path, text).map_err(|source| ValidateError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Reads a golden array from JSON and checks that its shape matches the data.
///
/// Terms: PH-30-015
pub fn load_golden(path: &Path) -> Result<Golden, ValidateError> {
    let text = std::fs::read_to_string(path).map_err(|source| ValidateError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let golden: Golden = serde_json::from_str(&text)?;
    Golden::new(golden.name, golden.shape, golden.data)
}

/// Compares a computed array with a golden array under `tol`.
///
/// Returns an error when the computed shape differs from the golden shape (no pass/fail
/// is attempted in that case), or when `actual_shape` does not match `actual.len()`.
///
/// Terms: PH-30-015
pub fn check_golden(
    golden: &Golden,
    actual_shape: &[usize],
    actual: &[f64],
    tol: Tolerance,
) -> Result<Comparison, ValidateError> {
    let expected = product(actual_shape);
    if expected != actual.len() {
        return Err(ValidateError::ShapeDataMismatch {
            shape: actual_shape.to_vec(),
            expected,
            actual: actual.len(),
        });
    }
    if golden.shape != actual_shape {
        return Err(ValidateError::ShapeMismatch {
            golden: golden.shape.clone(),
            actual: actual_shape.to_vec(),
        });
    }
    Ok(compare(actual, &golden.data, tol))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: Tolerance = Tolerance::new(1e-9, 1e-12);

    fn scratch_path(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("echo-validate-tests");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(format!("{tag}-{}.json", std::process::id()))
    }

    #[test]
    fn new_rejects_shape_data_mismatch() {
        let err = Golden::matrix("g", 2, 3, vec![0.0; 5]).unwrap_err();
        assert!(matches!(
            err,
            ValidateError::ShapeDataMismatch {
                expected: 6,
                actual: 5,
                ..
            }
        ));
        assert!(Golden::matrix("g", 2, 3, vec![0.0; 6]).is_ok());
    }

    #[test]
    fn json_round_trip_is_exact() {
        let values = vec![
            std::f64::consts::PI,
            -1.0e-300,
            0.1 + 0.2,
            6.02214076e23,
            0.0,
        ];
        let golden = Golden::matrix("round_trip", 1, 5, values.clone()).unwrap();
        let path = scratch_path("round-trip");
        save_golden(&path, &golden).unwrap();
        let loaded = load_golden(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(loaded, golden);
        assert_eq!(loaded.data, values);
    }

    #[test]
    fn save_rejects_non_finite_values() {
        let golden = Golden::vector("bad", vec![1.0, f64::NAN]);
        let path = scratch_path("non-finite");
        let err = save_golden(&path, &golden).unwrap_err();
        assert!(matches!(err, ValidateError::NonFiniteValue { index: 1 }));
        assert!(!path.exists());
    }

    #[test]
    fn load_reports_missing_file_and_bad_shape() {
        let missing = scratch_path("missing-never-written");
        assert!(matches!(
            load_golden(&missing),
            Err(ValidateError::Io { .. })
        ));

        let path = scratch_path("bad-shape");
        std::fs::write(&path, r#"{"name":"x","shape":[2,2],"data":[1.0]}"#).unwrap();
        let err = load_golden(&path).unwrap_err();
        std::fs::remove_file(&path).ok();
        assert!(matches!(err, ValidateError::ShapeDataMismatch { .. }));
    }

    #[test]
    fn check_golden_passes_within_tolerance_and_fails_outside() {
        let golden = Golden::matrix("g", 2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let shape = [2, 2];

        let ok = check_golden(&golden, &shape, &[1.0, 2.0, 3.0, 4.0 + 1e-13], TOL).unwrap();
        assert!(ok.passed);

        let ng = check_golden(&golden, &shape, &[1.0, 2.0, 3.0, 4.1], TOL).unwrap();
        assert!(!ng.passed);
        assert_eq!(ng.max_abs_error_index, Some(3));
    }

    #[test]
    fn check_golden_rejects_shape_mismatch() {
        let golden = Golden::matrix("g", 2, 2, vec![0.0; 4]).unwrap();
        let err = check_golden(&golden, &[4], &[0.0; 4], TOL).unwrap_err();
        assert!(matches!(err, ValidateError::ShapeMismatch { .. }));

        let err = check_golden(&golden, &[2, 2], &[0.0; 3], TOL).unwrap_err();
        assert!(matches!(err, ValidateError::ShapeDataMismatch { .. }));
    }
}
