//! Error type for file I/O and shape handling in the validation harness.

use std::path::PathBuf;

/// Errors produced by golden file handling and report serialization.
///
/// Terms: PH-30-015
#[derive(Debug, thiserror::Error)]
pub enum ValidateError {
    /// Reading or writing a golden file failed.
    #[error("I/O error on {path}: {source}")]
    Io {
        /// File that was being accessed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// A golden file is not valid JSON of the expected form, or serialization failed.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// The product of the shape does not match the number of stored values.
    #[error("shape {shape:?} requires {expected} values, but {actual} were given")]
    ShapeDataMismatch {
        /// Declared shape.
        shape: Vec<usize>,
        /// Number of values implied by the shape.
        expected: usize,
        /// Number of values actually stored.
        actual: usize,
    },
    /// The shape of an actual result differs from the golden shape.
    #[error("shape mismatch: golden {golden:?}, actual {actual:?}")]
    ShapeMismatch {
        /// Shape stored in the golden file.
        golden: Vec<usize>,
        /// Shape of the computed result.
        actual: Vec<usize>,
    },
    /// A golden value is NaN or infinite, which JSON cannot represent faithfully.
    #[error("non-finite golden value at index {index}")]
    NonFiniteValue {
        /// Flat index of the offending value.
        index: usize,
    },
}
