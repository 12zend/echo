//! Complex refractive index of metals (Au, Ag, Cu) from tabulated optical constants.
//!
//! Data are read from CSV files under `data/optics/metal/` (`<name>.csv`, columns
//! `wavelength_um,n,k`), produced by `data/optics/metal/fetch.sh` from Johnson & Christy,
//! Phys. Rev. B 6, 4370 (1972), via the refractiveindex.info database (CC0 1.0).
//! Values are linearly interpolated in wavelength. Queries outside the tabulated
//! range are errors, not extrapolations.
//!
//! Terms: PH-08-078, PH-08-010

use std::fs;
use std::path::{Path, PathBuf};

use echo_core::units::Length;

use crate::fresnel::ComplexIor;

/// Errors from loading a metal table or evaluating its optical constants.
#[derive(Debug)]
pub enum MetalError {
    /// The metal name contains characters other than ASCII letters and digits.
    InvalidName(String),
    /// The CSV file could not be read.
    Io(std::io::Error),
    /// A line of the CSV file could not be parsed, or the table is not sorted.
    Parse {
        /// One-based line number in the file.
        line: usize,
        /// Human-readable description of the problem.
        message: String,
    },
    /// The table has fewer than two rows.
    TooFewRows,
    /// The wavelength lies outside the tabulated range.
    OutOfRange {
        /// Requested wavelength (µm).
        lambda_um: f64,
        /// Lower bound of the table (µm).
        min_um: f64,
        /// Upper bound of the table (µm).
        max_um: f64,
    },
}

impl std::fmt::Display for MetalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidName(name) => write!(f, "invalid metal name: {name:?}"),
            Self::Io(e) => write!(f, "failed to read metal table: {e}"),
            Self::Parse { line, message } => {
                write!(f, "metal table line {line}: {message}")
            }
            Self::TooFewRows => write!(f, "metal table needs at least two rows"),
            Self::OutOfRange {
                lambda_um,
                min_um,
                max_um,
            } => write!(
                f,
                "wavelength {lambda_um} um is outside the tabulated range {min_um}-{max_um} um"
            ),
        }
    }
}

impl std::error::Error for MetalError {}

impl From<std::io::Error> for MetalError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Tabulated complex refractive index of a metal, interpolated linearly in wavelength.
#[derive(Clone, Debug, PartialEq)]
pub struct MetalIor {
    name: String,
    /// Wavelengths in micrometres, strictly increasing.
    lambda_um: Vec<f64>,
    n: Vec<f64>,
    k: Vec<f64>,
}

/// Directory holding the metal CSV files, resolved from the crate manifest location.
pub fn default_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/metal")
}

impl MetalIor {
    /// Loads a metal (`"Au"`, `"Ag"`, `"Cu"`) from the repository data directory.
    ///
    /// Terms: PH-08-078
    pub fn load(name: &str) -> Result<Self, MetalError> {
        Self::load_from(&default_data_dir(), name)
    }

    /// Loads `<dir>/<name>.csv`.
    ///
    /// Terms: PH-08-078
    pub fn load_from(dir: &Path, name: &str) -> Result<Self, MetalError> {
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric()) {
            return Err(MetalError::InvalidName(name.to_owned()));
        }
        let text = fs::read_to_string(dir.join(format!("{name}.csv")))?;
        Self::from_csv_str(name, &text)
    }

    /// Parses CSV text with the header `wavelength_um,n,k`.
    ///
    /// Terms: PH-08-078
    pub fn from_csv_str(name: &str, text: &str) -> Result<Self, MetalError> {
        let mut lambda_um = Vec::new();
        let mut n = Vec::new();
        let mut k = Vec::new();
        for (idx, raw) in text.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') || line == "wavelength_um,n,k" {
                continue;
            }
            let fields: Vec<&str> = line.split(',').collect();
            if fields.len() != 3 {
                return Err(MetalError::Parse {
                    line: line_no,
                    message: format!("expected 3 fields, found {}", fields.len()),
                });
            }
            let parse = |s: &str| -> Result<f64, MetalError> {
                s.trim().parse::<f64>().map_err(|e| MetalError::Parse {
                    line: line_no,
                    message: format!("{s:?}: {e}"),
                })
            };
            let w = parse(fields[0])?;
            if let Some(&prev) = lambda_um.last() {
                if w <= prev {
                    return Err(MetalError::Parse {
                        line: line_no,
                        message: "wavelengths must be strictly increasing".to_owned(),
                    });
                }
            }
            lambda_um.push(w);
            n.push(parse(fields[1])?);
            k.push(parse(fields[2])?);
        }
        if lambda_um.len() < 2 {
            return Err(MetalError::TooFewRows);
        }
        Ok(Self {
            name: name.to_owned(),
            lambda_um,
            n,
            k,
        })
    }

    /// Metal name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Tabulated wavelength range `(min, max)` in metres.
    pub fn range(&self) -> (Length<f64>, Length<f64>) {
        let first = self.lambda_um[0];
        let last = self.lambda_um[self.lambda_um.len() - 1];
        (Length::new(first * 1.0e-6), Length::new(last * 1.0e-6))
    }

    /// Complex refractive index `n + i k` at wavelength `lambda`, linearly interpolated.
    ///
    /// Returns `Err(MetalError::OutOfRange)` outside the tabulated range.
    ///
    /// Terms: PH-08-078, PH-08-010
    pub fn ior_at(&self, lambda: Length<f64>) -> Result<ComplexIor, MetalError> {
        let lambda_um = lambda.value() * 1.0e6;
        let min_um = self.lambda_um[0];
        let max_um = self.lambda_um[self.lambda_um.len() - 1];
        if !(min_um..=max_um).contains(&lambda_um) {
            return Err(MetalError::OutOfRange {
                lambda_um,
                min_um,
                max_um,
            });
        }
        // Index of the first table point at or above lambda, clamped to a valid segment.
        let hi = self
            .lambda_um
            .partition_point(|&w| w < lambda_um)
            .clamp(1, self.lambda_um.len() - 1);
        let lo = hi - 1;
        let t = (lambda_um - self.lambda_um[lo]) / (self.lambda_um[hi] - self.lambda_um[lo]);
        let lerp = |a: &[f64]| a[lo] + t * (a[hi] - a[lo]);
        Ok(ComplexIor::new(lerp(&self.n), lerp(&self.k)))
    }
}
