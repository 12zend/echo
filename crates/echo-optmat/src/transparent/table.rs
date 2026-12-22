//! Tabulated complex refractive index `n + ik` of a transparent medium.
//!
//! Tables are CSV files with the header `wavelength_um,n,k` (lines starting with
//! `#` are comments), produced by `data/optics/liquid/fetch.sh` from
//! refractiveindex.info (CC0 1.0). The wavelength is in micrometres.
//!
//! Interpolation rules:
//! - `n` is interpolated linearly in wavelength. It varies smoothly.
//! - `k` is interpolated linearly in `ln k` against wavelength. `k` changes by
//!   orders of magnitude across the visible and near infrared (about 1e-11 to 1e-1),
//!   so linear interpolation of `k` would be dominated by the larger end of each
//!   interval and would overestimate the absorption where `k` is small. For a
//!   spectrum that is locally exponential in wavelength, `ln k` interpolation is
//!   the natural choice, and it reproduces the table points exactly.
//! - The absorption coefficient is `alpha = 4 pi k / lambda` (Beer-Lambert,
//!   `I = I0 exp(-alpha L)` for intensity).
//!
//! Queries outside the tabulated range are errors, not extrapolations.
//!
//! Terms: PH-08-010, PH-08-038

use std::fs;
use std::path::Path;

use echo_core::units::{InverseLength, Length};

/// Errors from loading or evaluating a tabulated optical-constant table.
#[derive(Debug)]
pub enum TableError {
    /// The CSV file could not be read.
    Io(std::io::Error),
    /// A line could not be parsed, or the wavelengths are not strictly increasing.
    Parse {
        /// One-based line number in the file.
        line: usize,
        /// Human-readable description of the problem.
        message: String,
    },
    /// `k` must be strictly positive for the logarithmic interpolation.
    NonPositiveK {
        /// One-based line number in the file.
        line: usize,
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

impl std::fmt::Display for TableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "failed to read optical table: {e}"),
            Self::Parse { line, message } => write!(f, "optical table line {line}: {message}"),
            Self::NonPositiveK { line } => write!(f, "optical table line {line}: k must be > 0"),
            Self::TooFewRows => write!(f, "optical table needs at least two rows"),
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

impl std::error::Error for TableError {}

impl From<std::io::Error> for TableError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// A tabulated `n(lambda)` and `k(lambda)` with strictly increasing wavelengths.
///
/// Terms: PH-08-010, PH-08-038
#[derive(Clone, Debug, PartialEq)]
pub struct SpectralTable {
    lambda_um: Vec<f64>,
    n: Vec<f64>,
    k: Vec<f64>,
}

impl SpectralTable {
    /// Loads a CSV table from disk.
    ///
    /// Terms: PH-08-010
    pub fn load(path: &Path) -> Result<Self, TableError> {
        let text = fs::read_to_string(path)?;
        Self::from_csv_str(&text)
    }

    /// Parses CSV text with the header `wavelength_um,n,k`.
    ///
    /// Terms: PH-08-010
    pub fn from_csv_str(text: &str) -> Result<Self, TableError> {
        let mut lambda_um = Vec::new();
        let mut n = Vec::new();
        let mut k = Vec::new();
        for (idx, raw) in text.lines().enumerate() {
            let line = idx + 1;
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed == "wavelength_um,n,k" {
                continue;
            }
            let fields: Vec<&str> = trimmed.split(',').collect();
            if fields.len() != 3 {
                return Err(TableError::Parse {
                    line,
                    message: format!("expected 3 fields, found {}", fields.len()),
                });
            }
            let parse = |s: &str| -> Result<f64, TableError> {
                s.trim().parse::<f64>().map_err(|e| TableError::Parse {
                    line,
                    message: format!("{s:?}: {e}"),
                })
            };
            let w = parse(fields[0])?;
            if let Some(&prev) = lambda_um.last() {
                if w <= prev {
                    return Err(TableError::Parse {
                        line,
                        message: "wavelengths must be strictly increasing".to_owned(),
                    });
                }
            }
            let kv = parse(fields[2])?;
            if kv.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                return Err(TableError::NonPositiveK { line });
            }
            lambda_um.push(w);
            n.push(parse(fields[1])?);
            k.push(kv);
        }
        if lambda_um.len() < 2 {
            return Err(TableError::TooFewRows);
        }
        Ok(Self { lambda_um, n, k })
    }

    /// Tabulated wavelength range `(min, max)` in micrometres.
    pub fn range_um(&self) -> (f64, f64) {
        (self.lambda_um[0], self.lambda_um[self.lambda_um.len() - 1])
    }

    /// Index of the table segment `[lo, hi]` that contains `lambda_um`, with the
    /// interpolation weight `t` in `[0, 1]`.
    fn locate(&self, lambda_um: f64) -> Result<(usize, usize, f64), TableError> {
        let (min_um, max_um) = self.range_um();
        // Relative slack for the round trip nm/um/m conversions at the table ends.
        let slack = 1.0e-12;
        if !(min_um * (1.0 - slack)..=max_um * (1.0 + slack)).contains(&lambda_um) {
            return Err(TableError::OutOfRange {
                lambda_um,
                min_um,
                max_um,
            });
        }
        let lambda_um = lambda_um.clamp(min_um, max_um);
        let hi = self
            .lambda_um
            .partition_point(|&w| w < lambda_um)
            .clamp(1, self.lambda_um.len() - 1);
        let lo = hi - 1;
        let t = (lambda_um - self.lambda_um[lo]) / (self.lambda_um[hi] - self.lambda_um[lo]);
        Ok((lo, hi, t))
    }

    /// Refractive index `n` at `lambda`, linearly interpolated.
    ///
    /// Terms: PH-08-038
    pub fn n_at(&self, lambda: Length<f64>) -> Result<f64, TableError> {
        let (lo, hi, t) = self.locate(lambda.value() * 1.0e6)?;
        Ok(self.n[lo] + t * (self.n[hi] - self.n[lo]))
    }

    /// Extinction coefficient `k` at `lambda`, interpolated linearly in `ln k`
    /// (see the module documentation for the reason).
    ///
    /// Terms: PH-08-010
    pub fn k_at(&self, lambda: Length<f64>) -> Result<f64, TableError> {
        let (lo, hi, t) = self.locate(lambda.value() * 1.0e6)?;
        let ln_lo = self.k[lo].ln();
        let ln_hi = self.k[hi].ln();
        Ok((ln_lo + t * (ln_hi - ln_lo)).exp())
    }

    /// Absorption coefficient `alpha = 4 pi k / lambda` (inverse metres).
    ///
    /// Terms: PH-08-010
    pub fn absorption_at(&self, lambda: Length<f64>) -> Result<InverseLength<f64>, TableError> {
        let k = self.k_at(lambda)?;
        Ok(InverseLength::new(
            4.0 * std::f64::consts::PI * k / lambda.value(),
        ))
    }
}
