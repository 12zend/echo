//! Sellmeier dispersion for transparent glasses.
//!
//! `n^2(lambda) = 1 + sum_i B_i lambda^2 / (lambda^2 - C_i)`, with `lambda` in
//! micrometres and `C_i` in micrometres squared (the convention used by SCHOTT
//! and Malitson). Material data are read from TOML files under
//! `data/optics/glass/`, one file per material, which carry the coefficients,
//! the validity range, and the source citation.
//!
//! Terms: PH-08-038

use std::fs;
use std::path::Path;

use echo_core::units::Length;
use serde::Deserialize;

/// Abbe-number reference wavelengths in nanometres: d, F, C lines.
const LAMBDA_D_NM: f64 = 587.5618;
const LAMBDA_F_NM: f64 = 486.1327;
const LAMBDA_C_NM: f64 = 656.2725;

/// Errors from loading a glass file or evaluating its dispersion.
#[derive(Debug)]
pub enum GlassError {
    /// The file could not be read.
    Io(std::io::Error),
    /// The file is not valid TOML or lacks required fields.
    Parse(toml::de::Error),
    /// The wavelength lies outside the Sellmeier validity range.
    OutOfRange {
        /// Requested wavelength (nm).
        lambda_nm: f64,
        /// Lower bound of the validity range (nm).
        min_nm: f64,
        /// Upper bound of the validity range (nm).
        max_nm: f64,
    },
}

impl std::fmt::Display for GlassError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "failed to read glass file: {e}"),
            Self::Parse(e) => write!(f, "failed to parse glass file: {e}"),
            Self::OutOfRange {
                lambda_nm,
                min_nm,
                max_nm,
            } => write!(
                f,
                "wavelength {lambda_nm} nm is outside the valid range {min_nm}-{max_nm} nm"
            ),
        }
    }
}

impl std::error::Error for GlassError {}

impl From<std::io::Error> for GlassError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<toml::de::Error> for GlassError {
    fn from(e: toml::de::Error) -> Self {
        Self::Parse(e)
    }
}

#[derive(Deserialize)]
struct GlassFile {
    name: String,
    sellmeier: SellmeierFile,
}

#[derive(Deserialize)]
struct SellmeierFile {
    #[serde(rename = "B")]
    b: [f64; 3],
    #[serde(rename = "C_um2")]
    c_um2: [f64; 3],
    valid_range_um: [f64; 2],
}

/// A transparent material described by Sellmeier coefficients.
#[derive(Clone, Debug, PartialEq)]
pub struct Glass {
    name: String,
    b: [f64; 3],
    c_um2: [f64; 3],
    valid_range_um: [f64; 2],
}

impl Glass {
    /// Loads a glass definition from a TOML file.
    ///
    /// Terms: PH-08-038
    pub fn load(path: &Path) -> Result<Self, GlassError> {
        let text = fs::read_to_string(path)?;
        Self::from_toml_str(&text)
    }

    /// Parses a glass definition from TOML text.
    ///
    /// Terms: PH-08-038
    pub fn from_toml_str(text: &str) -> Result<Self, GlassError> {
        let file: GlassFile = toml::from_str(text)?;
        Ok(Self {
            name: file.name,
            b: file.sellmeier.b,
            c_um2: file.sellmeier.c_um2,
            valid_range_um: file.sellmeier.valid_range_um,
        })
    }

    /// Material name as given in the data file.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Real refractive index `n(lambda)` (dimensionless).
    ///
    /// Returns `Err(GlassError::OutOfRange)` outside the validity range.
    ///
    /// Terms: PH-08-038
    pub fn refractive_index(&self, lambda: Length<f64>) -> Result<f64, GlassError> {
        // Length is stored in SI metres; the Sellmeier fit uses micrometres.
        let lambda_um = lambda.value() * 1.0e6;
        let lambda_nm = lambda_um * 1.0e3;
        let [min_um, max_um] = self.valid_range_um;
        if !(min_um..=max_um).contains(&lambda_um) {
            return Err(GlassError::OutOfRange {
                lambda_nm,
                min_nm: min_um * 1.0e3,
                max_nm: max_um * 1.0e3,
            });
        }
        let l2 = lambda_um * lambda_um;
        let n2 = 1.0
            + self
                .b
                .iter()
                .zip(self.c_um2.iter())
                .map(|(b, c)| b * l2 / (l2 - c))
                .sum::<f64>();
        Ok(n2.sqrt())
    }

    /// Abbe number `v_d = (n_d - 1) / (n_F - n_C)` (dimensionless).
    ///
    /// Uses the d, F, and C lines (587.5618, 486.1327, 656.2725 nm).
    ///
    /// Terms: PH-08-038
    pub fn abbe_vd(&self) -> Result<f64, GlassError> {
        let n_d = self.refractive_index(Length::new(LAMBDA_D_NM * 1.0e-9))?;
        let n_f = self.refractive_index(Length::new(LAMBDA_F_NM * 1.0e-9))?;
        let n_c = self.refractive_index(Length::new(LAMBDA_C_NM * 1.0e-9))?;
        Ok((n_d - 1.0) / (n_f - n_c))
    }
}
