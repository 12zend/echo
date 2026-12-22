//! Sellmeier dispersion for transparent glasses.
//!
//! `n^2(lambda) = 1 + sum_i B_i lambda^2 / (lambda^2 - C_i)`, with `lambda` in
//! micrometres and `C_i` in micrometres squared (the convention used by SCHOTT
//! and Malitson). Material data are read from TOML files under
//! `data/optics/glass/`, one file per material, which carry the coefficients,
//! the validity range, and the source citation.
//!
//! Terms: PH-08-038

use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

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

/// How the refractive index of a [`Glass`] is evaluated.
#[derive(Clone)]
enum Model {
    /// Sellmeier coefficients `B_i` and `C_i` (micrometres squared).
    Sellmeier { b: [f64; 3], c_um2: [f64; 3] },
    /// An index given by a function of wavelength: a formula with further inputs (for example
    /// the IAPWS water formula at a fixed temperature and density) or a tabulated medium.
    Function(Arc<dyn Fn(Length<f64>) -> f64 + Send + Sync>),
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sellmeier { b, c_um2 } => f
                .debug_struct("Sellmeier")
                .field("b", b)
                .field("c_um2", c_um2)
                .finish(),
            Self::Function(_) => f.write_str("Function(..)"),
        }
    }
}

impl PartialEq for Model {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Sellmeier { b: b1, c_um2: c1 }, Self::Sellmeier { b: b2, c_um2: c2 }) => {
                b1 == b2 && c1 == c2
            }
            // Two functions are equal only when they are the same object.
            (Self::Function(f1), Self::Function(f2)) => Arc::ptr_eq(f1, f2),
            _ => false,
        }
    }
}

/// A transparent material: a refractive index as a function of wavelength, valid over a
/// stated range.
///
/// Either Sellmeier coefficients (data files, [`Glass::load`]) or a function of wavelength
/// ([`Glass::from_function`]). Both are checked against the validity range in the same way.
#[derive(Clone, Debug, PartialEq)]
pub struct Glass {
    name: String,
    model: Model,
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
            model: Model::Sellmeier {
                b: file.sellmeier.b,
                c_um2: file.sellmeier.c_um2,
            },
            valid_range_um: file.sellmeier.valid_range_um,
        })
    }

    /// Material whose index is `index(lambda)` on the validity range `valid_range_um` (in
    /// micrometres). Used for indices that come from a formula with further inputs or from a
    /// table.
    ///
    /// The caller must make `index` finite on the whole range; the constructors of the
    /// optical data types check both ends before they build a `Glass`.
    ///
    /// Terms: PH-08-038
    pub fn from_function<F>(name: &str, valid_range_um: [f64; 2], index: F) -> Self
    where
        F: Fn(Length<f64>) -> f64 + Send + Sync + 'static,
    {
        Self {
            name: name.to_owned(),
            model: Model::Function(Arc::new(index)),
            valid_range_um,
        }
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
        match &self.model {
            Model::Sellmeier { b, c_um2 } => {
                let l2 = lambda_um * lambda_um;
                let n2 = 1.0
                    + b.iter()
                        .zip(c_um2.iter())
                        .map(|(b, c)| b * l2 / (l2 - c))
                        .sum::<f64>();
                Ok(n2.sqrt())
            }
            Model::Function(index) => Ok(index(lambda)),
        }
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
