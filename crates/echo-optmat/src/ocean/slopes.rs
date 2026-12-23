//! Sea-surface slope statistics: the Cox & Munk (1954) clean-sea wind fit and the
//! anisotropic Gaussian slope density.
//!
//! The fit gives the mean-square slopes along the wind (upwind, `x`) and across it
//! (crosswind, `y`) as linear functions of the wind speed `U` at the reference height of the
//! fit (12.5 m, the height of Cox & Munk's measurements). Coefficients are in
//! `data/optics/ocean/cox_munk_1954.toml`, whose source status (secondary quotation only) is
//! stated there and in `data/optics/ocean/README.md`.
//!
//! Terms: (none in coverage yet)

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use core::f64::consts::PI;

use echo_core::units::Velocity;
use serde::Deserialize;

/// Dimensionless mean-square slopes `sigma²` along the wind (`upwind`) and across it (`crosswind`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlopeVariance {
    /// `sigma_u²`: slope variance along the wind direction.
    pub upwind: f64,
    /// `sigma_c²`: slope variance across the wind direction.
    pub crosswind: f64,
}

/// Errors from loading the wind fit.
#[derive(Debug)]
pub enum SlopeError {
    /// The TOML file could not be read.
    Io(io::Error),
    /// The TOML file could not be parsed.
    Toml(toml::de::Error),
}

impl From<io::Error> for SlopeError {
    fn from(e: io::Error) -> Self {
        SlopeError::Io(e)
    }
}

impl From<toml::de::Error> for SlopeError {
    fn from(e: toml::de::Error) -> Self {
        SlopeError::Toml(e)
    }
}

#[derive(Deserialize)]
struct FitFile {
    fit: FitSection,
}

#[derive(Deserialize)]
struct FitSection {
    upwind_slope: f64,
    crosswind_intercept: f64,
    crosswind_slope: f64,
    total_intercept: f64,
    total_slope: f64,
    fitted_wind_min_m_s: f64,
    fitted_wind_max_m_s: f64,
}

/// Cox & Munk (1954) clean-sea mean-square slope fit, `mu_u = a U`, `mu_c = b + c U`.
///
/// `U` is the wind speed at 12.5 m in m/s. Use [`CoxMunkFit::is_fitted_wind`] to see whether
/// a speed lies inside the range over which the fit was made.
///
/// Terms: (none in coverage yet)
#[derive(Clone, Debug, PartialEq)]
pub struct CoxMunkFit {
    upwind_slope: f64,
    crosswind_intercept: f64,
    crosswind_slope: f64,
    total_intercept: f64,
    total_slope: f64,
    fitted_min: f64,
    fitted_max: f64,
}

/// Default location of the coefficient file, from the crate manifest.
pub fn default_fit_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/ocean/cox_munk_1954.toml")
}

impl CoxMunkFit {
    /// Loads `cox_munk_1954.toml` from the repository data directory.
    ///
    /// Terms: (none in coverage yet)
    pub fn load() -> Result<Self, SlopeError> {
        Self::load_from(&default_fit_path())
    }

    /// Loads the fit from the given TOML file.
    pub fn load_from(path: &Path) -> Result<Self, SlopeError> {
        Self::from_toml_str(&fs::read_to_string(path)?)
    }

    /// Parses the fit from TOML text.
    pub fn from_toml_str(text: &str) -> Result<Self, SlopeError> {
        let file: FitFile = toml::from_str(text)?;
        let f = file.fit;
        Ok(Self {
            upwind_slope: f.upwind_slope,
            crosswind_intercept: f.crosswind_intercept,
            crosswind_slope: f.crosswind_slope,
            total_intercept: f.total_intercept,
            total_slope: f.total_slope,
            fitted_min: f.fitted_wind_min_m_s,
            fitted_max: f.fitted_wind_max_m_s,
        })
    }

    /// Mean-square slopes at the wind speed `wind` (at 12.5 m).
    ///
    /// Speeds outside the fitted range are evaluated by extrapolation; check
    /// [`CoxMunkFit::is_fitted_wind`].
    ///
    /// Terms: (none in coverage yet)
    pub fn variance(&self, wind: Velocity<f64>) -> SlopeVariance {
        let u = wind.value();
        SlopeVariance {
            upwind: self.upwind_slope * u,
            crosswind: self.crosswind_intercept + self.crosswind_slope * u,
        }
    }

    /// Total mean-square slope `sigma_c² + sigma_u²` from its own regression (Cox & Munk 1956,
    /// p. 431). It is fitted independently, so it need not equal the sum of the components.
    pub fn total_variance(&self, wind: Velocity<f64>) -> f64 {
        self.total_intercept + self.total_slope * wind.value()
    }

    /// Whether `wind` lies in the range over which the fit was made.
    pub fn is_fitted_wind(&self, wind: Velocity<f64>) -> bool {
        let u = wind.value();
        (self.fitted_min..=self.fitted_max).contains(&u)
    }
}

/// Anisotropic Gaussian slope density, normalised in slope space.
///
/// `p(zx, zy) = exp(−zx²/(2 σu²) − zy²/(2 σc²)) / (2π σu σc)`, with `zx` along the wind.
///
/// Terms: (none in coverage yet)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianSlopes {
    upwind: f64,
    crosswind: f64,
}

impl GaussianSlopes {
    /// Builds the density from the slope variances.
    ///
    /// Both variances must be positive; the mirror limit (zero wind) is not represented.
    ///
    /// # Panics
    /// Panics if either variance is not positive.
    pub fn from_variance(v: SlopeVariance) -> Self {
        assert!(
            v.upwind > 0.0 && v.crosswind > 0.0,
            "slope variances must be positive (wind speed must be above zero)"
        );
        Self {
            upwind: v.upwind,
            crosswind: v.crosswind,
        }
    }

    /// The two variances.
    pub fn variances(&self) -> SlopeVariance {
        SlopeVariance {
            upwind: self.upwind,
            crosswind: self.crosswind,
        }
    }

    /// Slope density at `(zx, zy)`, normalised so that its integral over the slope plane is 1.
    pub fn density(&self, zx: f64, zy: f64) -> f64 {
        let e = zx * zx / (2.0 * self.upwind) + zy * zy / (2.0 * self.crosswind);
        (-e).exp() / (2.0 * PI * (self.upwind * self.crosswind).sqrt())
    }

    /// Slope variance seen along the azimuth `phi` (radians, measured from the wind):
    /// `cos²φ σu² + sin²φ σc²`. This is the `α_o²/2` of Heitz (2014), Eq. (80).
    pub fn variance_towards(&self, phi: f64) -> f64 {
        let (s, c) = phi.sin_cos();
        c * c * self.upwind + s * s * self.crosswind
    }
}
