//! Refractive index of liquid water `n(T, rho, lambda)` from IAPWS R9-97.
//!
//! The formulation (Eq. 1 of the release) is read from
//! `data/optics/liquid/water_r97.toml`, which carries the coefficients, the
//! reduced-variable constants, the endorsed validity range, and the source and
//! licence text. Queries outside the endorsed range are errors, not extrapolations.
//!
//! Absorption: water uses the Segelstein (1981) `k` table (CC0 1.0 via
//! refractiveindex.info); ice uses the Warren & Brandt (2008) `n` and `k` table.
//! Pope & Fry (1997) is used only as an independent comparison, not imported
//! (see `data/optics/liquid/README.md`).
//!
//! Terms: PH-08-038

use std::fs;
use std::path::{Path, PathBuf};

use echo_core::spectral::{Spectrum, SpectrumError};
use echo_core::units::{Density, InverseLength, Length, Temperature};

use crate::dispersion::Glass;
use serde::Deserialize;

pub mod table;

pub use table::{SpectralTable, TableError};

/// Optical constants of a transparent medium at one wavelength: the refractive
/// index `n` (dimensionless) and the absorption coefficient `alpha` (inverse metres,
/// `alpha = 4 pi k / lambda`).
///
/// This is the common output of the water and ice types in this module.
///
/// Terms: PH-08-010, PH-08-038
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpticalConstants {
    /// Real refractive index `n` (dimensionless).
    pub n: f64,
    /// Absorption coefficient `alpha` (inverse metres).
    pub absorption: InverseLength<f64>,
}

/// Errors from [`WaterOptics`] and [`IceOptics`]: either the refractive-index
/// formula or a tabulated absorption table.
#[derive(Debug)]
pub enum OpticsError {
    /// The IAPWS R9-97 formula failed (input outside the endorsed range or a load error).
    Formula(WaterError),
    /// A tabulated table failed (input outside the table or a load error).
    Table(TableError),
    /// A spectrum built from the optical constants was invalid (for example, the wavelengths
    /// were not strictly increasing).
    Spectrum(SpectrumError),
}

impl std::fmt::Display for OpticsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Formula(e) => write!(f, "{e}"),
            Self::Table(e) => write!(f, "{e}"),
            Self::Spectrum(e) => write!(f, "{e:?}"),
        }
    }
}

impl std::error::Error for OpticsError {}

impl From<WaterError> for OpticsError {
    fn from(e: WaterError) -> Self {
        Self::Formula(e)
    }
}

impl From<TableError> for OpticsError {
    fn from(e: TableError) -> Self {
        Self::Table(e)
    }
}

impl From<SpectrumError> for OpticsError {
    fn from(e: SpectrumError) -> Self {
        Self::Spectrum(e)
    }
}

/// Absorption coefficient `alpha(lambda)` of a table on the given wavelengths, as a spectrum
/// for a participating medium (`MediumSpec` in echo-light takes `sigma_a` in m⁻¹).
fn absorption_spectrum(
    absorption: impl Fn(Length<f64>) -> Result<InverseLength<f64>, OpticsError>,
    lambdas: &[Length<f64>],
) -> Result<Spectrum, OpticsError> {
    let points = lambdas
        .iter()
        .map(|&lambda| Ok((lambda, absorption(lambda)?.value())))
        .collect::<Result<Vec<_>, OpticsError>>()?;
    Ok(Spectrum::new(&points)?)
}

/// Shrinks a validity range by a relative margin, so that the endpoints survive the round trip
/// through the unit conversion of [`Length`].
fn inner_range(range: [f64; 2]) -> [f64; 2] {
    const MARGIN: f64 = 1.0e-9;
    [range[0] * (1.0 + MARGIN), range[1] * (1.0 - MARGIN)]
}

/// Absorption of pure water (1/m) every 10 nm from 380 nm to 720 nm, measured in an integrating
/// cavity: R. M. Pope and E. S. Fry, Appl. Opt. 36, 8710-8723 (1997). Values cited from the
/// paper's table; checked against the copy at omlc.org.
const POPE_FRY_1997: [f64; 35] = [
    0.011_37, 0.008_51, 0.006_63, 0.004_73, 0.004_54, 0.004_95, 0.006_35, 0.009_22, 0.009_79,
    0.010_6, 0.012_7, 0.015_0, 0.020_4, 0.032_5, 0.040_9, 0.043_4, 0.047_4, 0.056_5, 0.061_9,
    0.069_5, 0.089_6, 0.135_1, 0.222_4, 0.264_4, 0.275_5, 0.291_6, 0.310_8, 0.340, 0.410, 0.439,
    0.465, 0.516, 0.624, 0.827, 1.231,
];

/// Interpolates [`POPE_FRY_1997`] in the logarithm; `None` outside 380-720 nm.
fn pope_fry(lambda: Length<f64>) -> Option<InverseLength<f64>> {
    let x = (lambda.value() * 1.0e9 - 380.0) / 10.0;
    // A wavelength of exactly 380 or 720 nm may miss by the rounding of the metre.
    if !(-1.0e-6..=34.000_001).contains(&x) {
        return None;
    }
    let i = (x.max(0.0) as usize).min(33);
    let f = (x - i as f64).clamp(0.0, 1.0);
    let (a, b) = (POPE_FRY_1997[i].ln(), POPE_FRY_1997[i + 1].ln());
    Some(InverseLength::new((a + f * (b - a)).exp()))
}

/// Liquid water: `n` from IAPWS R9-97 (depends on temperature and density); absorption from
/// Pope and Fry (1997) between 380 nm and 720 nm, and outside it from `k` of the Segelstein (1981)
/// table (25 °C, 298 K). Segelstein's compilation is 2 to 8 times too high in the blue, which
/// would turn deep water cyan instead of blue.
///
/// Terms: PH-08-010, PH-08-038
#[derive(Clone, Debug, PartialEq)]
pub struct WaterOptics {
    ior: WaterIor,
    absorption: SpectralTable,
}

impl WaterOptics {
    /// Loads both formulations from the repository data directory.
    ///
    /// Terms: PH-08-010
    pub fn load() -> Result<Self, OpticsError> {
        let dir = default_data_dir();
        Ok(Self {
            ior: WaterIor::load_from(&dir.join("water_r97.toml"))?,
            absorption: SpectralTable::load(&dir.join("water_segelstein.csv"))?,
        })
    }

    /// Optical constants at `lambda`, temperature `temperature` and density `density`.
    ///
    /// The absorption comes from the 25 °C table, so the coefficient does not follow
    /// the temperature argument; that is a limit of the data set, not of this function.
    ///
    /// Terms: PH-08-010, PH-08-038
    pub fn optical_constants_at(
        &self,
        lambda: Length<f64>,
        temperature: Temperature<f64>,
        density: Density<f64>,
    ) -> Result<OpticalConstants, OpticsError> {
        Ok(OpticalConstants {
            n: self.ior.refractive_index(lambda, temperature, density)?,
            absorption: self.absorption_at(lambda)?,
        })
    }

    /// Liquid water at `temperature` and `density` as a [`Glass`]: its index is the IAPWS R9-97
    /// formula evaluated exactly at every wavelength (not interpolated), over the formula's
    /// wavelength range.
    ///
    /// Fails if the state is outside the endorsed range of the formula.
    ///
    /// Terms: PH-08-038
    pub fn glass_at(
        &self,
        temperature: Temperature<f64>,
        density: Density<f64>,
    ) -> Result<Glass, OpticsError> {
        let ior = self.ior.clone();
        let range = ior.lambda_range_um;
        for lambda_um in range {
            ior.refractive_index(Length::new(lambda_um * 1.0e-6), temperature, density)?;
        }
        Ok(Glass::from_function(
            "water (IAPWS R9-97)",
            range,
            move |lambda| {
                ior.refractive_index(lambda, temperature, density)
                    .expect("the state and the wavelength range are checked by glass_at")
            },
        ))
    }

    /// Absorption coefficient at `lambda`: measured in the visible, tabulated outside.
    fn absorption_at(&self, lambda: Length<f64>) -> Result<InverseLength<f64>, OpticsError> {
        match pope_fry(lambda) {
            Some(a) => Ok(a),
            None => Ok(self.absorption.absorption_at(lambda)?),
        }
    }

    /// Absorption coefficient spectrum (m⁻¹) of water on the given wavelengths. The spectrum interpolates linearly between the given wavelengths.
    ///
    /// Terms: PH-08-010
    pub fn absorption_spectrum(&self, lambdas: &[Length<f64>]) -> Result<Spectrum, OpticsError> {
        absorption_spectrum(|l| self.absorption_at(l), lambdas)
    }
}

/// Ice Ih at 266.15 K (Warren & Brandt 2008): `n` and `k` both from the table.
///
/// Terms: PH-08-010, PH-08-038
#[derive(Clone, Debug, PartialEq)]
pub struct IceOptics {
    table: SpectralTable,
}

impl IceOptics {
    /// Loads the table from the repository data directory.
    ///
    /// Terms: PH-08-010
    pub fn load() -> Result<Self, OpticsError> {
        Ok(Self {
            table: SpectralTable::load(&default_data_dir().join("ice_warren2008.csv"))?,
        })
    }

    /// Optical constants of ice at `lambda`.
    ///
    /// Terms: PH-08-010, PH-08-038
    pub fn optical_constants_at(
        &self,
        lambda: Length<f64>,
    ) -> Result<OpticalConstants, OpticsError> {
        Ok(OpticalConstants {
            n: self.table.n_at(lambda)?,
            absorption: self.table.absorption_at(lambda)?,
        })
    }

    /// Ice Ih as a [`Glass`]: the index is the table's, interpolated as in
    /// [`SpectralTable::n_at`], over the table's wavelength range.
    ///
    /// Terms: PH-08-038
    pub fn glass(&self) -> Result<Glass, OpticsError> {
        let table = self.table.clone();
        let (lo, hi) = table.range_um();
        let range = [lo, hi];
        for lambda_um in inner_range(range) {
            table.n_at(Length::new(lambda_um * 1.0e-6))?;
        }
        Ok(Glass::from_function(
            "ice Ih (Warren & Brandt 2008)",
            range,
            move |lambda| {
                table
                    .n_at(lambda)
                    .expect("the wavelength range is checked by glass")
            },
        ))
    }

    /// Absorption coefficient spectrum (m⁻¹) of ice on the given wavelengths.
    ///
    /// Terms: PH-08-010
    pub fn absorption_spectrum(&self, lambdas: &[Length<f64>]) -> Result<Spectrum, OpticsError> {
        absorption_spectrum(|l| Ok(self.table.absorption_at(l)?), lambdas)
    }
}

/// Errors from loading the water formulation or evaluating it.
#[derive(Debug)]
pub enum WaterError {
    /// The data file could not be read.
    Io(std::io::Error),
    /// The data file is not valid TOML or lacks required fields.
    Parse(toml::de::Error),
    /// An input lies outside the range endorsed by the release.
    OutOfRange {
        /// Name of the quantity (`"temperature"`, `"density"`, `"wavelength"`).
        quantity: &'static str,
        /// Requested value, in the unit named in `unit`.
        value: f64,
        /// Unit of `value` and of the bounds.
        unit: &'static str,
        /// Lower bound of the endorsed range.
        min: f64,
        /// Upper bound of the endorsed range.
        max: f64,
    },
}

impl std::fmt::Display for WaterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "failed to read water data file: {e}"),
            Self::Parse(e) => write!(f, "failed to parse water data file: {e}"),
            Self::OutOfRange {
                quantity,
                value,
                unit,
                min,
                max,
            } => write!(
                f,
                "{quantity} {value} {unit} is outside the R9-97 range {min}-{max} {unit}"
            ),
        }
    }
}

impl std::error::Error for WaterError {}

impl From<std::io::Error> for WaterError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<toml::de::Error> for WaterError {
    fn from(e: toml::de::Error) -> Self {
        Self::Parse(e)
    }
}

#[derive(Deserialize)]
struct WaterFile {
    name: String,
    constants: ConstantsFile,
    formulation: FormulationFile,
    range: RangeFile,
}

#[derive(Deserialize)]
struct ConstantsFile {
    #[serde(rename = "T_star_K")]
    t_star_k: f64,
    rho_star_kg_m3: f64,
    lambda_star_um: f64,
}

#[derive(Deserialize)]
struct FormulationFile {
    a: [f64; 8],
    #[serde(rename = "lambda_UV")]
    lambda_uv: f64,
    #[serde(rename = "lambda_IR")]
    lambda_ir: f64,
}

#[derive(Deserialize)]
struct RangeFile {
    #[serde(rename = "temperature_C")]
    temperature_c: [f64; 2],
    density_kg_m3: [f64; 2],
    wavelength_um: [f64; 2],
}

/// Slack for the endpoints of the range, absorbing round-off from converting
/// kelvin to degrees Celsius (e.g. 261.15 K - 273.15 K).
const RANGE_SLACK: f64 = 1.0e-9;

/// IAPWS R9-97 refractive index of liquid (and vapour) water.
///
/// Terms: PH-08-038
#[derive(Clone, Debug, PartialEq)]
pub struct WaterIor {
    name: String,
    t_star_k: f64,
    rho_star: f64,
    lambda_star_um: f64,
    a: [f64; 8],
    lambda_uv: f64,
    lambda_ir: f64,
    t_range_c: [f64; 2],
    rho_range: [f64; 2],
    lambda_range_um: [f64; 2],
}

/// Directory holding the water data file, resolved from the crate manifest location.
pub fn default_data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/liquid")
}

impl WaterIor {
    /// Loads `water_r97.toml` from the repository data directory.
    ///
    /// Terms: PH-08-038
    pub fn load() -> Result<Self, WaterError> {
        Self::load_from(&default_data_dir().join("water_r97.toml"))
    }

    /// Loads the formulation from the given TOML file.
    ///
    /// Terms: PH-08-038
    pub fn load_from(path: &Path) -> Result<Self, WaterError> {
        let text = fs::read_to_string(path)?;
        Self::from_toml_str(&text)
    }

    /// Parses the formulation from TOML text.
    ///
    /// Terms: PH-08-038
    pub fn from_toml_str(text: &str) -> Result<Self, WaterError> {
        let file: WaterFile = toml::from_str(text)?;
        Ok(Self {
            name: file.name,
            t_star_k: file.constants.t_star_k,
            rho_star: file.constants.rho_star_kg_m3,
            lambda_star_um: file.constants.lambda_star_um,
            a: file.formulation.a,
            lambda_uv: file.formulation.lambda_uv,
            lambda_ir: file.formulation.lambda_ir,
            t_range_c: file.range.temperature_c,
            rho_range: file.range.density_kg_m3,
            lambda_range_um: file.range.wavelength_um,
        })
    }

    /// Name of the formulation as given in the data file.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Real refractive index `n` (dimensionless) at the given wavelength,
    /// temperature (ITS-90) and mass density.
    ///
    /// The release's Eq. 1 is `(n^2 - 1)/(n^2 + 2) / rho = F`, with `rho` in units
    /// of 1000 kg m^-3. It is solved for `n` in closed form, `n^2 = (1 + 2y)/(1 - y)`
    /// with `y = rho F`, so `rho = 0` gives `n = 1`.
    ///
    /// Returns `Err(WaterError::OutOfRange)` outside the endorsed range
    /// (-12 to 500 C, 0 to 1060 kg m^-3, 0.2 to 1.1 um).
    ///
    /// Terms: PH-08-038
    pub fn refractive_index(
        &self,
        lambda: Length<f64>,
        temperature: Temperature<f64>,
        density: Density<f64>,
    ) -> Result<f64, WaterError> {
        let lambda_um = lambda.value() * 1.0e6;
        let t_c = temperature.value() - self.t_star_k;
        let rho = density.value();
        check("temperature", t_c, "C", self.t_range_c)?;
        check("density", rho, "kg/m^3", self.rho_range)?;
        check("wavelength", lambda_um, "um", self.lambda_range_um)?;

        let tr = temperature.value() / self.t_star_k;
        let rr = rho / self.rho_star;
        let lr = lambda_um / self.lambda_star_um;
        let l2 = lr * lr;
        let [a0, a1, a2, a3, a4, a5, a6, a7] = self.a;
        let uv2 = self.lambda_uv * self.lambda_uv;
        let ir2 = self.lambda_ir * self.lambda_ir;
        let f = a0
            + a1 * rr
            + a2 * tr
            + a3 * l2 * tr
            + a4 / l2
            + a5 / (l2 - uv2)
            + a6 / (l2 - ir2)
            + a7 * rr * rr;
        let y = rr * f;
        Ok(((1.0 + 2.0 * y) / (1.0 - y)).sqrt())
    }
}

fn check(
    quantity: &'static str,
    value: f64,
    unit: &'static str,
    [min, max]: [f64; 2],
) -> Result<(), WaterError> {
    if (min - RANGE_SLACK..=max + RANGE_SLACK).contains(&value) {
        Ok(())
    } else {
        Err(WaterError::OutOfRange {
            quantity,
            value,
            unit,
            min,
            max,
        })
    }
}
