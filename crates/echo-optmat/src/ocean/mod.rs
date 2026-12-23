//! Wind-roughened sea surface: slope statistics and specular glint (reference implementation).
//!
//! 担当分野: §8 光学（材料側）、海面の反射（`docs/01_architecture.md` §11）。
//! Scope in this version: the Cox & Munk (1954) clean-sea slope fit, the anisotropic Gaussian
//! slope density, Smith's masking term, and the Fresnel-based glint BRDF as a Mueller matrix.
//! Not included (open items, see `data/optics/ocean/README.md`): underwater upwelling and
//! the foam fraction, both awaiting a checked source; biological optics (`not_modelled`).
//!
//! Terms: (none in coverage yet; the coverage table has no row for the sea-surface glint)

pub mod reflection;
pub mod shadowing;
pub mod slopes;
pub mod water_body;
pub mod water_scattering;

use core::f64::consts::PI;

use echo_core::units::{Density, Length, Temperature};

use crate::fresnel::ComplexIor;
use crate::transparent::{OpticsError, WaterError, WaterIor, WaterOptics};

pub use reflection::{SeaMueller, SeaSurface, ShadowingMode};
pub use shadowing::{erf, erfc, smith_lambda};
pub use slopes::{CoxMunkFit, GaussianSlopes, SlopeError, SlopeVariance};

/// Errors from [`water_ior`].
#[derive(Debug)]
pub enum OceanError {
    /// The refractive-index formula failed (state outside its range).
    Water(WaterError),
    /// The absorption table failed.
    Optics(OpticsError),
}

impl From<WaterError> for OceanError {
    fn from(e: WaterError) -> Self {
        OceanError::Water(e)
    }
}

impl From<OpticsError> for OceanError {
    fn from(e: OpticsError) -> Self {
        OceanError::Optics(e)
    }
}

/// Complex index of liquid water `n + ik` at the given wavelength and state.
///
/// `n` is the IAPWS R9-97 formula (`data/optics/liquid/water_r97.toml`); `k = α λ / (4π)` from
/// the Segelstein (1981) absorption table (`data/optics/liquid/water_segelstein.csv`, 25 °C,
/// see its README for the temperature caveat).
///
/// Terms: PH-08-038, PH-08-010
pub fn water_ior(
    lambda: Length<f64>,
    temperature: Temperature<f64>,
    density: Density<f64>,
) -> Result<ComplexIor, OceanError> {
    let ior = WaterIor::load()?;
    let optics = WaterOptics::load()?;
    let n = ior.refractive_index(lambda, temperature, density)?;
    let constants = optics.optical_constants_at(lambda, temperature, density)?;
    let k = constants.absorption.value() * lambda.value() / (4.0 * PI);
    Ok(ComplexIor::new(n, k))
}
