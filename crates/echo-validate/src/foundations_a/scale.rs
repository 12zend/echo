//! Knudsen number from the kinetic-theory mean free path of air.
//!
//! Terms: PH-01-029

use echo_core::units::{Length, Pressure, Temperature};

use super::FoundationsError;

/// Boltzmann constant k_B in J K^-1 (exact, SI 2019; BIPM SI Brochure 9th ed.).
const K_B: f64 = 1.380_649e-23;
/// Effective collision diameter of an air molecule in m (~3.7e-10 m, textbook value,
/// not checked against a primary source).
const AIR_MOLECULE_DIAMETER_M: f64 = 3.7e-10;
/// Knudsen number below which the continuum approximation is usually acceptable.
const CONTINUUM_LIMIT: f64 = 0.01;
/// Knudsen number below which slip flow is still treated as nearly continuous.
const SLIP_LIMIT: f64 = 0.1;
/// Knudsen number above which the flow is usually free molecular.
const FREE_MOLECULAR_LIMIT: f64 = 10.0;

/// Flow regime selected by the Knudsen number.
///
/// Terms: PH-01-029
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowRegime {
    /// `Kn < 0.01`: continuum approximation.
    ///
    /// Terms: PH-01-029
    Continuum,
    /// `0.01 <= Kn < 0.1`: slip regime.
    ///
    /// Terms: PH-01-029
    Slip,
    /// `0.1 <= Kn < 10`: transition regime.
    ///
    /// Terms: PH-01-029
    Transition,
    /// `Kn >= 10`: free molecular flow.
    ///
    /// Terms: PH-01-029
    FreeMolecular,
}

/// Result of a scale comparison for air at `(temperature, pressure)` and length `length`.
///
/// Terms: PH-01-029
#[derive(Debug, Clone, PartialEq)]
pub struct ScaleState {
    /// Mean free path `k_B T / (sqrt(2) pi d^2 p)` (m).
    pub mean_free_path: Length,
    /// Knudsen number `mean_free_path / length` (dimensionless).
    pub knudsen: f64,
    /// Regime selected from `knudsen`.
    pub regime: FlowRegime,
}

/// Computes the air mean free path from kinetic theory and the resulting Knudsen number.
///
/// Terms: PH-01-029
pub fn knudsen_state(
    temperature: Temperature,
    pressure: Pressure,
    length: Length,
) -> Result<ScaleState, FoundationsError> {
    let t = temperature.value();
    let p = pressure.value();
    let l = length.value();
    if !(t.is_finite() && t > 0.0 && p.is_finite() && p > 0.0 && l.is_finite() && l > 0.0) {
        return Err(FoundationsError::new(
            "temperature, pressure and length must be positive",
        ));
    }
    let d = AIR_MOLECULE_DIAMETER_M;
    let mean_free_path = K_B * t / (core::f64::consts::SQRT_2 * core::f64::consts::PI * d * d * p);
    let knudsen = mean_free_path / l;
    let regime = if knudsen < CONTINUUM_LIMIT {
        FlowRegime::Continuum
    } else if knudsen < SLIP_LIMIT {
        FlowRegime::Slip
    } else if knudsen < FREE_MOLECULAR_LIMIT {
        FlowRegime::Transition
    } else {
        FlowRegime::FreeMolecular
    };
    Ok(ScaleState {
        mean_free_path: Length::new(mean_free_path),
        knudsen,
        regime,
    })
}
