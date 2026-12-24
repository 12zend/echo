//! Parallel-plate waveguide: cutoff and propagation of the TM_n modes between two
//! perfectly conducting plates.
//!
//! Plates at `y = 0` and `y = b`, with `E_z` along the plates. The TM_n mode has
//! `E_z proportional to sin(n pi y / b)` and the dispersion relation
//! `beta^2 = k^2 - (n pi / b)^2`, with `k = omega / c`. The cutoff is `f_c = n c / (2 b)`.
//! Below cutoff the mode is evanescent with attenuation `alpha^2 = (n pi / b)^2 - k^2`.
//! The formulas are in Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, section 3.3
//! (edition to be confirmed against the book).
//!
//! Terms: PH-07-067, PH-07-023

use echo_core::units::{Frequency, InverseLength, Length};

use super::WaveError;
use crate::plasma::constants::SPEED_OF_LIGHT;

/// Cutoff frequency of the TM_n mode between plates a distance `spacing` apart.
///
/// # Errors
/// Returns [`WaveError::InvalidConfig`] when `n` is zero or the spacing is not positive.
///
/// Terms: PH-07-067
pub fn cutoff_frequency(n: u32, spacing: Length) -> Result<Frequency, WaveError> {
    if n == 0 {
        return Err(WaveError::InvalidConfig(
            "TM_0 between parallel plates is not a mode of this form",
        ));
    }
    let b = spacing.value();
    if b.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return Err(WaveError::InvalidConfig("plate spacing must be positive"));
    }
    Ok(Frequency::new(n as f64 * SPEED_OF_LIGHT / (2.0 * b)))
}

/// A mode at a given frequency: propagating with phase constant `beta`, or evanescent with
/// attenuation `alpha`.
///
/// Terms: PH-07-067
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlateMode {
    /// Above cutoff: propagates with phase constant `beta`.
    Propagating {
        /// Phase constant along the plates.
        beta: InverseLength,
    },
    /// Below cutoff: decays with attenuation `alpha`.
    Evanescent {
        /// Attenuation constant along the plates.
        alpha: InverseLength,
    },
}

/// Mode TM_n at frequency `f` between plates `spacing` apart (continuum, no grid dispersion).
///
/// Terms: PH-07-067
pub fn plate_mode(n: u32, spacing: Length, frequency: Frequency) -> Result<PlateMode, WaveError> {
    let fc = cutoff_frequency(n, spacing)?;
    let k = 2.0 * std::f64::consts::PI * frequency.value() / SPEED_OF_LIGHT;
    let kn = n as f64 * std::f64::consts::PI / spacing.value();
    if frequency.value() > fc.value() {
        Ok(PlateMode::Propagating {
            beta: InverseLength::new((k * k - kn * kn).sqrt()),
        })
    } else {
        Ok(PlateMode::Evanescent {
            alpha: InverseLength::new((kn * kn - k * k).sqrt()),
        })
    }
}
