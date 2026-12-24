//! Dielectric loss (Debye relaxation) and dielectric heating.
//!
//! Complex permittivity with the electrical-engineering convention `ε = ε' − jε''`
//! and `e^{jωt}`:
//!
//! - `ε_r(ω) = ε∞ + (ε_s − ε∞)/(1 + jωτ)`,
//! - `ε' = ε∞ + (ε_s − ε∞)/(1 + ω²τ²)`, `ε'' = (ε_s − ε∞) ωτ/(1 + ω²τ²)`.
//!
//! Limits: `ε' → ε_s` as `ω → 0`, `ε' → ε∞` as `ω → ∞`, and the maximum loss
//! `ε''_max = (ε_s − ε∞)/2` at `ωτ = 1`.
//!
//! Time-averaged heating of a dielectric in a field of rms amplitude `E_rms`:
//! `p = ω ε₀ ε'' E_rms²` (W m⁻³). With peak amplitude `E₀`, `p = ½ ω ε₀ ε'' E₀²`.
//!
//! Constants: `ε₀` from `crate::plasma::constants` (CODATA 2022). Material
//! values (`ε_s`, `ε∞`, `τ`, `ε''`) come from the caller, for example from `data/materials/`.
//!
//! Terms: PH-07-028, PH-07-037

use core::f64::consts::PI;

use echo_core::units::{Frequency, Time};

use super::{CircuitError, ElectricField, PowerDensity};
use crate::plasma::constants::EPSILON_0;

/// Complex relative permittivity `ε' − jε''` (dimensionless).
///
/// Terms: PH-07-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelativePermittivity {
    /// Real part `ε'`.
    pub real: f64,
    /// Loss factor `ε''` (≥ 0 for a passive medium).
    pub loss: f64,
}

impl RelativePermittivity {
    /// Loss tangent `tan δ = ε''/ε'`.
    ///
    /// Terms: PH-07-028
    #[must_use]
    pub fn loss_tangent(self) -> f64 {
        self.loss / self.real
    }
}

/// Debye single-relaxation permittivity at angular frequency `ω`.
///
/// Terms: PH-07-028
pub fn debye(
    eps_static: f64,
    eps_inf: f64,
    tau: Time<f64>,
    omega: Frequency<f64>,
) -> Result<RelativePermittivity, CircuitError> {
    let wt = omega.value() * tau.value();
    if !(eps_static >= eps_inf && eps_inf >= 1.0 && eps_static.is_finite()) {
        return Err(CircuitError::InvalidParameter("require ε_s ≥ ε∞ ≥ 1"));
    }
    if !(tau.value() > 0.0 && omega.value() >= 0.0 && wt.is_finite()) {
        return Err(CircuitError::InvalidParameter(
            "τ must be positive and ω non-negative",
        ));
    }
    let denom = 1.0 + wt * wt;
    let step = eps_static - eps_inf;
    Ok(RelativePermittivity {
        real: eps_inf + step / denom,
        loss: step * wt / denom,
    })
}

/// Time-averaged dielectric heating `p = ω ε₀ ε'' E_rms²` (W m⁻³).
///
/// Terms: PH-07-037
pub fn heating_density(
    omega: Frequency<f64>,
    loss_factor: f64,
    e_rms: ElectricField<f64>,
) -> Result<PowerDensity<f64>, CircuitError> {
    let e = e_rms.value();
    if !(loss_factor >= 0.0 && loss_factor.is_finite() && omega.value() > 0.0 && e.is_finite()) {
        return Err(CircuitError::InvalidParameter(
            "loss factor ≥ 0, ω > 0, and a finite field",
        ));
    }
    Ok(PowerDensity::new(
        omega.value() * EPSILON_0 * loss_factor * e * e,
    ))
}

/// Angular frequency `ω = 2πf` for a frequency given in hertz.
///
/// Terms: PH-07-037
#[must_use]
pub fn angular(frequency_hz: f64) -> Frequency<f64> {
    Frequency::new(2.0 * PI * frequency_hz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maximum_loss_is_half_the_relaxation_strength_at_omega_tau_one() {
        let tau = Time::new(1e-11);
        let omega = Frequency::new(1.0 / 1e-11);
        let eps = debye(78.4, 5.2, tau, omega).unwrap();
        assert!((eps.loss - (78.4 - 5.2) / 2.0).abs() < 1e-12);
    }
}
