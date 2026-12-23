//! Shared parameters of the aeolian transport and bed-evolution model.
//!
//! Terms: PH-13-031, PH-13-032

use echo_core::units::{Density, Dimensionless, Length, Velocity};

use super::AeolianError;
use super::flux::{BagnoldParams, MassFlux, bagnold_flux_unchecked};

/// Parameters of the coupled saltation/bed model.
///
/// All quantities are explicit fields; the caller supplies them (tests write
/// representative values in place, as required by the wave rules). Sources:
///
/// - Bagnold flux and threshold: Bagnold (1941), see [`BagnoldParams`].
/// - Linear-theory relief speed-up `α_r`: potential flow over gentle relief has
///   dimensionless response of order one; the empirical boundary-layer value is
///   unverified and supplied by the caller.
/// - Windward-slope response `α_s`: sharp-crest / lee-shadow slope dependence
///   of the saturated flux (Sharp 1963; Sørensen 2004; values unverified),
///   supplied by the caller.
/// - Saturation length `L`: length over which the flux relaxes to the local
///   saturated value, `q + L ∂q/∂x = q_sat(u*)`.
/// - Bed bulk density `ρ_b`: dry bulk density of the sand layer, e.g.
///   `(1 − φ) ρ_s` ≈ 1590 kg m⁻³ for `φ = 0.4`, `ρ_s = 2650 kg m⁻³` (unverified
///   card values).
///
/// Terms: PH-13-031, PH-13-032
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AeolianModel {
    /// Bagnold saturated-flux parameters, including the threshold velocity.
    pub bagnold: BagnoldParams,
    /// Reference friction velocity `u*_0` over a flat bed (m s⁻¹).
    pub wind_u_star: Velocity,
    /// Dimensionless linear-theory relief speed-up coefficient `α_r`.
    pub relief_response: Dimensionless,
    /// Dimensionless windward-slope response coefficient `α_s`.
    pub slope_response: Dimensionless,
    /// Saturation length `L` of the flux relaxation (m).
    pub saturation_length: Length,
    /// Bulk density `ρ_b` of the sand bed (kg m⁻³).
    pub bed_density: Density,
}

impl AeolianModel {
    /// Validates all parameters for finiteness and physical range.
    ///
    /// The saturation length must be strictly positive and the reference
    /// friction velocity non-negative. `α_r = α_s = 0` is allowed (no wind
    /// perturbation: a flat bed then remains flat).
    ///
    /// Terms: PH-13-031, PH-13-032
    pub fn validate(&self) -> Result<(), AeolianError> {
        self.bagnold.validate()?;
        let u0 = self.wind_u_star.value();
        let ar = self.relief_response.into_scalar();
        let a_s = self.slope_response.into_scalar();
        let lag = self.saturation_length.value();
        let rho_b = self.bed_density.value();
        if !(u0.is_finite()
            && ar.is_finite()
            && a_s.is_finite()
            && lag.is_finite()
            && rho_b.is_finite())
        {
            return Err(AeolianError::InvalidParameter(
                "model parameter must be finite",
            ));
        }
        if u0 < 0.0 || lag <= 0.0 || rho_b <= 0.0 {
            return Err(AeolianError::InvalidParameter(
                "wind_u_star >= 0, saturation_length > 0 and bed_density > 0 are required",
            ));
        }
        Ok(())
    }

    /// Saturated Bagnold flux at the reference friction velocity over flat sand.
    ///
    /// Terms: PH-13-031
    pub fn reference_saturated_flux(&self) -> Result<MassFlux, AeolianError> {
        self.validate()?;
        Ok(MassFlux::new(bagnold_flux_unchecked(
            self.wind_u_star.value(),
            &self.bagnold,
        )))
    }
}
