//! Diffusional (vapour) growth of a droplet.
//!
//! For a droplet of radius r in air at temperature T and pressure p, with the vapour
//! pressure at the droplet surface equal to S_eq · e_s(T):
//!
//! r · dr/dt = (S − S_eq) / (F_k + F_d)
//! F_k = (ρ_w L_v / (K T)) (L_v / (R_v T) − 1)          (heat conduction)
//! F_d = ρ_w R_v T / (e_s(T) D)                          (vapour diffusion)
//!
//! Pruppacher & Klett 1997, Microphysics of Clouds and Precipitation, 2nd ed. (unverified
//! against the text). With S_eq = 1 (no curvature or solute term) this gives
//! r² = r_0² + 2 (S − 1) t / F, the card law for PH-09-015 (T1).
//!
//! The vapour diffusivity D(T, p) = 2.11 × 10⁻⁵ (T/273.15)^1.94 (101325/p) m² s⁻¹ is the
//! Hall & Pruppacher (1976) form (unverified against the text).
//!
//! Terms: PH-09-015

use echo_core::units::{Dim, Dimensionless, Length, Pressure, Quantity, Temperature, Velocity};
use typenum::consts::{N2, P1, Z0};

use super::CloudConstants;
use super::CloudError;
use super::constants::DiffusivityCoefficient;

/// Growth resistance F (s m⁻²).
pub type GrowthResistance = Quantity<Dim<N2, Z0, P1, Z0, Z0, Z0, Z0>>;

/// Kinetic and diffusive resistances of the growth law.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResistanceTerms {
    /// Heat-conduction term F_k.
    pub kinetic: GrowthResistance,
    /// Vapour-diffusion term F_d.
    pub diffusive: GrowthResistance,
}

impl ResistanceTerms {
    /// F_k + F_d.
    #[must_use]
    pub fn total(&self) -> GrowthResistance {
        GrowthResistance::new(self.kinetic.value() + self.diffusive.value())
    }
}

/// Vapour diffusivity D(T, p) in air (m² s⁻¹).
///
/// Terms: PH-09-015
#[must_use]
pub fn vapor_diffusivity(temperature: Temperature, pressure: Pressure) -> DiffusivityCoefficient {
    let t = temperature.value();
    let p = pressure.value();
    DiffusivityCoefficient::new(2.11e-5 * (t / 273.15).powf(1.94) * (101_325.0 / p))
}

/// Growth resistances F_k and F_d.
///
/// `saturation_vapor_pressure` is e_s(T) over liquid water; the caller supplies it so
/// that the formula used can be changed (Murphy & Koop 2005 is the intended choice).
///
/// # Errors
/// Returns [`CloudError::NonPositive`] when T, p or e_s is not positive.
///
/// Terms: PH-09-015
pub fn resistance_terms(
    constants: &CloudConstants,
    temperature: Temperature,
    pressure: Pressure,
    saturation_vapor_pressure: Pressure,
) -> Result<ResistanceTerms, CloudError> {
    let t = temperature.value();
    if super::not_positive(t) {
        return Err(CloudError::NonPositive {
            quantity: "temperature",
        });
    }
    if super::not_positive(pressure.value()) {
        return Err(CloudError::NonPositive {
            quantity: "pressure",
        });
    }
    let es = saturation_vapor_pressure.value();
    if super::not_positive(es) {
        return Err(CloudError::NonPositive {
            quantity: "saturation vapour pressure",
        });
    }
    let rho_w = constants.liquid_density.value();
    let l = constants.latent_heat.value();
    let k = constants.air_thermal_conductivity.value();
    let rv = constants.vapor_gas_constant().value();
    let d = vapor_diffusivity(temperature, pressure).value();
    let kinetic = rho_w * l / (k * t) * (l / (rv * t) - 1.0);
    let diffusive = rho_w * rv * t / (es * d);
    Ok(ResistanceTerms {
        kinetic: GrowthResistance::new(kinetic),
        diffusive: GrowthResistance::new(diffusive),
    })
}

/// Radius rate dr/dt = (S − S_eq) / (r F).
///
/// `saturation` is the ambient saturation ratio S, `equilibrium` the droplet's
/// equilibrium saturation ratio (1 for the pure diffusional law).
///
/// Terms: PH-09-015
#[must_use]
pub fn radius_rate(
    resistance: GrowthResistance,
    radius: Length,
    saturation: Dimensionless,
    equilibrium: Dimensionless,
) -> Velocity {
    Velocity::new(
        (saturation.value() - equilibrium.value()) / (radius.value() * resistance.value()),
    )
}
