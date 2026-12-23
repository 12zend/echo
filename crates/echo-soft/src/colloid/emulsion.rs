//! Emulsion droplet size and capillary pressure (PH-23-006).
//!
//! Terms: PH-23-006

use echo_core::units::{Density, Length, Pressure};

use super::{ColloidResult, SpecificPower, SurfaceTension, require_positive};

/// Maximum stable droplet diameter in an isotropic turbulent field
/// (Kolmogorov–Hinze):
///
/// `d_max = C_KH (γ / ρ_c)^{3/5} ε^{-2/5}`,
///
/// with interfacial tension `γ` (N m^-1), continuous-phase density `ρ_c`
/// (kg m^-3), specific energy dissipation `ε` (W kg^-1) and coefficient
/// `C_KH` (≈ 0.725 in Hinze 1955, AIChE J. 1, 289; coefficient and source text
/// not checked, unverified). Valid for inertial-range breakup of dilute
/// emulsions (Kolmogorov length smaller than the droplet).
///
/// Terms: PH-23-006
pub fn kolmogorov_hinze_max_diameter(
    interfacial_tension: SurfaceTension,
    continuous_density: Density,
    energy_dissipation: SpecificPower,
    c_kh: f64,
) -> ColloidResult<Length> {
    let gamma = require_positive(interfacial_tension.value(), "interfacial tension")?;
    let rho = require_positive(continuous_density.value(), "continuous phase density")?;
    let epsilon = require_positive(energy_dissipation.value(), "energy dissipation rate")?;
    let coefficient = require_positive(c_kh, "Kolmogorov-Hinze coefficient")?;
    let diameter = coefficient * (gamma / rho).powf(0.6) * epsilon.powf(-0.4);
    Ok(Length::new(diameter))
}

/// Laplace pressure difference across a spherical droplet interface:
/// `ΔP = 2 γ / r`.
///
/// Terms: PH-23-006
pub fn laplace_pressure(
    interfacial_tension: SurfaceTension,
    radius: Length,
) -> ColloidResult<Pressure> {
    let gamma = require_positive(interfacial_tension.value(), "interfacial tension")?;
    let r = require_positive(radius.value(), "droplet radius")?;
    Ok(Pressure::new(2.0 * gamma / r))
}
