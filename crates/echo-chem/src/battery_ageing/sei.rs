//! Solid-electrolyte interphase (SEI) growth on the negative electrode (PH-24-004).
//!
//! Sign convention (PH-24-001): the electrode reaction current density `i` is positive for
//! oxidation; the side reaction of solvent reduction has `j_s < 0`. The growth of the film
//! obeys mass conservation
//!
//! ```text
//! d(delta)/dt = -(M_SEI / (n F rho_SEI)) j_s,          (5)
//! j_s = -i_0,s exp(-alpha_c,s F (E_neg - E_SEI) / (R T))
//! ```
//!
//! with `delta` the film thickness (m), `M_SEI` its molar mass (kg mol⁻¹), `rho_SEI` its
//! density (kg m⁻³) and `E_SEI` the reduction potential of the electrolyte. When
//! `E_neg` is above `E_SEI` the exponential is tiny and growth stops.
//!
//! Diffusivity-limited growth through the film (Peled-type, T2): with a reactant flux
//! `D_s c_s / delta` into the electrode, the thickness obeys
//! `d(delta)/dt = (M_SEI / rho_SEI) D_s c_s / delta`, whose solution is
//! `delta(t) = sqrt(delta_0^2 + 2 (M_SEI / rho_SEI) D_s c_s t)`.
//!
//! Sources: formula (5) and the T2 form are taken from card PH-24-004 (the card marks the
//! material constants as unverified). Faraday constant from `echo-chem::electrochemistry`.
//!
//! Terms: PH-24-004

use super::{
    BatteryError, BatteryResult, Concentration, Conductivity, CurrentDensity, Density, Diffusivity,
    Length, MolarMass, ResistanceArea, Temperature, Time, Velocity, Voltage, non_empty_electrons,
    non_negative, positive,
};
use crate::electrochemistry::constants::{FARADAY, GAS_CONSTANT};
use crate::electrochemistry::units::SurfaceChargeDensity;

/// Cathodic (reduction) side-reaction current density `j_s` (A m⁻², negative when reducing).
///
/// `j_s = -i_0 exp(-alpha_c n F (E_neg - E_SEI) / (R T))`. The value is negative when
/// `E_neg < E_SEI` and nearly zero when `E_neg` is above the reduction potential.
///
/// # Errors
///
/// `InvalidInput` for a non-positive exchange current density or temperature, a
/// transfer coefficient outside `(0, 1)`, a zero electron count, or non-finite potentials.
///
/// Terms: PH-24-004
pub fn side_reaction_current(
    exchange_current: CurrentDensity,
    alpha_c: f64,
    electrons: u32,
    temperature: Temperature,
    electrode_potential: Voltage,
    reduction_potential: Voltage,
) -> BatteryResult<CurrentDensity> {
    let i0 = positive(
        exchange_current.value(),
        "exchange current density must be > 0",
    )?;
    let t = positive(temperature.value(), "temperature must be > 0")?;
    let n = non_empty_electrons(electrons)?;
    if !(alpha_c.is_finite() && alpha_c > 0.0 && alpha_c < 1.0) {
        return Err(BatteryError::InvalidInput(
            "cathodic transfer coefficient must lie in (0, 1)",
        ));
    }
    if !(electrode_potential.value().is_finite() && reduction_potential.value().is_finite()) {
        return Err(BatteryError::InvalidInput("potentials must be finite"));
    }
    let drop = electrode_potential.value() - reduction_potential.value();
    let exponent = -alpha_c * n * FARADAY.value() * drop / (GAS_CONSTANT.value() * t);
    Ok(CurrentDensity::new(-i0 * exponent.exp()))
}

/// Film growth rate `d(delta)/dt = -(M / (n F rho)) j_s` (m s⁻¹).
///
/// A negative `j_s` (reduction) gives a positive growth rate.
///
/// # Errors
///
/// `InvalidInput` for a non-positive molar mass or density, a zero electron count, or a
/// non-finite current density.
///
/// Terms: PH-24-004
pub fn thickness_rate(
    side_current: CurrentDensity,
    molar_mass: MolarMass,
    density: Density,
    electrons: u32,
) -> BatteryResult<Velocity> {
    let m = positive(molar_mass.value(), "molar mass must be > 0")?;
    let rho = positive(density.value(), "density must be > 0")?;
    let n = non_empty_electrons(electrons)?;
    if !side_current.value().is_finite() {
        return Err(BatteryError::InvalidInput("current density must be finite"));
    }
    Ok(Velocity::new(
        -m * side_current.value() / (n * FARADAY.value() * rho),
    ))
}

/// Film thickness under a constant growth rate, `delta = rate * t` (m).
///
/// # Errors
///
/// `InvalidInput` for a negative rate or time.
///
/// Terms: PH-24-004
pub fn thickness_from_rate(rate: Velocity, duration: Time) -> BatteryResult<Length> {
    let r = non_negative(rate.value(), "growth rate must be >= 0")?;
    let t = non_negative(duration.value(), "time must be >= 0")?;
    Ok(Length::new(r * t))
}

/// Charge consumed per unit area by film growth, `q = n F rho delta / M` (C m⁻²).
///
/// `delta` is the film thickness, `molar_mass` and `density` its material values.
///
/// # Errors
///
/// `InvalidInput` for a negative thickness, non-positive molar mass or density, or a zero
/// electron count.
///
/// Terms: PH-24-004
pub fn film_charge_per_area(
    thickness: Length,
    molar_mass: MolarMass,
    density: Density,
    electrons: u32,
) -> BatteryResult<SurfaceChargeDensity> {
    let d = non_negative(thickness.value(), "thickness must be >= 0")?;
    let m = positive(molar_mass.value(), "molar mass must be > 0")?;
    let rho = positive(density.value(), "density must be > 0")?;
    let n = non_empty_electrons(electrons)?;
    Ok(SurfaceChargeDensity::new(n * FARADAY.value() * rho * d / m))
}

/// Diffusion-limited film thickness `delta(t) = sqrt(delta_0^2 + 2 (M/rho) D c t)` (m).
///
/// # Errors
///
/// `InvalidInput` for a negative initial thickness or time, or non-positive molar mass,
/// density, diffusivity or concentration.
///
/// Terms: PH-24-004
pub fn diffusion_limited_thickness(
    initial_thickness: Length,
    molar_mass: MolarMass,
    density: Density,
    diffusivity: Diffusivity,
    concentration: Concentration,
    duration: Time,
) -> BatteryResult<Length> {
    let d0 = non_negative(initial_thickness.value(), "initial thickness must be >= 0")?;
    let t = non_negative(duration.value(), "time must be >= 0")?;
    let m = positive(molar_mass.value(), "molar mass must be > 0")?;
    let rho = positive(density.value(), "density must be > 0")?;
    let d = positive(diffusivity.value(), "diffusivity must be > 0")?;
    let c = positive(concentration.value(), "concentration must be > 0")?;
    Ok(Length::new((d0 * d0 + 2.0 * (m / rho) * d * c * t).sqrt()))
}

/// Growth rate of the diffusion-limited film at thickness `delta`, `(M/rho) D c / delta`
/// (m s⁻¹).
///
/// # Errors
///
/// `InvalidInput` for a non-positive thickness or material values, or a negative
/// concentration.
///
/// Terms: PH-24-004
pub fn diffusion_limited_rate(
    thickness: Length,
    molar_mass: MolarMass,
    density: Density,
    diffusivity: Diffusivity,
    concentration: Concentration,
) -> BatteryResult<Velocity> {
    let d = positive(thickness.value(), "thickness must be > 0")?;
    let m = positive(molar_mass.value(), "molar mass must be > 0")?;
    let rho = positive(density.value(), "density must be > 0")?;
    let diff = positive(diffusivity.value(), "diffusivity must be > 0")?;
    let c = non_negative(concentration.value(), "concentration must be >= 0")?;
    Ok(Velocity::new((m / rho) * diff * c / d))
}

/// Area-specific resistance of the film `R_SEI = delta / (sigma * resistance_scale)` (Ω m²).
///
/// `resistance_scale` is the counterfactual multiplier of the film resistance (1 is reality).
///
/// # Errors
///
/// `InvalidInput` for a negative thickness, a non-positive conductivity or resistance scale.
///
/// Terms: PH-24-004
pub fn film_resistance(
    thickness: Length,
    conductivity: Conductivity,
    resistance_scale: f64,
) -> BatteryResult<ResistanceArea> {
    let d = non_negative(thickness.value(), "thickness must be >= 0")?;
    let sigma = positive(conductivity.value(), "conductivity must be > 0")?;
    let scale = positive(resistance_scale, "resistance scale must be > 0")?;
    Ok(ResistanceArea::new(d / (sigma * scale)))
}

/// Checks that the electrode potential is below the reduction potential, i.e. the side
/// reaction is favourable (`E_neg < E_SEI`).
///
/// # Errors
///
/// `InvalidInput` for non-finite potentials.
///
/// Terms: PH-24-004
pub fn reduction_is_favourable(
    electrode_potential: Voltage,
    reduction_potential: Voltage,
) -> BatteryResult<bool> {
    if !(electrode_potential.value().is_finite() && reduction_potential.value().is_finite()) {
        return Err(BatteryError::InvalidInput("potentials must be finite"));
    }
    Ok(electrode_potential.value() < reduction_potential.value())
}
