//! Growth of a rust layer when oxygen transport through the layer limits the corrosion
//! current (PH-27-017, PH-11-028).
//!
//! Model (1D, quasi-steady film of thickness `x`):
//! - Let `i_r` be the corrosion current the metal surface would carry alone (reaction
//!   limited, `i = i_r c_int / c_b` with `c_int` the oxygen at the metal).
//! - Oxygen crosses the layer by diffusion, `D (c_b − c_int) / x = i / (z F)`. In series
//!   the two resistances give `1 / i = 1 / i_r + x / (z F D c_b)`, so
//!   `i(x) = i_r / (1 + β x)` with `β = i_r / (z F D c_b)` (m⁻¹).
//! - The metal consumed per unit time gives the rust growth through the
//!   Pilling–Bedworth ratio (PBR): `dx/dt = PBR · i M / (z F ρ) = k_r / (1 + β x)`
//!   with `k_r = PBR · i_r M / (z F ρ)` (m s⁻¹).
//!
//! Closed form with `x(0) = 0`: `x(t) = (sqrt(1 + 2 β k_r t) − 1) / β`.
//! - Early (reaction-limited, `β x ≪ 1`): `x ≈ k_r t`.
//! - Late (diffusion-limited, `β x ≫ 1`): `x ≈ sqrt(2 k_r t / β)`, that is `x ∝ √t`.
//!
//! The PBR of iron is about 2 (value unverified), so it is passed in as an argument.
//!
//! Terms: PH-27-017, PH-11-028

use echo_core::units::Dimensionless;

use super::constants::FARADAY;
use super::units::{
    Concentration, CurrentDensity, Density, Diffusivity, Length, MolarMass, Time, Velocity,
};
use super::{AgeingError, AgeingResult, non_negative, positive};

/// Transport coefficient `β = i_r / (z F D c_b)` (m⁻¹).
///
/// Terms: PH-11-028
///
/// # Errors
/// `InvalidInput` for a negative reaction current, a non-positive `D` or `c_b`, or `z = 0`.
pub fn transport_coefficient(
    reaction_current: CurrentDensity,
    diffusivity: Diffusivity,
    bulk_oxygen: Concentration,
    electrons: u32,
) -> AgeingResult<f64> {
    let ir = non_negative(reaction_current.value(), "reaction current must be >= 0")?;
    let d = positive(diffusivity.value(), "diffusivity must be > 0")?;
    let c = positive(bulk_oxygen.value(), "bulk oxygen must be > 0")?;
    let z = electron_count(electrons)?;
    Ok(ir / (f64::from(z) * FARADAY.value() * d * c))
}

/// Corrosion current through a rust layer of thickness `x`, `i = i_r / (1 + β x)` (A m⁻²).
///
/// Terms: PH-27-017, PH-11-028
///
/// # Errors
/// See [`transport_coefficient`]; also `InvalidInput` for a negative thickness.
pub fn corrosion_current(
    reaction_current: CurrentDensity,
    thickness: Length,
    diffusivity: Diffusivity,
    bulk_oxygen: Concentration,
    electrons: u32,
) -> AgeingResult<CurrentDensity> {
    let x = non_negative(thickness.value(), "thickness must be >= 0")?;
    let beta = transport_coefficient(reaction_current, diffusivity, bulk_oxygen, electrons)?;
    let ir = reaction_current.value();
    Ok(CurrentDensity::new(ir / (1.0 + beta * x)))
}

/// Reaction-limited growth rate `k_r = PBR · i_r M / (z F ρ)` (m s⁻¹).
///
/// Terms: PH-27-017, PH-11-028
///
/// # Errors
/// `InvalidInput` for a negative reaction current, or a non-positive PBR, molar mass or
/// density, or `z = 0`.
pub fn reaction_limited_growth_rate(
    reaction_current: CurrentDensity,
    pilling_bedworth_ratio: Dimensionless,
    molar_mass: MolarMass,
    density: Density,
    electrons: u32,
) -> AgeingResult<Velocity> {
    let ir = non_negative(reaction_current.value(), "reaction current must be >= 0")?;
    let pbr = positive(
        pilling_bedworth_ratio.value(),
        "Pilling–Bedworth ratio must be > 0",
    )?;
    let m = positive(molar_mass.value(), "molar mass must be > 0")?;
    let rho = positive(density.value(), "density must be > 0")?;
    let z = electron_count(electrons)?;
    Ok(Velocity::new(
        pbr * ir * m / (f64::from(z) * FARADAY.value() * rho),
    ))
}

/// Rust thickness after time `t` from the closed form
/// `x = (sqrt(1 + 2 β k_r t) − 1) / β = 2 k_r t / (1 + sqrt(1 + 2 β k_r t))`.
///
/// The second form is stable for small `β` (and gives `x = 0` when `i_r = 0`).
///
/// Terms: PH-27-017, PH-11-028
///
/// # Errors
/// Any error of [`transport_coefficient`] or [`reaction_limited_growth_rate`], and
/// `InvalidInput` for a negative time.
// The eight inputs are the physical parameters of the closed form, kept explicit for
// callers and their units; bundling them would hide the dimensions at the call site.
#[allow(clippy::too_many_arguments)]
pub fn rust_thickness(
    reaction_current: CurrentDensity,
    pilling_bedworth_ratio: Dimensionless,
    molar_mass: MolarMass,
    density: Density,
    diffusivity: Diffusivity,
    bulk_oxygen: Concentration,
    electrons: u32,
    duration: Time,
) -> AgeingResult<Length> {
    let kr = reaction_limited_growth_rate(
        reaction_current,
        pilling_bedworth_ratio,
        molar_mass,
        density,
        electrons,
    )?
    .value();
    let beta = transport_coefficient(reaction_current, diffusivity, bulk_oxygen, electrons)?;
    let t = non_negative(duration.value(), "duration must be >= 0")?;
    Ok(Length::new(
        2.0 * kr * t / (1.0 + (1.0 + 2.0 * beta * kr * t).sqrt()),
    ))
}

/// Checks an electron count (must be at least 1).
///
/// Terms: PH-11-028
///
/// # Errors
/// `InvalidInput` if `z = 0`.
pub fn electron_count(z: u32) -> AgeingResult<u32> {
    if z == 0 {
        Err(AgeingError::InvalidInput("electron count must be >= 1"))
    } else {
        Ok(z)
    }
}
