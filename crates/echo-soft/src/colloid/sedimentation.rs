//! Sedimentation, creaming and sedimentation–diffusion equilibrium of dilute
//! spheres (PH-23-001, PH-23-007).
//!
//! Terms: PH-23-001, PH-23-007

use core::f64::consts::PI;

use echo_core::units::{Acceleration, Density, Dimensionless, Length, Temperature, Velocity};

use super::{
    BOLTZMANN, ColloidError, ColloidResult, Diffusivity, DynamicViscosity, NumberDensity,
    require_finite, require_non_negative, require_positive,
};

/// Stokes velocity of a single sphere, signed along gravity:
/// `v = (2/9) (ρ_dispersed − ρ_continuous) g r² / μ`.
///
/// Positive values mean motion along gravity (settling); negative values mean
/// motion against gravity (creaming). Valid for particle Reynolds number `Re_p ≪ 1`
/// and dilute suspensions. Stokes (1851); source text not checked (unverified).
///
/// Terms: PH-23-001
pub fn stokes_velocity(
    radius: Length,
    density_difference: Density,
    gravity: Acceleration,
    viscosity: DynamicViscosity,
) -> ColloidResult<Velocity> {
    let r = require_positive(radius.value(), "particle radius")?;
    let delta_rho = require_finite(density_difference.value(), "density difference")?;
    let g = require_positive(gravity.value(), "gravity")?;
    let mu = require_positive(viscosity.value(), "viscosity")?;
    Ok(Velocity::new(2.0 / 9.0 * delta_rho * g * r * r / mu))
}

/// Stokes creaming velocity of an oil droplet (positive upward):
/// `v = (2/9) (ρ_continuous − ρ_dispersed) g r² / μ`.
///
/// PH-23-007 uses this form for droplets lighter than the continuous phase.
///
/// Terms: PH-23-007
pub fn stokes_creaming_velocity(
    radius: Length,
    continuous_density: Density,
    dispersed_density: Density,
    gravity: Acceleration,
    viscosity: DynamicViscosity,
) -> ColloidResult<Velocity> {
    let difference = require_finite(
        continuous_density.value() - dispersed_density.value(),
        "density difference",
    )?;
    stokes_velocity(radius, Density::new(difference), gravity, viscosity)
}

/// Stokes–Einstein diffusion coefficient `D = k_B T / (6 π μ r)`.
///
/// Einstein (1905); source text not checked (unverified).
///
/// Terms: PH-23-001
pub fn stokes_einstein_diffusivity(
    radius: Length,
    temperature: Temperature,
    viscosity: DynamicViscosity,
) -> ColloidResult<Diffusivity> {
    let r = require_positive(radius.value(), "particle radius")?;
    let t = require_positive(temperature.value(), "temperature")?;
    let mu = require_positive(viscosity.value(), "viscosity")?;
    Ok(Diffusivity::new(BOLTZMANN * t / (6.0 * PI * mu * r)))
}

/// Richardson–Zaki hindered settling / creaming factor `(1 − φ)^n`.
///
/// Valid for `0 ≤ φ < 1`. The exponent `n` is supplied by the caller (about 4.65
/// in the small-Re limit; Richardson & Zaki 1954, unverified).
///
/// Terms: PH-23-007
pub fn richardson_zaki_factor(
    volume_fraction: Dimensionless,
    exponent: f64,
) -> ColloidResult<Dimensionless> {
    let phi = volume_fraction.value();
    if !phi.is_finite() || !(0.0..1.0).contains(&phi) {
        return Err(ColloidError::OutOfRange {
            quantity: "volume fraction",
            range: "0 <= phi < 1",
        });
    }
    let n = require_non_negative(exponent, "Richardson-Zaki exponent")?;
    Ok(Dimensionless::new((1.0 - phi).powf(n)))
}

/// Hindered velocity `v = v_0 (1 − φ)^n` from the dilute Stokes velocity `v_0`.
///
/// Terms: PH-23-007
pub fn richardson_zaki_velocity(
    dilute_velocity: Velocity,
    volume_fraction: Dimensionless,
    exponent: f64,
) -> ColloidResult<Velocity> {
    let v0 = require_finite(dilute_velocity.value(), "dilute velocity")?;
    let factor = richardson_zaki_factor(volume_fraction, exponent)?;
    Ok(Velocity::new(v0 * factor.value()))
}

/// Barometric / sedimentation–diffusion scale height
/// `H = k_B T / (m_b g)` with buoyant mass `m_b = (4/3) π r³ |Δρ|`.
///
/// The equilibrium number density varies as `n(z) = n_0 exp(−z/H)` with `z`
/// measured upward for a species denser than the continuous phase.
///
/// Terms: PH-23-001
pub fn sedimentation_scale_height(
    radius: Length,
    density_difference: Density,
    gravity: Acceleration,
    temperature: Temperature,
) -> ColloidResult<Length> {
    let r = require_positive(radius.value(), "particle radius")?;
    let delta_rho = require_non_negative(
        density_difference.value().abs(),
        "density difference magnitude",
    )?;
    if delta_rho == 0.0 {
        return Err(ColloidError::InvalidInput {
            quantity: "density difference",
            reason: "must be non-zero for sedimentation equilibrium",
        });
    }
    let g = require_positive(gravity.value(), "gravity")?;
    let t = require_positive(temperature.value(), "temperature")?;
    let buoyant_mass = 4.0 / 3.0 * PI * r * r * r * delta_rho;
    Ok(Length::new(BOLTZMANN * t / (buoyant_mass * g)))
}

/// Exponential sedimentation equilibrium profile `n(z) = n_0 exp(−z/H)`.
///
/// `height` is the distance upward from the reference level and must be
/// non-negative. `scale_height` must be positive.
///
/// Terms: PH-23-001
pub fn sedimentation_equilibrium_number_density(
    reference_density: NumberDensity,
    height: Length,
    scale_height: Length,
) -> ColloidResult<NumberDensity> {
    let n0 = require_non_negative(reference_density.value(), "reference number density")?;
    let z = require_non_negative(height.value(), "height")?;
    let h = require_positive(scale_height.value(), "scale height")?;
    Ok(NumberDensity::new(n0 * (-z / h).exp()))
}
