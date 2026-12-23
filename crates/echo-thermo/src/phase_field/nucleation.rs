//! Classical nucleation theory (CNT) for a spherical or spherical-cap nucleus.
//!
//! Free energy of a sphere of radius `r` in a supersaturated (or undercooled)
//! phase with driving force per unit volume `Δg = k_B T ln S / v_m`:
//!
//! `ΔG(r) = 4π γ r² − (4π/3) r³ Δg`
//!
//! Its maximum gives `r* = 2γ / Δg` and `ΔG* = (16π/3) γ³ / Δg²` (Volmer & Weber 1926,
//! Becker & Döring 1935, Zeldovich 1943). A nucleus on a flat substrate with contact
//! angle θ has the barrier multiplied by `f(θ) = (2 + cos θ)(1 − cos θ)² / 4`
//! (Fletcher 1958; the factor equals the ratio of the cap volume to the full-sphere
//! volume at the same radius, and is 0 at θ = 0 and 1 at θ = π).
//!
//! The rate prefactor `J_0` is not given here. Only the exponential dependence on the
//! barrier is computed. The prefactor belongs to the kinetic model and is passed in.
//!
//! Values are SI, no fitting constants. Physical constants are the SI 2019 exact values:
//! `k_B = 1.380 649 × 10⁻²³ J K⁻¹` (SI Brochure 9th ed., 2019).
//!
//! Terms: PH-06-025, PH-06-023

use typenum::consts::{N2, P1, Z0};

use echo_core::units::Dim;
use echo_core::units::{Dimensionless, Energy, Length, Quantity, Temperature, Volume};

/// Boltzmann constant (SI 2019 exact value), J K⁻¹.
pub const BOLTZMANN: f64 = 1.380_649e-23;

/// Surface (interfacial) energy, J m⁻² (kg s⁻²).
///
/// Terms: PH-06-025
pub type SurfaceEnergy<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Errors from the nucleation formulas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NucleationError {
    /// `ln S` is not positive, so there is no driving force and the barrier is infinite.
    NoDrivingForce,
    /// A physical input (γ, v_m, T) is not strictly positive.
    NonPositiveInput,
    /// Contact angle outside `[0, π]`.
    ContactAngleOutOfRange,
}

/// Driving force per unit volume `Δg = k_B T ln S / v_m` (J m⁻³).
///
/// Terms: PH-06-025
pub fn driving_force(
    molecular_volume: Volume,
    temperature: Temperature,
    ln_saturation: Dimensionless,
) -> Result<f64, NucleationError> {
    let v = molecular_volume.value();
    let t = temperature.value();
    let s = ln_saturation.value();
    if v <= 0.0 || t <= 0.0 {
        return Err(NucleationError::NonPositiveInput);
    }
    if s <= 0.0 {
        return Err(NucleationError::NoDrivingForce);
    }
    Ok(BOLTZMANN * t * s / v)
}

/// Critical radius `r* = 2γ / Δg` (CNT, sphere).
///
/// Terms: PH-06-025
pub fn critical_radius(
    gamma: SurfaceEnergy,
    molecular_volume: Volume,
    temperature: Temperature,
    ln_saturation: Dimensionless,
) -> Result<Length, NucleationError> {
    let g = gamma.value();
    if g <= 0.0 {
        return Err(NucleationError::NonPositiveInput);
    }
    let dg = driving_force(molecular_volume, temperature, ln_saturation)?;
    Ok(Length::new(2.0 * g / dg))
}

/// Homogeneous barrier `ΔG* = (16π/3) γ³ / Δg²` (CNT, sphere).
///
/// Terms: PH-06-025, PH-06-023
pub fn homogeneous_barrier(
    gamma: SurfaceEnergy,
    molecular_volume: Volume,
    temperature: Temperature,
    ln_saturation: Dimensionless,
) -> Result<Energy, NucleationError> {
    let g = gamma.value();
    if g <= 0.0 {
        return Err(NucleationError::NonPositiveInput);
    }
    let dg = driving_force(molecular_volume, temperature, ln_saturation)?;
    Ok(Energy::new(
        16.0 * std::f64::consts::PI / 3.0 * g.powi(3) / (dg * dg),
    ))
}

/// Shape factor of a heterogeneous nucleus on a flat substrate,
/// `f(θ) = (2 + cos θ)(1 − cos θ)² / 4`, with contact angle θ in radians.
///
/// The barrier is `f(θ) · ΔG*_homogeneous`.
///
/// Terms: PH-06-025
pub fn heterogeneous_shape_factor(contact_angle: f64) -> Result<f64, NucleationError> {
    if !(0.0..=std::f64::consts::PI).contains(&contact_angle) {
        return Err(NucleationError::ContactAngleOutOfRange);
    }
    let c = contact_angle.cos();
    Ok((2.0 + c) * (1.0 - c) * (1.0 - c) / 4.0)
}

/// Heterogeneous barrier `f(θ) ΔG*`.
///
/// Terms: PH-06-025
pub fn heterogeneous_barrier(
    gamma: SurfaceEnergy,
    molecular_volume: Volume,
    temperature: Temperature,
    ln_saturation: Dimensionless,
    contact_angle: f64,
) -> Result<Energy, NucleationError> {
    let base = homogeneous_barrier(gamma, molecular_volume, temperature, ln_saturation)?;
    let f = heterogeneous_shape_factor(contact_angle)?;
    Ok(Energy::new(base.value() * f))
}

/// Nucleation rate `J = J_0 exp(−ΔG / k_B T)` (m⁻³ s⁻¹ when `J_0` is given in those units).
///
/// `J_0` is the kinetic prefactor and is an input. It is not a physical default here.
///
/// Terms: PH-06-025, PH-06-023
pub fn nucleation_rate(
    prefactor: f64,
    barrier: Energy,
    temperature: Temperature,
) -> Result<f64, NucleationError> {
    let t = temperature.value();
    if t <= 0.0 {
        return Err(NucleationError::NonPositiveInput);
    }
    Ok(prefactor * (-barrier.value() / (BOLTZMANN * t)).exp())
}
