//! Thermally activated dislocation glide: Peach–Koehler force, Kocks activation
//! free energy and the Orowan relation between dislocation motion and plastic
//! shear strain.
//!
//! Terms: PH-04-032

use echo_core::units::{
    Dimensionless, Energy, Frequency, Length, Pressure, Temperature, Time, Velocity,
};

use super::{MetallurgyError, Result, non_negative, positive};

/// Material parameters of thermally activated dislocation glide.
///
/// Terms: PH-04-032
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DislocationMaterial {
    /// Burgers vector magnitude b (m).
    pub burgers: Length,
    /// Critical resolved shear stress τ_0 (Pa).
    pub critical_shear: Pressure,
    /// Thermal activation free energy ΔG_0 at zero stress (J).
    pub activation_energy: Energy,
    /// Kocks exponent p (shape of the activation-energy curve).
    pub p: f64,
    /// Kocks exponent q (shape of the activation-energy curve).
    pub q: f64,
    /// Pre-exponential velocity v_0 (m s^-1).
    pub attempt_velocity: Velocity,
}

/// Peach–Koehler force per unit length `f = τ b` (N m^-1).
///
/// Terms: PH-04-032
pub fn peach_koehler_force(shear: Pressure, burgers: Length) -> f64 {
    shear.value() * burgers.value()
}

/// Thermal activation free energy `ΔG(τ) = ΔG_0 [1 − (τ/τ_0)^p]^q` (J).
///
/// Valid for `0 ≤ τ ≤ τ_0`; the stress is the positive resolved shear stress.
///
/// Terms: PH-04-032
pub fn activation_energy(shear: Pressure, mat: &DislocationMaterial) -> Result<Energy> {
    let tau = shear.value();
    let tau0 = mat.critical_shear.value();
    let dg0 = mat.activation_energy.value();
    if !(positive(tau0) && non_negative(dg0) && positive(mat.p) && positive(mat.q)) {
        return Err(MetallurgyError::InvalidInput(
            "dislocation material must have positive τ_0, p, q and non-negative ΔG_0",
        ));
    }
    if tau < 0.0 || tau > tau0 {
        return Err(MetallurgyError::OutOfRange(
            "resolved shear stress must lie in 0..=τ_0",
        ));
    }
    let x = (tau / tau0).powf(mat.p);
    let g = dg0 * (1.0 - x).max(0.0).powf(mat.q);
    Ok(Energy::new(g))
}

/// Dislocation velocity `v = v_0 exp(−ΔG(τ) / (k_B T))` (m s^-1).
///
/// `k_b` is Boltzmann's constant in J K^-1.
///
/// Terms: PH-04-032
pub fn dislocation_velocity(
    shear: Pressure,
    temperature: Temperature,
    k_b: f64,
    mat: &DislocationMaterial,
) -> Result<Velocity> {
    let t = temperature.value();
    if !(positive(t) && positive(k_b)) {
        return Err(MetallurgyError::InvalidInput(
            "temperature and Boltzmann constant must be positive",
        ));
    }
    let v0 = mat.attempt_velocity.value();
    if !non_negative(v0) {
        return Err(MetallurgyError::InvalidInput(
            "attempt velocity must be non-negative",
        ));
    }
    let g = activation_energy(shear, mat)?.value();
    let exponent = -g / (k_b * t);
    Ok(Velocity::new(v0 * exponent.exp()))
}

/// Plastic shear strain rate from mobile dislocations, `γ̇ = ρ_m b v` (s^-1).
///
/// `mobile_density` is the mobile dislocation line length per volume in m^-2.
///
/// Terms: PH-04-032
pub fn orowan_strain_rate(
    mobile_density: f64,
    burgers: Length,
    velocity: Velocity,
) -> Result<Frequency> {
    if !(non_negative(mobile_density)
        && positive(burgers.value())
        && non_negative(velocity.value()))
    {
        return Err(MetallurgyError::InvalidInput(
            "Orowan relation needs ρ_m ≥ 0, b > 0 and v ≥ 0",
        ));
    }
    Ok(Frequency::new(
        mobile_density * burgers.value() * velocity.value(),
    ))
}

/// Plastic shear strain accumulated at constant strain rate over `time`, `γ = γ̇ t`.
///
/// Terms: PH-04-032
pub fn shear_strain(rate: Frequency, time: Time) -> Result<Dimensionless> {
    if time.value() < 0.0 {
        return Err(MetallurgyError::OutOfRange("time must be non-negative"));
    }
    Ok(Dimensionless::new(rate.value() * time.value()))
}
