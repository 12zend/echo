//! Acoustic radiation pressure and Gor'kov radiation forces (PH-17-021, PH-17-046).
//!
//! Terms: PH-17-021, PH-17-046

use std::f64::consts::PI;

use echo_core::units::{Density, Force, Length, Pressure, Velocity};

use super::NonlinearError;

/// Gor'kov contrast factors `f₁ = 1 − κ_p/κ₀` and
/// `f₂ = 2(ρ_p − ρ₀)/(2ρ_p + ρ₀)` for a small sphere.
///
/// Terms: PH-17-021, PH-17-046
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GorkovFactors {
    /// Monopole (compressibility) contrast factor.
    pub f1: f64,
    /// Dipole (density) contrast factor.
    pub f2: f64,
}

/// Computes the Gor'kov contrast factors from particle and fluid properties.
///
/// `particle_sound_speed` is used only through `κ_p = 1/(ρ_p c_p²)`.
/// Terms: PH-17-021, PH-17-046
pub fn gorkov_factors(
    particle_density: Density<f64>,
    particle_sound_speed: Velocity<f64>,
    fluid_density: Density<f64>,
    fluid_sound_speed: Velocity<f64>,
) -> Result<GorkovFactors, NonlinearError> {
    let rp = particle_density.value();
    let cp = particle_sound_speed.value();
    let r0 = fluid_density.value();
    let c0 = fluid_sound_speed.value();
    if !(rp > 0.0 && cp > 0.0 && r0 > 0.0 && c0 > 0.0)
        || ![rp, cp, r0, c0].iter().all(|v| v.is_finite())
    {
        return Err(NonlinearError::OutOfRange(
            "densities and sound speeds must be positive",
        ));
    }
    let kappa_p = 1.0 / (rp * cp * cp);
    let kappa_0 = 1.0 / (r0 * c0 * c0);
    Ok(GorkovFactors {
        f1: 1.0 - kappa_p / kappa_0,
        f2: 2.0 * (rp - r0) / (2.0 * rp + r0),
    })
}

/// Time-averaged radiation pressure on a plane reflector at normal incidence:
/// `P_rad = (1 + R_I) p_rms² / (ρ c²)`.
///
/// `energy_reflectance` is the intensity reflectance `R_I = |r_p|²` in `[0, 1]`.
/// Terms: PH-17-021
pub fn plane_wave_radiation_pressure(
    p_rms: Pressure<f64>,
    density: Density<f64>,
    sound_speed: Velocity<f64>,
    energy_reflectance: f64,
) -> Result<Pressure<f64>, NonlinearError> {
    let p = p_rms.value();
    let rho = density.value();
    let c = sound_speed.value();
    if !(p.is_finite() && rho > 0.0 && c > 0.0)
        || !(energy_reflectance.is_finite() && (0.0..=1.0).contains(&energy_reflectance))
    {
        return Err(NonlinearError::OutOfRange(
            "pressure, density, sound speed or reflectance out of range",
        ));
    }
    let energy_density = p * p / (rho * c * c);
    Ok(Pressure::new((1.0 + energy_reflectance) * energy_density))
}

/// Gor'kov radiation potential `U = V [ f₁ ⟨p²⟩/(2ρ₀c₀²) − (3/4) f₂ ρ₀ ⟨v²⟩ ]`.
///
/// `p2_mean` and `v2_mean` are time-averaged squares (not amplitudes).
/// Terms: PH-17-021, PH-17-046
pub fn gorkov_potential(
    volume: f64,
    factors: GorkovFactors,
    p2_mean: f64,
    v2_mean: f64,
    fluid_density: Density<f64>,
    fluid_sound_speed: Velocity<f64>,
) -> Result<f64, NonlinearError> {
    let rho = fluid_density.value();
    let c = fluid_sound_speed.value();
    if !(volume > 0.0 && rho > 0.0 && c > 0.0)
        || !(p2_mean >= 0.0 && v2_mean >= 0.0)
        || ![volume, p2_mean, v2_mean].iter().all(|v| v.is_finite())
    {
        return Err(NonlinearError::OutOfRange(
            "volume, density and mean squares must be physical",
        ));
    }
    let u =
        volume * (factors.f1 * p2_mean / (2.0 * rho * c * c) - 0.75 * factors.f2 * rho * v2_mean);
    Ok(u)
}

/// Time-averaged `(⟨p²⟩, ⟨v²⟩)` of a 1-D standing wave
/// `p = p_a cos(kx) cos(ωt)` in a fluid of density `ρ` and sound speed `c`.
///
/// Terms: PH-17-021, PH-17-046
pub fn standing_wave_field(
    x: Length<f64>,
    pressure_amplitude: Pressure<f64>,
    wavenumber: f64,
    fluid_density: Density<f64>,
    fluid_sound_speed: Velocity<f64>,
) -> Result<(f64, f64), NonlinearError> {
    let rho = fluid_density.value();
    let c = fluid_sound_speed.value();
    let p = pressure_amplitude.value();
    if !(rho > 0.0 && c > 0.0 && wavenumber > 0.0) || !(p.is_finite() && x.value().is_finite()) {
        return Err(NonlinearError::OutOfRange(
            "standing-wave parameters must be positive",
        ));
    }
    let kx = wavenumber * x.value();
    let p2 = 0.5 * p * p * kx.cos().powi(2);
    let v2 = 0.5 * (p / (rho * c)).powi(2) * kx.sin().powi(2);
    Ok((p2, v2))
}

/// Gor'kov potential of a sphere of `radius` in a 1-D pressure standing wave.
///
/// Terms: PH-17-021, PH-17-046
pub fn standing_wave_potential(
    x: Length<f64>,
    pressure_amplitude: Pressure<f64>,
    wavenumber: f64,
    fluid_density: Density<f64>,
    fluid_sound_speed: Velocity<f64>,
    radius: Length<f64>,
    factors: GorkovFactors,
) -> Result<f64, NonlinearError> {
    let r = radius.value();
    if !(r > 0.0 && r.is_finite()) {
        return Err(NonlinearError::OutOfRange(
            "particle radius must be positive",
        ));
    }
    let volume = 4.0 / 3.0 * PI * r.powi(3);
    let (p2, v2) = standing_wave_field(
        x,
        pressure_amplitude,
        wavenumber,
        fluid_density,
        fluid_sound_speed,
    )?;
    gorkov_potential(volume, factors, p2, v2, fluid_density, fluid_sound_speed)
}

/// Axial acoustic radiation force `F = −dU/dx` on a small sphere in a 1-D
/// standing wave: `F = V (p_a²/(ρ₀c₀²)) k (f₁/4 + 3f₂/8) sin(2kx)`.
///
/// Terms: PH-17-021, PH-17-046
#[allow(clippy::too_many_arguments)]
pub fn standing_wave_force(
    x: Length<f64>,
    pressure_amplitude: Pressure<f64>,
    wavenumber: f64,
    fluid_density: Density<f64>,
    fluid_sound_speed: Velocity<f64>,
    radius: Length<f64>,
    factors: GorkovFactors,
) -> Result<Force<f64>, NonlinearError> {
    let r = radius.value();
    let rho = fluid_density.value();
    let c = fluid_sound_speed.value();
    let p = pressure_amplitude.value();
    if !(r > 0.0 && rho > 0.0 && c > 0.0 && wavenumber > 0.0)
        || !(p.is_finite() && x.value().is_finite())
    {
        return Err(NonlinearError::OutOfRange(
            "standing-wave force parameters out of range",
        ));
    }
    let volume = 4.0 / 3.0 * PI * r.powi(3);
    let scale = volume * p * p / (rho * c * c) * wavenumber;
    let force =
        scale * (factors.f1 / 4.0 + 3.0 * factors.f2 / 8.0) * (2.0 * wavenumber * x.value()).sin();
    Ok(Force::new(force))
}
