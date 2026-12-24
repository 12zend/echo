//! Rayleigh acoustic streaming in a standing wave (PH-17-045).
//!
//! Terms: PH-17-045

use std::f64::consts::PI;

use echo_core::units::{Frequency, Length, Velocity};

use super::NonlinearError;

/// Velocity scale `U² / c₀` of the streaming flow for particle-velocity
/// amplitude `U`. Terms: PH-17-045
pub fn speed_scale(
    particle_velocity_amplitude: Velocity<f64>,
    sound_speed: Velocity<f64>,
) -> Result<Velocity<f64>, NonlinearError> {
    let u = particle_velocity_amplitude.value();
    let c = sound_speed.value();
    if !(u.is_finite() && c.is_finite() && c > 0.0) {
        return Err(NonlinearError::OutOfRange(
            "particle velocity must be finite and sound speed positive",
        ));
    }
    Ok(Velocity::new(u * u / c))
}

/// Outer Rayleigh streaming velocity in a 1-D standing wave:
/// `u_s(x) = −(3 U²/(8 c₀)) sin(2 k x)`, with `U(x) = U sin(kx)`.
///
/// `x` is measured from a velocity node (`U(x) = 0`). The negative sign means
/// the outer flow moves toward the velocity node.
/// Terms: PH-17-045
pub fn rayleigh_streaming_velocity(
    x: Length<f64>,
    particle_velocity_amplitude: Velocity<f64>,
    wavenumber: f64,
    sound_speed: Velocity<f64>,
) -> Result<Velocity<f64>, NonlinearError> {
    let c = sound_speed.value();
    let u = particle_velocity_amplitude.value();
    if !(c.is_finite() && c > 0.0 && wavenumber.is_finite() && wavenumber > 0.0)
        || !(u.is_finite() && x.value().is_finite())
    {
        return Err(NonlinearError::OutOfRange(
            "streaming parameters must be positive and finite",
        ));
    }
    let amplitude = 3.0 * u * u / (8.0 * c);
    Ok(Velocity::new(
        -amplitude * (2.0 * wavenumber * x.value()).sin(),
    ))
}

/// Stokes boundary-layer thickness `δ = sqrt(2 ν / ω)`.
///
/// `kinematic_viscosity` is in m² s⁻¹. Terms: PH-17-045
pub fn stokes_layer_thickness(
    kinematic_viscosity: f64,
    frequency: Frequency<f64>,
) -> Result<Length<f64>, NonlinearError> {
    let nu = kinematic_viscosity;
    let omega = 2.0 * PI * frequency.value();
    if !(nu.is_finite() && nu > 0.0) || !(omega.is_finite() && omega > 0.0) {
        return Err(NonlinearError::OutOfRange(
            "viscosity and frequency must be positive",
        ));
    }
    Ok(Length::new((2.0 * nu / omega).sqrt()))
}
