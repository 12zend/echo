//! Finite-amplitude acoustics, bubbles, radiation forces, acoustic streaming and
//! impedance mismatch.
//!
//! Terms: PH-17-019 (low-frequency room modes), PH-17-020 (nonlinear acoustics),
//! PH-17-021 (acoustic radiation pressure), PH-17-022 (cavitation sound),
//! PH-17-045 (acoustic streaming), PH-17-046 (acoustic levitation),
//! PH-17-047 (sonoluminescence), PH-17-028 (acoustic impedance mismatch).
//!
//! The models are the textbook leading-order forms named on the cards:
//! - low-frequency rectangular-room modes,
//! - inviscid Burgers equation / Fubini series,
//! - Rayleigh-Plesset bubble dynamics and Minnaert resonance,
//! - Gor'kov acoustic radiation potential,
//! - Rayleigh boundary-layer streaming,
//! - plane-wave and layered-fluid acoustic impedance matching.

mod bubble;
mod burgers;
mod interface;
mod radiation;
mod streaming;

pub use bubble::{
    BubbleFluid, adiabatic_temperature, collapse_time_empty, minnaert_frequency,
    numerical_collapse_time, rp_derivative, rp_step_rk4,
};
pub use burgers::{
    acoustic_mach_number, bessel_j, fubini_harmonic_ratio, fubini_waveform, implicit_waveform,
    shock_formation_distance,
};
pub use interface::{InterfaceCoefficients, normal_interface, single_layer_reflectance};
pub use radiation::{
    GorkovFactors, gorkov_factors, gorkov_potential, plane_wave_radiation_pressure,
    standing_wave_field, standing_wave_force, standing_wave_potential,
};
pub use streaming::{rayleigh_streaming_velocity, speed_scale, stokes_layer_thickness};

use std::fmt;

/// Errors from the nonlinear-sound models.
///
/// Terms: PH-17-020, PH-17-022, PH-17-046
#[derive(Debug, Clone, PartialEq)]
pub enum NonlinearError {
    /// An input is non-physical or outside the model's range.
    OutOfRange(&'static str),
    /// A numerical iteration did not converge.
    NotConverged,
}

impl fmt::Display for NonlinearError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange(what) => write!(f, "out of range: {what}"),
            Self::NotConverged => f.write_str("numerical iteration did not converge"),
        }
    }
}

impl std::error::Error for NonlinearError {}

/// Angular frequency of a rectangular rigid room mode `(nx, ny, nz)`.
///
/// `dims` are the three room dimensions in metres. Terms: PH-17-019
pub fn room_mode_frequency(
    dims: [echo_core::units::Length<f64>; 3],
    sound_speed: echo_core::units::Velocity<f64>,
    mode: [u32; 3],
) -> Result<echo_core::units::Frequency<f64>, NonlinearError> {
    let c = sound_speed.value();
    if !(c.is_finite() && c > 0.0) {
        return Err(NonlinearError::OutOfRange("sound speed must be positive"));
    }
    let mut sum = 0.0;
    for a in 0..3 {
        let l = dims[a].value();
        if !(l.is_finite() && l > 0.0) {
            return Err(NonlinearError::OutOfRange(
                "room dimensions must be positive",
            ));
        }
        let n = f64::from(mode[a]);
        sum += (n / l) * (n / l);
    }
    if sum == 0.0 {
        return Err(NonlinearError::OutOfRange(
            "at least one mode index must be nonzero",
        ));
    }
    let f = 0.5 * c * sum.sqrt();
    Ok(echo_core::units::Frequency::new(f))
}

/// Schroeder frequency `f_s = 2000 sqrt(T60 / V)` in hertz.
///
/// Terms: PH-17-019
pub fn schroeder_frequency(
    reverberation_time: echo_core::units::Time<f64>,
    volume: echo_core::units::Volume<f64>,
) -> Result<echo_core::units::Frequency<f64>, NonlinearError> {
    let t = reverberation_time.value();
    let v = volume.value();
    if !(t.is_finite() && t > 0.0 && v.is_finite() && v > 0.0) {
        return Err(NonlinearError::OutOfRange(
            "reverberation time and volume must be positive",
        ));
    }
    Ok(echo_core::units::Frequency::new(2000.0 * (t / v).sqrt()))
}
