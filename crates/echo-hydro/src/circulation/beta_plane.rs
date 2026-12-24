//! Linear shallow-water waves on an f-plane and a beta-plane (PH-10-001 T1, PH-10-002 T1).
//!
//! Linearised depth-averaged equations about rest, with constant depth `H`, wave speed
//! `c = sqrt(g H)`, and Coriolis parameter `f`:
//!
//! - `u_t - f v = -g eta_x`, `v_t + f u = -g eta_y`, `eta_t + H (u_x + v_y) = 0`.
//!
//! Dispersion relations used here:
//!
//! - Inertia-gravity waves on an f-plane: `omega^2 = f^2 + c^2 (k^2 + l^2)`. This is the
//!   root of the determinant of the 3 x 3 system for a plane wave `exp(i (k x + l y - omega t))`.
//! - Kelvin waves along a straight coast (wall at `y = 0`): `omega = c k`, with the
//!   surface elevation trapped as `exp(-f y / c)`. The e-folding width is the
//!   Rossby radius of deformation `c / |f|`.
//! - Rossby waves on a beta-plane, in the quasi-geostrophic limit: the potential-vorticity
//!   equation `d/dt (nabla^2 psi - psi / L_d^2) + beta psi_x = 0` with `L_d = c / f0` gives
//!   `omega = -beta k / (k^2 + l^2 + 1 / L_d^2)` (Gill, 1982; Pedlosky, 1987; unverified).
//!
//! Terms: PH-10-001, PH-10-002

use echo_core::units::{Acceleration, Frequency, InverseLength, Length, Time, Velocity};

use super::{Beta, CirculationError, require_positive};

/// Gravity-wave speed `c = sqrt(g H)` of a layer of depth `H`.
///
/// Terms: PH-10-001
pub fn gravity_wave_speed(
    gravity: Acceleration<f64>,
    depth: Length<f64>,
) -> Result<Velocity<f64>, CirculationError> {
    require_positive(gravity.value())?;
    require_positive(depth.value())?;
    Ok(Velocity::new((gravity.value() * depth.value()).sqrt()))
}

/// Angular frequency of inertia-gravity waves `sqrt(f^2 + c^2 (k^2 + l^2))`.
///
/// Terms: PH-10-001
pub fn inertia_gravity_frequency(
    coriolis: Frequency<f64>,
    wave_speed: Velocity<f64>,
    kx: InverseLength<f64>,
    ky: InverseLength<f64>,
) -> Frequency<f64> {
    let (f, c) = (coriolis.value(), wave_speed.value());
    let k2 = kx.value() * kx.value() + ky.value() * ky.value();
    Frequency::new((f * f + c * c * k2).sqrt())
}

/// Angular frequency of a coastal Kelvin wave `omega = c k`, signed by `k`.
///
/// Terms: PH-10-001
pub fn kelvin_wave_frequency(wave_speed: Velocity<f64>, kx: InverseLength<f64>) -> Frequency<f64> {
    Frequency::new(wave_speed.value() * kx.value())
}

/// Offshore e-folding width of a coastal Kelvin wave, `c / |f|`.
///
/// Returns an error for `f = 0`, where the wave is not trapped at the coast.
///
/// Terms: PH-10-001
pub fn kelvin_decay_length(
    wave_speed: Velocity<f64>,
    coriolis: Frequency<f64>,
) -> Result<Length<f64>, CirculationError> {
    require_positive(coriolis.value().abs())?;
    Ok(Length::new(wave_speed.value() / coriolis.value().abs()))
}

/// Rossby radius of deformation `L_d = c / |f|`.
///
/// Terms: PH-10-001
pub fn rossby_radius(
    wave_speed: Velocity<f64>,
    coriolis: Frequency<f64>,
) -> Result<Length<f64>, CirculationError> {
    kelvin_decay_length(wave_speed, coriolis)
}

/// Signed angular frequency of a Rossby wave `-beta k / (k^2 + l^2 + 1 / L_d^2)`.
///
/// Phase propagates westward for `k > 0` and eastward for `k < 0`.
///
/// Terms: PH-10-001
pub fn rossby_wave_frequency(
    beta: Beta<f64>,
    wave_speed: Velocity<f64>,
    coriolis: Frequency<f64>,
    kx: InverseLength<f64>,
    ky: InverseLength<f64>,
) -> Result<Frequency<f64>, CirculationError> {
    require_positive(wave_speed.value())?;
    let c = wave_speed.value();
    let f = coriolis.value();
    if !f.is_finite() || f == 0.0 {
        return Err(CirculationError::OutOfRange);
    }
    let k = kx.value();
    let l = ky.value();
    let inv_ld2 = (f / c) * (f / c);
    let denom = k * k + l * l + inv_ld2;
    Ok(Frequency::new(-beta.value() * k / denom))
}

/// Period of an angular frequency, `2 pi / omega`.
///
/// Terms: PH-10-001
pub fn period_of(frequency: Frequency<f64>) -> Result<Time<f64>, CirculationError> {
    require_positive(frequency.value().abs())?;
    Ok(Time::new(
        2.0 * std::f64::consts::PI / frequency.value().abs(),
    ))
}
