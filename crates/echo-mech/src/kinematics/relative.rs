//! Relative motion: Galilean frames, a rotating frame and a Lorentz boost.
//!
//! Vectors are three-component arrays in SI units (`[f64; 3]` inside the kernel,
//! unit-tagged arrays at the public boundary).
//!
//! Terms: PH-03-013

use echo_core::units::{Acceleration, Energy, Length, Momentum, Time, Velocity};

use super::{AngularVelocity, KinematicsError, ensure_finite, ensure_positive};

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Galilean transformation from an inertial frame to a frame whose origin is at
/// `frame_origin` at `time = 0` and which moves with constant velocity
/// `frame_velocity`.
///
/// Returns position, velocity and acceleration in the moving frame:
/// `r' = r − (R₀ + V t)`, `v' = v − V`, `a' = a`.
///
/// Terms: PH-03-013
pub fn galilean_transform(
    position: [Length; 3],
    velocity: [Velocity; 3],
    acceleration: [Acceleration; 3],
    frame_origin: [Length; 3],
    frame_velocity: [Velocity; 3],
    elapsed: Time,
) -> ([Length; 3], [Velocity; 3], [Acceleration; 3]) {
    let t = elapsed.value();
    let position_out: [Length; 3] = core::array::from_fn(|i| {
        Length::new(position[i].value() - (frame_origin[i].value() + frame_velocity[i].value() * t))
    });
    let velocity_out: [Velocity; 3] =
        core::array::from_fn(|i| Velocity::new(velocity[i].value() - frame_velocity[i].value()));
    (position_out, velocity_out, acceleration)
}

/// Apparent acceleration in a frame rotating with angular velocity `omega`:
/// `a_app = −2 Ω × v − Ω × (Ω × r)`.
///
/// The first term is the Coriolis and the second the centrifugal term. The angular
/// velocity components are in rad s⁻¹.
///
/// Terms: PH-03-013
pub fn rotating_apparent_acceleration(
    position: [Length; 3],
    velocity: [Velocity; 3],
    omega: [AngularVelocity; 3],
) -> [Acceleration; 3] {
    let r = position.map(|x| x.value());
    let v = velocity.map(|x| x.value());
    let w = omega.map(|x| x.value());
    let coriolis = cross(w, v);
    let centrifugal = cross(w, cross(w, r));
    core::array::from_fn(|i| Acceleration::new(-2.0 * coriolis[i] - centrifugal[i]))
}

/// Lorentz boost of energy and momentum along the x axis with velocity `boost`.
///
/// `E' = γ (E − β p c)`, `p' = γ (p − β E / c)` with `β = boost / c` and
/// `γ = 1 / √(1 − β²)`. `momentum` is the x component along the boost.
///
/// # Errors
///
/// Rejects a non-finite or non-positive light speed, a non-finite boost or energy,
/// and `|boost| >= c`.
///
/// Terms: PH-03-013
pub fn lorentz_boost(
    energy: Energy,
    momentum: Momentum,
    boost: Velocity,
    light_speed: Velocity,
) -> Result<(Energy, Momentum), KinematicsError> {
    ensure_positive(light_speed.value(), "light_speed")?;
    ensure_finite(boost.value(), "boost")?;
    ensure_finite(energy.value(), "energy")?;
    ensure_finite(momentum.value(), "momentum")?;
    let c = light_speed.value();
    let beta = boost.value() / c;
    if beta.abs() >= 1.0 {
        return Err(KinematicsError::OutOfRange { name: "boost" });
    }
    let gamma = 1.0 / (1.0 - beta * beta).sqrt();
    let e = energy.value();
    let p = momentum.value();
    let energy_out = gamma * (e - beta * p * c);
    let momentum_out = gamma * (p - beta * e / c);
    Ok((Energy::new(energy_out), Momentum::new(momentum_out)))
}

/// Rest energy from the invariant `E² − (p c)² = (m c²)²`.
///
/// Returns `√(E² − (p c)²)`, which equals `m c²` on the mass shell.
///
/// # Errors
///
/// Rejects non-finite inputs, a non-positive light speed and a timelike-invalid
/// state with `E² < (p c)²`.
///
/// Terms: PH-03-013
pub fn rest_energy(
    energy: Energy,
    momentum: Momentum,
    light_speed: Velocity,
) -> Result<Energy, KinematicsError> {
    ensure_positive(light_speed.value(), "light_speed")?;
    ensure_finite(energy.value(), "energy")?;
    ensure_finite(momentum.value(), "momentum")?;
    let c = light_speed.value();
    let e = energy.value();
    let pc = momentum.value() * c;
    let invariant = e * e - pc * pc;
    if invariant < -1.0e-12 * e.abs().max(pc).powi(2) {
        return Err(KinematicsError::OutOfRange { name: "invariant" });
    }
    Ok(Energy::new(invariant.max(0.0).sqrt()))
}
