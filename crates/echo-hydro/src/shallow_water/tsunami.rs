//! Long-wave (tsunami) relations: nondispersive wave speed, Green's law shoaling,
//! dispersion error estimate, and the linear Carrier–Greenspan standing wave on a
//! plane beach.
//!
//! `c = sqrt(g h)` is the shallow-water long-wave speed (PH-05-039 T0). Green's law
//! `A ∝ h^(-1/4)` follows from conservation of energy flux `A^2 c` in a channel of
//! constant width for a slowly varying depth (Stoker, *Water Waves*, 1957; the
//! edition is unverified here).
//!
//! The Carrier–Greenspan linear solution is equations (27) of the Coastal Wiki
//! article "Waves on a sloping bed" (which reproduces Carrier & Greenspan, *J. Fluid
//! Mech.* 4, 1958); the original paper text has not been opened here, so these
//! formulas are unverified against the original. Here the beach is `b(x) = beta x`
//! with the still shoreline at `x = 0`, sea at `x < 0`, and `beta > 0`.
//!
//! Terms: PH-05-039, PH-05-038

use echo_core::units::{Acceleration, Frequency, Length, Velocity};

use super::ShallowWaterError;

/// Nondispersive shallow-water wave speed `c = sqrt(g h)`.
///
/// Terms: PH-05-039
pub fn wave_speed(
    depth: Length<f64>,
    gravity: Acceleration<f64>,
) -> Result<Velocity<f64>, ShallowWaterError> {
    let h = depth.value();
    let g = gravity.value();
    if !h.is_finite() || h <= 0.0 || !g.is_finite() || g <= 0.0 {
        return Err(ShallowWaterError::OutOfRange);
    }
    Ok(Velocity::new((g * h).sqrt()))
}

/// Green's law amplitude amplification `A / A0 = (h / h0)^(-1/4)` for a wave travelling
/// from depth `depth0` to depth `depth`.
///
/// Terms: PH-05-039
pub fn green_law_amplitude(
    amplitude0: Length<f64>,
    depth0: Length<f64>,
    depth: Length<f64>,
) -> Result<Length<f64>, ShallowWaterError> {
    let a0 = amplitude0.value();
    let h0 = depth0.value();
    let h = depth.value();
    if !a0.is_finite() || !h0.is_finite() || h0 <= 0.0 || !h.is_finite() || h <= 0.0 {
        return Err(ShallowWaterError::OutOfRange);
    }
    Ok(Length::new(a0 * (h / h0).powf(-0.25)))
}

/// Relative phase-speed deficit of the nondispersive shallow-water approximation
/// compared with the finite-depth linear dispersion relation:
/// `1 - sqrt(tanh(k h) / (k h))`, with `k = 2 pi / lambda`.
///
/// For small `k h` this is `(k h)^2 / 6 + ...`. A value much larger than a desired
/// accuracy means that dispersion should be included.
///
/// Terms: PH-05-039
pub fn dispersion_phase_speed_error(
    depth: Length<f64>,
    wavelength: Length<f64>,
) -> Result<f64, ShallowWaterError> {
    let h = depth.value();
    let lambda = wavelength.value();
    if !h.is_finite() || h <= 0.0 || !lambda.is_finite() || lambda <= 0.0 {
        return Err(ShallowWaterError::OutOfRange);
    }
    let kh = 2.0 * std::f64::consts::PI * h / lambda;
    let ratio = (kh.tanh() / kh).max(0.0);
    Ok(1.0 - ratio.sqrt())
}

/// Bessel function `J0(z)` by its power series (accurate for the moderate arguments
/// used by the near-shore Carrier–Greenspan formulas).
fn bessel_j0(z: f64) -> f64 {
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    let z2 = 0.25 * z * z;
    for m in 1..80 {
        term *= -z2 / ((m as f64) * (m as f64));
        sum += term;
        if term.abs() < 1.0e-17 * sum.abs().max(1.0) {
            break;
        }
    }
    sum
}

/// Bessel function `J1(z)` by its power series.
fn bessel_j1(z: f64) -> f64 {
    let mut term = 0.5 * z;
    let mut sum = term;
    let z2 = 0.25 * z * z;
    for m in 1..80 {
        term *= -z2 / ((m as f64) * (m as f64 + 1.0));
        sum += term;
        if term.abs() < 1.0e-17 * sum.abs().max(1.0) {
            break;
        }
    }
    sum
}

/// Linear Carrier–Greenspan standing-wave surface elevation on a plane beach.
///
/// `eta(x,t) = eta_max J0(k) sin(omega t - psi)`,
/// `k = (2 omega / (g beta)) sqrt(-g beta x)` for `x <= 0` on the sea side
/// (`bed = beta x`, still shoreline at `x = 0`). `phase` is `psi` in radians.
///
/// Terms: PH-05-039
#[allow(clippy::too_many_arguments)]
pub fn carrier_greenspan_linear_eta(
    eta_max: Length<f64>,
    x: Length<f64>,
    time: echo_core::units::Time<f64>,
    gravity: Acceleration<f64>,
    slope: f64,
    omega: Frequency<f64>,
    phase: f64,
) -> Result<Length<f64>, ShallowWaterError> {
    let a = eta_max.value();
    let xx = x.value();
    let g = gravity.value();
    let w = omega.value();
    if !a.is_finite()
        || !xx.is_finite()
        || xx > 0.0
        || !g.is_finite()
        || g <= 0.0
        || !slope.is_finite()
        || slope <= 0.0
        || !w.is_finite()
        || w <= 0.0
    {
        return Err(ShallowWaterError::OutOfRange);
    }
    let h = -slope * xx;
    let k = if h <= 0.0 {
        0.0
    } else {
        2.0 * w / (g * slope) * (g * h).sqrt()
    };
    Ok(Length::new(
        a * bessel_j0(k) * (w * time.value() - phase).sin(),
    ))
}

/// Linear Carrier–Greenspan standing-wave velocity on a plane beach (same
/// conventions as [`carrier_greenspan_linear_eta`]):
/// `u = g eta_max / sqrt(-g beta x) * J1(k) cos(omega t - psi)`.
///
/// At the still shoreline `x = 0` the limiting value is `g eta_max omega / (2 g beta) * ...`
/// through `J1(k) ~ k/2`; the function returns zero at `x = 0` to avoid `0/0`.
///
/// Terms: PH-05-039
#[allow(clippy::too_many_arguments)]
pub fn carrier_greenspan_linear_velocity(
    eta_max: Length<f64>,
    x: Length<f64>,
    time: echo_core::units::Time<f64>,
    gravity: Acceleration<f64>,
    slope: f64,
    omega: Frequency<f64>,
    phase: f64,
) -> Result<Velocity<f64>, ShallowWaterError> {
    let a = eta_max.value();
    let xx = x.value();
    let g = gravity.value();
    let w = omega.value();
    if !a.is_finite()
        || !xx.is_finite()
        || xx > 0.0
        || !g.is_finite()
        || g <= 0.0
        || !slope.is_finite()
        || slope <= 0.0
        || !w.is_finite()
        || w <= 0.0
    {
        return Err(ShallowWaterError::OutOfRange);
    }
    let h = -slope * xx;
    if h <= 0.0 {
        return Ok(Velocity::new(0.0));
    }
    let k = 2.0 * w / (g * slope) * (g * h).sqrt();
    let u = g * a / (g * h).sqrt() * bessel_j1(k) * (w * time.value() - phase).cos();
    Ok(Velocity::new(u))
}
