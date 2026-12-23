//! Balanced horizontal winds: geostrophic and gradient wind, and Coriolis parameter.
//!
//! Terms: PH-09-002, PH-09-003

use echo_core::units::{Density, Dimensionless, Frequency, Length, Pressure, Velocity};

use crate::moist::thermo::{MoistError, PressureGradient, require_positive};

/// Horizontal pressure gradient with eastward and northward components, Pa m^-1.
///
/// Terms: PH-09-003
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PressureGradient2 {
    /// `dp/dx` (eastward pressure gradient), Pa m^-1.
    pub east: PressureGradient,
    /// `dp/dy` (northward pressure gradient), Pa m^-1.
    pub north: PressureGradient,
}

/// Horizontal wind vector with eastward and northward components.
///
/// Terms: PH-09-002, PH-09-003
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizontalWind {
    /// Eastward component `u`, m s^-1.
    pub east: Velocity,
    /// Northward component `v`, m s^-1.
    pub north: Velocity,
}

/// Whether the balanced curved flow is around a low- or a high-pressure center.
///
/// Terms: PH-09-002
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressureSystem {
    /// Low pressure (cyclonic): `V^2/r + |f| V = |grad p| / rho`.
    Low,
    /// High pressure (anticyclonic): `V^2/r - |f| V = -|grad p| / rho`.
    High,
}

/// Coriolis parameter `f = 2 Omega sin(latitude)`.
///
/// `latitude_rad` is the latitude in radians (dimensionless angle quantity).
///
/// Terms: PH-09-003
pub fn coriolis_parameter(angular_velocity: Frequency, latitude_rad: Dimensionless) -> Frequency {
    Frequency::new(2.0 * angular_velocity.value() * latitude_rad.value().sin())
}

/// Geostrophic wind from the horizontal pressure gradient, density and signed Coriolis
/// parameter.
///
/// `u_g = -(1/(rho f)) dp/dy`, `v_g = +(1/(rho f)) dp/dx`, with `f = 2 Omega sin(lat)`.
/// Flipping the sign of `f` (the other hemisphere) reverses the wind.
///
/// Terms: PH-09-003
pub fn geostrophic_wind(
    gradient: PressureGradient2,
    density: Density,
    coriolis: Frequency,
) -> Result<HorizontalWind, MoistError> {
    let rho = require_positive("density", density.value())?;
    let f = coriolis.value();
    if f == 0.0 || !f.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "coriolis parameter f (geostrophic wind undefined at f = 0)",
            value: f,
        });
    }
    let dpdx = gradient.east.value();
    let dpdy = gradient.north.value();
    if !dpdx.is_finite() || !dpdy.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "pressure gradient",
            value: dpdx.max(dpdy),
        });
    }
    Ok(HorizontalWind {
        east: Velocity::new(-dpdy / (rho * f)),
        north: Velocity::new(dpdx / (rho * f)),
    })
}

/// Magnitude of the gradient wind around a circular low or high.
///
/// With `A = r |grad p| / rho` and `f = |coriolis|`:
/// - Low: `V = -f r / 2 + sqrt((f r / 2)^2 + A)` (always exists, tends to the cyclostrophic
///   value `sqrt(A)` as `f -> 0`).
/// - High: `V = f r / 2 - sqrt((f r / 2)^2 - A)`; exists only when `f^2 r^2 >= 4 A` and
///   approaches the limiting value `f r / 2` at the boundary.
///
/// The stable quadratic form is used to avoid cancellation.
///
/// Terms: PH-09-002
pub fn gradient_wind_speed(
    pressure_gradient_magnitude: PressureGradient,
    density: Density,
    coriolis: Frequency,
    radius: Length,
    system: PressureSystem,
) -> Result<Velocity, MoistError> {
    let grad = pressure_gradient_magnitude.value();
    if !grad.is_finite() || grad < 0.0 {
        return Err(MoistError::OutOfRange {
            what: "pressure_gradient_magnitude",
            value: grad,
        });
    }
    let rho = require_positive("density", density.value())?;
    let r = require_positive("radius", radius.value())?;
    let f = coriolis.value().abs();
    if !f.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "coriolis parameter",
            value: coriolis.value(),
        });
    }
    let a = r * grad / rho;
    let fr = f * r;
    if a == 0.0 {
        return Ok(Velocity::new(0.0));
    }
    match system {
        PressureSystem::Low => {
            let denom = fr + (fr * fr + 4.0 * a).sqrt();
            Ok(Velocity::new(2.0 * a / denom))
        }
        PressureSystem::High => {
            let disc = fr * fr - 4.0 * a;
            if disc < 0.0 {
                let scale = (fr * fr).max(1.0);
                if disc > -1.0e-12 * scale {
                    // Exactly at the limiting gradient within rounding.
                    return Ok(Velocity::new(0.5 * fr));
                }
                return Err(MoistError::NoSteadySolution { discriminant: disc });
            }
            let sqrt_disc = disc.max(0.0).sqrt();
            let denom = fr + sqrt_disc;
            if denom <= 0.0 {
                return Err(MoistError::NoSteadySolution { discriminant: disc });
            }
            Ok(Velocity::new(2.0 * a / denom))
        }
    }
}

/// Rotation sense of the gradient wind: `+1` counterclockwise (eastward at the northern
/// edge... i.e. mathematically positive), `-1` clockwise.
///
/// Northern hemisphere (`f > 0`): low pressure is counterclockwise, high pressure
/// clockwise. Southern hemisphere (`f < 0`): the reverse.
///
/// Terms: PH-09-002
pub fn gradient_wind_rotation_sign(
    system: PressureSystem,
    coriolis: Frequency,
) -> Result<i8, MoistError> {
    let f = coriolis.value();
    if f == 0.0 || !f.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "coriolis parameter f",
            value: f,
        });
    }
    let hemi = if f > 0.0 { 1_i8 } else { -1_i8 };
    Ok(match system {
        PressureSystem::Low => hemi,
        PressureSystem::High => -hemi,
    })
}

/// Convenience constructor for a pressure gradient from eastward and northward components
/// in Pa m^-1.
///
/// Terms: PH-09-003
pub fn pressure_gradient(east_pa_per_m: f64, north_pa_per_m: f64) -> PressureGradient2 {
    PressureGradient2 {
        east: PressureGradient::new(east_pa_per_m),
        north: PressureGradient::new(north_pa_per_m),
    }
}

/// Pressure gradient magnitude from a scalar gradient, Pa m^-1.
///
/// Terms: PH-09-002
pub fn pressure_gradient_magnitude(
    pressure: Pressure,
    distance: Length,
) -> Result<PressureGradient, MoistError> {
    let d = require_positive("distance", distance.value())?;
    let dp = pressure.value();
    if !dp.is_finite() || dp < 0.0 {
        return Err(MoistError::OutOfRange {
            what: "pressure difference",
            value: dp,
        });
    }
    Ok(PressureGradient::new(dp / d))
}
