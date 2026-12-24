//! Steady thin-film flow of a lava layer on a slope (Jeffreys and Bingham).
//!
//! Layer of depth `h` on a plane inclined at angle `θ` (radians, `0 ≤ θ ≤ π/2`), flowing down the
//! slope in the `x` direction. Gravity drives the shear stress `τ(z) = ρ g sinθ (h − z)` at height
//! `z` above the bed. Let `G = ρ g sinθ`.
//!
//! - Newtonian (Jeffreys 1925): `u(z) = (G / μ)(h z − z²/2)`, mean `ū = G h² / (3μ)`,
//!   flux per unit width `q = ū h = G h³ / (3μ)`.
//! - Bingham (yield stress `τ_y`): the layer stops when `h ≤ h_c = τ_y / G`. Otherwise the sheared
//!   part is `0 ≤ z ≤ z_p = h − h_c` and the top `z_p ≤ z ≤ h` moves as a plug, with
//!   `u(z) = (G / μ)(z_p z − z²/2)` below `z_p` and `u(z) = u(z_p)` above. The flux per width is
//!   `q = (G / μ)(z_p³/3 + h_c z_p²/2)`, which equals `(G h³ / 3μ)(1 − 3ξ/2 + ξ³/2)` with `ξ = h_c/h`.
//!
//! Both are the standard results for a wide channel with no-slip at the bed and a free surface at
//! the top. The model is valid only for a steady, laminar, uniform layer with a constant viscosity
//! and no inertia. Outside that range it returns an error or the value is marked in the report.
//!
//! Terms: PH-13-011

use echo_core::units::{Acceleration, Density, Length, Pressure, Velocity};

use super::{AreaFlux, DynamicViscosity, VolcanicError};
use echo_core::units::Quantity;

/// Checks the slope angle `θ` in `[0, π/2]`.
fn check_slope(slope_rad: f64) -> Result<(), VolcanicError> {
    if !(0.0..=std::f64::consts::FRAC_PI_2).contains(&slope_rad) {
        return Err(VolcanicError(format!(
            "slope {slope_rad} rad is outside [0, π/2]"
        )));
    }
    Ok(())
}

/// Checks that the layer's physical inputs are positive and finite.
fn check_inputs(rho: f64, g: f64, mu: f64, h: f64) -> Result<(), VolcanicError> {
    for (name, v) in [
        ("density", rho),
        ("gravity", g),
        ("viscosity", mu),
        ("thickness", h),
    ] {
        if !(v.is_finite() && v > 0.0) {
            return Err(VolcanicError(format!(
                "{name} must be positive and finite, got {v}"
            )));
        }
    }
    Ok(())
}

/// Driving stress per unit depth, `G = ρ g sinθ` (Pa m⁻¹).
fn driving_gradient(rho: f64, g: f64, slope_rad: f64) -> f64 {
    rho * g * slope_rad.sin()
}

/// Velocity along the slope at height `z` above the bed for a Newtonian layer (Jeffreys).
///
/// # Errors
/// Returns an error if an input is out of range or `z` is outside `[0, h]`.
///
/// Terms: PH-13-011
pub fn jeffreys_velocity(
    density: Density,
    gravity: Acceleration,
    thickness: Length,
    slope_rad: f64,
    viscosity: DynamicViscosity,
    z: Length,
) -> Result<Velocity, VolcanicError> {
    let (rho, g, h, mu, z) = (
        density.value(),
        gravity.value(),
        thickness.value(),
        viscosity.value(),
        z.value(),
    );
    check_slope(slope_rad)?;
    check_inputs(rho, g, mu, h)?;
    if !(0.0..=h).contains(&z) {
        return Err(VolcanicError(format!("height {z} m is outside [0, h]")));
    }
    let big_g = driving_gradient(rho, g, slope_rad);
    Ok(Quantity::new(big_g / mu * (h * z - 0.5 * z * z)))
}

/// Mean velocity along the slope of a Newtonian layer: `ū = ρ g h² sinθ / (3μ)`.
///
/// # Errors
/// Returns an error if an input is out of range.
///
/// Terms: PH-13-011
pub fn jeffreys_mean_velocity(
    density: Density,
    gravity: Acceleration,
    thickness: Length,
    slope_rad: f64,
    viscosity: DynamicViscosity,
) -> Result<Velocity, VolcanicError> {
    let (rho, g, h, mu) = (
        density.value(),
        gravity.value(),
        thickness.value(),
        viscosity.value(),
    );
    check_slope(slope_rad)?;
    check_inputs(rho, g, mu, h)?;
    Ok(Quantity::new(
        driving_gradient(rho, g, slope_rad) * h * h / (3.0 * mu),
    ))
}

/// Depth at which a Bingham layer stops: `h_c = τ_y / (ρ g sinθ)`.
///
/// # Errors
/// Returns an error if the slope is flat (`θ = 0`), because a layer on a flat bed never
/// moves under gravity, or if an input is out of range.
///
/// Terms: PH-13-011
pub fn bingham_stop_thickness(
    density: Density,
    gravity: Acceleration,
    slope_rad: f64,
    yield_stress: Pressure,
) -> Result<Length, VolcanicError> {
    let (rho, g, tau_y) = (density.value(), gravity.value(), yield_stress.value());
    check_slope(slope_rad)?;
    check_inputs(rho, g, 1.0, 1.0)?;
    if !(tau_y.is_finite() && tau_y >= 0.0) {
        return Err(VolcanicError(format!(
            "yield stress must be non-negative, got {tau_y}"
        )));
    }
    if slope_rad == 0.0 {
        return Err(VolcanicError(
            "a Bingham layer on a flat bed never moves".into(),
        ));
    }
    Ok(Quantity::new(tau_y / driving_gradient(rho, g, slope_rad)))
}

/// Velocity along the slope at height `z` for a Bingham layer (sheared part below `z_p`, plug above).
///
/// # Errors
/// Returns an error if an input is out of range, the slope is flat, or `z` is outside `[0, h]`.
///
/// Terms: PH-13-011
pub fn bingham_velocity(
    density: Density,
    gravity: Acceleration,
    thickness: Length,
    slope_rad: f64,
    viscosity: DynamicViscosity,
    yield_stress: Pressure,
    z: Length,
) -> Result<Velocity, VolcanicError> {
    let (rho, g, h, mu, z) = (
        density.value(),
        gravity.value(),
        thickness.value(),
        viscosity.value(),
        z.value(),
    );
    let stop = bingham_stop_thickness(density, gravity, slope_rad, yield_stress)?.value();
    check_inputs(rho, g, mu, h)?;
    if !(0.0..=h).contains(&z) {
        return Err(VolcanicError(format!("height {z} m is outside [0, h]")));
    }
    let big_g = driving_gradient(rho, g, slope_rad);
    if h <= stop {
        return Ok(Quantity::new(0.0));
    }
    let z_p = h - stop;
    let zc = z.min(z_p);
    Ok(Quantity::new(big_g / mu * (z_p * zc - 0.5 * zc * zc)))
}

/// Flux per unit width of a Bingham layer, `q = (G / μ)(z_p³/3 + h_c z_p²/2)`, zero if `h ≤ h_c`.
///
/// # Errors
/// Returns an error if an input is out of range or the slope is flat.
///
/// Terms: PH-13-011
pub fn bingham_flux_per_width(
    density: Density,
    gravity: Acceleration,
    thickness: Length,
    slope_rad: f64,
    viscosity: DynamicViscosity,
    yield_stress: Pressure,
) -> Result<AreaFlux, VolcanicError> {
    let (rho, g, h, mu) = (
        density.value(),
        gravity.value(),
        thickness.value(),
        viscosity.value(),
    );
    let stop = bingham_stop_thickness(density, gravity, slope_rad, yield_stress)?.value();
    check_inputs(rho, g, mu, h)?;
    if h <= stop {
        return Ok(Quantity::new(0.0));
    }
    let z_p = h - stop;
    let big_g = driving_gradient(rho, g, slope_rad);
    Ok(Quantity::new(
        big_g / mu * (z_p.powi(3) / 3.0 + stop * z_p * z_p / 2.0),
    ))
}
