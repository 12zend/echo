//! Closed-form relations used by the granular DEM and its validation tests.
//!
//! Terms: PH-04-023, PH-04-025, PH-04-057, PH-04-058, PH-04-060

use echo_core::units::{
    Acceleration, Density, Dimensionless, Force, Length, Mass, Pressure, Quantity, Time, Velocity,
};
use typenum::consts::{N2, P1, Z0};

use super::GranularError;
use super::contact::{
    HERTZ_TIME_INTEGRAL, hertz_force_mag, mindlin_tangential_stiffness as mindlin_stiffness_raw,
};

/// Angle in radians (dimensionless).
///
/// Terms: PH-04-060
pub type Angle<T = f64> = Dimensionless<T>;

/// Contact stiffness, M^1 T^-2 (N m^-1 = kg s^-2).
///
/// Terms: PH-04-057
pub type Stiffness<T = f64> = Quantity<echo_core::units::Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

fn finite_positive(name: &'static str, value: f64) -> Result<f64, GranularError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(GranularError::InvalidParameter(name))
    }
}

fn finite_non_negative(name: &'static str, value: f64) -> Result<f64, GranularError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(GranularError::InvalidParameter(name))
    }
}

/// Elastic Hertz normal force
/// `F_n = (4/3) E* sqrt(R*) delta^(3/2)` (Hertz 1882; Johnson 1985).
///
/// Returns zero for zero overlap. Fails for negative overlap or non-positive
/// material/geometry parameters.
///
/// Terms: PH-04-057, PH-04-058
pub fn hertz_elastic_force(
    overlap: Length,
    effective_modulus: Pressure,
    effective_radius: Length,
) -> Result<Force, GranularError> {
    let delta = finite_non_negative("overlap", overlap.value())?;
    let e_star = finite_positive("effective_modulus", effective_modulus.value())?;
    let r_star = finite_positive("effective_radius", effective_radius.value())?;
    Ok(Force::new(hertz_force_mag(e_star, r_star, delta)))
}

/// Elastic Hertz contact duration for a head-on collision with no damping
/// (Hertz 1882).
///
/// From energy conservation `1/2 m* v^2 = (2/5) K delta_max^(5/2)` with
/// `K = (4/3) E* sqrt(R*)`:
///
/// `delta_max = (15 m* v^2 / (16 E* sqrt(R*)))^(2/5)`,
/// `t_c = 2 delta_max / v * integral_0^1 (1 - u^(5/2))^(-1/2) du`.
///
/// The integral equals `(2/5) B(2/5, 1/2) = 1.4716375921623523`.
///
/// Terms: PH-04-057
pub fn hertz_contact_time(
    effective_mass: Mass,
    effective_radius: Length,
    effective_modulus: Pressure,
    impact_speed: Velocity,
) -> Result<Time, GranularError> {
    let m = finite_positive("effective_mass", effective_mass.value())?;
    let r = finite_positive("effective_radius", effective_radius.value())?;
    let e = finite_positive("effective_modulus", effective_modulus.value())?;
    let v = finite_positive("impact_speed", impact_speed.value())?;
    let delta_max = ((15.0 * m * v * v) / (16.0 * e * r.sqrt())).powf(0.4);
    let t_c = 2.0 * HERTZ_TIME_INTEGRAL * delta_max / v;
    Ok(Time::new(t_c))
}

/// Mindlin tangential stiffness `k_t = 8 G* sqrt(R* delta)` (Mindlin 1949).
///
/// Terms: PH-04-023, PH-04-057
pub fn mindlin_tangential_stiffness(
    shear_modulus: Pressure,
    effective_radius: Length,
    overlap: Length,
) -> Result<Stiffness, GranularError> {
    let g = finite_positive("shear_modulus", shear_modulus.value())?;
    let r = finite_positive("effective_radius", effective_radius.value())?;
    let d = finite_non_negative("overlap", overlap.value())?;
    Ok(Stiffness::new(mindlin_stiffness_raw(g, r, d)))
}

/// Janssen vertical stress at depth `z` in a vertical container with wall
/// friction (Janssen 1895):
///
/// `sigma_v(z) = (rho g R_h / (mu K)) * (1 - exp(-mu K z / R_h))`,
///
/// where `R_h = A / U` is the hydraulic radius (`A`: cross-section area, `U`:
/// wetted perimeter; for a circular cylinder `R_h = R / 2`).
///
/// `rho`, `g`, `R_h`, `mu` and `K` must be positive; `z` non-negative. The
/// frictionless or zero-lateral-pressure limit is outside this function's
/// domain and returns [`GranularError::InvalidParameter`].
///
/// Terms: PH-04-025, PH-04-058
pub fn jansen_vertical_stress(
    depth: Length,
    bulk_density: Density,
    gravity: Acceleration,
    hydraulic_radius: Length,
    wall_friction: Dimensionless,
    lateral_pressure_ratio: Dimensionless,
) -> Result<Pressure, GranularError> {
    let z = finite_non_negative("depth", depth.value())?;
    let rho = finite_positive("bulk_density", bulk_density.value())?;
    let g = finite_non_negative("gravity", gravity.value())?;
    let rh = finite_positive("hydraulic_radius", hydraulic_radius.value())?;
    let mu = finite_positive("wall_friction", wall_friction.value())?;
    let k = finite_positive("lateral_pressure_ratio", lateral_pressure_ratio.value())?;
    let scale = rho * g * rh / (mu * k);
    let x = mu * k * z / rh;
    Ok(Pressure::new(-scale * (-x).exp_m1()))
}

/// Janssen saturation stress
/// `sigma_v(infinity) = rho g R_h / (mu K)`.
///
/// Terms: PH-04-025, PH-04-058
pub fn jansen_saturation_stress(
    bulk_density: Density,
    gravity: Acceleration,
    hydraulic_radius: Length,
    wall_friction: Dimensionless,
    lateral_pressure_ratio: Dimensionless,
) -> Result<Pressure, GranularError> {
    let rho = finite_positive("bulk_density", bulk_density.value())?;
    let g = finite_non_negative("gravity", gravity.value())?;
    let rh = finite_positive("hydraulic_radius", hydraulic_radius.value())?;
    let mu = finite_positive("wall_friction", wall_friction.value())?;
    let k = finite_positive("lateral_pressure_ratio", lateral_pressure_ratio.value())?;
    Ok(Pressure::new(rho * g * rh / (mu * k)))
}

/// Coulomb critical slope angle `theta_c = atan(mu)` for an infinite
/// cohesionless slope (Coulomb 1776; Mohr-Coulomb criterion).
///
/// Terms: PH-04-060
pub fn coulomb_critical_angle(friction: Dimensionless) -> Result<Angle, GranularError> {
    let mu = finite_non_negative("friction", friction.value())?;
    Ok(Angle::new(mu.atan()))
}

/// Tests the infinite-slope Coulomb stability condition `tan theta <= mu`.
///
/// Returns `true` when the slope is stable. Fails for negative friction or
/// non-finite inputs.
///
/// Terms: PH-04-060
pub fn coulomb_slope_stable(
    slope_angle: Angle,
    friction: Dimensionless,
) -> Result<bool, GranularError> {
    let theta = slope_angle.value();
    let mu = finite_non_negative("friction", friction.value())?;
    if !theta.is_finite() {
        return Err(GranularError::InvalidParameter("slope_angle"));
    }
    Ok(theta.tan() <= mu)
}
