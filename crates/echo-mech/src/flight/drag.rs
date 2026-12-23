//! Drag on a sphere across a wide Reynolds-number range.
//!
//! The drag force acts opposite to the relative velocity of the body with respect
//! to the fluid. Three models are provided:
//!
//! - Stokes linear drag `F = 6π μ R v_rel`, valid for `Re << 1`.
//! - Quadratic drag `F = ½ ρ C_D A |v_rel| v_rel` with a caller-supplied constant `C_D`.
//! - Sphere correlation with `C_D(Re)` from Morrison (2013).
//!
//! # Sphere drag correlation
//!
//! Source: F. A. Morrison, "Data Correlation for Drag Coefficient for Sphere",
//! Michigan Technological University (2013; revised 2016). The correlation is
//! reproduced here as
//!
//! ```text
//! C_D = 24/Re
//!     + 2.6 a / (1 + a^1.52)
//!     + 0.411 x^-7.94 / (1 + x^-8)
//!     + Re^0.8 / 461000
//! ```
//!
//! with `a = Re/5` and `x = Re/263000`. The term `x^-7.94 / (1 + x^-8)` is
//! evaluated in the algebraically equivalent form `x^0.06 / (1 + x^8)` to avoid
//! overflow at small `Re`. The correlation constants were checked against
//! secondary reproductions; the primary PDF was not opened during this task, so
//! the primary source itself is **unverified**.
//!
//! Supported range: `0 < Re <= 1e6` (incompressible flow; above about `3e5` the
//! correlation describes the drag crisis; compressibility is not modelled).
//! Outside that range the function returns [`FlightError::ReynoldsOutOfRange`].
//!
//! Terms: PH-03-028 (drag), PH-03-005 (falling), PH-03-006 (projectile)

use crate::flight::FlightError;
use crate::flight::vector::Vector3;
use echo_core::math::Vec3;
use echo_core::units::{Area, Density, Dimensionless, Force, Length, Velocity};

/// Dynamic viscosity, `M L^-1 T^-1` (Pa s = kg m^-1 s^-1).
///
/// Terms: PH-03-028
pub type DynamicViscosity = echo_core::units::Quantity<
    echo_core::units::Dim<
        typenum::consts::N1,
        typenum::consts::P1,
        typenum::consts::N1,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
    >,
>;

/// Upper Reynolds number of the Morrison sphere drag correlation used here.
///
/// Terms: PH-03-028
pub const SPHERE_DRAG_MAX_REYNOLDS: f64 = 1.0e6;

/// Drag model for a body moving through a fluid.
///
/// Terms: PH-03-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DragLaw {
    /// No aerodynamic drag. Useful for vacuum projectiles.
    ///
    /// Terms: PH-03-028
    None,
    /// Stokes drag `F = 6π μ R v_rel` (low Reynolds number).
    ///
    /// Terms: PH-03-028
    Stokes,
    /// Quadratic drag with a constant drag coefficient supplied by the caller.
    ///
    /// Terms: PH-03-028
    Quadratic {
        /// Constant drag coefficient `C_D`.
        coefficient: Dimensionless,
    },
    /// Quadratic drag with `C_D(Re)` from the Morrison (2013) sphere correlation.
    ///
    /// Terms: PH-03-028
    SphereMorrison,
}

/// Returns the sphere drag coefficient from the Morrison (2013) correlation.
///
/// The Reynolds number uses the sphere diameter as the length scale.
///
/// # Errors
///
/// Returns [`FlightError::ReynoldsOutOfRange`] when `Re > 1e6` and
/// [`FlightError::InvalidArgument`] when `Re <= 0` or not finite.
///
/// Terms: PH-03-028
pub fn sphere_drag_coefficient(reynolds: Dimensionless) -> Result<Dimensionless, FlightError> {
    let re = reynolds.value();
    if !re.is_finite() || re <= 0.0 {
        return Err(FlightError::InvalidArgument(
            "Reynolds number must be positive and finite",
        ));
    }
    if re > SPHERE_DRAG_MAX_REYNOLDS {
        return Err(FlightError::ReynoldsOutOfRange { reynolds: re });
    }
    let a = re / 5.0;
    let x = re / 263_000.0;
    let cd = 24.0 / re
        + 2.6 * a / (1.0 + a.powf(1.52))
        + 0.411 * x.powf(0.06) / (1.0 + x.powi(8))
        + re.powf(0.8) / 461_000.0;
    Ok(Dimensionless::new(cd))
}

/// Returns the Reynolds number `Re = ρ |v_rel| D / μ` for a sphere.
///
/// `diameter` is `2 R`. The viscosity must be positive and finite.
///
/// # Errors
///
/// Returns [`FlightError::InvalidArgument`] for a non-positive or non-finite
/// viscosity or diameter.
///
/// Terms: PH-03-028
pub fn sphere_reynolds_number(
    fluid_density: Density,
    relative_speed: Velocity,
    diameter: Length,
    viscosity: DynamicViscosity,
) -> Result<Dimensionless, FlightError> {
    let mu = viscosity.value();
    let d = diameter.value();
    if !mu.is_finite() || mu <= 0.0 || !d.is_finite() || d <= 0.0 {
        return Err(FlightError::InvalidArgument(
            "viscosity and diameter must be positive and finite",
        ));
    }
    let re = fluid_density.value() * relative_speed.value().abs() * d / mu;
    Ok(Dimensionless::new(re))
}

/// Stokes drag force `F = -6π μ R v_rel` on a sphere.
///
/// Terms: PH-03-028
pub fn stokes_drag_force(
    viscosity: DynamicViscosity,
    radius: Length,
    relative_velocity: Vector3<Velocity>,
) -> Vector3<Force> {
    let factor = -6.0 * core::f64::consts::PI * viscosity.value() * radius.value();
    relative_velocity.map(|v| Force::new(factor * v.value()))
}

/// Quadratic drag force `F = -½ ρ C_D A |v_rel| v_rel` on a body.
///
/// `relative_velocity` is the body velocity relative to the fluid. The caller
/// supplies the drag coefficient and the reference area (for a sphere the
/// cross-sectional area `π R²`).
///
/// Terms: PH-03-028
pub fn quadratic_drag_force(
    fluid_density: Density,
    drag_coefficient: Dimensionless,
    area: Area,
    relative_velocity: Vector3<Velocity>,
) -> Vector3<Force> {
    let raw = raw_velocity(relative_velocity);
    let speed = raw.norm();
    let factor = -0.5 * fluid_density.value() * drag_coefficient.value() * area.value() * speed;
    relative_velocity.map(|v| Force::new(factor * v.value()))
}

pub(crate) fn raw_velocity(v: Vector3<Velocity>) -> Vec3<f64> {
    Vec3::new(v.x.value(), v.y.value(), v.z.value())
}
