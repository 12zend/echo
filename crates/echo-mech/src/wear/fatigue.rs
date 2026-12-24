//! Rolling contact fatigue (PH-25-008).
//!
//! Hertz point and line contacts (PH-25-002), the subsurface maximum shear stress
//! (PH-25-002), and the ISO 281 basic rating life
//! `L10 = (C/P)^p` with `p = 3` for ball and `p = 10/3` for roller bearings
//! (card eq. 4, version unverified) with linear Miner damage accumulation.
//!
//! Terms: PH-25-008

use echo_core::units::{Dimensionless, Force, Length, Pressure};

use crate::tribology::hertz::{
    ElasticBody, HertzError, LinearLoad, line_contact, sphere_on_plane, sphere_on_sphere,
};
use crate::tribology::subsurface::{
    MaxShear, line_max_shear, sphere_axis_stress, sphere_max_shear,
};

use super::{WearError, require_finite, require_non_negative, require_positive};

/// Result of a point (spherical) Hertz contact.
///
/// Terms: PH-25-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointContact {
    /// Contact radius `a` (m).
    pub contact_radius: Length,
    /// Maximum contact pressure `p0` (Pa).
    pub max_pressure: Pressure,
    /// Mean contact pressure `F / (pi a^2)` (Pa).
    pub mean_pressure: Pressure,
    /// Elastic approach `delta = a^2 / R` (m).
    pub approach: Length,
    /// Reduced modulus `E*` (Pa).
    pub reduced_modulus: Pressure,
    /// Reduced radius `R*` (m).
    pub reduced_radius: Length,
}

/// Result of a line (cylindrical) Hertz contact.
///
/// Terms: PH-25-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineHertzContact {
    /// Contact half-width `b` (m).
    pub half_width: Length,
    /// Maximum pressure `p0 = 2 w'/(pi b)` (Pa).
    pub max_pressure: Pressure,
    /// Reduced modulus `E*` (Pa).
    pub reduced_modulus: Pressure,
    /// Reduced radius `R` (m).
    pub reduced_radius: Length,
}

fn map_hertz(e: HertzError) -> WearError {
    match e {
        HertzError::NonPositive(name) => WearError::InvalidInput {
            quantity: name,
            reason: "must be strictly positive",
        },
        HertzError::PoissonOutOfRange => WearError::OutOfRange {
            quantity: "Poisson ratio",
            range: "-1 < nu < 0.5",
        },
    }
}

/// Point Hertz contact of a sphere of reduced radius `radius` with force `force` and
/// two elastic bodies.
///
/// `radius` is the effective radius `R*` (`1/R* = 1/R1 + 1/R2`); use
/// [`point_contact_sphere_on_sphere`] for two spheres.
///
/// # Errors
///
/// Propagates invalid radius, force, moduli or Poisson ratios.
///
/// Terms: PH-25-008
pub fn point_contact(
    force: Force,
    reduced_radius: Length,
    bodies: [ElasticBody; 2],
) -> Result<PointContact, WearError> {
    require_positive(force.value(), "normal force")?;
    require_positive(reduced_radius.value(), "reduced radius")?;
    let c = sphere_on_plane(force, reduced_radius, bodies).map_err(map_hertz)?;
    Ok(PointContact {
        contact_radius: c.contact_radius,
        max_pressure: c.max_pressure,
        mean_pressure: c.mean_pressure,
        approach: c.approach,
        reduced_modulus: c.reduced_modulus,
        reduced_radius: c.reduced_radius,
    })
}

/// Point Hertz contact between two elastic spheres of radii `r1`, `r2`.
///
/// Terms: PH-25-008
pub fn point_contact_sphere_on_sphere(
    force: Force,
    r1: Length,
    body1: ElasticBody,
    r2: Length,
    body2: ElasticBody,
) -> Result<PointContact, WearError> {
    require_positive(force.value(), "normal force")?;
    let c = sphere_on_sphere(force, r1, body1, r2, body2).map_err(map_hertz)?;
    Ok(PointContact {
        contact_radius: c.contact_radius,
        max_pressure: c.max_pressure,
        mean_pressure: c.mean_pressure,
        approach: c.approach,
        reduced_modulus: c.reduced_modulus,
        reduced_radius: c.reduced_radius,
    })
}

/// Line Hertz contact of a cylinder of radius `radius` on a plane with load per length
/// `load_per_length`.
///
/// Terms: PH-25-008
pub fn line_contact_result(
    load_per_length: LinearLoad,
    radius: Length,
    bodies: [ElasticBody; 2],
) -> Result<LineHertzContact, WearError> {
    require_positive(load_per_length.value(), "load per length")?;
    require_positive(radius.value(), "cylinder radius")?;
    let c = line_contact(load_per_length, radius, bodies).map_err(map_hertz)?;
    Ok(LineHertzContact {
        half_width: c.half_width,
        max_pressure: c.max_pressure,
        reduced_modulus: c.reduced_modulus,
        reduced_radius: c.reduced_radius,
    })
}

/// Subsurface maximum shear stress and depth below a circular Hertz contact.
///
/// Terms: PH-25-008
pub fn subsurface_max_shear(
    max_pressure: Pressure,
    contact_radius: Length,
    poisson: Dimensionless,
) -> Result<MaxShear, WearError> {
    require_positive(max_pressure.value(), "maximum contact pressure p0")?;
    require_positive(contact_radius.value(), "contact radius a")?;
    let nu = require_finite(poisson.value(), "Poisson ratio")?;
    if !(-1.0 < nu && nu < 0.5) {
        return Err(WearError::OutOfRange {
            quantity: "Poisson ratio",
            range: "-1 < nu < 0.5",
        });
    }
    Ok(sphere_max_shear(max_pressure, contact_radius, poisson))
}

/// Subsurface maximum shear stress below a line Hertz contact.
///
/// Terms: PH-25-008
pub fn subsurface_line_max_shear(
    max_pressure: Pressure,
    half_width: Length,
    poisson: Dimensionless,
    panels: usize,
) -> Result<MaxShear, WearError> {
    require_positive(max_pressure.value(), "maximum contact pressure p0")?;
    require_positive(half_width.value(), "contact half-width b")?;
    let nu = require_finite(poisson.value(), "Poisson ratio")?;
    if !(-1.0 < nu && nu < 0.5) {
        return Err(WearError::OutOfRange {
            quantity: "Poisson ratio",
            range: "-1 < nu < 0.5",
        });
    }
    if panels == 0 {
        return Err(WearError::InvalidInput {
            quantity: "panels",
            reason: "must be positive",
        });
    }
    Ok(line_max_shear(max_pressure, half_width, poisson, panels))
}

/// Magnitude of the in-plane shear stress `(sigma_r - sigma_z)/2` on the axis of a
/// circular Hertz contact at depth `depth` below the surface.
///
/// Terms: PH-25-008
pub fn axis_shear_at_depth(
    max_pressure: Pressure,
    contact_radius: Length,
    poisson: Dimensionless,
    depth: Length,
) -> Result<Pressure, WearError> {
    require_positive(max_pressure.value(), "maximum contact pressure p0")?;
    require_positive(contact_radius.value(), "contact radius a")?;
    let nu = require_finite(poisson.value(), "Poisson ratio")?;
    let z = require_finite(depth.value(), "depth")?;
    if z < 0.0 {
        return Err(WearError::InvalidInput {
            quantity: "depth",
            reason: "must be non-negative",
        });
    }
    let s = sphere_axis_stress(
        max_pressure,
        contact_radius,
        Length::new(z),
        Dimensionless::new(nu),
    );
    Ok(Pressure::new(
        0.5 * (s.sigma_r.value() - s.sigma_z.value()).abs(),
    ))
}

/// ISO 281 basic rating life `L10 = (C/P)^p` in units of `10^6` revolutions.
///
/// Terms: PH-25-008
pub fn l10_life(
    dynamic_load_rating: Force,
    equivalent_load: Force,
    exponent: Dimensionless,
) -> Result<Dimensionless, WearError> {
    let c = require_positive(dynamic_load_rating.value(), "dynamic load rating C")?;
    let p_load = require_positive(equivalent_load.value(), "equivalent load P")?;
    let p = require_finite(exponent.value(), "life exponent p")?;
    if p <= 0.0 {
        return Err(WearError::OutOfRange {
            quantity: "life exponent p",
            range: "p > 0",
        });
    }
    Ok(Dimensionless::new((c / p_load).powf(p)))
}

/// Miner linear damage `D = N / L10` for `cycles_millions` million revolutions.
///
/// Failure is reached at `D = 1`.
///
/// Terms: PH-25-008
pub fn miner_damage(
    cycles_millions: Dimensionless,
    life_millions: Dimensionless,
) -> Result<Dimensionless, WearError> {
    let n = require_non_negative(cycles_millions.value(), "cycle count N")?;
    let l = require_positive(life_millions.value(), "life L10")?;
    Ok(Dimensionless::new(n / l))
}
