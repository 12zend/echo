//! Electrorheological and magnetorheological yield stress and Bingham slit flow.
//!
//! ER: `tau_y = C phi beta^2 eps0 eps_f E^2`, `beta = (eps_p - eps_f)/(eps_p + 2 eps_f)`.
//! MR: `tau_y = C phi beta_m^2 mu0 H^2`, `beta_m = (mu_p - mu_f)/(mu_p + 2 mu_f)`.
//! Bingham slit flow uses the analytic Buckingham–Reiner velocity profile with
//! wall stress `tau_w` and half gap `h`.
//!
//! References: Winslow (1949); Bingham (1922); Buckingham (1921). Editions unverified.
//!
//! Terms: PH-07-070

use echo_core::units::{Length, Pressure, Velocity};

use super::{MagneticFieldStrength, MagneticMediaError, Viscosity};
use crate::plasma::ElectricField;
use crate::plasma::constants::{EPSILON_0, MU_0};

fn positive(value: f64, what: &'static str) -> Result<f64, MagneticMediaError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MagneticMediaError::InvalidInput(what))
    }
}

fn nonnegative(value: f64, what: &'static str) -> Result<f64, MagneticMediaError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(MagneticMediaError::InvalidInput(what))
    }
}

fn volume_fraction(phi: f64) -> Result<f64, MagneticMediaError> {
    if phi.is_finite() && (0.0..=1.0).contains(&phi) {
        Ok(phi)
    } else {
        Err(MagneticMediaError::InvalidInput("volume fraction"))
    }
}

/// Electrorheological yield stress `tau_y` in Pa.
///
/// Terms: PH-07-070
pub fn er_yield_stress(
    volume_fraction_value: f64,
    particle_relative_permittivity: f64,
    fluid_relative_permittivity: f64,
    field: ElectricField,
    coefficient: f64,
) -> Result<Pressure, MagneticMediaError> {
    let phi = volume_fraction(volume_fraction_value)?;
    let ep = positive(particle_relative_permittivity, "particle permittivity")?;
    let ef = positive(fluid_relative_permittivity, "fluid permittivity")?;
    let e = field.value();
    if !e.is_finite() {
        return Err(MagneticMediaError::InvalidInput("electric field"));
    }
    let c = nonnegative(coefficient, "coefficient")?;
    let beta = (ep - ef) / (ep + 2.0 * ef);
    Ok(Pressure::new(
        c * phi * beta * beta * EPSILON_0 * ef * e * e,
    ))
}

/// Magnetorheological yield stress `tau_y` in Pa.
///
/// Terms: PH-07-070
pub fn mr_yield_stress(
    volume_fraction_value: f64,
    particle_relative_permeability: f64,
    fluid_relative_permeability: f64,
    field: MagneticFieldStrength,
    coefficient: f64,
) -> Result<Pressure, MagneticMediaError> {
    let phi = volume_fraction(volume_fraction_value)?;
    let mp = positive(particle_relative_permeability, "particle permeability")?;
    let mf = positive(fluid_relative_permeability, "fluid permeability")?;
    let h = field.value();
    if !h.is_finite() {
        return Err(MagneticMediaError::InvalidInput("magnetic field"));
    }
    let c = nonnegative(coefficient, "coefficient")?;
    let beta = (mp - mf) / (mp + 2.0 * mf);
    Ok(Pressure::new(c * phi * beta * beta * MU_0 * h * h))
}

/// Velocity profile of a Bingham fluid in a slit between plates at `y = +-h`.
///
/// Terms: PH-07-070
#[derive(Debug, Clone, PartialEq)]
pub struct BinghamProfile {
    /// Position across the gap, from `-h` to `+h` (m).
    pub positions: Vec<Length>,
    /// Velocity along the slit (m s^-1).
    pub velocities: Vec<Velocity>,
    /// Half-width of the unyielded plug (m).
    pub plug_half_width: Length,
}

/// Analytic Buckingham–Reiner velocity profile of a Bingham slit flow.
///
/// `wall_stress` is the shear stress at the wall `|tau_w|`, `yield_stress` the
/// Bingham yield stress `tau_y`, `half_gap` the half distance between plates,
/// and `viscosity` the plastic viscosity. When `|tau_w| <= tau_y` the material
/// does not flow and the profile is identically zero.
///
/// Terms: PH-07-070
pub fn bingham_slit_velocity(
    wall_stress: Pressure,
    yield_stress: Pressure,
    half_gap: Length,
    viscosity: Viscosity,
    samples: usize,
) -> Result<BinghamProfile, MagneticMediaError> {
    let tau_w = nonnegative(wall_stress.value(), "wall stress")?;
    let tau_y = nonnegative(yield_stress.value(), "yield stress")?;
    let h = positive(half_gap.value(), "half gap")?;
    let eta = positive(viscosity.value(), "viscosity")?;
    if samples < 2 {
        return Err(MagneticMediaError::InvalidInput("samples"));
    }
    let mut positions = Vec::with_capacity(samples);
    let mut velocities = Vec::with_capacity(samples);
    let (y0, plug_velocity) = if tau_w <= tau_y {
        (h, 0.0)
    } else {
        let y0 = h * tau_y / tau_w;
        let up = tau_w * (h * h - y0 * y0) / (2.0 * eta * h) - tau_y * (h - y0) / eta;
        (y0, up)
    };
    for i in 0..samples {
        let y = -h + 2.0 * h * i as f64 / (samples - 1) as f64;
        let ay = y.abs();
        let u = if tau_w <= tau_y || ay <= y0 {
            plug_velocity
        } else {
            tau_w * (h * h - ay * ay) / (2.0 * eta * h) - tau_y * (h - ay) / eta
        };
        positions.push(Length::new(y));
        velocities.push(Velocity::new(u));
    }
    Ok(BinghamProfile {
        positions,
        velocities,
        plug_half_width: Length::new(y0),
    })
}
