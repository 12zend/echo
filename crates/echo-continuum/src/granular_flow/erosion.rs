//! Particle and shear erosion (T1).
//!
//! Particle erosion follows the empirical form of the card,
//! `E = K_e v^n f(alpha)`: `E` is the removed mass per impact mass, `v` the
//! impact speed, `n` the velocity exponent and `f(alpha)` the angle factor.
//! The ductile shape function `f_d = sin(alpha) cos^4(alpha)` peaks at
//! `atan(1/2) = 26.6 deg`, inside the 20-30 deg band of Finnie's cutting
//! model; the brittle shape function `f_b = sin^2(alpha)` peaks at 90 deg.
//! These shape functions are laboratory forms with the qualitative peaks of
//! the card and are not fitted to a measured data set (unverified).
//!
//! Shear erosion is the Partheniades threshold law
//! `rate = K_s max(0, tau - tau_c)^a`.
//!
//! Terms: PH-04-015

use echo_core::units::{Density, Dimensionless, Length, Mass, Pressure, Velocity};

use super::{ArealMass, GranularFlowError, MassFluxDensity, non_negative, positive};

/// Maximum of `sin(alpha) cos^4(alpha)` at `tan(alpha) = 1/2`.
const DUCTILE_PEAK: f64 = 0.286_216_747_330_708_5;

/// Validates an incidence angle in `[0, pi/2]`.
fn angle_in_range(angle: f64) -> Result<f64, GranularFlowError> {
    if angle.is_finite() && (0.0..=core::f64::consts::FRAC_PI_2).contains(&angle) {
        Ok(angle)
    } else {
        Err(GranularFlowError::InvalidParameter("impact_angle"))
    }
}

/// Ductile-material angular factor `f_d(alpha) = sin(alpha) cos^4(alpha) / max`.
///
/// Peaks at `atan(1/2) = 26.565 deg`. Zero at 0 and 90 deg.
///
/// Terms: PH-04-015
pub fn ductile_angle_factor(angle: Dimensionless) -> Result<Dimensionless, GranularFlowError> {
    let a = angle_in_range(angle.value())?;
    let s = a.sin();
    let c = a.cos();
    Ok(Dimensionless::new(s * c.powi(4) / DUCTILE_PEAK))
}

/// Brittle-material angular factor `f_b(alpha) = sin^2(alpha)`.
///
/// Peaks at 90 deg and is zero at 0 deg.
///
/// Terms: PH-04-015
pub fn brittle_angle_factor(angle: Dimensionless) -> Result<Dimensionless, GranularFlowError> {
    let a = angle_in_range(angle.value())?;
    let s = a.sin();
    Ok(Dimensionless::new(s * s))
}

/// Particle erosion `E = K_e v^n f(alpha)` (removed mass per impact mass).
///
/// `coefficient` is `K_e` in `(m s^-1)^-n`; the laboratory defaults are
/// unverified material-pair constants.
///
/// Terms: PH-04-015
pub fn particle_erosion_rate(
    coefficient: f64,
    velocity: Velocity,
    exponent: Dimensionless,
    angle: Dimensionless,
    brittle: bool,
) -> Result<Dimensionless, GranularFlowError> {
    let k = positive("erosion_coefficient", coefficient)?;
    let v = non_negative("impact_velocity", velocity.value())?;
    let n = positive("velocity_exponent", exponent.value())?;
    let f = if brittle {
        brittle_angle_factor(angle)?
    } else {
        ductile_angle_factor(angle)?
    };
    Ok(Dimensionless::new(k * v.powf(n) * f.value()))
}

/// Shear erosion rate below/above the critical bed shear stress.
///
/// `rate = coefficient * max(0, tau - tau_c)^a` in kg m^-2 s^-1; the
/// coefficient carries the remaining units `kg m^-2 s^-1 Pa^-a`.
///
/// Terms: PH-04-015
pub fn shear_erosion_rate(
    coefficient: f64,
    shear_stress: Pressure,
    critical_stress: Pressure,
    exponent: Dimensionless,
) -> Result<MassFluxDensity, GranularFlowError> {
    let k = positive("shear_erosion_coefficient", coefficient)?;
    let tau = non_negative("shear_stress", shear_stress.value())?;
    let tau_c = non_negative("critical_stress", critical_stress.value())?;
    let a = positive("failure_exponent", exponent.value())?;
    if tau <= tau_c {
        return Ok(MassFluxDensity::new(0.0));
    }
    Ok(MassFluxDensity::new(k * (tau - tau_c).powf(a)))
}

/// Result of eroding a wavy surface by a uniform particle flux.
///
/// Terms: PH-04-015
#[derive(Clone, Debug, PartialEq)]
pub struct ErosionField {
    /// Side length of the square target patch (m).
    pub side: Length,
    /// Grid points per side.
    pub grid: usize,
    /// Erosion depth in row order (m), length `grid * grid`.
    pub depth: Vec<Length>,
    /// Removed mass recorded from the impact bookkeeping (kg).
    pub removed_mass: Mass,
}

/// Erodes a wavy surface `h(x) = amplitude cos(2 pi x / wavelength)` by a
/// uniform particle fluence at incidence angle `base_angle`.
///
/// The local incidence angle is `base_angle + atan(dh/dx)` clamped to
/// `[0, pi/2]`; each cell loses `depth = E(alpha) * fluence / rho_target`.
///
/// Terms: PH-04-015
#[allow(clippy::too_many_arguments)]
pub fn erode_wavy_surface(
    coefficient: f64,
    velocity: Velocity,
    exponent: Dimensionless,
    target_density: Density,
    fluence: ArealMass,
    base_angle: Dimensionless,
    amplitude: Length,
    wavelength: Length,
    side: Length,
    grid: usize,
) -> Result<ErosionField, GranularFlowError> {
    let rho = positive("target_density", target_density.value())?;
    let flu = non_negative("fluence", fluence.value())?;
    let a0 = angle_in_range(base_angle.value())?;
    let amp = non_negative("amplitude", amplitude.value())?;
    let lam = positive("wavelength", wavelength.value())?;
    let lx = positive("side", side.value())?;
    if grid < 2 {
        return Err(GranularFlowError::InvalidParameter("grid"));
    }
    let dx = lx / grid as f64;
    let cell_area = dx * dx;
    let mut depth = Vec::with_capacity(grid * grid);
    let mut removed_mass = 0.0_f64;
    for _iy in 0..grid {
        for ix in 0..grid {
            let x = -0.5 * lx + (ix as f64 + 0.5) * dx;
            let slope =
                -amp * (core::f64::consts::TAU / lam) * (core::f64::consts::TAU * x / lam).sin();
            let local = (a0 + slope.atan()).clamp(0.0, core::f64::consts::FRAC_PI_2);
            let e = particle_erosion_rate(
                coefficient,
                velocity,
                exponent,
                Dimensionless::new(local),
                false,
            )?;
            let d = e.value() * flu / rho;
            depth.push(Length::new(d));
            removed_mass += e.value() * flu * cell_area;
        }
    }
    Ok(ErosionField {
        side: Length::new(lx),
        grid,
        depth,
        removed_mass: Mass::new(removed_mass),
    })
}
