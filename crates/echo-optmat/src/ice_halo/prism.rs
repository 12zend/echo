//! Analytic minimum-deviation relations for ice prisms.
//!
//! Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
//!
//! A hexagonal ice prism realizes 60° prisms (two prism faces whose outward
//! normals differ by 120°, i.e. two faces with one face between them), 90°
//! prisms (a basal face and a prism face), and parallel slabs (faces whose
//! outward normals are opposite). The entries below give the closed-form
//! relations used to check the ray tracer.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_3, PI};

use super::HaloError;

fn check_index(n_ice: f64) -> Result<(), HaloError> {
    if n_ice.is_finite() && n_ice > 1.0 {
        Ok(())
    } else {
        Err(HaloError::InvalidRefractiveIndex)
    }
}

/// Minimum deviation angle of a prism in air, in radians.
///
/// `apex_angle` is the angle `A` between the two refracting faces measured
/// inside the prism; the surrounding medium has index 1 and the prism has real
/// index `n_ice`.
///
/// In the symmetric passage (angle of incidence equals angle of emergence
/// `i`, internal angles `r = r' = A/2`) Snell's law gives
/// `sin i = n sin(A/2)` and the deviation is
/// `D_min = 2 i − A = 2 asin(n sin(A/2)) − A`.
///
/// Reference: Born & Wolf, *Principles of Optics*, sec. 4.4.1 (prism
/// deviation); Greenler, *Science* 208, 67 (1980) for the ice-halo geometry.
///
/// Terms: PH-08-054, PH-08-113
pub fn minimum_deviation(n_ice: f64, apex_angle: f64) -> Result<f64, HaloError> {
    check_index(n_ice)?;
    if !(apex_angle.is_finite() && apex_angle > 0.0 && apex_angle < PI) {
        return Err(HaloError::InvalidApexAngle);
    }
    let s = n_ice * (0.5 * apex_angle).sin();
    if s > 1.0 {
        return Err(HaloError::TotalInternalReflection);
    }
    Ok(2.0 * s.asin() - apex_angle)
}

/// Azimuth offset of a parhelion (幻日) from the sun, in radians, for a
/// horizontally lying hexagonal plate at solar elevation `sun_elevation`
/// (radians above the horizon).
///
/// For a vertical prism edge, the vertical component of the wave vector is
/// conserved through the two vertical prism faces. The horizontal projection
/// therefore behaves as a two-dimensional prism in air with the same 60° apex
/// angle and an effective index
/// `n_eff = sqrt(n² − sin² h) / cos h`,
/// so the minimum horizontal deviation is
/// `D_az = 2 asin(n_eff sin 30°) − 60°`.
/// The parhelion sits at the same elevation as the sun, at azimuth offset
/// `±D_az` (minimum deviation is the bright inner edge of each parhelion).
///
/// Reference: Greenler, *Science* 208, 67 (1980); Tape & Moilanen,
/// *Atmospheric Halos* (AGU, 2006). Formula derived from Snell's law above.
///
/// Terms: PH-08-113
pub fn parhelion_azimuth_offset(n_ice: f64, sun_elevation: f64) -> Result<f64, HaloError> {
    check_index(n_ice)?;
    if !(sun_elevation.is_finite() && sun_elevation.abs() < FRAC_PI_2) {
        return Err(HaloError::InvalidSunElevation);
    }
    let sin_h = sun_elevation.sin();
    let cos_h = sun_elevation.cos();
    let n_eff = (n_ice * n_ice - sin_h * sin_h).sqrt() / cos_h;
    let s = n_eff * (0.5 * FRAC_PI_3).sin();
    if s > 1.0 {
        return Err(HaloError::TotalInternalReflection);
    }
    Ok(2.0 * s.asin() - FRAC_PI_3)
}

/// Maximum solar elevation, in radians, for which a ray entering the
/// horizontal top basal face of a horizontally oriented plate can exit through
/// a vertical prism face without total internal reflection.
///
/// Inside the ice the horizontal wave-vector component is `cos h` and the
/// vertical component is `−sqrt(n² − cos² h)` (wave-vector units `k0`).
/// At a vertical face whose normal is aligned with the horizontal ray the
/// internal incidence angle satisfies `cos i = cos h / n`; transmission
/// requires `sin t = n sin i < 1`, i.e.
/// `n² − cos² h < 1`, or `h < arccos(sqrt(n² − 1))`.
/// At larger elevation no azimuth of the hexagonal plate transmits directly
/// from the top basal face to a prism face, so the circumzenith arc (環天頂アーク)
/// disappears. For `n² >= 2` the threshold is zero and this returns
/// [`HaloError::TotalInternalReflection`].
///
/// Reference: Tape & Moilanen, *Atmospheric Halos* (AGU, 2006); geometry
/// derived from Snell's law above. For `n = 1.31` this is 32.19°.
///
/// Terms: PH-08-115
pub fn circumzenith_sun_elevation_limit(n_ice: f64) -> Result<f64, HaloError> {
    check_index(n_ice)?;
    let v = n_ice * n_ice - 1.0;
    if v >= 1.0 {
        return Err(HaloError::TotalInternalReflection);
    }
    Ok(v.sqrt().acos())
}
