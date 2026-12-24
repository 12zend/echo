//! Earthshine: sunlight reflected by a Lambertian Earth (Bond albedo `A`) illuminates the
//! night side of the Moon, whose surface reflects with the Hapke model of
//! `echo_optmat::regolith`.
//!
//! Geometry: `g` is the lunar phase angle (Sun–Moon–observer), `0` at full Moon and `π` at
//! new Moon. Seen from the Moon the Earth's phase angle is `α = π − g`. The disk-integrated
//! reflectance of a Lambert sphere with Bond albedo `A` is
//! `Φ_L(α) = (2 A / 3) [sin α + (π − α) cos α] / π`, the geometric albedo times the
//! normalized Lambert phase function. The Earth's irradiance at the Moon (on a surface normal
//! to the Earth direction) is `E_earth = E_sun (R_earth / d_Moon)² Φ_L(π − g)`.
//!
//! The Earth is approximated as a point source in the Earth direction (which is the observer
//! direction for an observer near the Earth), so earthshine on a lunar surface element is
//! `L_earth = f_r(μ_e, μ_e, 0) μ_e E_earth` with `μ_e = n · o`. Direct sunlight is
//! `L_sun = f_r(i, e, g) μ_s E_sun`. Both use the Hapke BRDF (Hapke 1981, 1984, 1986 as
//! documented in `echo_optmat::regolith`).
//!
//! Sources: Hapke, *Theory of Reflectance and Emittance Spectroscopy*, 2nd ed. (2012) and the
//! Hapke papers; Lambert phase relation standard (未照合 for the printed edition of Hapke).
//!
//! Terms: PH-08-116

use echo_core::math::Vec3;
use echo_optmat::regolith::{HapkeParams, brdf};

use super::{AppearanceError, finite_nonnegative, finite_positive};

/// Normalized Lambert phase function `φ(α) = [sin α + (π − α) cos α] / π` for phase angle
/// `α` in `[0, π]` radians; `φ(0) = 1`, `φ(π) = 0`.
///
/// Terms: PH-08-116
pub fn lambert_phase(alpha: f64) -> Result<f64, AppearanceError> {
    if !(alpha.is_finite() && (0.0..=std::f64::consts::PI).contains(&alpha)) {
        return Err(AppearanceError::new(format!(
            "phase angle must lie in [0, pi], got {alpha}"
        )));
    }
    Ok((alpha.sin() + (std::f64::consts::PI - alpha) * alpha.cos()) / std::f64::consts::PI)
}

/// Disk-integrated reflectance `Φ_L(α) = (2 A / 3) φ(α)` of a Lambert sphere with Bond albedo
/// `albedo` at phase angle `alpha` radians.
///
/// Terms: PH-08-116
pub fn lambert_sphere_disk_reflectance(albedo: f64, alpha: f64) -> Result<f64, AppearanceError> {
    if !(albedo.is_finite() && (0.0..=1.0).contains(&albedo)) {
        return Err(AppearanceError::new(format!(
            "albedo must lie in [0, 1], got {albedo}"
        )));
    }
    Ok((2.0 / 3.0) * albedo * lambert_phase(alpha)?)
}

/// Irradiance reflected by the Earth onto the Moon, on a plane normal to the Earth direction:
/// `E_earth = E_sun (R_earth / d_Moon)² Φ_L(π − g)`, where `g` is the lunar phase angle
/// (`[0, π]`), `solar_irradiance` is `E_sun` and the two lengths are in metres.
///
/// Terms: PH-08-116
pub fn earth_irradiance_at_moon(
    solar_irradiance: f64,
    earth_radius: f64,
    earth_moon_distance: f64,
    earth_albedo: f64,
    lunar_phase_angle: f64,
) -> Result<f64, AppearanceError> {
    finite_nonnegative("solar irradiance", solar_irradiance)?;
    finite_positive("Earth radius", earth_radius)?;
    finite_positive("Earth–Moon distance", earth_moon_distance)?;
    if !(lunar_phase_angle.is_finite() && (0.0..=std::f64::consts::PI).contains(&lunar_phase_angle))
    {
        return Err(AppearanceError::new(
            "lunar phase angle must lie in [0, pi]",
        ));
    }
    let earth_phase = std::f64::consts::PI - lunar_phase_angle;
    let disk = lambert_sphere_disk_reflectance(earth_albedo, earth_phase)?;
    let ratio = earth_radius / earth_moon_distance;
    Ok(solar_irradiance * ratio * ratio * disk)
}

/// Direct sunlight and earthshine radiance components of a lunar surface element.
///
/// Terms: PH-08-116
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoonRadiance {
    /// Radiance from direct sunlight (same units as `E_sun`, times sr^-1).
    pub direct: f64,
    /// Radiance from earthshine (same units as `E_earth`, times sr^-1).
    pub earthshine: f64,
}

/// Reflected radiance of a lunar surface element with outward unit normal `normal`, given unit
/// directions `sun_dir` (towards the Sun) and `observer_dir` (towards the observer/Earth),
/// solar irradiance `solar_irradiance`, Earth irradiance `earth_irradiance` and Hapke
/// parameters `params`.
///
/// The direct term uses phase angle `g = acos(sun_dir · observer_dir)`. The earthshine term
/// treats the Earth as a point source in the observer direction: `i = e = acos(n · o)` and
/// phase angle 0.
///
/// Terms: PH-08-116
pub fn moon_element_radiance(
    params: &HapkeParams,
    normal: Vec3<f64>,
    sun_dir: Vec3<f64>,
    observer_dir: Vec3<f64>,
    solar_irradiance: f64,
    earth_irradiance: f64,
) -> Result<MoonRadiance, AppearanceError> {
    if normal.norm() <= 0.0 || sun_dir.norm() <= 0.0 || observer_dir.norm() <= 0.0 {
        return Err(AppearanceError::new(
            "directions and normal must be non-zero",
        ));
    }
    let n = normal.normalized();
    let s = sun_dir.normalized();
    let o = observer_dir.normalized();
    let mu_s = n.dot(s);
    let mu_o = n.dot(o);
    let g = s.dot(o).clamp(-1.0, 1.0).acos();
    let direct = if mu_s > 0.0 && mu_o > 0.0 {
        let i = mu_s.clamp(-1.0, 1.0).acos();
        let e = mu_o.clamp(-1.0, 1.0).acos();
        brdf(params, i, e, g) * mu_s * solar_irradiance
    } else {
        0.0
    };
    let earthshine = if mu_o > 0.0 {
        let angle = mu_o.clamp(-1.0, 1.0).acos();
        brdf(params, angle, angle, 0.0) * mu_o * earth_irradiance
    } else {
        0.0
    };
    Ok(MoonRadiance { direct, earthshine })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lambert_phase_limits_and_quadrature() {
        let a = std::f64::consts::FRAC_PI_2;
        let phase = lambert_phase(a).unwrap();
        assert!((phase - 1.0 / std::f64::consts::PI).abs() < 1e-12);
        assert!((lambert_phase(0.0).unwrap() - 1.0).abs() < 1e-12);
        assert!(lambert_phase(std::f64::consts::PI).unwrap().abs() < 1e-12);
    }
}
