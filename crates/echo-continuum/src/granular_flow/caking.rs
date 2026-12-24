//! Caking: pendular liquid bridges, Young-Dupré surface energies and capillary
//! pull-off force (T1).
//!
//! Dupré: `W_ad = gamma_sv + gamma_lv - gamma_sl`.
//! Young: `cos(theta) = (gamma_sv - gamma_sl) / gamma_lv`.
//! Pendular capillary force: sphere-plane `F = 4 pi R gamma_lv cos(theta)`;
//! two spheres with radii `R1`, `R2` use the effective radius
//! `R_eff = R1 R2 / (R1 + R2)`, so `F = 4 pi R_eff gamma_lv cos(theta)`,
//! which equals `2 pi R gamma_lv cos(theta)` for equal spheres.
//!
//! Terms: PH-04-061

use echo_core::units::{Force, Length, Volume};

use super::{GranularFlowError, SurfaceEnergy, non_negative, positive};

/// Dupré work of adhesion `W_ad = gamma_sv + gamma_lv - gamma_sl`.
///
/// Terms: PH-04-061
pub fn surface_work(
    gamma_sv: SurfaceEnergy,
    gamma_sl: SurfaceEnergy,
    gamma_lv: SurfaceEnergy,
) -> Result<SurfaceEnergy, GranularFlowError> {
    let sv = non_negative("gamma_sv", gamma_sv.value())?;
    let sl = non_negative("gamma_sl", gamma_sl.value())?;
    let lv = non_negative("gamma_lv", gamma_lv.value())?;
    Ok(SurfaceEnergy::new(sv + lv - sl))
}

/// Young contact angle `theta = acos((gamma_sv - gamma_sl) / gamma_lv)`.
///
/// Terms: PH-04-061
pub fn contact_angle_young(
    gamma_sv: SurfaceEnergy,
    gamma_sl: SurfaceEnergy,
    gamma_lv: SurfaceEnergy,
) -> Result<echo_core::units::Dimensionless, GranularFlowError> {
    let sv = non_negative("gamma_sv", gamma_sv.value())?;
    let sl = non_negative("gamma_sl", gamma_sl.value())?;
    let lv = positive("gamma_lv", gamma_lv.value())?;
    let cos = (sv - sl) / lv;
    if !(-1.0..=1.0).contains(&cos) {
        return Err(GranularFlowError::InvalidParameter("young_cos_theta"));
    }
    Ok(echo_core::units::Dimensionless::new(cos.acos()))
}

/// Sphere-plane pendular capillary force `F = 4 pi R gamma cos(theta)`.
///
/// Terms: PH-04-061
pub fn capillary_force_sphere_plane(
    radius: Length,
    surface_tension: SurfaceEnergy,
    contact_angle: echo_core::units::Dimensionless,
) -> Result<Force, GranularFlowError> {
    let r = positive("radius", radius.value())?;
    let gamma = positive("surface_tension", surface_tension.value())?;
    let theta = contact_angle.value();
    if !theta.is_finite() {
        return Err(GranularFlowError::InvalidParameter("contact_angle"));
    }
    Ok(Force::new(
        4.0 * core::f64::consts::PI * r * gamma * theta.cos(),
    ))
}

/// Two-sphere pendular capillary force with effective radius `R1 R2/(R1+R2)`.
///
/// For equal radii this is `2 pi R gamma cos(theta)`.
///
/// Terms: PH-04-061
pub fn capillary_force_spheres(
    radius_1: Length,
    radius_2: Length,
    surface_tension: SurfaceEnergy,
    contact_angle: echo_core::units::Dimensionless,
) -> Result<Force, GranularFlowError> {
    let r1 = positive("radius_1", radius_1.value())?;
    let r2 = positive("radius_2", radius_2.value())?;
    let gamma = positive("surface_tension", surface_tension.value())?;
    let theta = contact_angle.value();
    if !theta.is_finite() {
        return Err(GranularFlowError::InvalidParameter("contact_angle"));
    }
    let r_eff = r1 * r2 / (r1 + r2);
    Ok(Force::new(
        4.0 * core::f64::consts::PI * r_eff * gamma * theta.cos(),
    ))
}

/// Sums volumes when liquid bridges coalesce (liquid volume is conserved).
///
/// Terms: PH-04-061
pub fn merge_bridges(volumes: &[Volume]) -> Result<Volume, GranularFlowError> {
    let mut sum = 0.0_f64;
    for v in volumes {
        sum += non_negative("bridge_volume", v.value())?;
    }
    Ok(Volume::new(sum))
}
