//! Fog microphysics and visibility (PH-09-022, T1).
//!
//! - Köhler curve `ln S = A / r - B / r^3` with
//!   `A = 2 sigma M_w / (rho_w R T)` (Köhler 1936; unverified edition).
//! - Monodisperse extinction `beta_ext = n pi r^2 Q_ext`, with `n` from the liquid water
//!   content and the density of water: `beta_ext = 3 LWC Q_ext / (4 rho_w r)`.
//! - Koschmieder visibility `V = -ln(epsilon) / beta_ext` with contrast threshold `epsilon`
//!   (Koschmieder 1924; 0.02 gives V = 3.912 / beta_ext, card PH-09-022).

use echo_core::units::{Dimensionless, InverseLength, Length, Temperature};

use super::{LiquidWaterContent, LocalWindError, NumberDensity, positive};

/// Surface tension of water at 20 degrees C, N m^-1 (CRC Handbook, unverified).
pub const WATER_SURFACE_TENSION: f64 = 0.072;
/// Molar mass of water, kg mol^-1 (IUPAC atomic weights, unverified).
pub const WATER_MOLAR_MASS: f64 = 0.018015;
/// Density of liquid water at 20 degrees C, kg m^-3 (CRC Handbook, unverified).
pub const WATER_DENSITY: f64 = 997.0;
/// Molar gas constant R = N_A k_B, J mol^-1 K^-1 (SI 2019 derived exact value).
pub const MOLAR_GAS_CONSTANT: f64 = 8.314_462_618_153_24;

/// Köhler coefficient `A = 2 sigma M_w / (rho_w R T)`, m.
///
/// Terms: PH-09-022
pub fn kohler_a(temperature: Temperature) -> Result<Length, LocalWindError> {
    let t = positive("temperature", temperature.value())?;
    Ok(Length::new(
        2.0 * WATER_SURFACE_TENSION * WATER_MOLAR_MASS / (WATER_DENSITY * MOLAR_GAS_CONSTANT * t),
    ))
}

/// Natural logarithm of the equilibrium saturation ratio over a solution droplet,
/// `ln S = A / r - B / r^3` with `r` in metres and `B` in m^3.
///
/// Terms: PH-09-022
pub fn kohler_log_saturation(radius: Length, a: Length, b: f64) -> Result<f64, LocalWindError> {
    let r = positive("droplet radius", radius.value())?;
    let aa = positive("Köhler A", a.value())?;
    if !b.is_finite() || b < 0.0 {
        return Err(LocalWindError::OutOfRange("solute parameter B", b));
    }
    Ok(aa / r - b / (r * r * r))
}

/// Critical point of the Köhler curve (`dr ln S / dr = 0`): radius and supersaturation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KohlerCritical {
    /// Critical radius `sqrt(3 B / A)`, m.
    pub radius: Length,
    /// Critical `ln S`, `sqrt(4 A^3 / (27 B))`.
    pub log_saturation: f64,
}

/// Critical point of the Köhler curve. Returns `None` when `B = 0` (no finite maximum:
/// the curve has no activation barrier, card PH-09-022).
///
/// Terms: PH-09-022
pub fn kohler_critical(a: Length, b: f64) -> Result<Option<KohlerCritical>, LocalWindError> {
    let aa = positive("Köhler A", a.value())?;
    if !b.is_finite() || b < 0.0 {
        return Err(LocalWindError::OutOfRange("solute parameter B", b));
    }
    if b == 0.0 {
        return Ok(None);
    }
    let radius = (3.0 * b / aa).sqrt();
    let log_saturation = (4.0 * aa * aa * aa / (27.0 * b)).sqrt();
    Ok(Some(KohlerCritical {
        radius: Length::new(radius),
        log_saturation,
    }))
}

/// Droplet number density from liquid water content, radius, and water density, m^-3.
///
/// Terms: PH-09-022
pub fn number_density_from_lwc(
    lwc: LiquidWaterContent,
    radius: Length,
    water_density: f64,
) -> Result<NumberDensity, LocalWindError> {
    let l = super::non_negative("liquid water content", lwc.value())?;
    let r = positive("droplet radius", radius.value())?;
    let rho = positive("water density", water_density)?;
    let volume = 4.0 / 3.0 * std::f64::consts::PI * r * r * r;
    Ok(NumberDensity::new(l / (rho * volume)))
}

/// Extinction coefficient of a monodisperse droplet population, m^-1.
///
/// `beta_ext = n pi r^2 Q_ext`.
///
/// Terms: PH-09-022
pub fn extinction_monodisperse(
    n: NumberDensity,
    radius: Length,
    q_ext: Dimensionless,
) -> Result<InverseLength, LocalWindError> {
    let count = super::non_negative("number density", n.value())?;
    let r = positive("droplet radius", radius.value())?;
    let q = positive("extinction efficiency", q_ext.value())?;
    Ok(InverseLength::new(count * std::f64::consts::PI * r * r * q))
}

/// Extinction coefficient from liquid water content, radius, water density and `Q_ext`, m^-1.
///
/// Terms: PH-09-022
pub fn extinction_from_lwc(
    lwc: LiquidWaterContent,
    radius: Length,
    water_density: f64,
    q_ext: Dimensionless,
) -> Result<InverseLength, LocalWindError> {
    let n = number_density_from_lwc(lwc, radius, water_density)?;
    extinction_monodisperse(n, radius, q_ext)
}

/// Koschmieder visibility `V = -ln(contrast) / beta_ext`, m.
///
/// Terms: PH-09-022
pub fn koschmieder_visibility(
    beta: InverseLength,
    contrast_threshold: Dimensionless,
) -> Result<Length, LocalWindError> {
    let b = positive("extinction coefficient", beta.value())?;
    let eps = contrast_threshold.value();
    if !(0.0 < eps && eps < 1.0) {
        return Err(LocalWindError::OutOfRange("contrast threshold", eps));
    }
    Ok(Length::new(-eps.ln() / b))
}
