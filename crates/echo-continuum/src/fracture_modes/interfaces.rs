//! Tearing of thin sheets and delamination of layered materials
//! (`PH-04-051`, `PH-04-069`).
//!
//! Terms: PH-04-051 PH-04-069

use echo_core::units::{Dimensionless, Force, Length, Pressure};

use crate::inelastic::fracture::StressIntensity;

use super::{FractureEnergy, FractureError, Result};

/// Mode-III energy release rate `G_III = K_III² / (2 μ)`.
///
/// `shear_modulus` is μ (Pa); `k` is `K_III` (Pa√m).
///
/// Terms: PH-04-051
pub fn mode_iii_energy_release(
    k: StressIntensity,
    shear_modulus: Pressure,
) -> Result<FractureEnergy> {
    let mu = shear_modulus.value();
    if mu <= 0.0 || !mu.is_finite() {
        return Err(FractureError::InvalidParameter(
            "shear modulus must be positive",
        ));
    }
    FractureEnergy::new(k.value() * k.value() / (2.0 * mu))
}

/// Trouser-tear approximation `G = 2 F / t` for average tear force `F` (N)
/// and sheet thickness `t` (m). The factor 2 comes from two new surfaces
/// (per card; derivation conditions to be confirmed in the card).
///
/// Terms: PH-04-051
pub fn trouser_tear_energy_release(force: Force, thickness: Length) -> Result<FractureEnergy> {
    let f = force.value();
    let t = thickness.value();
    if f <= 0.0 || t <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "tear force and thickness must be positive",
        ));
    }
    FractureEnergy::new(2.0 * f / t)
}

/// Mode-I energy release rate of a double cantilever beam (DCB):
/// `G_I = 12 P² a² / (E b² h³)`.
///
/// `load` is P (N), `crack` is the delamination length a (m), `youngs` is E
/// (Pa), `width` is b (m) and `arm_thickness` is h (m) of each beam arm.
///
/// Terms: PH-04-069
pub fn dcb_energy_release(
    load: Force,
    crack: Length,
    youngs: Pressure,
    width: Length,
    arm_thickness: Length,
) -> Result<FractureEnergy> {
    let p = load.value();
    let a = crack.value();
    let e = youngs.value();
    let b = width.value();
    let h = arm_thickness.value();
    if !(p > 0.0 && a > 0.0 && e > 0.0 && b > 0.0 && h > 0.0) {
        return Err(FractureError::InvalidParameter(
            "DCB load, crack, modulus, width and thickness must be positive",
        ));
    }
    let g = 12.0 * p * p * a * a / (e * b * b * h * h * h);
    if !g.is_finite() {
        return Err(FractureError::OutOfRange(
            "DCB energy release rate is not finite",
        ));
    }
    FractureEnergy::new(g)
}

/// Euler–Bernoulli DCB compliance `C = 8 a³ / (E b h³)` in m/N.
///
/// Terms: PH-04-069
pub fn dcb_compliance(
    crack: Length,
    youngs: Pressure,
    width: Length,
    arm_thickness: Length,
) -> Result<f64> {
    let a = crack.value();
    let e = youngs.value();
    let b = width.value();
    let h = arm_thickness.value();
    if !(a > 0.0 && e > 0.0 && b > 0.0 && h > 0.0) {
        return Err(FractureError::InvalidParameter(
            "DCB crack, modulus, width and thickness must be positive",
        ));
    }
    Ok(8.0 * a * a * a / (e * b * h * h * h))
}

/// Benzeggagh–Kenane mixed-mode toughness:
/// `G_c(η) = G_Ic + (G_IIc − G_Ic) (G_II / (G_I + G_II))^η`.
///
/// Terms: PH-04-069
pub fn benzeggagh_kenane_toughness(
    g1: FractureEnergy,
    g2: FractureEnergy,
    g1c: FractureEnergy,
    g2c: FractureEnergy,
    eta: Dimensionless,
) -> Result<FractureEnergy> {
    let total = g1.value() + g2.value();
    let e = eta.value();
    if total <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "total energy release rate must be positive",
        ));
    }
    if !(e > 0.0 && e.is_finite()) {
        return Err(FractureError::InvalidParameter(
            "BK exponent must be positive",
        ));
    }
    let ratio = g2.value() / total;
    let gc = g1c.value() + (g2c.value() - g1c.value()) * ratio.powf(e);
    if !(gc > 0.0 && gc.is_finite()) {
        return Err(FractureError::OutOfRange(
            "BK mixed-mode toughness is not positive",
        ));
    }
    FractureEnergy::new(gc)
}
