//! Hydrostatic temperature profiles with inversions (PH-09-011, T1).
//!
//! Piecewise-linear temperature `T(z) = T_base + a (z - z_base)` with ideal-gas hydrostatic
//! balance `dp/dz = -rho g`, `rho = p / (R_d T)`. For constant lapse rate `a`:
//!
//! `p(z) = p0 (T(z) / T0)^(-g / (R_d a))` (a != 0), and
//! `p(z) = p0 exp(-g dz / (R_d T0))` (a = 0)
//!
//! (card PH-09-011; U.S. Standard Atmosphere 1976 reference, unverified edition).

use echo_core::units::{Acceleration, Density, Length, Pressure, Temperature};

use super::{LapseRate, LocalWindError, positive};
use crate::moist::thermo::SpecificHeat;

/// One layer of a piecewise-linear temperature profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layer {
    /// Layer thickness, m.
    pub thickness: Length,
    /// Temperature lapse rate `dT/dz`, K m^-1 (negative in the troposphere, positive in an
    /// inversion).
    pub lapse: LapseRate,
}

/// One point of a hydrostatic profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfilePoint {
    /// Geometric height, m.
    pub height: Length,
    /// Temperature, K.
    pub temperature: Temperature,
    /// Pressure, Pa.
    pub pressure: Pressure,
    /// Density, kg m^-3.
    pub density: Density,
}

/// Hydrostatic pressure at the top of a single linear-temperature layer.
///
/// Terms: PH-09-011
pub fn hydrostatic_layer_pressure(
    p_base: Pressure,
    t_base: Temperature,
    lapse: LapseRate,
    thickness: Length,
    gravity: Acceleration,
    rd: SpecificHeat,
) -> Result<Pressure, LocalWindError> {
    let p0 = positive("base pressure", p_base.value())?;
    let t0 = positive("base temperature", t_base.value())?;
    let g = positive("gravity", gravity.value())?;
    let r = positive("specific gas constant", rd.value())?;
    let dz = super::non_negative("thickness", thickness.value())?;
    let a = lapse.value();
    if !a.is_finite() {
        return Err(LocalWindError::OutOfRange("lapse rate", a));
    }
    let t_top = t0 + a * dz;
    if t_top <= 0.0 {
        return Err(LocalWindError::OutOfRange("top temperature", t_top));
    }
    let ln_ratio = if a.abs() < 1.0e-12 {
        -g * dz / (r * t0)
    } else {
        -(g / (r * a)) * ((t_top - t0) / t0).ln_1p()
    };
    Ok(Pressure::new(p0 * ln_ratio.exp()))
}

/// Builds a hydrostatic profile from a base state and a list of layers.
///
/// Returns the base point followed by the top of each layer.
///
/// Terms: PH-09-011
pub fn hydrostatic_profile(
    base_temperature: Temperature,
    base_pressure: Pressure,
    layers: &[Layer],
    gravity: Acceleration,
    rd: SpecificHeat,
) -> Result<Vec<ProfilePoint>, LocalWindError> {
    let t0 = positive("base temperature", base_temperature.value())?;
    let p0 = positive("base pressure", base_pressure.value())?;
    let r = positive("specific gas constant", rd.value())?;
    let g = positive("gravity", gravity.value())?;
    let mut out = vec![ProfilePoint {
        height: Length::new(0.0),
        temperature: Temperature::new(t0),
        pressure: Pressure::new(p0),
        density: Density::new(p0 / (r * t0)),
    }];
    let mut z = 0.0_f64;
    let mut t = t0;
    let mut p = p0;
    for layer in layers {
        let dz = super::non_negative("layer thickness", layer.thickness.value())?;
        let p_top = hydrostatic_layer_pressure(
            Pressure::new(p),
            Temperature::new(t),
            layer.lapse,
            Length::new(dz),
            Acceleration::new(g),
            SpecificHeat::new(r),
        )?
        .value();
        let t_top = t + layer.lapse.value() * dz;
        z += dz;
        p = p_top;
        t = t_top;
        out.push(ProfilePoint {
            height: Length::new(z),
            temperature: Temperature::new(t),
            pressure: Pressure::new(p),
            density: Density::new(p / (r * t)),
        });
    }
    Ok(out)
}
