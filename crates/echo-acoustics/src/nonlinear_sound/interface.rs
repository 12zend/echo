//! Normal-incidence acoustic impedance mismatch between two fluids (PH-17-028).
//!
//! Terms: PH-17-028

use crate::waves::Impedance;
use echo_core::units::Dimensionless;

use super::NonlinearError;

/// Pressure/energy reflection and transmission of a plane interface.
///
/// Terms: PH-17-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InterfaceCoefficients {
    /// Pressure reflection coefficient `r_p = (Z₂ − Z₁)/(Z₂ + Z₁)`.
    pub pressure_reflection: f64,
    /// Pressure transmission coefficient `t_p = 2 Z₂/(Z₂ + Z₁)`.
    pub pressure_transmission: f64,
    /// Intensity (energy) reflectance `R_I = r_p²`.
    pub energy_reflectance: f64,
    /// Intensity (energy) transmittance `T_I = 4 Z₁ Z₂/(Z₁ + Z₂)²`.
    pub energy_transmittance: f64,
}

/// Plane-wave interface coefficients at normal incidence from impedance `z1` to `z2`.
///
/// Terms: PH-17-028
pub fn normal_interface(
    z1: Impedance<f64>,
    z2: Impedance<f64>,
) -> Result<InterfaceCoefficients, NonlinearError> {
    let a = z1.value();
    let b = z2.value();
    if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0) {
        return Err(NonlinearError::OutOfRange("impedances must be positive"));
    }
    let r = (b - a) / (b + a);
    let t = 2.0 * b / (b + a);
    let denom = (a + b) * (a + b);
    Ok(InterfaceCoefficients {
        pressure_reflection: r,
        pressure_transmission: t,
        energy_reflectance: r * r,
        energy_transmittance: 4.0 * a * b / denom,
    })
}

/// Intensity reflection coefficient `|r_s|²` of a fluid layer of thickness `d`
/// and impedance `z_layer` between `z_above` and `z_below` at wavenumber `k`.
///
/// Uses the Airy series sum `r = r₁ + t₁ t₁' r₂ e^{2ikd} / (1 − r₁' r₂ e^{2ikd})`.
/// Terms: PH-17-028
pub fn single_layer_reflectance(
    z_above: Impedance<f64>,
    z_layer: Impedance<f64>,
    z_below: Impedance<f64>,
    kd: f64,
) -> Result<Dimensionless<f64>, NonlinearError> {
    let za = z_above.value();
    let zl = z_layer.value();
    let zb = z_below.value();
    if !(za > 0.0 && zl > 0.0 && zb > 0.0) || ![za, zl, zb, kd].iter().all(|v| v.is_finite()) {
        return Err(NonlinearError::OutOfRange(
            "layer impedances must be positive and finite",
        ));
    }
    let r1 = (zl - za) / (zl + za); // above -> layer
    let r2 = (zb - zl) / (zb + zl); // layer -> below
    // With r_{layer->above} = -r1 and t1 t1' = 1 - r1^2, the Airy sum reduces to
    // r = (r1 + r2 e^{i 2kd}) / (1 + r1 r2 e^{i 2kd}).
    let phase = 2.0 * kd;
    let (s, c) = phase.sin_cos();
    let e_re = c;
    let e_im = s;
    let a = r1 * r2;
    let den_re = 1.0 + a * e_re;
    let den_im = a * e_im;
    let den2 = den_re * den_re + den_im * den_im;
    let num_re = r1 + r2 * e_re;
    let num_im = r2 * e_im;
    let re = (num_re * den_re + num_im * den_im) / den2;
    let im = (num_im * den_re - num_re * den_im) / den2;
    Ok(Dimensionless::new(re * re + im * im))
}
