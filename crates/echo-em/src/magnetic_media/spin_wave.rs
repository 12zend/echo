//! Exchange spin waves and Gilbert-damped Landau–Lifshitz–Gilbert dynamics.
//!
//! Exchange-region dispersion `omega(k) = gamma [B_0 + (2 A / M_s) k^2]` with
//! `B_0 = mu_0 H_0` in tesla (Kittel 1948; exchange approximation, unverified).
//! The LLG equation `dm/dt = -gamma m x B + alpha m x dm/dt` is integrated in
//! its Landau–Lifshitz form `dm/dt = -gamma/(1+alpha^2) [m x B + alpha m x (m x B)]`.
//!
//! Terms: PH-07-064

use echo_core::units::{Frequency, Time};

use super::{
    ExchangeStiffness, InverseLength, MagneticFluxDensity, MagneticMediaError,
    SaturationMagnetization,
};
use crate::plasma::constants::{MU_0, PLANCK};

const HBAR: f64 = PLANCK / (2.0 * core::f64::consts::PI);

/// Electron Landé g factor (CODATA 2018).
///
/// Terms: PH-07-064
pub const ELECTRON_G_FACTOR: f64 = 2.002_319_304_36;
/// Bohr magneton in J T^-1 (CODATA 2018).
///
/// Terms: PH-07-064
pub const BOHR_MAGNETON: f64 = 9.274_010_078_3e-24;
/// Electron gyromagnetic ratio `gamma = g mu_B / hbar` in rad s^-1 T^-1.
///
/// Terms: PH-07-064
pub const ELECTRON_GYROMAGNETIC_RATIO: f64 = ELECTRON_G_FACTOR * BOHR_MAGNETON / HBAR;

fn nonnegative(value: f64, what: &'static str) -> Result<f64, MagneticMediaError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(MagneticMediaError::InvalidInput(what))
    }
}

fn positive(value: f64, what: &'static str) -> Result<f64, MagneticMediaError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MagneticMediaError::InvalidInput(what))
    }
}

/// Exchange-region spin-wave angular frequency `gamma [B_0 + (2 A / M_s) k^2]`.
///
/// `field` is the applied flux density `B_0 = mu_0 H_0` in tesla; the returned
/// `Frequency` stores angular frequency in rad s^-1.
///
/// Terms: PH-07-064
pub fn exchange_spin_wave_frequency(
    field: MagneticFluxDensity,
    exchange: ExchangeStiffness,
    saturation: SaturationMagnetization,
    wavenumber: InverseLength,
) -> Result<Frequency, MagneticMediaError> {
    let b0 = nonnegative(field.value(), "bias field")?;
    let a = nonnegative(exchange.value(), "exchange stiffness")?;
    let ms = positive(saturation.value(), "saturation magnetization")?;
    let k = nonnegative(wavenumber.value(), "wavenumber")?;
    Ok(Frequency::new(
        ELECTRON_GYROMAGNETIC_RATIO * (b0 + 2.0 * a / ms * k * k),
    ))
}

/// Uniform ferromagnetic resonance angular frequency `omega = gamma B_0`.
///
/// Terms: PH-07-064
pub fn uniform_resonance_frequency(
    field: MagneticFluxDensity,
) -> Result<Frequency, MagneticMediaError> {
    let b0 = nonnegative(field.value(), "bias field")?;
    Ok(Frequency::new(ELECTRON_GYROMAGNETIC_RATIO * b0))
}

/// Linear Gilbert relaxation rate `Gamma = alpha gamma B_0 / (1 + alpha^2)`.
///
/// Terms: PH-07-064
pub fn gilbert_relaxation_rate(
    field: MagneticFluxDensity,
    alpha: f64,
) -> Result<Frequency, MagneticMediaError> {
    let b0 = nonnegative(field.value(), "bias field")?;
    let a = nonnegative(alpha, "damping constant")?;
    Ok(Frequency::new(
        a * ELECTRON_GYROMAGNETIC_RATIO * b0 / (1.0 + a * a),
    ))
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// One RK4 step of the Landau–Lifshitz–Gilbert equation for a unit vector `m`.
///
/// `b_eff` is the effective flux density in tesla (exchange and bias included).
/// The state is renormalized to unit length after the step.
///
/// Terms: PH-07-064
pub fn llg_step(
    m: [f64; 3],
    b_eff: [MagneticFluxDensity; 3],
    alpha: f64,
    dt: Time,
) -> Result<[f64; 3], MagneticMediaError> {
    let h = positive(dt.value(), "time step")?;
    let a = nonnegative(alpha, "damping constant")?;
    let b = [b_eff[0].value(), b_eff[1].value(), b_eff[2].value()];
    if m.iter().chain(b.iter()).any(|v| !v.is_finite()) {
        return Err(MagneticMediaError::InvalidInput("magnetization or field"));
    }
    let gamma = ELECTRON_GYROMAGNETIC_RATIO / (1.0 + a * a);
    let deriv = |state: [f64; 3]| -> [f64; 3] {
        let mxb = cross(state, b);
        let mxmxb = cross(state, mxb);
        [
            -gamma * (mxb[0] + a * mxmxb[0]),
            -gamma * (mxb[1] + a * mxmxb[1]),
            -gamma * (mxb[2] + a * mxmxb[2]),
        ]
    };
    let k1 = deriv(m);
    let s2 = [
        m[0] + 0.5 * h * k1[0],
        m[1] + 0.5 * h * k1[1],
        m[2] + 0.5 * h * k1[2],
    ];
    let k2 = deriv(s2);
    let s3 = [
        m[0] + 0.5 * h * k2[0],
        m[1] + 0.5 * h * k2[1],
        m[2] + 0.5 * h * k2[2],
    ];
    let k3 = deriv(s3);
    let s4 = [m[0] + h * k3[0], m[1] + h * k3[1], m[2] + h * k3[2]];
    let k4 = deriv(s4);
    let mut out = [
        m[0] + h * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0,
        m[1] + h * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0,
        m[2] + h * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]) / 6.0,
    ];
    let norm = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2]).sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return Err(MagneticMediaError::OutsideDomain(
            "non-finite magnetization",
        ));
    }
    for v in &mut out {
        *v /= norm;
    }
    Ok(out)
}

/// Reference value of `mu_0` used in the dispersion unit conversion (N A^-2).
///
/// Terms: PH-07-064
pub fn vacuum_permeability() -> f64 {
    MU_0
}
