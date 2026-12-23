//! Knife-edge diffraction and the Fresnel–Kirchhoff insertion loss.
//!
//! ```text
//! F(v) = (1 + i)/2 ∫_v^∞ exp(−i π t² / 2) dt
//! IL = −20 log10 |F(v)|
//! v = h sqrt( 2 (d1 + d2) / (λ d1 d2) )
//! ```
//!
//! `h > 0` means the edge rises above the source–receiver line (shadow side),
//! `h < 0` means the line of sight passes above the edge. Reference: Maekawa
//! (1968) and standard Fresnel–Kirchhoff knife-edge diffraction; the edition
//! of the original references was not checked here (unverified).
//!
//! Terms: PH-17-029

use std::fmt;

use echo_core::math::complex::Complex64;
use echo_core::units::{Dimensionless, Frequency, Length, Velocity};

/// Errors from the diffraction module.
///
/// Terms: PH-17-029
#[derive(Debug, Clone, PartialEq)]
pub enum DiffractionError {
    /// A distance or wavelength is not positive/finite.
    InvalidGeometry,
    /// The Fresnel argument is not finite or is too large for the evaluation.
    InvalidArgument,
}

impl fmt::Display for DiffractionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry => f.write_str("invalid diffraction geometry"),
            Self::InvalidArgument => f.write_str("invalid Fresnel argument"),
        }
    }
}

impl std::error::Error for DiffractionError {}

/// Fresnel diffraction parameter `v` for an edge of signed height `h`.
///
/// Terms: PH-17-029
pub fn fresnel_parameter(
    h: Length,
    d1: Length,
    d2: Length,
    wavelength: Length,
) -> Result<Dimensionless, DiffractionError> {
    let (hh, a, b, w) = (h.value(), d1.value(), d2.value(), wavelength.value());
    if !(hh.is_finite() && a > 0.0 && b > 0.0 && w > 0.0)
        || !a.is_finite()
        || !b.is_finite()
        || !w.is_finite()
    {
        return Err(DiffractionError::InvalidGeometry);
    }
    let v = hh * (2.0 * (a + b) / (w * a * b)).sqrt();
    Ok(Dimensionless::new(v))
}

/// Wavelength `λ = c / f`.
///
/// Terms: PH-17-029
pub fn wavelength(frequency: Frequency, sound_speed: Velocity) -> Result<Length, DiffractionError> {
    if !(frequency.value() > 0.0 && sound_speed.value() > 0.0)
        || !frequency.value().is_finite()
        || !sound_speed.value().is_finite()
    {
        return Err(DiffractionError::InvalidGeometry);
    }
    Ok(Length::new(sound_speed.value() / frequency.value()))
}

// 8-point Gauss–Legendre nodes and weights on [-1, 1] (Abramowitz & Stegun table;
// standard symmetric values).
const GL_NODES: [f64; 4] = [
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];
const GL_WEIGHTS: [f64; 4] = [
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_5,
    0.101_228_536_290_376_3,
];

/// Fresnel integrals `C(x)`, `S(x)` for `x >= 0`:
/// `∫_0^x e^{−i π t² / 2} dt = C(x) − i S(x)`.
fn fresnel_positive(x: f64) -> (f64, f64) {
    if x == 0.0 {
        return (0.0, 0.0);
    }
    // Composite 8-point Gauss–Legendre for moderate x.
    if x <= 8.0 {
        let n = ((x / 0.25).ceil() as usize).max(1);
        let h = x / n as f64;
        let mut c = 0.0;
        let mut s = 0.0;
        for seg in 0..n {
            let mid = (seg as f64 + 0.5) * h;
            let half = 0.5 * h;
            for j in 0..4 {
                let dx = half * GL_NODES[j];
                let w = GL_WEIGHTS[j] * half;
                for t in [mid - dx, mid + dx] {
                    let phase = 0.5 * std::f64::consts::PI * t * t;
                    c += w * phase.cos();
                    s += w * phase.sin();
                }
            }
        }
        return (c, s);
    }
    // Large-x asymptotic from the tail integral
    // I(x) = ∫_x^∞ e^{−iπt²/2} dt ≈ e^{−iπx²/2} · i/(π x).
    let phase = 0.5 * std::f64::consts::PI * x * x;
    let iv = Complex64::new(phase.cos(), -phase.sin())
        * Complex64::new(0.0, 1.0 / (std::f64::consts::PI * x));
    // C(x) = 1/2 − Re I(x), S(x) = 1/2 + Im I(x).
    (0.5 - iv.re, 0.5 + iv.im)
}

/// Complex knife-edge diffraction factor `F(v)`.
///
/// Terms: PH-17-029
pub fn knife_edge_factor(v: Dimensionless) -> Result<Complex64, DiffractionError> {
    let x = v.value();
    if !x.is_finite() || x.abs() > 1.0e6 {
        return Err(DiffractionError::InvalidArgument);
    }
    let (c_pos, s_pos) = fresnel_positive(x.abs());
    let (c, s) = if x < 0.0 {
        (-c_pos, -s_pos)
    } else {
        (c_pos, s_pos)
    };
    // I(v) = ∫_v^∞ e^{−iπt²/2} dt = (1 − i)/2 − (C(v) − i S(v))
    //      = (0.5 − C) + i(−0.5 + S).
    let i_v = Complex64::new(0.5 - c, -0.5 + s);
    let prefactor = Complex64::new(0.5, 0.5);
    Ok(prefactor * i_v)
}

/// Insertion loss `IL = −20 log10 |F(v)|` in decibels.
///
/// Terms: PH-17-029
pub fn insertion_loss_db(v: Dimensionless) -> Result<f64, DiffractionError> {
    let f = knife_edge_factor(v)?;
    let mag = f.abs();
    if mag <= 0.0 {
        return Err(DiffractionError::InvalidArgument);
    }
    Ok(-20.0 * mag.log10())
}
