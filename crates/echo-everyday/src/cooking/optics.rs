//! Colour of a browned surface from the reaction degree (Kubelka-Munk).
//!
//! For an optically thick layer of absorbing and scattering material with absorption
//! coefficient `K` and scattering coefficient `S` (both per unit length), the reflectance
//! of the infinitely thick layer is `R∞ = 1 + a - sqrt(a² + 2a)` with `a = K / S`
//! (Kubelka and Munk, 1931, Z. Tech. Phys. 12, 593; the form is standard in colour science,
//! page-level check unverified). The inverse is `K / S = (1 - R∞)² / (2 R∞)`.
//!
//! Browning adds absorption that grows with the reaction degree `X`, concentrated at short
//! wavelengths: `μ_a(λ, X) = μ_a,0(λ) + X g(λ)`. The gain `g(λ)` is supplied per band.
//!
//! Terms: PH-27-004

use echo_core::units::{Dimensionless, InverseLength};

use super::CookingError;

/// Reflectance of an infinitely thick layer for absorption-to-scattering ratio `K / S`.
///
/// Terms: PH-27-004
pub fn reflectance_infinite(k_over_s: Dimensionless) -> Result<Dimensionless, CookingError> {
    let a = k_over_s.value();
    if !(a.is_finite() && a >= 0.0) {
        return Err(CookingError::InvalidParameter {
            name: "k_over_s",
            value: a,
        });
    }
    Ok(Dimensionless::new(1.0 + a - (a * a + 2.0 * a).sqrt()))
}

/// Absorption-to-scattering ratio `K / S` that gives reflectance `R∞` (inverse of
/// [`reflectance_infinite`]).
///
/// `R∞` must lie in `(0, 1]`.
///
/// Terms: PH-27-004
pub fn k_over_s_from_reflectance(
    reflectance: Dimensionless,
) -> Result<Dimensionless, CookingError> {
    let r = reflectance.value();
    if !(r.is_finite() && r > 0.0 && r <= 1.0) {
        return Err(CookingError::InvalidParameter {
            name: "reflectance",
            value: r,
        });
    }
    Ok(Dimensionless::new((1.0 - r) * (1.0 - r) / (2.0 * r)))
}

/// Absorption coefficient of a browned band, `μ_a(λ, X) = μ_a,0 + X g`.
///
/// `degree` is the reaction degree of the surface layer (0 to 1). The gain is a per-band
/// input; it is not a fitted colour adjustment.
///
/// Terms: PH-27-004
pub fn browning_absorption(
    baseline: InverseLength,
    gain: InverseLength,
    degree: Dimensionless,
) -> Result<InverseLength, CookingError> {
    let x = degree.value();
    if !(x.is_finite() && (0.0..=1.0).contains(&x)) {
        return Err(CookingError::InvalidParameter {
            name: "degree",
            value: x,
        });
    }
    if !(baseline.value() >= 0.0 && gain.value() >= 0.0) {
        return Err(CookingError::InvalidParameter {
            name: "absorption",
            value: gain.value(),
        });
    }
    Ok(InverseLength::new(baseline.value() + x * gain.value()))
}

/// Reflectance of a band at reaction degree `X` for a fixed scattering coefficient.
///
/// Terms: PH-27-004
pub fn band_reflectance(
    baseline: InverseLength,
    gain: InverseLength,
    scattering: InverseLength,
    degree: Dimensionless,
) -> Result<Dimensionless, CookingError> {
    if !(scattering.value() > 0.0 && scattering.value().is_finite()) {
        return Err(CookingError::InvalidParameter {
            name: "scattering",
            value: scattering.value(),
        });
    }
    let k = browning_absorption(baseline, gain, degree)?;
    reflectance_infinite(Dimensionless::new(k.value() / scattering.value()))
}
