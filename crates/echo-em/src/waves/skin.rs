//! Skin effect and the complex propagation constant of a conducting medium.
//!
//! For a medium with conductivity `sigma`, permittivity `eps` and permeability `mu`, a
//! harmonic wave `exp(i(omega t - gamma z))` has `gamma^2 = i omega mu (sigma + i omega eps)`.
//! Its real part is the attenuation `alpha`, its imaginary part the phase constant `beta`.
//! In a good conductor (`sigma >> omega eps`) the skin depth is `delta = sqrt(2 / (omega mu sigma))`
//! and `alpha = beta = 1 / delta`.
//!
//! The AC resistance of a round wire at high frequency has the asymptotic form
//! `R_ac / R_dc = a / (2 delta) + 1/4` (Ramo, Whinnery and Van Duzer, *Fields and Waves in
//! Communication Electronics*, 3rd ed., Wiley, 1994; edition and page to be confirmed).
//!
//! Terms: PH-07-038

use echo_core::units::{Dim, Frequency, InverseLength, Length, Quantity};
use typenum::consts::{N1, N3, P2, P3, Z0};

use super::WaveError;
use crate::plasma::constants::{EPSILON_0, MU_0};

/// Electrical conductivity, `L^-3 M^-1 T^3 I^2` (S m^-1).
///
/// Terms: PH-07-038
pub type Conductivity<T = f64> = Quantity<Dim<N3, N1, P3, P2, Z0, Z0, Z0>, T>;

/// Skin depth `delta = sqrt(2 / (omega mu sigma))` of a conductor, for a frequency `f`
/// (Hz; `omega = 2 pi f`), conductivity `sigma`, and relative permeability `mu_r`.
///
/// # Errors
/// Returns [`WaveError::InvalidConfig`] when the frequency, conductivity or permeability is
/// not positive.
///
/// Terms: PH-07-038
pub fn skin_depth(
    frequency: Frequency,
    sigma: Conductivity,
    mu_r: f64,
) -> Result<Length, WaveError> {
    let omega = 2.0 * std::f64::consts::PI * frequency.value();
    let s = sigma.value();
    if !(omega > 0.0 && s > 0.0 && mu_r > 0.0) {
        return Err(WaveError::InvalidConfig(
            "frequency, conductivity and mu_r must be positive",
        ));
    }
    let mu = MU_0 * mu_r;
    Ok(Length::new((2.0 / (omega * mu * s)).sqrt()))
}

/// Complex propagation constant of a lossy medium, `gamma = alpha + i beta`.
///
/// The attenuation `alpha` and the phase constant `beta` are returned as
/// `InverseLength`. The medium has relative permittivity `eps_r` and relative permeability
/// `mu_r`, and the conductivity is `sigma`.
///
/// Terms: PH-07-038, PH-07-023
pub fn propagation_constant(
    frequency: Frequency,
    sigma: Conductivity,
    eps_r: f64,
    mu_r: f64,
) -> Result<(InverseLength, InverseLength), WaveError> {
    let omega = 2.0 * std::f64::consts::PI * frequency.value();
    if !(omega > 0.0 && eps_r > 0.0 && mu_r > 0.0 && sigma.value() >= 0.0) {
        return Err(WaveError::InvalidConfig(
            "frequency and eps_r, mu_r must be positive",
        ));
    }
    let mu = MU_0 * mu_r;
    let eps = EPSILON_0 * eps_r;
    // gamma^2 = i omega mu (sigma + i omega eps) = x + i y
    let x = -omega * omega * mu * eps;
    let y = omega * mu * sigma.value();
    let modulus = (x * x + y * y).sqrt();
    let alpha = ((modulus + x) / 2.0).sqrt();
    let beta = ((modulus - x) / 2.0).sqrt();
    Ok((InverseLength::new(alpha), InverseLength::new(beta)))
}

/// Asymptotic AC-to-DC resistance ratio of a round wire, `a / (2 delta) + 1/4`.
///
/// Valid for `a >= 10 delta`; below that the formula is outside its domain.
///
/// Terms: PH-07-038
pub fn wire_ac_dc_ratio(radius: Length, delta: Length) -> Result<f64, WaveError> {
    let a = radius.value();
    let d = delta.value();
    if !(a > 0.0 && d > 0.0) {
        return Err(WaveError::InvalidConfig(
            "radius and skin depth must be positive",
        ));
    }
    if a < 10.0 * d {
        return Err(WaveError::OutsideDomain(
            "the asymptotic ratio needs a >= 10 delta",
        ));
    }
    Ok(a / (2.0 * d) + 0.25)
}
