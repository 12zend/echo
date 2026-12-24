//! Fading of a dye or pigment by photobleaching (PH-27-018), with the reflectance
//! through the Kubelka–Munk relation as the optical output.
//!
//! Thin-layer model (T1): the concentration obeys a first-order law in the
//! photon dose, `dC/dt = −k C`, with
//! `k = ln(10) ∫ φ(λ) ε(λ) E_p(λ) dλ`, where
//! - `φ(λ)` is the quantum yield (dimensionless),
//! - `ε(λ)` is the decadic molar absorptivity (m² mol⁻¹), so that `ln(10) ε` is the
//!   natural absorptivity,
//! - `E_p(λ) = E(λ) λ / (h c N_A)` is the spectral photon irradiance (mol m⁻³ s⁻¹),
//!   converted from the spectral energy irradiance `E(λ)` (W m⁻³).
//!
//! The solution is `C(t) = C_0 exp(−k t)`. The spectral integral is evaluated with
//! composite Simpson's rule, which is 4th order for smooth spectra.
//!
//! Optical output: the Kubelka–Munk relation for a scattering, optically thin layer,
//! `K/S = (1 − R_∞)² / (2 R_∞)`, and the Beer–Lambert absorption coefficient
//! `K = ln(10) ε C`. Source: Kubelka and Munk (1931, *Z. Tech. Phys.* 12, 593–601;
//! page range unverified).
//!
//! Not implemented here: the optically thick layer (PH-27-018 acceptance item
//! "厚い層のロバート関数の解"). The definition of the Robert function was not
//! identified in the card or the sources available to this worker.
//!
//! Terms: PH-27-018

use echo_core::units::{Dimensionless, Energy, Frequency, InverseLength, Length, Time};

use super::AgeingError;
use super::AgeingResult;
use super::constants::{AVOGADRO, LN_10, PLANCK, SPEED_OF_LIGHT};
use super::units::{
    Concentration, MolarAbsorptivity, SpectralIrradiance, SpectralPhotonIrradiance,
};

/// Energy of one photon at a wavelength, `h c / λ` (J).
///
/// Terms: PH-27-018
///
/// # Errors
/// `InvalidInput` if the wavelength is not positive.
pub fn photon_energy(wavelength: Length) -> AgeingResult<Energy> {
    let lambda = positive(wavelength.value())?;
    Ok(Energy::new(PLANCK * SPEED_OF_LIGHT / lambda))
}

/// Spectral photon irradiance from a spectral energy irradiance,
/// `E_p = E λ / (h c N_A)` (mol m⁻³ s⁻¹).
///
/// Terms: PH-27-018
///
/// # Errors
/// `InvalidInput` if the wavelength is not positive or the irradiance is negative.
pub fn photon_irradiance(
    spectral_irradiance: SpectralIrradiance,
    wavelength: Length,
) -> AgeingResult<SpectralPhotonIrradiance> {
    let lambda = positive(wavelength.value())?;
    let e = non_negative(spectral_irradiance.value())?;
    Ok(SpectralPhotonIrradiance::new(
        e * lambda / (PLANCK * SPEED_OF_LIGHT * AVOGADRO),
    ))
}

/// Spectral samples on a uniform wavelength grid for the photobleaching integral.
///
/// All three slices have the same length, which must be odd and at least 3 (Simpson).
///
/// Terms: PH-27-018
#[derive(Debug, Clone, Copy)]
pub struct SpectralSamples<'a> {
    /// Uniform wavelength step Δλ.
    pub step: Length,
    /// Quantum yield φ(λ) at each grid point.
    pub quantum_yield: &'a [Dimensionless],
    /// Decadic molar absorptivity ε(λ) at each grid point.
    pub absorptivity: &'a [MolarAbsorptivity],
    /// Spectral photon irradiance E_p(λ) at each grid point.
    pub photon_irradiance: &'a [SpectralPhotonIrradiance],
}

/// First-order photobleaching rate constant `k = ln(10) ∫ φ ε E_p dλ` (s⁻¹).
///
/// Terms: PH-27-018
///
/// # Errors
/// `InvalidInput` for a non-positive step, mismatched or too few samples, or a
/// negative quantum yield, absorptivity or irradiance.
pub fn photobleaching_rate(samples: &SpectralSamples<'_>) -> AgeingResult<Frequency> {
    let n = samples.quantum_yield.len();
    if n != samples.absorptivity.len() || n != samples.photon_irradiance.len() {
        return Err(AgeingError::InvalidInput("spectral sample lengths differ"));
    }
    let mut integrand = Vec::with_capacity(n);
    for ((phi, eps), ep) in samples
        .quantum_yield
        .iter()
        .zip(samples.absorptivity.iter())
        .zip(samples.photon_irradiance.iter())
    {
        let p = non_negative(phi.value())?;
        let e = non_negative(eps.value())?;
        let irr = non_negative(ep.value())?;
        integrand.push(p * e * irr);
    }
    let integral = simpson(samples.step, &integrand)?;
    Ok(Frequency::new(LN_10 * integral))
}

/// Composite Simpson's rule for uniformly spaced values, `∫ f dx` with step `h`.
///
/// `values` has an odd length of at least 3. The rule is 4th order for smooth `f`.
///
/// Terms: PH-27-018
///
/// # Errors
/// `InvalidInput` for a non-positive step or an even or too short sample count.
pub fn simpson(step: Length, values: &[f64]) -> AgeingResult<f64> {
    let h = positive(step.value())?;
    let n = values.len();
    if n < 3 || n % 2 == 0 {
        return Err(AgeingError::InvalidInput(
            "Simpson needs an odd count of at least 3",
        ));
    }
    let mut sum = values[0] + values[n - 1];
    for (i, v) in values.iter().enumerate().take(n - 1).skip(1) {
        sum += if i % 2 == 1 { 4.0 * v } else { 2.0 * v };
    }
    Ok(sum * h / 3.0)
}

/// Remaining fraction of the dye after a photon dose time, `C/C_0 = exp(−k t)`.
///
/// Terms: PH-27-018
///
/// # Errors
/// `InvalidInput` for a negative rate constant or time.
pub fn remaining_fraction(rate: Frequency, duration: Time) -> AgeingResult<Dimensionless> {
    let k = non_negative(rate.value())?;
    let t = non_negative(duration.value())?;
    Ok(Dimensionless::new((-k * t).exp()))
}

/// Time for the dye to fall to half its concentration, `ln 2 / k` (s).
///
/// Terms: PH-27-018
///
/// # Errors
/// `InvalidInput` if the rate constant is not positive.
pub fn half_time(rate: Frequency) -> AgeingResult<Time> {
    let k = positive(rate.value())?;
    Ok(Time::new(core::f64::consts::LN_2 / k))
}

/// Decadic Beer–Lambert absorption coefficient `K = ln(10) ε C` (m⁻¹).
///
/// Terms: PH-27-018
///
/// # Errors
/// `InvalidInput` for a negative absorptivity or concentration.
pub fn absorption_coefficient(
    absorptivity: MolarAbsorptivity,
    concentration: Concentration,
) -> AgeingResult<InverseLength> {
    let e = non_negative(absorptivity.value())?;
    let c = non_negative(concentration.value())?;
    Ok(InverseLength::new(LN_10 * e * c))
}

/// Kubelka–Munk reflectance of an infinitely thick layer from `K/S`,
/// `R_∞ = 1 + x − sqrt(x² + 2x) = 1 / (1 + x + sqrt(x² + 2x))` with `x = K/S`.
/// The second form avoids the cancellation of the first for large `x`.
///
/// Terms: PH-27-018
///
/// # Errors
/// `InvalidInput` for a negative `K/S`.
pub fn kubelka_munk_reflectance(k_over_s: Dimensionless) -> AgeingResult<Dimensionless> {
    let x = non_negative(k_over_s.value())?;
    Ok(Dimensionless::new(
        1.0 / (1.0 + x + (x * x + 2.0 * x).sqrt()),
    ))
}

/// Kubelka–Munk `K/S = (1 − R_∞)² / (2 R_∞)` from a reflectance `R_∞`.
///
/// Terms: PH-27-018
///
/// # Errors
/// `InvalidInput` unless `0 < R_∞ <= 1`.
pub fn kubelka_munk_k_over_s(reflectance: Dimensionless) -> AgeingResult<Dimensionless> {
    let r = reflectance.value();
    if !(r > 0.0 && r <= 1.0) {
        return Err(AgeingError::InvalidInput("reflectance must be in (0, 1]"));
    }
    Ok(Dimensionless::new((1.0 - r) * (1.0 - r) / (2.0 * r)))
}

/// Optical input of a faded surface layer for the optics bridge: thickness, absorption
/// coefficient and the share of the absorbing species.
///
/// Terms: PH-27-018, PH-27-017
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpticalInput {
    /// Layer thickness, m.
    pub thickness: Length,
    /// Absorption coefficient, m⁻¹ (already multiplied by the share).
    pub absorption: InverseLength,
    /// Share of the absorbing species, 0 to 1 (for example, the remaining dye fraction).
    pub fraction: Dimensionless,
}

/// Builds the optical input from the layer thickness, absorptivity, concentration and
/// the share of the absorbing species.
///
/// Terms: PH-27-018
///
/// # Errors
/// `InvalidInput` for a negative thickness or a share outside `[0, 1]`, or any error of
/// [`absorption_coefficient`].
pub fn optical_input(
    thickness: Length,
    absorptivity: MolarAbsorptivity,
    concentration: Concentration,
    fraction: Dimensionless,
) -> AgeingResult<OpticalInput> {
    let d = non_negative(thickness.value())?;
    let f = fraction.value();
    if !(0.0..=1.0).contains(&f) {
        return Err(AgeingError::InvalidInput("share must be in [0, 1]"));
    }
    let k = absorption_coefficient(absorptivity, concentration)?;
    Ok(OpticalInput {
        thickness: Length::new(d),
        absorption: InverseLength::new(f * k.value()),
        fraction,
    })
}

fn positive(x: f64) -> AgeingResult<f64> {
    super::positive(x, "value must be > 0")
}

fn non_negative(x: f64) -> AgeingResult<f64> {
    super::non_negative(x, "value must be >= 0")
}
