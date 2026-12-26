//! Hero-wavelength sampling (Wilkie et al. 2014, "Hero Wavelength Spectral Sampling").
//!
//! One uniform number `u` in `[0, 1)` yields `N` wavelengths spread evenly over
//! the visible range, wrapping around it. Each wavelength is marginally uniform
//! on `[360, 830)` nm, so its pdf is `1 / 470` per nanometre.
//!
//! Terms: PH-08-038

use crate::units::Length;

/// Lower bound of the sampled range in nanometres (CIE visible range).
pub const LAMBDA_MIN_NM: f64 = 360.0;
/// Upper bound (exclusive for sampling) of the sampled range in nanometres.
pub const LAMBDA_MAX_NM: f64 = 830.0;
/// Width of the sampled range `Δ = 830 - 360 = 470` nm.
pub const LAMBDA_RANGE_NM: f64 = LAMBDA_MAX_NM - LAMBDA_MIN_NM;

/// `N` wavelengths sampled together from a single uniform number.
///
/// The public interface uses [`Length`]; internally wavelengths are stored in nm.
///
/// Terms: PH-08-038
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampledWavelengths<const N: usize> {
    nm: [f64; N],
}

impl<const N: usize> SampledWavelengths<N> {
    /// Hero-wavelength sample from a uniform `u` in `[0, 1)`.
    ///
    /// With `Δ = 470` nm the wavelengths are
    /// `λ₀ = 360 + u·Δ` and `λᵢ = 360 + ((λ₀ − 360) + i·Δ/N) mod Δ`.
    /// The first element is always `λ₀`.
    ///
    /// Terms: PH-08-038
    #[inline]
    pub fn sample_hero(u: f64) -> Self {
        debug_assert!((0.0..1.0).contains(&u), "u must lie in [0, 1), got {u}");
        assert!(N > 0, "at least one wavelength is required");
        let step = LAMBDA_RANGE_NM / N as f64;
        let offset = u * LAMBDA_RANGE_NM;
        let mut nm = [0.0; N];
        for (i, slot) in nm.iter_mut().enumerate() {
            let x = offset + i as f64 * step;
            let wrapped = if x >= LAMBDA_RANGE_NM {
                x - LAMBDA_RANGE_NM
            } else {
                x
            };
            *slot = LAMBDA_MIN_NM + wrapped;
        }
        Self { nm }
    }

    /// Wavelength `i` as a [`Length`].
    ///
    /// Terms: PH-08-038
    #[inline]
    pub fn wavelength(&self, i: usize) -> Length {
        Length::new(self.nm[i] * 1e-9)
    }

    /// All wavelengths as [`Length`] values, in sample order.
    ///
    /// Terms: PH-08-038
    #[inline]
    pub fn wavelengths(&self) -> [Length; N] {
        std::array::from_fn(|i| self.wavelength(i))
    }

    /// Wavelengths in nanometres, in sample order.
    #[inline]
    pub fn nm(&self) -> [f64; N] {
        self.nm
    }

    /// Sampling pdf of each wavelength, per nanometre (`1 / 470`).
    ///
    /// Terms: PH-08-038
    #[inline]
    pub fn pdf_per_nm(&self) -> f64 {
        1.0 / LAMBDA_RANGE_NM
    }
}
