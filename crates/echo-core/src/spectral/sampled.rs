//! Per-wavelength values for a set of `N` sampled wavelengths.
//!
//! Terms: PH-08-038

use std::ops::{Add, Div, Mul, Sub};

/// Values attached to each of `N` sampled wavelengths. Arithmetic is element-wise.
///
/// Terms: PH-08-038
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampledSpectrum<const N: usize> {
    values: [f64; N],
}

impl<const N: usize> SampledSpectrum<N> {
    /// Wraps per-wavelength values.
    #[inline]
    pub fn new(values: [f64; N]) -> Self {
        Self { values }
    }

    /// Same value for every wavelength.
    #[inline]
    pub fn splat(value: f64) -> Self {
        Self { values: [value; N] }
    }

    /// Per-wavelength values in sample order.
    #[inline]
    pub fn values(&self) -> &[f64; N] {
        &self.values
    }

    #[inline]
    fn zip_with(self, rhs: Self, f: impl Fn(f64, f64) -> f64) -> Self {
        Self {
            values: std::array::from_fn(|i| f(self.values[i], rhs.values[i])),
        }
    }
}

impl<const N: usize> Add for SampledSpectrum<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.zip_with(rhs, |a, b| a + b)
    }
}

impl<const N: usize> Sub for SampledSpectrum<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.zip_with(rhs, |a, b| a - b)
    }
}

impl<const N: usize> Mul for SampledSpectrum<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.zip_with(rhs, |a, b| a * b)
    }
}

impl<const N: usize> Div for SampledSpectrum<N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self.zip_with(rhs, |a, b| a / b)
    }
}

impl<const N: usize> Mul<f64> for SampledSpectrum<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            values: self.values.map(|a| a * rhs),
        }
    }
}

impl<const N: usize> Div<f64> for SampledSpectrum<N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self {
            values: self.values.map(|a| a / rhs),
        }
    }
}
