//! Piecewise-linear spectral distribution.
//!
//! Terms: PH-08-038

use std::fmt;

use super::sampled::SampledSpectrum;
use super::wavelengths::SampledWavelengths;
use crate::units::Length;

/// Error building a [`Spectrum`].
#[derive(Debug, Clone, PartialEq)]
pub enum SpectrumError {
    /// No control points were given.
    Empty,
    /// Wavelengths are not strictly increasing at `index`.
    NotIncreasing { index: usize },
    /// A wavelength or value is NaN or infinite at `index`.
    NonFinite { index: usize },
}

impl fmt::Display for SpectrumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "spectrum has no control points"),
            Self::NotIncreasing { index } => {
                write!(f, "wavelengths must strictly increase (at index {index})")
            }
            Self::NonFinite { index } => write!(f, "non-finite value at index {index}"),
        }
    }
}

impl std::error::Error for SpectrumError {}

/// Piecewise-linear spectrum given by `(wavelength, value)` control points.
///
/// Values are zero outside the first and last control wavelengths. The value
/// unit is chosen by the caller (for example spectral radiance); it is carried
/// through unchanged.
///
/// Terms: PH-08-038
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    nm: Vec<f64>,
    value: Vec<f64>,
}

impl Spectrum {
    /// Builds a spectrum from control points with strictly increasing wavelengths.
    ///
    /// Terms: PH-08-038
    pub fn new(points: &[(Length, f64)]) -> Result<Self, SpectrumError> {
        if points.is_empty() {
            return Err(SpectrumError::Empty);
        }
        let mut nm = Vec::with_capacity(points.len());
        let mut value = Vec::with_capacity(points.len());
        for (index, &(lambda, v)) in points.iter().enumerate() {
            let x = lambda.value() * 1e9;
            if !x.is_finite() || !v.is_finite() {
                return Err(SpectrumError::NonFinite { index });
            }
            if nm.last().is_some_and(|&prev| x <= prev) {
                return Err(SpectrumError::NotIncreasing { index });
            }
            nm.push(x);
            value.push(v);
        }
        Ok(Self { nm, value })
    }

    /// Control points as `(wavelength, value)`.
    pub fn points(&self) -> impl Iterator<Item = (Length, f64)> + '_ {
        self.nm
            .iter()
            .zip(&self.value)
            .map(|(&nm, &v)| (Length::new(nm * 1e-9), v))
    }

    /// Value at `lambda` by linear interpolation; zero outside the control range.
    ///
    /// Terms: PH-08-038
    pub fn eval(&self, lambda: Length) -> f64 {
        self.eval_nm(lambda.value() * 1e9)
    }

    /// Value at each sampled wavelength.
    ///
    /// Terms: PH-08-038
    pub fn sample<const N: usize>(
        &self,
        wavelengths: &SampledWavelengths<N>,
    ) -> SampledSpectrum<N> {
        SampledSpectrum::new(wavelengths.nm().map(|nm| self.eval_nm(nm)))
    }

    pub(crate) fn eval_nm(&self, nm: f64) -> f64 {
        const EPS_NM: f64 = 1e-9;
        let n = self.nm.len();
        let (first, last) = (self.nm[0], self.nm[n - 1]);
        if nm < first - EPS_NM || nm > last + EPS_NM {
            return 0.0;
        }
        let i = self.nm.partition_point(|&p| p <= nm);
        if i == 0 {
            return self.value[0];
        }
        if i == n {
            return self.value[n - 1];
        }
        let (x0, x1) = (self.nm[i - 1], self.nm[i]);
        let (v0, v1) = (self.value[i - 1], self.value[i]);
        v0 + (nm - x0) / (x1 - x0) * (v1 - v0)
    }
}
