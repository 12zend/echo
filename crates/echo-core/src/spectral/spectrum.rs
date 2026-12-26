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
    first_nm: f64,
    last_nm: f64,
    constant: Option<f64>,
    uniform_inv_step: Option<f64>,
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
        let first_nm = nm[0];
        let last_nm = nm[nm.len() - 1];
        let v0 = value[0];
        let constant = ((v0 != 0.0 || v0.is_sign_positive())
            && value
                .iter()
                .all(|&v| v == v0 && (v != 0.0 || v.is_sign_positive())))
        .then_some(v0);
        let uniform_inv_step = if nm.len() > 2 {
            let step = nm[1] - nm[0];
            let uniform = step > 0.0
                && nm
                    .windows(2)
                    .all(|w| ((w[1] - w[0]) - step).abs() <= 1e-12 * step.abs());
            uniform.then_some(1.0 / step)
        } else {
            None
        };
        Ok(Self {
            nm,
            value,
            first_nm,
            last_nm,
            constant,
            uniform_inv_step,
        })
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
    #[inline]
    pub fn eval(&self, lambda: Length) -> f64 {
        self.eval_nm(lambda.value() * 1e9)
    }

    /// Value at each sampled wavelength.
    ///
    /// Terms: PH-08-038
    #[inline]
    pub fn sample<const N: usize>(
        &self,
        wavelengths: &SampledWavelengths<N>,
    ) -> SampledSpectrum<N> {
        SampledSpectrum::new(wavelengths.nm().map(|nm| self.eval_nm(nm)))
    }

    #[inline]
    pub(crate) fn eval_nm(&self, nm: f64) -> f64 {
        const EPS_NM: f64 = 1e-9;
        if nm < self.first_nm - EPS_NM || nm > self.last_nm + EPS_NM {
            return 0.0;
        }
        if let Some(v) = self.constant {
            return v;
        }
        let n = self.nm.len();
        let i = if n == 2 {
            if nm < self.first_nm {
                return self.value[0];
            }
            if nm >= self.last_nm {
                return self.value[1];
            }
            1
        } else if let Some(inv_step) = self.uniform_inv_step {
            let hint = ((nm - self.first_nm) * inv_step).floor() as isize + 1;
            if hint > 0 && (hint as usize) < n {
                let h = hint as usize;
                if self.nm[h - 1] <= nm && nm < self.nm[h] {
                    h
                } else {
                    self.nm.partition_point(|&p| p <= nm)
                }
            } else {
                self.nm.partition_point(|&p| p <= nm)
            }
        } else {
            self.nm.partition_point(|&p| p <= nm)
        };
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
