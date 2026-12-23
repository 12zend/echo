//! Periodic Fourier pseudo-spectral time evolution of the lubrication film
//! equation.
//!
//! The equation integrated is
//! `h_t = - d/dx [ (h^3/(3 mu)) (rho g sin(theta) - rho g cos(theta) h_x + sigma h_xxx)
//!                 + h^2 tau_s / (2 mu) ]`.
//!
//! Stiff linear terms (normal gravity diffusion and capillary fourth-order
//! smoothing) are treated with the constant-coefficient linear operator at the
//! mean thickness using an exponential time-differencing RK2 (ETD2RK) step;
//! the variable-mobility remainder is evaluated pseudo-spectrally with the
//! 2/3-rule dealiasing.
//!
//! The explicit Marangoni advection term `h^2 tau_s / (2 mu)` is limited by the
//! usual advective CFL condition `dt <= ~ 1 / (|tau_s| h k_max / mu)`; the
//! caller chooses `dt`.
//!
//! Terms: PH-05-061, PH-05-085

use echo_core::math::complex::Complex64;
use echo_core::units::{Area, InverseLength, Length, Time};

use super::lubrication::FilmProperties;
use super::{SurfaceTensionGradient, ThinFilmError, require_finite, require_positive};

/// Angular wavenumber of a periodic mode on a domain of `length`: `2 pi mode / L`.
///
/// Terms: PH-05-085
pub fn periodic_wavenumber(mode: i32, length: Length) -> Result<InverseLength, ThinFilmError> {
    let l = require_positive(length.value(), "domain length")?;
    Ok(InverseLength::new(std::f64::consts::TAU * mode as f64 / l))
}

/// Discrete Fourier transform `X_k = sum_j x_j exp(-2 pi i k j / N)`.
fn dft(values: &[f64], roots: &[Complex64]) -> Vec<Complex64> {
    let n = values.len();
    let mut out = vec![Complex64::ZERO; n];
    for (k, slot) in out.iter_mut().enumerate() {
        let mut sum = Complex64::ZERO;
        for (j, &x) in values.iter().enumerate() {
            let r = roots[(k * j) % n];
            sum = sum + Complex64::new(x * r.re, x * r.im);
        }
        *slot = sum;
    }
    out
}

/// Inverse DFT `x_j = (1/N) sum_k X_k exp(+2 pi i k j / N)`.
fn idft(coeffs: &[Complex64], roots: &[Complex64]) -> Vec<f64> {
    let n = coeffs.len();
    let mut out = vec![0.0_f64; n];
    for (j, slot) in out.iter_mut().enumerate() {
        let mut sum = Complex64::ZERO;
        for (k, &c) in coeffs.iter().enumerate() {
            let r = roots[(k * j) % n].conj();
            sum = sum + c * r;
        }
        *slot = sum.re / n as f64;
    }
    out
}

fn scale(z: Complex64, s: f64) -> Complex64 {
    Complex64::new(z.re * s, z.im * s)
}

fn phi1_phi2(z: f64) -> (f64, f64) {
    if z.abs() < 1e-6 {
        let phi1 = 1.0 + z / 2.0 + z * z / 6.0 + z * z * z / 24.0;
        let phi2 = 0.5 + z / 6.0 + z * z / 24.0 + z * z * z / 120.0;
        (phi1, phi2)
    } else {
        let e = z.exp();
        let phi1 = (e - 1.0) / z;
        let phi2 = (e - 1.0 - z) / (z * z);
        (phi1, phi2)
    }
}

/// Periodic finite-film solver.
///
/// Terms: PH-05-061, PH-05-085
#[derive(Debug, Clone)]
pub struct FilmSolver {
    props: FilmProperties,
    n: usize,
    length: f64,
    dx: f64,
    roots: Vec<Complex64>,
    k_values: Vec<f64>,
    linear: Vec<f64>,
    marangoni: Option<Vec<f64>>,
    hhat: Vec<Complex64>,
    h: Vec<f64>,
}

impl FilmSolver {
    /// Creates a solver from cell-centred thicknesses and an optional surface
    /// tension gradient `tau_s = d sigma / dx` sampled at the same cells.
    ///
    /// Requires positive density and viscosity, positive domain length, at
    /// least 8 cells, and strictly positive finite thicknesses (the film must
    /// cover the periodic domain; for compact drops use the finite-volume
    /// gravity solver).
    ///
    /// Terms: PH-05-061, PH-05-085
    pub fn new(
        props: &FilmProperties,
        length: Length,
        initial: &[Length],
        marangoni_gradient: Option<&[SurfaceTensionGradient]>,
    ) -> Result<Self, ThinFilmError> {
        props.validate()?;
        let l = require_positive(length.value(), "domain length")?;
        if initial.len() < 8 {
            return Err(ThinFilmError::InvalidInput {
                quantity: "cells",
                reason: "must be at least 8",
            });
        }
        let n = initial.len();
        let mut h = Vec::with_capacity(n);
        for value in initial {
            h.push(require_positive(value.value(), "film thickness")?);
        }
        let marangoni = match marangoni_gradient {
            Some(values) => {
                if values.len() != n {
                    return Err(ThinFilmError::InvalidInput {
                        quantity: "surface tension gradient",
                        reason: "must match the number of thickness cells",
                    });
                }
                let mut v = Vec::with_capacity(n);
                for value in values {
                    v.push(require_finite(value.value(), "surface tension gradient")?);
                }
                Some(v)
            }
            None => None,
        };
        let roots: Vec<Complex64> = (0..n)
            .map(|m| {
                let angle = -std::f64::consts::TAU * m as f64 / n as f64;
                Complex64::new(angle.cos(), angle.sin())
            })
            .collect();
        let hhat = dft(&h, &roots);
        let h_mean = hhat[0].re / n as f64;
        let half = n / 2;
        let k_values: Vec<f64> = (0..n)
            .map(|m| {
                let signed = if m <= half {
                    m as f64
                } else {
                    m as f64 - n as f64
                };
                std::f64::consts::TAU * signed / l
            })
            .collect();
        let mu = props.viscosity.value();
        let mobility = h_mean.powi(3) / (3.0 * mu);
        let normal =
            props.density.value() * props.gravity.value() * props.inclination.value().cos();
        let sigma = props.surface_tension.value();
        let linear: Vec<f64> = k_values
            .iter()
            .map(|&k| -mobility * (normal * k * k + sigma * k.powi(4)))
            .collect();
        Ok(Self {
            props: *props,
            n,
            length: l,
            dx: l / n as f64,
            roots,
            k_values,
            linear,
            marangoni,
            hhat,
            h,
        })
    }

    /// Final/current cell-centred thicknesses in metres.
    ///
    /// Terms: PH-05-085
    pub fn thickness(&self) -> Vec<Length> {
        self.h.iter().map(|&v| Length::new(v)).collect()
    }

    /// Integrated area per unit width `integral h dx` (conserved to roundoff).
    ///
    /// Terms: PH-05-085
    pub fn area_per_width(&self) -> Area {
        let sum: f64 = self.h.iter().sum();
        Area::new(sum * self.dx)
    }

    /// Domain length.
    ///
    /// Terms: PH-05-085
    pub fn length(&self) -> Length {
        Length::new(self.length)
    }

    /// Number of cells.
    ///
    /// Terms: PH-05-085
    pub fn cells(&self) -> usize {
        self.n
    }

    /// Amplitude of Fourier mode `mode` (`0 <= mode < n`): for `mode > 0`,
    /// `2 |X_mode| / N`; for mode 0, `|X_0| / N`.
    ///
    /// Terms: PH-05-085
    pub fn mode_amplitude(&self, mode: usize) -> f64 {
        let c = self.hhat[mode % self.n];
        let mag = c.abs();
        if mode == 0 {
            mag / self.n as f64
        } else {
            2.0 * mag / self.n as f64
        }
    }

    fn derivative_real(&self, hhat: &[Complex64], power: usize) -> Vec<f64> {
        let mut coeff = vec![Complex64::ZERO; self.n];
        for i in 0..self.n {
            let k = self.k_values[i];
            // (i k)^1 or (i k)^3 = -i k^3
            let factor = if power == 1 {
                Complex64::new(0.0, k)
            } else {
                Complex64::new(0.0, -k * k * k)
            };
            coeff[i] = hhat[i] * factor;
        }
        idft(&coeff, &self.roots)
    }

    /// Full Fourier-space right-hand side `h_t`.
    fn rhs_hat(&self, hhat: &[Complex64]) -> Vec<Complex64> {
        let h = idft(hhat, &self.roots);
        let hx = self.derivative_real(hhat, 1);
        let hxxx = self.derivative_real(hhat, 3);
        let mu = self.props.viscosity.value();
        let theta = self.props.inclination.value();
        let driving = self.props.density.value() * self.props.gravity.value() * theta.sin();
        let normal = self.props.density.value() * self.props.gravity.value() * theta.cos();
        let sigma = self.props.surface_tension.value();
        let mut q = vec![0.0_f64; self.n];
        for j in 0..self.n {
            let hj = h[j];
            let mobility = hj * hj * hj / (3.0 * mu);
            let mut flux = mobility * (driving - normal * hx[j] + sigma * hxxx[j]);
            if let Some(ref grad) = self.marangoni {
                flux += hj * hj / (2.0 * mu) * grad[j];
            }
            q[j] = flux;
        }
        let mut qhat = dft(&q, &self.roots);
        // 2/3-rule dealiasing.
        let cutoff = self.n / 3;
        for (m, value) in qhat.iter_mut().enumerate() {
            if m > cutoff && m < self.n - cutoff {
                *value = Complex64::ZERO;
            }
        }
        let mut out = vec![Complex64::ZERO; self.n];
        for i in 0..self.n {
            let k = self.k_values[i];
            // h_t = -i k qhat
            let ht = qhat[i] * Complex64::new(0.0, -k);
            out[i] = ht;
        }
        out
    }

    /// Nonlinear remainder `N(h) = RHS(h) - L h` in Fourier space.
    fn nonlinear_hat(&self, hhat: &[Complex64]) -> Vec<Complex64> {
        let rhs = self.rhs_hat(hhat);
        let mut out = Vec::with_capacity(self.n);
        for i in 0..self.n {
            let lin = scale(hhat[i], self.linear[i]);
            out.push(rhs[i] - lin);
        }
        out
    }

    /// Advances by `dt` with ETD2RK (second-order exponential time differencing).
    ///
    /// Terms: PH-05-061, PH-05-085
    pub fn step(&mut self, dt: Time) -> Result<(), ThinFilmError> {
        let h = require_positive(dt.value(), "time step")?;
        let n1 = self.nonlinear_hat(&self.hhat);
        let mut a = vec![Complex64::ZERO; self.n];
        for i in 0..self.n {
            let z = self.linear[i] * h;
            let e = z.exp();
            let (phi1, _) = phi1_phi2(z);
            a[i] =
                Complex64::new(e * self.hhat[i].re, e * self.hhat[i].im) + scale(n1[i], h * phi1);
        }
        let na = self.nonlinear_hat(&a);
        let mut next = vec![Complex64::ZERO; self.n];
        for i in 0..self.n {
            let z = self.linear[i] * h;
            let (_, phi2) = phi1_phi2(z);
            let delta = na[i] - n1[i];
            next[i] = a[i] + scale(delta, h * phi2);
        }
        let new_h = idft(&next, &self.roots);
        if new_h.iter().any(|v| !v.is_finite()) {
            return Err(ThinFilmError::InvalidInput {
                quantity: "film thickness",
                reason: "integration produced a non-finite value",
            });
        }
        self.hhat = next;
        self.h = new_h;
        Ok(())
    }
}
