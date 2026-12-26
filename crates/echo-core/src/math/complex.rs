//! Double-precision complex numbers, the single complex type shared by the
//! optics crates (Fresnel, thin film, and later BSDF code).
//!
//! `Complex64` is a plain `re + i * im` pair over `f64`. Dimensionless
//! quantities only: complex refractive indices and amplitude coefficients.
//!
//! Branch convention for [`Complex64::sqrt`]: the principal root, with the
//! branch cut on the negative real axis. Its real part is non-negative, and
//! for a negative real input the result is `+i sqrt(|z|)`. The cut itself
//! (`im == 0`, including `-0.0`) therefore takes the upper side, so
//! `sqrt(-4 + i 0) = 2i`, `sqrt(-4 + i e) -> +2i` as `e -> 0+`, and
//! `sqrt(-4 - i e) -> -2i` as `e -> 0+`. The function is discontinuous across
//! that cut. [`Complex64::arg`] returns values in `(-pi, pi]`, consistent with it.
//!
//! Terms: PH-08-078, PH-08-052

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A complex number `re + i * im` over `f64`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex64 {
    /// The additive identity `0 + 0i`.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    /// The multiplicative identity `1 + 0i`.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    /// Creates `re + i * im`.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Creates a purely real number `re + 0i`.
    pub const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Creates the purely imaginary number `0 + i * im`.
    pub const fn imag(im: f64) -> Self {
        Self { re: 0.0, im }
    }

    /// Creates `r * exp(i * theta)` from polar coordinates (`theta` in radians).
    #[inline]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        Self {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }

    /// Complex conjugate `re - i * im`.
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Squared modulus `|z|^2 = re^2 + im^2`.
    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Modulus `|z|`, computed with `hypot` for accuracy.
    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Argument (phase) `atan2(im, re)` in `(-pi, pi]`.
    #[inline]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    /// Principal square root (branch cut on the negative real axis; see the
    /// module documentation). Returns `0` for `0`.
    ///
    /// Uses the cancellation-free form: the component that does not cancel is
    /// computed directly, and the other follows from `2 re im = Im(z)`. This keeps
    /// `sqrt(z)^2 = z` accurate for `z` just above or below the negative real axis.
    #[inline]
    pub fn sqrt(self) -> Self {
        let r = self.abs();
        if r == 0.0 {
            return Self::ZERO;
        }
        if self.re >= 0.0 {
            let re = ((r + self.re) * 0.5).sqrt();
            Self {
                re,
                im: self.im / (2.0 * re),
            }
        } else {
            let mag = ((r - self.re) * 0.5).sqrt();
            let im = if self.im < 0.0 { -mag } else { mag };
            Self {
                re: self.im / (2.0 * im),
                im,
            }
        }
    }

    /// Complex exponential `exp(re) * (cos(im) + i sin(im))`.
    #[inline]
    pub fn exp(self) -> Self {
        Self::from_polar(self.re.exp(), self.im)
    }

    /// Cosine of a complex argument: `cos x cosh y - i sin x sinh y`.
    #[inline]
    pub fn cos(self) -> Self {
        Self {
            re: self.re.cos() * self.im.cosh(),
            im: -self.re.sin() * self.im.sinh(),
        }
    }

    /// Sine of a complex argument: `sin x cosh y + i cos x sinh y`.
    #[inline]
    pub fn sin(self) -> Self {
        Self {
            re: self.re.sin() * self.im.cosh(),
            im: self.re.cos() * self.im.sinh(),
        }
    }
}

impl Add for Complex64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Complex64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl Div for Complex64 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        // Same operation order as the original thin-film division (z * conj(w) / |w|^2),
        // so the existing thin-film and Fresnel results are reproduced bit for bit.
        let denom = rhs.norm_sqr();
        let num = self * rhs.conj();
        Self {
            re: num.re / denom,
            im: num.im / denom,
        }
    }
}

impl Neg for Complex64 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}
