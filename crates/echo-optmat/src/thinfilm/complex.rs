//! Minimal complex number used by the thin-film transfer-matrix code.
//!
//! This type is private to the thin-film module on purpose: the fresnel
//! module keeps its own complex type, and the two are unified later.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A complex number `re + i * im` over `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// The additive identity.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    /// The multiplicative identity.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    /// Creates `re + i * im`.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Creates a purely real number.
    pub const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Creates the purely imaginary number `i * im`.
    pub const fn imag(im: f64) -> Self {
        Self { re: 0.0, im }
    }

    /// Squared modulus `|z|^2`.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Complex conjugate.
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Principal square root (real part >= 0; on the negative real axis the
    /// result is on the positive imaginary axis).
    pub fn sqrt(self) -> Self {
        let modulus = self.re.hypot(self.im);
        if modulus == 0.0 {
            return Self::ZERO;
        }
        let re = ((modulus + self.re) * 0.5).sqrt();
        let magnitude_im = ((modulus - self.re) * 0.5).sqrt();
        let im = if self.im < 0.0 {
            -magnitude_im
        } else {
            magnitude_im
        };
        Self { re, im }
    }

    /// Cosine of a complex argument: `cos x cosh y - i sin x sinh y`.
    pub fn cos(self) -> Self {
        Self {
            re: self.re.cos() * self.im.cosh(),
            im: -self.re.sin() * self.im.sinh(),
        }
    }

    /// Sine of a complex argument: `sin x cosh y + i cos x sinh y`.
    pub fn sin(self) -> Self {
        Self {
            re: self.re.sin() * self.im.cosh(),
            im: self.re.cos() * self.im.sinh(),
        }
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Complex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl Div for Complex {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        let denom = rhs.norm_sqr();
        let num = self * rhs.conj();
        Self {
            re: num.re / denom,
            im: num.im / denom,
        }
    }
}

impl Neg for Complex {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}
