//! Minimal complex number used by the Fresnel equations.
//!
//! Kept deliberately small and private to the `fresnel` module. The thin-film
//! module (T-0017) defines its own complex type and does not share this one.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A complex number `re + i * im`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// Builds `re + i * im`.
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Builds a complex number with zero imaginary part.
    pub fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Squared modulus `|z|^2`.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Modulus `|z|`, computed with `hypot` for accuracy.
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Principal square root: the root with non-negative real part, and with
    /// non-negative imaginary part when the real part is zero.
    ///
    /// For a negative real input this returns `+i sqrt(|z|)`, which is the
    /// branch needed for evanescent waves (decay into the second medium).
    pub fn sqrt(self) -> Self {
        let r = self.abs();
        let re = ((r + self.re) * 0.5).max(0.0).sqrt();
        let im_mag = ((r - self.re) * 0.5).max(0.0).sqrt();
        let im = if self.im < 0.0 { -im_mag } else { im_mag };
        Self { re, im }
    }
}

impl Add for Complex {
    type Output = Complex;
    fn add(self, o: Complex) -> Complex {
        Complex::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for Complex {
    type Output = Complex;
    fn sub(self, o: Complex) -> Complex {
        Complex::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for Complex {
    type Output = Complex;
    fn mul(self, o: Complex) -> Complex {
        Complex::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

impl Div for Complex {
    type Output = Complex;
    fn div(self, o: Complex) -> Complex {
        let d = o.norm_sqr();
        Complex::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
}

impl Neg for Complex {
    type Output = Complex;
    fn neg(self) -> Complex {
        Complex::new(-self.re, -self.im)
    }
}
