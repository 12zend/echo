//! Optical resolution and quantization noise (PH-20-003).
//!
//! ## Circular-aperture diffraction
//!
//! The scalar Fraunhofer intensity of a uniformly illuminated circular aperture
//! of diameter `D` at wavelength `lambda`, as a function of angle `theta` from
//! the optical axis, is the Airy pattern
//!
//! ```text
//! I(theta) = [ 2 J1(x) / x ]^2,   x = pi D theta / lambda,
//! ```
//!
//! normalized to `I(0) = 1` (Born & Wolf, *Principles of Optics*, 7th ed. 1999,
//! §8.5.2; Abramowitz & Stegun 1964, table of Bessel zeros — both citations
//! are from card PH-20-003 and the original texts were not opened here:
//! unverified citations). The first zero of `J1` is
//! `x1 = 3.8317059702075125`, so the Rayleigh angle is
//! `theta_R = x1 lambda / (pi D)` (`1.21967 lambda / D`; the common rounded
//! coefficient is 1.22). The numerical value of `x1` is independently checked
//! in the tests by numerical quadrature of the Bessel integral.
//!
//! Two incoherent equal point sources separated by `s` give
//! `I_tot(theta) = A(theta - s/2) + A(theta + s/2)`. The Rayleigh criterion puts
//! the diffraction maximum of one at the first zero of the other. The Sparrow
//! criterion is the separation at which the midpoint `theta = 0` stops being a
//! local minimum, i.e. `A''(s/2) = 0`; this is solved here by bisection on the
//! analytic derivative using `J0` and `J1`.
//!
//! ## Quantization
//!
//! A uniform round-to-nearest quantizer with step `q` has variance `q^2 / 12`
//! **if** the error is uniformly distributed over one step. The derivation is
//! direct: `(1/q) integral_{-q/2}^{q/2} e^2 de = q^2/12`. The uniform-error
//! assumption breaks down when the signal does not span many quantization steps
//! (for example a small sinusoid whose amplitude is comparable to or smaller
//! than `q`), where the error follows the signal instead of being uniform.
//! The textbook reference (W. R. Bennett, Bell System Technical Journal 27,
//! 446, 1948) has not been checked against its original text here: treat the
//! citation as unverified.
//!
//! Terms: PH-20-003

use std::f64::consts::PI;

use echo_core::units::{Dimensionless, Length};

use super::{MeasurementError, require_finite};

/// First positive zero of the Bessel function `J1`.
///
/// Value from Abramowitz & Stegun (1964) tables, re-used in card PH-20-003 §4.
/// It is also verified in the tests by an independent root solve.
///
/// Terms: PH-20-003
pub const AIRY_FIRST_ZERO: f64 = 3.831_705_970_207_512_5;

/// Bessel function `J0(x)` by its power series (sufficient for the arguments
/// used by the Airy pattern).
fn bessel_j0(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 12.0 {
        let half = 0.5 * ax;
        let half2 = half * half;
        let mut term = 1.0;
        let mut sum = 1.0;
        for m in 1..200 {
            term *= -half2 / ((m as f64) * (m as f64));
            sum += term;
            if term.abs() <= 1e-17 * sum.abs().max(f64::MIN_POSITIVE) {
                break;
            }
        }
        sum
    } else {
        // Asymptotic expansion, DLMF 10.17.3, five terms of each parity series.
        let mu = 0.0;
        asymptotic_j(ax, mu, 0)
    }
}

/// Bessel function `J1(x)`.
fn bessel_j1(x: f64) -> f64 {
    let ax = x.abs();
    let value = if ax <= 12.0 {
        let half = 0.5 * ax;
        let half2 = half * half;
        let mut term = half;
        let mut sum = term;
        for m in 1..200 {
            term *= -half2 / ((m as f64) * ((m + 1) as f64));
            sum += term;
            if term.abs() <= 1e-17 * sum.abs().max(f64::MIN_POSITIVE) {
                break;
            }
        }
        sum
    } else {
        asymptotic_j(ax, 4.0, 1)
    };
    if x < 0.0 { -value } else { value }
}

/// Asymptotic expansion of `J_nu(x)` for `x > 12` (DLMF 10.17.3),
/// with `mu = 4 nu^2`. `nu` is 0 or 1.
fn asymptotic_j(x: f64, mu: f64, nu: u32) -> f64 {
    let mut a = [0.0f64; 6];
    a[0] = 1.0;
    for k in 1..6 {
        let odd = (2 * k - 1) as f64;
        a[k] = a[k - 1] * (mu - odd * odd) / ((k as f64) * 8.0);
    }
    let inv_x = 1.0 / x;
    let mut even = 0.0;
    let mut odd = 0.0;
    let mut xp = 1.0;
    for k in (0..6).step_by(2) {
        even += if (k / 2) % 2 == 0 { 1.0 } else { -1.0 } * a[k] * xp;
        xp *= inv_x * inv_x;
    }
    xp = inv_x;
    for k in (1..6).step_by(2) {
        odd += if ((k - 1) / 2) % 2 == 0 { 1.0 } else { -1.0 } * a[k] * xp;
        xp *= inv_x * inv_x;
    }
    let omega = x - (nu as f64) * PI * 0.5 - PI * 0.25;
    (2.0 / (PI * x)).sqrt() * (omega.cos() * even - omega.sin() * odd)
}

/// Airy intensity `A(x) = [2 J1(x)/x]^2`, normalized to `A(0) = 1`.
fn airy_of_x(x: f64) -> f64 {
    if x.abs() < 1e-8 {
        // 2 J1(x)/x = 1 - x^2/8 + x^4/192 - ...
        let x2 = x * x;
        let f = 1.0 - x2 / 8.0 + x2 * x2 / 192.0;
        f * f
    } else {
        let f = 2.0 * bessel_j1(x) / x;
        f * f
    }
}

/// Second derivative of the Airy pattern with respect to `x`, `A''(x)`.
///
/// With `f(x) = 2 J1(x)/x`, `A = f^2`, `A'' = 2 (f'^2 + f f'')`.
/// Using `J1' = J0 - J1/x` and the Bessel equation gives
/// `f'' = -6 J0/x^2 - 2 J1/x + 12 J1/x^3`.
fn airy_second_derivative_x(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        // A(x) = 1 - x^2/4 + 5 x^4/192 + ... => A''(0) = -1/2.
        let x2 = x * x;
        return -0.5 + 2.0 * (5.0 / 192.0) * 6.0 * x2;
    }
    let j0 = bessel_j0(x);
    let j1 = bessel_j1(x);
    let inv = 1.0 / x;
    let f = 2.0 * j1 * inv;
    let fp = 2.0 * (j0 - j1 * inv) * inv - 2.0 * j1 * inv * inv;
    let fpp = -6.0 * j0 * inv * inv - 2.0 * j1 * inv + 12.0 * j1 * inv * inv * inv;
    2.0 * (fp * fp + f * fpp)
}

fn validate_optics(wavelength: Length, aperture: Length) -> Result<(), MeasurementError> {
    let lambda = wavelength.value();
    let diameter = aperture.value();
    require_finite(lambda, "wavelength")?;
    require_finite(diameter, "aperture diameter")?;
    if lambda <= 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "wavelength must be positive",
        ));
    }
    if diameter <= 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "aperture diameter must be positive",
        ));
    }
    if diameter < lambda {
        return Err(MeasurementError::OutOfDomain(
            "scalar diffraction requires aperture diameter >= wavelength",
        ));
    }
    Ok(())
}

/// Airy point-spread function of a circular aperture, normalized to 1 on axis.
///
/// `theta` is the angle from the optical axis (radians, dimensionless typed
/// quantity). The pattern is symmetric in `theta`.
///
/// Terms: PH-20-003
pub fn airy_psf(
    theta: Dimensionless,
    wavelength: Length,
    aperture: Length,
) -> Result<Dimensionless, MeasurementError> {
    validate_optics(wavelength, aperture)?;
    let th = theta.value();
    require_finite(th, "angle")?;
    let x = PI * aperture.value() * th.abs() / wavelength.value();
    Ok(Dimensionless::new(airy_of_x(x)))
}

/// Rayleigh angular resolution `theta_R = x1 lambda / (pi D)` in radians.
///
/// `x1 = 3.8317059702075125` is the first positive zero of `J1`.
///
/// Terms: PH-20-003
pub fn rayleigh_angle(
    wavelength: Length,
    aperture: Length,
) -> Result<Dimensionless, MeasurementError> {
    validate_optics(wavelength, aperture)?;
    let theta = AIRY_FIRST_ZERO * wavelength.value() / (PI * aperture.value());
    Ok(Dimensionless::new(theta))
}

/// Sparrow angular resolution (two-point separation where the midpoint loses
/// its dip, `A''(s/2) = 0`) in radians.
///
/// The root is found by bisection on the analytic second derivative, so it is
/// independent of any intensity grid.
///
/// Terms: PH-20-003
pub fn sparrow_angle(
    wavelength: Length,
    aperture: Length,
) -> Result<Dimensionless, MeasurementError> {
    validate_optics(wavelength, aperture)?;
    let mut lo = 1.0f64;
    let mut hi = 2.5f64;
    let f_lo = airy_second_derivative_x(lo);
    let f_hi = airy_second_derivative_x(hi);
    if !(f_lo <= 0.0 && f_hi >= 0.0) {
        return Err(MeasurementError::OutOfDomain("Sparrow root not bracketed"));
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let f_mid = airy_second_derivative_x(mid);
        if f_mid <= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-15 * mid.max(1.0) {
            break;
        }
    }
    let x_root = 0.5 * (lo + hi);
    let separation = 2.0 * x_root * wavelength.value() / (PI * aperture.value());
    Ok(Dimensionless::new(separation))
}

/// Combined intensity of two incoherent equal Airy patterns separated by
/// `separation`, evaluated at `theta` (peak-normalized single PSF).
///
/// Terms: PH-20-003
pub fn two_point_psf(
    theta: Dimensionless,
    separation: Dimensionless,
    wavelength: Length,
    aperture: Length,
) -> Result<Dimensionless, MeasurementError> {
    validate_optics(wavelength, aperture)?;
    let th = theta.value();
    let s = separation.value();
    require_finite(th, "angle")?;
    require_finite(s, "separation")?;
    if s < 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "separation must be non-negative",
        ));
    }
    let scale = PI * aperture.value() / wavelength.value();
    let a = airy_of_x(scale * (th - 0.5 * s));
    let b = airy_of_x(scale * (th + 0.5 * s));
    Ok(Dimensionless::new(a + b))
}

/// Fractional valley depth of two equal Airy patterns separated by `separation`.
///
/// Defined as `1 - I_mid / I_peak`, where `I_mid` is the combined intensity at
/// the midpoint and `I_peak = 1 + A(s)` is the combined intensity at either
/// source position. For zero or very small separation the dip is zero.
///
/// Terms: PH-20-003
pub fn valley_depth(
    separation: Dimensionless,
    wavelength: Length,
    aperture: Length,
) -> Result<Dimensionless, MeasurementError> {
    validate_optics(wavelength, aperture)?;
    let s = separation.value();
    require_finite(s, "separation")?;
    if s < 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "separation must be non-negative",
        ));
    }
    let x_sep = PI * aperture.value() * s / wavelength.value();
    if x_sep == 0.0 {
        return Ok(Dimensionless::new(0.0));
    }
    let i_mid = 2.0 * airy_of_x(0.5 * x_sep);
    let i_peak = 1.0 + airy_of_x(x_sep);
    let depth = (1.0 - i_mid / i_peak).clamp(0.0, 1.0);
    Ok(Dimensionless::new(depth))
}

/// Uniform round-to-nearest quantization to a grid of step `step`.
///
/// Ties round away from zero (`f64::round`).
///
/// Terms: PH-20-003
pub fn quantize(
    value: Dimensionless,
    step: Dimensionless,
) -> Result<Dimensionless, MeasurementError> {
    let x = value.value();
    let q = step.value();
    require_finite(x, "value")?;
    require_finite(q, "quantization step")?;
    if q <= 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "quantization step must be positive",
        ));
    }
    let n = (x / q).round();
    let out = n * q;
    if !out.is_finite() {
        return Err(MeasurementError::NonfiniteInput("quantized value"));
    }
    Ok(Dimensionless::new(out))
}

/// Variance `q^2 / 12` of uniform quantization noise with step `step`.
///
/// Valid only when the quantization error is uniformly distributed over one
/// step; the tests exercise a small-amplitude sinusoid where this assumption
/// fails.
///
/// Terms: PH-20-003
pub fn uniform_quantization_variance(
    step: Dimensionless,
) -> Result<Dimensionless, MeasurementError> {
    let q = step.value();
    require_finite(q, "quantization step")?;
    if q <= 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "quantization step must be positive",
        ));
    }
    Ok(Dimensionless::new(q * q / 12.0))
}
