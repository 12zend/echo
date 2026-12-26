//! Diffraction gratings: the grating equation, the scalar efficiency of a
//! sawtooth (blazed) phase profile, and the broadening by the solar disk.
//!
//! Scalar theory: a thin phase grating with transmission `exp(i φ(x))` over one
//! period `p` has the diffraction order `m` with amplitude
//! `c_m = (1/p) ∫_0^p exp(i φ(x) − 2π i m x / p) dx`. For a linear ramp of total
//! phase `2π Φ` (in cycles), `|c_m|² = sinc²(Φ − m)` with `sinc(x) = sin(π x)/(π x)`.
//! The efficiencies of all orders sum to 1 (Parseval). This is valid when the
//! period is many wavelengths, the profile is not steep, and the grating is thin.
//!
//! Terms: PH-08-077, PH-08-091, PH-08-092, PH-08-103, PH-08-104

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::units::Length;

use super::WaveError;

fn lambda_m(lambda: Length) -> Result<f64, WaveError> {
    let l = lambda.value();
    if l.is_finite() && l > 0.0 {
        Ok(l)
    } else {
        Err(WaveError::InvalidWavelength)
    }
}

/// Direction of diffraction order `order` (sin θ_m = m λ / d − sin θ_i), in radians
/// from the normal. Returns `Ok(None)` when the order is evanescent (|sin θ_m| > 1).
///
/// Terms: PH-08-077
pub fn order_angle(
    pitch: Length,
    lambda: Length,
    order: i32,
    incidence: f64,
) -> Result<Option<f64>, WaveError> {
    let d = pitch.value();
    if !(d.is_finite() && d > 0.0) {
        return Err(WaveError::InvalidSize);
    }
    if !incidence.is_finite() {
        return Err(WaveError::InvalidAngle);
    }
    let s = f64::from(order) * lambda_m(lambda)? / d - incidence.sin();
    if s.abs() > 1.0 {
        Ok(None)
    } else {
        Ok(Some(s.asin()))
    }
}

/// `sin(π x) / (π x)` with the limit 1 at `x = 0`.
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// Phase depth of a transmission grating in cycles, `Φ = (n − 1) h / λ`, for a
/// profile of height `h` and index `n` in the grating medium (normal incidence,
/// thin-grating approximation).
///
/// Terms: PH-08-077
pub fn phase_depth_cycles(
    index_minus_one: f64,
    height: Length,
    lambda: Length,
) -> Result<f64, WaveError> {
    let h = height.value();
    if !(h.is_finite() && h >= 0.0) {
        return Err(WaveError::InvalidSize);
    }
    Ok(index_minus_one * h / lambda_m(lambda)?)
}

/// Scalar efficiency of order `order` of an ideal linear sawtooth with phase
/// depth `cycles` (in cycles, `Φ`): `η_m = sinc²(Φ − m)`.
///
/// Terms: PH-08-077
pub fn sawtooth_efficiency(cycles: f64, order: i32) -> f64 {
    let s = sinc(cycles - f64::from(order));
    s * s
}

/// Efficiency of the same sawtooth computed numerically: sample the phase ramp on
/// `samples` points of one period, take the discrete Fourier coefficient of
/// `order`, and return its squared modulus. Independent of the `sinc` formula.
///
/// Terms: PH-08-077
pub fn sawtooth_efficiency_numeric(cycles: f64, order: i32, samples: usize) -> f64 {
    let n = samples as f64;
    let mut acc = Complex64::ZERO;
    for k in 0..samples {
        let x = k as f64 / n;
        let phase = 2.0 * PI * (cycles * x - f64::from(order) * x);
        acc = acc + Complex64::from_polar(1.0 / n, phase);
    }
    acc.norm_sqr()
}

/// Scalar efficiency of order `order` of a rectangular (lamellar) profile that fills the share
/// `duty` of the period with the phase step `cycles`: `c_0 = 1 + w (e^{iφ} − 1)`,
/// `c_m = w sinc(m w) (e^{iφ} − 1)` up to a unit phase, with `φ = 2π · cycles`. The tracks of an
/// optical disc are close to this profile.
///
/// Terms: PH-08-077
pub fn lamellar_efficiency(cycles: f64, duty: f64, order: i32) -> f64 {
    let step = 2.0 * (1.0 - (2.0 * PI * cycles).cos());
    if order == 0 {
        1.0 - duty * (1.0 - duty) * step
    } else {
        let s = duty * sinc(f64::from(order) * duty);
        s * s * step
    }
}

/// Average of `f(dx, dy)` over a uniform disk of radius `radius` (the apparent
/// solar disk, as a direction offset in radians), by polar midpoint quadrature
/// with `rings` radial and `spokes` azimuthal nodes.
///
/// Terms: PH-08-092, PH-08-104
pub fn disk_average(
    f: impl Fn(f64, f64) -> f64,
    radius: f64,
    rings: usize,
    spokes: usize,
) -> Result<f64, WaveError> {
    if !(radius.is_finite() && radius >= 0.0) {
        return Err(WaveError::InvalidAngle);
    }
    if rings == 0 || spokes == 0 {
        return Err(WaveError::InvalidSize);
    }
    let mut sum = 0.0;
    let mut weight = 0.0;
    for i in 0..rings {
        // Midpoint in area: r_i = R sqrt((i + 1/2) / rings) gives equal-area annuli.
        let r = radius * ((i as f64 + 0.5) / rings as f64).sqrt();
        for j in 0..spokes {
            let phi = 2.0 * PI * (j as f64 + 0.5) / spokes as f64;
            sum += f(r * phi.cos(), r * phi.sin());
            weight += 1.0;
        }
    }
    Ok(sum / weight)
}
