//! Cherenkov radiation: emission angle, threshold and the Frank-Tamm photon yield.
//!
//! Angular condition `cos theta = 1 / (n beta)` with `beta = v / c`; radiation exists only
//! for `beta n > 1`. The Frank-Tamm spectrum is
//! `d^2 N / (dx d lambda) = 2 pi alpha / lambda^2 (1 - 1 / (beta^2 n^2))`
//! (Frank & Tamm, 1937; Jelley, *Cerenkov Radiation and Its Applications*, 1958;
//! card PH-08-066).
//!
//! Terms: PH-08-066

use std::f64::consts::PI;

use echo_core::units::Length;

use super::{NonlinearError, invalid, out_of_range, positive};

/// Whether a particle of speed `beta` radiates in a medium of index `n`.
///
/// Terms: PH-08-066
pub fn emits_cherenkov(beta: f64, n_index: f64) -> Result<bool, NonlinearError> {
    let b = positive(beta, "beta")?;
    let n = positive(n_index, "refractive index")?;
    Ok(b * n > 1.0)
}

/// Cherenkov emission half-angle `theta` (radians) for `beta = v / c` and medium index `n`.
///
/// Returns `OutOfRange` below threshold `beta n <= 1`.
///
/// Terms: PH-08-066
pub fn cherenkov_angle(beta: f64, n_index: f64) -> Result<f64, NonlinearError> {
    let b = positive(beta, "beta")?;
    let n = positive(n_index, "refractive index")?;
    if b * n <= 1.0 {
        return Err(out_of_range(format!(
            "beta*n = {:.6} <= 1: no Cherenkov radiation",
            b * n
        )));
    }
    Ok((1.0 / (n * b)).clamp(-1.0, 1.0).acos())
}

/// Frank-Tamm photon yield per unit path length and unit wavelength
/// `d^2 N / (dx d lambda)` in m^-2, at vacuum wavelength `wavelength` and fine-structure
/// constant `alpha` (e.g. `const.alpha`).
///
/// Returns 0 below the Cherenkov threshold.
///
/// Terms: PH-08-066
pub fn frank_tamm_density(
    beta: f64,
    n_index: f64,
    alpha: f64,
    wavelength: Length,
) -> Result<f64, NonlinearError> {
    let b = positive(beta, "beta")?;
    let n = positive(n_index, "refractive index")?;
    let a = positive(alpha, "fine-structure constant")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    if b * n <= 1.0 {
        return Ok(0.0);
    }
    let factor = 1.0 - 1.0 / (b * b * n * n);
    Ok(2.0 * PI * a / (lambda * lambda) * factor)
}

/// Frank-Tamm photon yield per unit path length (m^-1) integrated numerically over
/// `[lambda_min, lambda_max]` by composite Simpson's rule.
///
/// Terms: PH-08-066
pub fn photons_per_length(
    beta: f64,
    n_index: f64,
    alpha: f64,
    lambda_min: Length,
    lambda_max: Length,
    intervals: usize,
) -> Result<f64, NonlinearError> {
    let l1 = positive(lambda_min.value(), "lambda_min")?;
    let l2 = positive(lambda_max.value(), "lambda_max")?;
    if l2 <= l1 {
        return Err(invalid("lambda_max must exceed lambda_min"));
    }
    if intervals == 0 {
        return Err(invalid("intervals must be positive"));
    }
    if !emits_cherenkov(beta, n_index)? {
        return Ok(0.0);
    }
    let n = if intervals % 2 == 0 {
        intervals
    } else {
        intervals + 1
    };
    let h = (l2 - l1) / n as f64;
    let mut sum = 0.0;
    for k in 0..=n {
        let x = l1 + k as f64 * h;
        let f = frank_tamm_density(beta, n_index, alpha, Length::new(x))?;
        let w = if k == 0 || k == n {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * f;
    }
    Ok(sum * h / 3.0)
}
