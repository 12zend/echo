//! Plateau–Rayleigh instability, Laplace pressure and drip drop size.
//!
//! Terms: PH-05-040, PH-05-060

use std::f64::consts::PI;

use echo_core::units::{
    Acceleration, Density, Dimensionless, InverseLength, Length, Mass, Pressure, Volume,
};

use super::{
    DispersedError, FrequencySquared, GrowthRate, SurfaceTension, require_non_negative,
    require_positive,
};

/// Modified Bessel function `I_0(x)` by its power series.
fn modified_bessel_i0(x: f64) -> f64 {
    let mut sum = 0.0;
    let mut term = 1.0;
    let quarter_x_sq = 0.25 * x * x;
    for k in 1..=500 {
        sum += term;
        let kf = k as f64;
        term *= quarter_x_sq / (kf * kf);
        if term.abs() <= 1.0e-17 * sum.abs() {
            break;
        }
    }
    sum + term
}

/// Modified Bessel function `I_1(x)` by its power series.
fn modified_bessel_i1(x: f64) -> f64 {
    let mut sum = 0.0;
    let mut term = 0.5 * x;
    let quarter_x_sq = 0.25 * x * x;
    for k in 1..=500 {
        sum += term;
        let kf = k as f64;
        term *= quarter_x_sq / (kf * (kf + 1.0));
        if term.abs() <= 1.0e-17 * sum.abs() {
            break;
        }
    }
    sum + term
}

/// Dimensionless Plateau–Rayleigh factor `x (1 - x^2) I_1(x) / I_0(x)`.
fn dispersion_factor(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    x * (1.0 - x * x) * modified_bessel_i1(x) / modified_bessel_i0(x)
}

/// Laplace pressure across a spherical interface `delta_p = 2 sigma / R`.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for a non-positive radius or negative surface
/// tension.
///
/// Terms: PH-05-040
pub fn laplace_pressure(
    surface_tension: SurfaceTension,
    radius: Length,
) -> Result<Pressure, DispersedError> {
    let sigma = require_non_negative(surface_tension.value(), "surface tension")?;
    let r = require_positive(radius.value(), "radius")?;
    Ok(Pressure::new(2.0 * sigma / r))
}

/// Rayleigh dispersion relation `omega^2 = (gamma / (rho a^3)) x (1 - x^2) I_1(x) / I_0(x)`.
///
/// `x = k a` is the dimensionless axial wavenumber, `a` the column radius, `gamma` the
/// surface tension and `rho` the liquid density. The result is negative for stable modes
/// (`x > 1`, oscillatory) and positive for unstable modes (`0 < x < 1`). Rayleigh (1892),
/// as quoted in PH-05-060 (primary paper not opened). The accepted range is `0 <= x <= 50`.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive radius or density, negative
/// surface tension or wavenumber, and [`DispersedError::OutOfRange`] for `x > 50`.
///
/// Terms: PH-05-060
pub fn plateau_rayleigh_omega_squared(
    wave_number: InverseLength,
    column_radius: Length,
    density: Density,
    surface_tension: SurfaceTension,
) -> Result<FrequencySquared, DispersedError> {
    let k = require_non_negative(wave_number.value(), "wave number")?;
    let a = require_positive(column_radius.value(), "column radius")?;
    let rho = require_positive(density.value(), "density")?;
    let gamma = require_non_negative(surface_tension.value(), "surface tension")?;
    let x = k * a;
    if x > 50.0 {
        return Err(DispersedError::OutOfRange {
            quantity: "Plateau-Rayleigh dimensionless wavenumber",
            range: "0 <= k a <= 50",
        });
    }
    let omega_sq = gamma / (rho * a * a * a) * dispersion_factor(x);
    Ok(FrequencySquared::new(omega_sq))
}

/// Positive growth rate of an unstable Plateau–Rayleigh mode, `omega = sqrt(omega^2)`.
///
/// Only modes with `k a < 1` are unstable; for `k a >= 1` the mode is stable (oscillatory)
/// and an error is returned so that the caller cannot mistake it for zero growth.
///
/// # Errors
///
/// Propagates [`plateau_rayleigh_omega_squared`] errors, and returns
/// [`DispersedError::OutOfRange`] for stable modes (`k a >= 1` or non-positive `omega^2`).
///
/// Terms: PH-05-060
pub fn plateau_rayleigh_growth_rate(
    wave_number: InverseLength,
    column_radius: Length,
    density: Density,
    surface_tension: SurfaceTension,
) -> Result<GrowthRate, DispersedError> {
    let a = require_positive(column_radius.value(), "column radius")?;
    let x = wave_number.value() * a;
    if x >= 1.0 {
        return Err(DispersedError::OutOfRange {
            quantity: "Plateau-Rayleigh growth rate",
            range: "0 < k a < 1 (unstable modes only)",
        });
    }
    let omega_sq =
        plateau_rayleigh_omega_squared(wave_number, column_radius, density, surface_tension)?
            .value();
    if !omega_sq.is_finite() || omega_sq <= 0.0 {
        return Err(DispersedError::OutOfRange {
            quantity: "Plateau-Rayleigh growth rate",
            range: "0 < k a < 1 (unstable modes only)",
        });
    }
    Ok(GrowthRate::new(omega_sq.sqrt()))
}

/// Most unstable Plateau–Rayleigh mode of a liquid column.
///
/// `x = 0.69702` maximizes `x (1 - x^2) I_1(x) / I_0(x)`; the wavelength is
/// `lambda = 2 pi a / x = 9.014 a` and the growth rate is
/// `omega = sqrt(gamma / (rho a^3) * f(x))`. The maximum is located numerically by a ternary
/// search on `(0, 1)` (deterministic, no randomness).
///
/// Terms: PH-05-060
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnstableMode {
    /// Dimensionless wavenumber `k a` at the maximum.
    pub x: Dimensionless,
    /// Wavenumber `k`.
    pub wavenumber: InverseLength,
    /// Wavelength `lambda = 2 pi / k`.
    pub wavelength: Length,
    /// Growth rate `omega` in s^-1.
    pub growth_rate: GrowthRate,
}

/// Locate the fastest-growing Plateau–Rayleigh mode of a column of radius `a`.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive column radius or density, or
/// negative surface tension.
///
/// Terms: PH-05-060
pub fn most_unstable_mode(
    column_radius: Length,
    density: Density,
    surface_tension: SurfaceTension,
) -> Result<UnstableMode, DispersedError> {
    let a = require_positive(column_radius.value(), "column radius")?;
    let rho = require_positive(density.value(), "density")?;
    let gamma = require_non_negative(surface_tension.value(), "surface tension")?;

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..100 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if dispersion_factor(m1) < dispersion_factor(m2) {
            lo = m1;
        } else {
            hi = m2;
        }
    }
    let x = 0.5 * (lo + hi);
    let k = x / a;
    let omega = (gamma / (rho * a * a * a) * dispersion_factor(x)).sqrt();
    Ok(UnstableMode {
        x: Dimensionless::new(x),
        wavenumber: InverseLength::new(k),
        wavelength: Length::new(2.0 * PI / k),
        growth_rate: GrowthRate::new(omega),
    })
}

/// Tate's-law drop mass `m = 2 pi a sigma / g` for a drop detaching from a nozzle of radius
/// `a`.
///
/// This is the quasi-static force balance (weight against surface tension around the
/// nozzle). It neglects the Harkins–Brown correction, which lowers the detached mass to
/// roughly 0.5–1 of this value depending on `a / V^(1/3)`; the uncorrected law therefore
/// gives an upper bound for the drop size. Tate (1864), as quoted in standard texts
/// (primary source not opened, unverified).
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive nozzle radius or gravity, or
/// negative surface tension.
///
/// Terms: PH-05-040
pub fn tate_drop_mass(
    nozzle_radius: Length,
    surface_tension: SurfaceTension,
    gravity: Acceleration,
) -> Result<Mass, DispersedError> {
    let a = require_positive(nozzle_radius.value(), "nozzle radius")?;
    let sigma = require_non_negative(surface_tension.value(), "surface tension")?;
    let g = require_positive(gravity.value(), "gravity")?;
    Ok(Mass::new(2.0 * PI * a * sigma / g))
}

/// Tate's-law drop volume `V = m / rho = 2 pi a sigma / (rho g)`.
///
/// See [`tate_drop_mass`] for the limitation regarding the Harkins–Brown correction.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive nozzle radius, density or
/// gravity, or negative surface tension.
///
/// Terms: PH-05-040
pub fn tate_drop_volume(
    nozzle_radius: Length,
    surface_tension: SurfaceTension,
    density: Density,
    gravity: Acceleration,
) -> Result<Volume, DispersedError> {
    let mass = tate_drop_mass(nozzle_radius, surface_tension, gravity)?;
    let rho = require_positive(density.value(), "density")?;
    Ok(Volume::new(mass.value() / rho))
}
