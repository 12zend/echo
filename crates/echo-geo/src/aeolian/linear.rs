//! Linear stability of a flat sand bed (ripples, PH-13-032) and the
//! shape-preserving marginal wave.
//!
//! Linearize the flux relaxation `q + L ∂q/∂x = q_sat(u*)` and the bed balance
//! `∂h/∂t = −(1/ρ_b) ∂q/∂x` about a flat bed with reference flux `q_0` and
//! mode `h = H exp(i k x + σ t)`. With `b = 3 u_0³ / (u_0³ − u*_t³)` the
//! Bagnold flux sensitivity and `c_r = b α_r`, `c_s = b α_s`:
//!
//! ```text
//! δq_sat / q_0 = (c_r + i c_s) k H
//! q_1 = δq_sat / (1 + i k L)
//! σ(k) = (q_0 / ρ_b) k² (c_s − i c_r) / (1 + i k L)
//! ```
//!
//! so with `x = k L`:
//!
//! ```text
//! Re σ = (q_0 / ρ_b) k² (c_s − c_r x) / (1 + x²)
//! Im σ = −(q_0 / ρ_b) k² (c_r + c_s x) / (1 + x²)
//! ```
//!
//! The relief term `c_r > 0` damps high wavenumbers and selects a finite
//! fastest-growing wavenumber, the positive root of `x³ + 3 x = 2 c_s / c_r`.
//! At the marginal wavenumber `k_m = c_s / (c_r L)` the growth rate vanishes
//! and the mode is shape-preserving: it translates downwind at the constant
//! speed `C = q_0 c_r k_m / ρ_b = Δq / (ρ_b Δh)` (the dune migration relation
//! `c = q / (ρ_b h)` for a bedform with flux difference `Δq` over height `Δh`).
//!
//! Terms: PH-13-031, PH-13-032

use std::f64::consts::TAU;

use echo_core::units::{Frequency, InverseLength, Length, Velocity};

use super::AeolianError;
use super::flux::{bagnold_flux_unchecked, flux_logarithmic_sensitivity};
use super::model::AeolianModel;

/// Linear growth rate and downwind angular frequency of a Fourier mode.
///
/// `growth = Re σ` is positive for an unstable bed; `angular_frequency = −Im σ`
/// is positive for a crest moving in the `+x` (downwind) direction.
///
/// Terms: PH-13-032
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrowthRate {
    /// Exponential growth rate `Re σ` (s⁻¹).
    pub growth: Frequency,
    /// Downwind angular frequency `−Im σ` (rad s⁻¹, s⁻¹ in SI).
    pub angular_frequency: Frequency,
}

/// Fastest-growing mode of the linear stability problem.
///
/// Terms: PH-13-032
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastestGrowth {
    /// Wavelength `2π / k_max` (m).
    pub wavelength: Length,
    /// Wavenumber `k_max` (m⁻¹).
    pub wavenumber: InverseLength,
    /// Growth rate at `k_max` (s⁻¹).
    pub growth: Frequency,
    /// Downwind angular frequency at `k_max` (rad s⁻¹).
    pub angular_frequency: Frequency,
}

/// Coefficients `(q_0 / ρ_b, c_r, c_s, L)` of the linearized model.
fn linear_coefficients(model: &AeolianModel) -> Result<(f64, f64, f64, f64), AeolianError> {
    model.validate()?;
    let u0 = model.wind_u_star;
    let q0 = bagnold_flux_unchecked(u0.value(), &model.bagnold);
    if q0 <= 0.0 {
        return Err(AeolianError::OutOfRange(
            "linear stability requires the reference wind above the threshold",
        ));
    }
    let elasticity = flux_logarithmic_sensitivity(u0, &model.bagnold)?.into_scalar();
    let c_r = elasticity * model.relief_response.into_scalar();
    let c_s = elasticity * model.slope_response.into_scalar();
    let q_over_rho = q0 / model.bed_density.value();
    let lag = model.saturation_length.value();
    Ok((q_over_rho, c_r, c_s, lag))
}

/// Linear growth rate and angular frequency at wavenumber `k`.
///
/// Requires `k > 0`, a positive reference saturated flux (`u*_0 > u*_t`), and
/// a valid model. The mode is unstable only when `c_s > c_r k L`.
///
/// Terms: PH-13-032
pub fn linear_growth(k: InverseLength, model: &AeolianModel) -> Result<GrowthRate, AeolianError> {
    let (q_over_rho, c_r, c_s, lag) = linear_coefficients(model)?;
    let kv = k.value();
    if !kv.is_finite() || kv <= 0.0 {
        return Err(AeolianError::InvalidParameter(
            "wavenumber must be finite and positive",
        ));
    }
    let x = kv * lag;
    let denom = 1.0 + x * x;
    let factor = q_over_rho * kv * kv / denom;
    let real = factor * (c_s - c_r * x);
    let imag = -factor * (c_r + c_s * x);
    Ok(GrowthRate {
        growth: Frequency::new(real),
        angular_frequency: Frequency::new(-imag),
    })
}

/// Resolves the positive root of `x³ + 3 x = ratio`.
fn solve_cubic_root(ratio: f64) -> Result<f64, AeolianError> {
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(AeolianError::OutOfRange(
            "fastest growth requires positive relief and slope responses",
        ));
    }
    // f(x) = x³ + 3x − ratio is monotone. Both ratio/3 and ratio^(1/3) are
    // upper bounds for x > 0; bisection reaches machine precision in ~100 steps.
    let mut lo = 0.0_f64;
    let mut hi = (ratio / 3.0).min(ratio.cbrt());
    if hi <= 0.0 || !hi.is_finite() {
        return Err(AeolianError::OutOfRange("cubic root bracket failed"));
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mid * mid * mid + 3.0 * mid < ratio {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Fastest-growing wavenumber, wavelength and growth rate of the linear model.
///
/// For `c_r > 0` and `c_s > 0`, `k_max = x / L` where `x³ + 3 x = 2 c_s / c_r`;
/// the wavelength is `2π / k_max`. If no mode is unstable (`c_s ≤ 0`) or the
/// relief response is non-positive (`c_r ≤ 0`), there is no finite selected
/// maximum and the function returns an `OutOfRange` error.
///
/// Terms: PH-13-032
pub fn fastest_growth(model: &AeolianModel) -> Result<FastestGrowth, AeolianError> {
    let (_, c_r, c_s, lag) = linear_coefficients(model)?;
    if c_r <= 0.0 || c_s <= 0.0 {
        return Err(AeolianError::OutOfRange(
            "no finite unstable maximum requires c_r > 0 and c_s > 0",
        ));
    }
    let ratio = 2.0 * c_s / c_r;
    let x = solve_cubic_root(ratio)?;
    let k = x / lag;
    let rate = linear_growth(InverseLength::new(k), model)?;
    if rate.growth.value() <= 0.0 {
        return Err(AeolianError::OutOfRange(
            "fastest-growth mode is not unstable",
        ));
    }
    Ok(FastestGrowth {
        wavelength: Length::new(TAU / k),
        wavenumber: InverseLength::new(k),
        growth: rate.growth,
        angular_frequency: rate.angular_frequency,
    })
}

/// Marginal wavenumber `k_m` where `Re σ = 0` and growth changes sign.
///
/// At `k_m = c_s / (c_r L)` the linearized mode is shape-preserving: the
/// saturation lag cancels the out-of-phase flux and the bed translates
/// downwind at `C = q_0 c_r k_m / ρ_b = Δq / (ρ_b Δh)` without amplitude change.
///
/// Terms: PH-13-032
pub fn marginal_wavenumber(model: &AeolianModel) -> Result<InverseLength, AeolianError> {
    let (_, c_r, c_s, lag) = linear_coefficients(model)?;
    if c_r <= 0.0 || c_s <= 0.0 {
        return Err(AeolianError::OutOfRange(
            "marginal wavenumber requires c_r > 0 and c_s > 0",
        ));
    }
    Ok(InverseLength::new(c_s / (c_r * lag)))
}

/// Downwind phase speed `−Im σ / k` of the linearized mode (m s⁻¹).
///
/// At [`marginal_wavenumber`] this equals the shape-preserving migration
/// speed `q_0 c_r k_m / ρ_b`.
///
/// Terms: PH-13-032
pub fn phase_speed(k: InverseLength, model: &AeolianModel) -> Result<Velocity, AeolianError> {
    let rate = linear_growth(k, model)?;
    let kv = k.value();
    if !kv.is_finite() || kv <= 0.0 {
        return Err(AeolianError::InvalidParameter(
            "wavenumber must be finite and positive",
        ));
    }
    Ok(Velocity::new(rate.angular_frequency.value() / kv))
}

/// Wavenumber vector `k_m` expressed as a wavelength `λ = 2π / k` (m), helper
/// for callers that set up periodic domains.
///
/// Terms: PH-13-032
pub fn wavelength_of(k: InverseLength) -> Result<Length, AeolianError> {
    let kv = k.value();
    if !kv.is_finite() || kv <= 0.0 {
        return Err(AeolianError::InvalidParameter(
            "wavenumber must be finite and positive",
        ));
    }
    Ok(Length::new(TAU / kv))
}
