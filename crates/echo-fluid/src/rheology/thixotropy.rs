//! Thixotropy: time-dependent structure decay and recovery.
//!
//! Kinetic model from `cards/s05/PH-05-075.md` T1:
//! `d lambda / dt = k1 (1 - lambda) - k2 gamma_dot lambda`,
//! `eta = eta_inf + lambda (eta_0 - eta_inf)`, with structure variable
//! `lambda` in `[0, 1]`.
//!
//! At constant shear rate the equation is linear with exact solution
//! `lambda(t) = lambda_eq + (lambda(0) - lambda_eq) exp(-t / tau_lambda)`,
//! `lambda_eq = k1 / (k1 + k2 gamma_dot)`,
//! `tau_lambda = 1 / (k1 + k2 gamma_dot)`.
//!
//! Source: the card cites Mewis & Wagner (2009) and Barnes (1997) and marks
//! the bibliographic detail as unverified; the primary papers were not opened
//! on this branch. The scalar model in the card is implemented as written.
//!
//! Terms: PH-05-075

use echo_core::units::{Dimensionless, Time};

use super::{DynamicViscosity, RheologyError, ShearRate, require_non_negative, require_positive};

/// Thixotropy model with one structure variable `lambda`.
///
/// Terms: PH-05-075
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThixotropyModel {
    /// Recovery rate `k_1` (s^-1).
    pub recovery_rate: echo_core::units::Frequency,
    /// Breakdown coefficient `k_2` (dimensionless).
    pub breakdown_coefficient: f64,
    /// Viscosity of the fully structured state `lambda = 1` (`eta_0`).
    pub eta_structured: DynamicViscosity,
    /// Viscosity of the fully broken state `lambda = 0` (`eta_inf`).
    pub eta_broken: DynamicViscosity,
}

impl ThixotropyModel {
    /// Validates `k_1 > 0`, `k_2 >= 0`, non-negative viscosities.
    ///
    /// Terms: PH-05-075
    pub fn new(
        recovery_rate: echo_core::units::Frequency,
        breakdown_coefficient: f64,
        eta_structured: DynamicViscosity,
        eta_broken: DynamicViscosity,
    ) -> Result<Self, RheologyError> {
        require_positive(recovery_rate.value(), "recovery rate k_1")?;
        require_non_negative(breakdown_coefficient, "breakdown coefficient k_2")?;
        require_non_negative(eta_structured.value(), "eta_0")?;
        require_non_negative(eta_broken.value(), "eta_inf")?;
        Ok(Self {
            recovery_rate,
            breakdown_coefficient,
            eta_structured,
            eta_broken,
        })
    }

    /// Steady structure `lambda_eq = k_1 / (k_1 + k_2 gamma_dot)`.
    ///
    /// Terms: PH-05-075
    pub fn steady_structure(&self, shear_rate: ShearRate) -> Result<Dimensionless, RheologyError> {
        let gd = require_non_negative(shear_rate.value(), "shear rate")?;
        let k1 = self.recovery_rate.value();
        let denom = k1 + self.breakdown_coefficient * gd;
        Ok(Dimensionless::new(k1 / denom))
    }

    /// Relaxation time `tau_lambda = 1 / (k_1 + k_2 gamma_dot)`.
    ///
    /// Terms: PH-05-075
    pub fn relaxation_time(&self, shear_rate: ShearRate) -> Result<Time, RheologyError> {
        let gd = require_non_negative(shear_rate.value(), "shear rate")?;
        let denom = self.recovery_rate.value() + self.breakdown_coefficient * gd;
        Ok(Time::new(1.0 / denom))
    }

    /// Viscosity `eta = eta_inf + lambda (eta_0 - eta_inf)`.
    ///
    /// `lambda` must lie in `[0, 1]`; values outside are rejected so that a
    /// numerical overshoot is not silently reported as a viscosity.
    ///
    /// Terms: PH-05-075
    pub fn viscosity(&self, lambda: Dimensionless) -> Result<DynamicViscosity, RheologyError> {
        let l = lambda.value();
        if !(l.is_finite() && (0.0..=1.0).contains(&l)) {
            return Err(RheologyError::OutOfRange {
                quantity: "structure variable lambda",
                range: "0 <= lambda <= 1",
            });
        }
        let eta =
            self.eta_broken.value() + l * (self.eta_structured.value() - self.eta_broken.value());
        Ok(DynamicViscosity::new(eta))
    }

    /// Exact structure after time `dt` at constant `shear_rate`.
    ///
    /// Uses the closed-form exponential update, which is stable for arbitrarily
    /// large `dt / tau_lambda`.
    ///
    /// Terms: PH-05-075
    pub fn structure_after(
        &self,
        shear_rate: ShearRate,
        lambda0: Dimensionless,
        dt: Time,
    ) -> Result<Dimensionless, RheologyError> {
        let gd = require_non_negative(shear_rate.value(), "shear rate")?;
        let l0 = lambda0.value();
        if !(l0.is_finite() && (0.0..=1.0).contains(&l0)) {
            return Err(RheologyError::OutOfRange {
                quantity: "structure variable lambda",
                range: "0 <= lambda <= 1",
            });
        }
        let t = dt.value();
        if !(t.is_finite() && t >= 0.0) {
            return Err(RheologyError::InvalidInput {
                quantity: "time step",
                reason: "must be finite and non-negative",
            });
        }
        let k1 = self.recovery_rate.value();
        let rate = k1 + self.breakdown_coefficient * gd;
        let lambda_eq = k1 / rate;
        let lambda = lambda_eq + (l0 - lambda_eq) * (-rate * t).exp();
        Ok(Dimensionless::new(lambda.clamp(0.0, 1.0)))
    }

    /// Exact analytic structure at time `t` starting from `lambda0`.
    ///
    /// Terms: PH-05-075
    pub fn analytic_structure(
        &self,
        shear_rate: ShearRate,
        lambda0: Dimensionless,
        time: Time,
    ) -> Result<Dimensionless, RheologyError> {
        self.structure_after(shear_rate, lambda0, time)
    }

    /// Right-hand side `d lambda / dt` at a structure and shear rate.
    ///
    /// Terms: PH-05-075
    pub fn rate(
        &self,
        lambda: Dimensionless,
        shear_rate: ShearRate,
    ) -> Result<Dimensionless, RheologyError> {
        let l = lambda.value();
        let gd = require_non_negative(shear_rate.value(), "shear rate")?;
        let k1 = self.recovery_rate.value();
        let k2 = self.breakdown_coefficient;
        Ok(Dimensionless::new(k1 * (1.0 - l) - k2 * gd * l))
    }
}

/// Integrates the structure variable through a piecewise-constant shear schedule.
///
/// `shear_rates[i]` applies over each interval of duration `dt`. Uses classical
/// RK4 on a fixed step for numerical comparison with the analytic update of
/// [`ThixotropyModel::structure_after`]. Returns the structure at each interval
/// boundary `0..=n`.
///
/// # Errors
///
/// Rejects a non-positive time step, an empty or mismatched schedule, and
/// non-finite or negative shear rates.
///
/// Terms: PH-05-075
pub fn integrate_structure_schedule(
    model: &ThixotropyModel,
    lambda0: Dimensionless,
    shear_rates: &[ShearRate],
    dt: Time,
) -> Result<Vec<Dimensionless>, RheologyError> {
    let l0 = lambda0.value();
    if !(l0.is_finite() && (0.0..=1.0).contains(&l0)) {
        return Err(RheologyError::OutOfRange {
            quantity: "structure variable lambda",
            range: "0 <= lambda <= 1",
        });
    }
    let h = dt.value();
    require_positive(h, "time step")?;
    if shear_rates.is_empty() {
        return Err(RheologyError::InvalidInput {
            quantity: "shear schedule",
            reason: "must not be empty",
        });
    }
    let mut out = Vec::with_capacity(shear_rates.len() + 1);
    let mut lambda = l0;
    out.push(Dimensionless::new(lambda));
    for &rate in shear_rates {
        let gd = require_non_negative(rate.value(), "shear rate")?;
        let k1 = model.recovery_rate.value();
        let k2 = model.breakdown_coefficient;
        let deriv = |l: f64| k1 * (1.0 - l) - k2 * gd * l;
        let k_1 = deriv(lambda);
        let k_2 = deriv(lambda + 0.5 * h * k_1);
        let k_3 = deriv(lambda + 0.5 * h * k_2);
        let k_4 = deriv(lambda + h * k_3);
        lambda += h / 6.0 * (k_1 + 2.0 * k_2 + 2.0 * k_3 + k_4);
        out.push(Dimensionless::new(lambda));
    }
    Ok(out)
}
