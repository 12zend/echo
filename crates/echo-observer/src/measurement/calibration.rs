//! Linear calibration, uncertainty propagation and instrument drift
//! (PH-20-011, PH-20-012).
//!
//! ## Linear calibration
//!
//! A linear response is `y = g x + o`. Given `n >= 3` calibration pairs
//! `(x_i, y_i)` the ordinary least-squares estimates are
//!
//! ```text
//! g = S_xy / S_xx,   o = y_bar - g x_bar,
//! S_xx = sum (x_i - x_bar)^2,   S_xy = sum (x_i - x_bar)(y_i - y_bar).
//! ```
//!
//! With residual variance `s^2 = sum r_i^2 / (n - 2)` (`r_i = y_i - g x_i - o`)
//! the parameter covariance matrix is `s^2 (X^T X)^{-1}`, where
//! `X = [1, x]`:
//!
//! ```text
//! Var(o)   = s^2 (1/n + x_bar^2 / S_xx),
//! Var(g)   = s^2 / S_xx,
//! Cov(o,g) = -s^2 x_bar / S_xx.
//! ```
//!
//! This is the standard linear regression result (normal equations and
//! Gauss-Markov covariance; see any regression text, for example Montgomery,
//! Peck & Vining, *Introduction to Linear Regression Analysis*; the uncertainty
//! framework is JCGM 100:2008 / GUM as cited in card PH-20-011). Neither the
//! regression text nor the GUM was opened here: unverified citations. The
//! tests verify the covariance against a Monte Carlo sampling distribution
//! rather than against another copy of the formula.
//!
//! ## Drift
//!
//! Card PH-20-012 defines:
//!
//! - T0: `y(t) = y0 + a t`;
//! - T1: `y(t) = y0 + a t + sum_i b_i (1 - exp(-t / tau_i))`;
//! - T2: zero and gain temperature coefficients,
//!   `y_zero(T) = ... + k_zero (T - T_ref)`,
//!   `g(T) = g0 + k_g (T - T_ref)`.
//!
//! The output for a constant true input `x` at time `t` and temperature `T` is
//! `reading = g(t, T) x + zero(t, T)`. Times before `t = 0` (start of the
//! calibration validity interval) are rejected; coefficients are supplied by
//! the caller and no default device values are embedded.
//!
//! Terms: PH-20-011, PH-20-012

use echo_core::units::{Dim, Dimensionless, Quantity, Temperature, Time};
use typenum::consts::{N1, Z0};

use super::{MeasurementError, require_finite};

/// Reciprocal thermodynamic temperature (K^-1), used for temperature
/// coefficients of zero offset and gain.
///
/// Terms: PH-20-012
pub type PerTemperature = Quantity<Dim<Z0, Z0, Z0, Z0, N1, Z0, Z0>, f64>;

/// Result of a linear least-squares calibration together with residuals.
///
/// Terms: PH-20-011
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationFit {
    /// Fitted gain, offset and their covariance.
    pub calibration: LinearCalibration,
    /// Residuals `y_i - (gain x_i + offset)` in input order.
    pub residuals: Vec<Dimensionless>,
}

/// Fitted linear calibration `y = gain * x + offset` and its uncertainty.
///
/// Terms: PH-20-011
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearCalibration {
    /// Fitted gain `g` (ADU per input unit, dimensionless here).
    pub gain: Dimensionless,
    /// Fitted offset `o`.
    pub offset: Dimensionless,
    /// Estimated variance of `offset`.
    pub var_offset: Dimensionless,
    /// Estimated covariance between `offset` and `gain`.
    pub cov_offset_gain: Dimensionless,
    /// Estimated variance of `gain`.
    pub var_gain: Dimensionless,
    /// Unbiased residual variance `s^2`.
    pub residual_variance: Dimensionless,
}

/// Fits `y = gain * x + offset` by ordinary least squares.
///
/// Requires at least three finite pairs and non-zero spread in `x` (so the
/// covariance matrix is finite). Returns the calibration and residuals.
///
/// Terms: PH-20-011
pub fn fit_linear(
    xs: &[Dimensionless],
    ys: &[Dimensionless],
) -> Result<CalibrationFit, MeasurementError> {
    if xs.len() != ys.len() {
        return Err(MeasurementError::InsufficientData(
            "x and y arrays must have the same length",
        ));
    }
    let n = xs.len();
    if n < 3 {
        return Err(MeasurementError::InsufficientData(
            "linear calibration needs at least 3 points",
        ));
    }
    let xs: Vec<f64> = xs.iter().map(|v| v.value()).collect();
    let ys: Vec<f64> = ys.iter().map(|v| v.value()).collect();
    for &v in &xs {
        require_finite(v, "calibration x")?;
    }
    for &v in &ys {
        require_finite(v, "calibration y")?;
    }
    let nf = n as f64;
    let x_bar = xs.iter().sum::<f64>() / nf;
    let y_bar = ys.iter().sum::<f64>() / nf;
    let mut s_xx = 0.0;
    let mut s_xy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - x_bar;
        s_xx += dx * dx;
        s_xy += dx * (y - y_bar);
    }
    if !(s_xx.is_finite() && s_xx > 0.0) {
        return Err(MeasurementError::OutOfDomain(
            "calibration x values have zero spread",
        ));
    }
    let gain = s_xy / s_xx;
    let offset = y_bar - gain * x_bar;
    let residuals: Vec<Dimensionless> = xs
        .iter()
        .zip(ys.iter())
        .map(|(&x, &y)| Dimensionless::new(y - (gain * x + offset)))
        .collect();
    let rss: f64 = residuals.iter().map(|r| r.value() * r.value()).sum();
    let residual_variance = rss / (nf - 2.0);
    let var_gain = residual_variance / s_xx;
    let var_offset = residual_variance * (1.0 / nf + x_bar * x_bar / s_xx);
    let cov_offset_gain = -residual_variance * x_bar / s_xx;
    for &v in &[
        gain,
        offset,
        var_gain,
        var_offset,
        cov_offset_gain,
        residual_variance,
    ] {
        if !v.is_finite() {
            return Err(MeasurementError::NonfiniteInput(
                "calibration result is non-finite",
            ));
        }
    }
    Ok(CalibrationFit {
        calibration: LinearCalibration {
            gain: Dimensionless::new(gain),
            offset: Dimensionless::new(offset),
            var_offset: Dimensionless::new(var_offset),
            cov_offset_gain: Dimensionless::new(cov_offset_gain),
            var_gain: Dimensionless::new(var_gain),
            residual_variance: Dimensionless::new(residual_variance),
        },
        residuals,
    })
}

/// Applies a linear calibration in the forward sense: `y = gain x + offset`.
///
/// Terms: PH-20-011
pub fn apply_linear(
    calibration: &LinearCalibration,
    x: Dimensionless,
) -> Result<Dimensionless, MeasurementError> {
    let xv = x.value();
    require_finite(xv, "calibration input")?;
    let out = calibration.gain.value() * xv + calibration.offset.value();
    require_finite(out, "calibrated value")?;
    Ok(Dimensionless::new(out))
}

/// Inverts a linear calibration: recovers `x = (y - offset) / gain`.
///
/// Returns an error if the fitted gain is zero or the result is non-finite.
///
/// Terms: PH-20-011
pub fn invert_linear(
    calibration: &LinearCalibration,
    y: Dimensionless,
) -> Result<Dimensionless, MeasurementError> {
    let yv = y.value();
    let g = calibration.gain.value();
    require_finite(yv, "raw reading")?;
    require_finite(g, "calibration gain")?;
    if g == 0.0 {
        return Err(MeasurementError::OutOfDomain(
            "calibration gain is zero and cannot be inverted",
        ));
    }
    let out = (yv - calibration.offset.value()) / g;
    require_finite(out, "inverted value")?;
    Ok(Dimensionless::new(out))
}

/// Standard uncertainty of the fitted mean response at input `x`:
/// `sqrt(Var(o) + 2 x Cov(o,g) + x^2 Var(g))`.
///
/// Terms: PH-20-011
pub fn prediction_std_dev(
    calibration: &LinearCalibration,
    x: Dimensionless,
) -> Result<Dimensionless, MeasurementError> {
    let xv = x.value();
    require_finite(xv, "prediction input")?;
    let variance = calibration.var_offset.value()
        + 2.0 * xv * calibration.cov_offset_gain.value()
        + xv * xv * calibration.var_gain.value();
    let variance = variance.max(0.0);
    require_finite(variance, "prediction variance")?;
    Ok(Dimensionless::new(variance.sqrt()))
}

/// One exponential startup relaxation term `b (1 - exp(-t / tau))`.
///
/// Terms: PH-20-012
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExponentialRelaxation {
    /// Amplitude `b` of the relaxation.
    pub amplitude: Dimensionless,
    /// Relaxation time constant `tau`.
    pub tau: Time,
}

/// Instrument drift model (linear drift, optional startup relaxations and
/// optional zero/gain temperature coefficients).
///
/// Terms: PH-20-012
#[derive(Debug, Clone, PartialEq)]
pub struct DriftModel {
    /// Zero offset at `t = 0` and `T = reference_temperature`.
    pub initial_zero: Dimensionless,
    /// Linear zero drift rate `a` (measured value per second).
    pub zero_rate: Dimensionless,
    /// Gain at `t = 0` and `T = reference_temperature`.
    pub initial_gain: Dimensionless,
    /// Linear gain drift rate (per second).
    pub gain_rate: Dimensionless,
    /// Startup relaxation terms.
    pub relaxations: Vec<ExponentialRelaxation>,
    /// Reference temperature at which the temperature coefficients vanish.
    pub reference_temperature: Temperature,
    /// Zero temperature coefficient (measured value per kelvin).
    pub zero_temperature_coefficient: PerTemperature,
    /// Gain temperature coefficient (per kelvin).
    pub gain_temperature_coefficient: PerTemperature,
}

impl DriftModel {
    /// Creates a model with the specified zero offset, zero drift rate and
    /// gain at time zero. Relaxations and temperature coefficients start at
    /// zero; reference temperature is required so callers cannot forget the
    /// physical reference.
    ///
    /// Terms: PH-20-012
    pub fn new(
        initial_zero: Dimensionless,
        zero_rate: Dimensionless,
        initial_gain: Dimensionless,
        reference_temperature: Temperature,
    ) -> Result<Self, MeasurementError> {
        for (v, name) in [
            (initial_zero.value(), "initial zero"),
            (zero_rate.value(), "zero drift rate"),
            (initial_gain.value(), "initial gain"),
            (reference_temperature.value(), "reference temperature"),
        ] {
            require_finite(v, name)?;
        }
        Ok(Self {
            initial_zero,
            zero_rate,
            initial_gain,
            gain_rate: Dimensionless::new(0.0),
            relaxations: Vec::new(),
            reference_temperature,
            zero_temperature_coefficient: PerTemperature::new(0.0),
            gain_temperature_coefficient: PerTemperature::new(0.0),
        })
    }

    /// Sets the linear gain drift rate.
    ///
    /// Terms: PH-20-012
    pub fn with_gain_rate(mut self, gain_rate: Dimensionless) -> Result<Self, MeasurementError> {
        require_finite(gain_rate.value(), "gain drift rate")?;
        self.gain_rate = gain_rate;
        Ok(self)
    }

    /// Appends an exponential startup relaxation term.
    ///
    /// Terms: PH-20-012
    pub fn with_relaxation(
        mut self,
        amplitude: Dimensionless,
        tau: Time,
    ) -> Result<Self, MeasurementError> {
        require_finite(amplitude.value(), "relaxation amplitude")?;
        require_finite(tau.value(), "relaxation time constant")?;
        if tau.value() <= 0.0 {
            return Err(MeasurementError::InvalidParameter(
                "relaxation time constant must be positive",
            ));
        }
        self.relaxations
            .push(ExponentialRelaxation { amplitude, tau });
        Ok(self)
    }

    /// Sets the zero and gain temperature coefficients.
    ///
    /// Terms: PH-20-012
    pub fn with_temperature_coefficients(
        mut self,
        zero_coefficient: PerTemperature,
        gain_coefficient: PerTemperature,
    ) -> Result<Self, MeasurementError> {
        require_finite(zero_coefficient.value(), "zero temperature coefficient")?;
        require_finite(gain_coefficient.value(), "gain temperature coefficient")?;
        self.zero_temperature_coefficient = zero_coefficient;
        self.gain_temperature_coefficient = gain_coefficient;
        Ok(self)
    }

    /// Zero offset at time `t` and temperature `temperature`.
    ///
    /// Terms: PH-20-012
    pub fn zero(
        &self,
        t: Time,
        temperature: Temperature,
    ) -> Result<Dimensionless, MeasurementError> {
        let tv = t.value();
        let temp = temperature.value();
        let tref = self.reference_temperature.value();
        require_finite(tv, "time")?;
        require_finite(temp, "temperature")?;
        require_finite(tref, "reference temperature")?;
        if tv < 0.0 {
            return Err(MeasurementError::OutOfDomain(
                "drift model is defined for t >= 0",
            ));
        }
        let mut value = self.initial_zero.value() + self.zero_rate.value() * tv;
        for term in &self.relaxations {
            let tau = term.tau.value();
            value += term.amplitude.value() * (1.0 - (-tv / tau).exp());
        }
        value += self.zero_temperature_coefficient.value() * (temp - tref);
        require_finite(value, "zero offset")?;
        Ok(Dimensionless::new(value))
    }

    /// Gain at time `t` and temperature `temperature`.
    ///
    /// Terms: PH-20-012
    pub fn gain(
        &self,
        t: Time,
        temperature: Temperature,
    ) -> Result<Dimensionless, MeasurementError> {
        let tv = t.value();
        let temp = temperature.value();
        let tref = self.reference_temperature.value();
        require_finite(tv, "time")?;
        require_finite(temp, "temperature")?;
        require_finite(tref, "reference temperature")?;
        if tv < 0.0 {
            return Err(MeasurementError::OutOfDomain(
                "drift model is defined for t >= 0",
            ));
        }
        let value = self.initial_gain.value()
            + self.gain_rate.value() * tv
            + self.gain_temperature_coefficient.value() * (temp - tref);
        require_finite(value, "gain")?;
        Ok(Dimensionless::new(value))
    }

    /// Instrument reading `y = gain(t, T) * x + zero(t, T)` for true input `x`.
    ///
    /// Terms: PH-20-012
    pub fn reading(
        &self,
        input: Dimensionless,
        t: Time,
        temperature: Temperature,
    ) -> Result<Dimensionless, MeasurementError> {
        let x = input.value();
        require_finite(x, "true input")?;
        let g = self.gain(t, temperature)?.value();
        let z = self.zero(t, temperature)?.value();
        let y = g * x + z;
        require_finite(y, "drift reading")?;
        Ok(Dimensionless::new(y))
    }

    /// Residual of the inverted calibration at time `t` for a constant true
    /// input: `invert_linear(calibration, reading(x, t, T)) - x`.
    ///
    /// Terms: PH-20-011, PH-20-012
    pub fn residual_after_calibration(
        &self,
        calibration: &LinearCalibration,
        true_input: Dimensionless,
        t: Time,
        temperature: Temperature,
    ) -> Result<Dimensionless, MeasurementError> {
        let raw = self.reading(true_input, t, temperature)?;
        let corrected = invert_linear(calibration, raw)?;
        Ok(Dimensionless::new(corrected.value() - true_input.value()))
    }
}
