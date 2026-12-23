//! Instrument temporal response: first- and second-order lag with an optional
//! pure delay (PH-20-013).
//!
//! Models:
//!
//! - First order: `tau * dy/dt = x(t) - y(t)`.
//!   Step response for `x = x0` before `t = 0` and `x = x1` afterwards,
//!   with pure delay `T_d`:
//!   `y(t) = x0` for `t <= T_d`,
//!   `y(t) = x1 + (x0 - x1) * exp(-(t - T_d)/tau)` otherwise.
//!   Transfer function `H(i w) = exp(-i w T_d) / (1 + i w tau)`.
//! - Second order (two cascaded first-order stages, state-space `(u, y)`):
//!   `tau1 du/dt = x(t) - u`, `tau2 dy/dt = u - y`.
//!   `H(i w) = exp(-i w T_d) / ((1 + i w tau1)(1 + i w tau2))`.
//!   The step response has the closed form
//!   `y(t) - x1 = (x0 - x1) * [1 - (tau1 e^{-t/tau1} - tau2 e^{-t/tau2}) / (tau1 - tau2)]`
//!   and the limit `1 - (1 + t/tau) e^{-t/tau}` for `tau1 == tau2`.
//!
//! The analytic formulas are standard linear systems results (see e.g.
//! Oppenheim & Willsky, *Signals and Systems*, for the first-order step and
//! frequency response; the second-order cascade follows by partial fractions;
//! the cited textbook was not opened here: unverified citation). The delay is
//! stated in card PH-20-013 §2 (T1: 10-90 % rise time `ln 9 * tau`).
//!
//! Terms: PH-20-013

use std::f64::consts::TAU;

use echo_core::units::{Dimensionless, Frequency, Time};

use super::{MeasurementError, require_finite};

/// First-order low-pass response with an optional pure delay.
///
/// Terms: PH-20-013
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FirstOrderResponse {
    tau: Time,
    delay: Time,
}

impl FirstOrderResponse {
    /// Creates a first-order response with time constant `tau` and zero delay.
    ///
    /// Terms: PH-20-013
    pub fn new(tau: Time) -> Result<Self, MeasurementError> {
        Self::with_delay(tau, Time::new(0.0))
    }

    /// Creates a first-order response with time constant `tau` and pure delay
    /// `delay` (cascade before the low-pass; LTI delays commute with the filter).
    ///
    /// Terms: PH-20-013
    pub fn with_delay(tau: Time, delay: Time) -> Result<Self, MeasurementError> {
        let t = tau.value();
        let d = delay.value();
        require_finite(t, "time constant")?;
        require_finite(d, "delay")?;
        if t <= 0.0 {
            return Err(MeasurementError::InvalidParameter(
                "time constant must be positive",
            ));
        }
        if d < 0.0 {
            return Err(MeasurementError::InvalidParameter(
                "delay must be non-negative",
            ));
        }
        Ok(Self { tau, delay })
    }

    /// Time constant.
    ///
    /// Terms: PH-20-013
    pub fn time_constant(&self) -> Time {
        self.tau
    }

    /// Pure delay.
    ///
    /// Terms: PH-20-013
    pub fn delay(&self) -> Time {
        self.delay
    }

    /// -3 dB bandwidth `1 / (2 pi tau)` in Hz.
    ///
    /// Terms: PH-20-013
    pub fn bandwidth(&self) -> Result<Frequency, MeasurementError> {
        let f = 1.0 / (TAU * self.tau.value());
        require_finite(f, "bandwidth")?;
        Ok(Frequency::new(f))
    }

    /// Analytic step response with `x0` before the step and `x1` afterwards.
    ///
    /// The input step occurs at `t = 0`; the pure delay shifts the response by
    /// `delay`.
    ///
    /// Terms: PH-20-013
    pub fn step(
        &self,
        t: Time,
        x0: Dimensionless,
        x1: Dimensionless,
    ) -> Result<Dimensionless, MeasurementError> {
        let tv = t.value();
        require_finite(tv, "time")?;
        require_finite(x0.value(), "x0")?;
        require_finite(x1.value(), "x1")?;
        if tv < 0.0 {
            return Err(MeasurementError::OutOfDomain(
                "step response is defined for t >= 0",
            ));
        }
        let d = self.delay.value();
        if tv <= d {
            return Ok(x0);
        }
        let u = tv - d;
        let x0 = x0.value();
        let x1 = x1.value();
        Ok(Dimensionless::new(
            x1 + (x0 - x1) * (-u / self.tau.value()).exp(),
        ))
    }

    /// Analytic sinusoidal steady-state response for `x(t) = sin(omega t)`.
    /// Returns `(gain, lag)` where the output is `gain * sin(omega t - lag)`
    /// and `lag` is in radians (non-negative).
    ///
    /// Terms: PH-20-013
    pub fn sine_gain_phase(
        &self,
        omega: Frequency,
    ) -> Result<(Dimensionless, Dimensionless), MeasurementError> {
        let w = omega.value();
        require_finite(w, "angular frequency")?;
        if w < 0.0 {
            return Err(MeasurementError::InvalidParameter(
                "angular frequency must be non-negative",
            ));
        }
        let wt = w * self.tau.value();
        let gain = 1.0 / (1.0 + wt * wt).sqrt();
        let lag = wt.atan() + w * self.delay.value();
        Ok((Dimensionless::new(gain), Dimensionless::new(lag)))
    }

    /// Integrates the first-order ODE with classical fourth-order Runge-Kutta
    /// on a uniform grid starting at `t = 0`.
    ///
    /// `input` is evaluated at `t - delay` and must be defined for negative
    /// arguments as well (as a step input at `t = 0` is). Returns `steps + 1`
    /// samples, including the initial state at `t = 0`.
    ///
    /// The response is linear, so the RK4 truncation error scales as `dt^4`
    /// for smooth inputs; the fixed step is intentionally explicit so that
    /// convergence can be measured in tests.
    ///
    /// Terms: PH-20-013
    pub fn simulate_rk4<F>(
        &self,
        input: F,
        dt: Time,
        initial: Dimensionless,
        steps: usize,
    ) -> Result<Vec<Dimensionless>, MeasurementError>
    where
        F: Fn(Time) -> Dimensionless,
    {
        let h = dt.value();
        require_finite(h, "time step")?;
        require_finite(initial.value(), "initial value")?;
        if h <= 0.0 {
            return Err(MeasurementError::InvalidParameter(
                "time step must be positive",
            ));
        }
        if steps == 0 {
            return Err(MeasurementError::InvalidParameter(
                "steps must be at least one",
            ));
        }
        let tau = self.tau.value();
        let delay = self.delay.value();
        let drive = |t: f64| input(Time::new(t - delay)).value();
        let mut y = initial.value();
        let mut out = Vec::with_capacity(steps + 1);
        out.push(initial);
        for i in 0..steps {
            let t = (i as f64) * h;
            let k1 = (drive(t) - y) / tau;
            let k2 = (drive(t + 0.5 * h) - (y + 0.5 * h * k1)) / tau;
            let k3 = (drive(t + 0.5 * h) - (y + 0.5 * h * k2)) / tau;
            let k4 = (drive(t + h) - (y + h * k3)) / tau;
            y += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
            if !y.is_finite() {
                return Err(MeasurementError::NonfiniteInput(
                    "RK4 state became non-finite",
                ));
            }
            out.push(Dimensionless::new(y));
        }
        Ok(out)
    }
}

/// Second-order response made of two cascaded first-order stages, with an
/// optional pure delay.
///
/// Terms: PH-20-013
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SecondOrderResponse {
    tau1: Time,
    tau2: Time,
    delay: Time,
}

impl SecondOrderResponse {
    /// Creates a two-stage response with time constants `tau1` and `tau2`.
    ///
    /// Terms: PH-20-013
    pub fn new(tau1: Time, tau2: Time) -> Result<Self, MeasurementError> {
        Self::with_delay(tau1, tau2, Time::new(0.0))
    }

    /// Creates a two-stage response with an optional pure delay.
    ///
    /// Terms: PH-20-013
    pub fn with_delay(tau1: Time, tau2: Time, delay: Time) -> Result<Self, MeasurementError> {
        for (t, name) in [
            (tau1, "first time constant"),
            (tau2, "second time constant"),
        ] {
            let v = t.value();
            require_finite(v, name)?;
            if v <= 0.0 {
                return Err(MeasurementError::InvalidParameter(
                    "time constants must be positive",
                ));
            }
        }
        let d = delay.value();
        require_finite(d, "delay")?;
        if d < 0.0 {
            return Err(MeasurementError::InvalidParameter(
                "delay must be non-negative",
            ));
        }
        Ok(Self { tau1, tau2, delay })
    }

    /// First time constant.
    ///
    /// Terms: PH-20-013
    pub fn tau1(&self) -> Time {
        self.tau1
    }

    /// Second time constant.
    ///
    /// Terms: PH-20-013
    pub fn tau2(&self) -> Time {
        self.tau2
    }

    /// Pure delay.
    ///
    /// Terms: PH-20-013
    pub fn delay(&self) -> Time {
        self.delay
    }

    /// -3 dB bandwidth in Hz.
    ///
    /// Solves `(1 + w^2 tau1^2)(1 + w^2 tau2^2) = 2` for `w >= 0`.
    /// For equal time constants this reduces to
    /// `f_b = sqrt(sqrt(2) - 1) / (2 pi tau)`.
    ///
    /// Terms: PH-20-013
    pub fn bandwidth(&self) -> Result<Frequency, MeasurementError> {
        let t1 = self.tau1.value();
        let t2 = self.tau2.value();
        let a = t1 * t1 * t2 * t2;
        let b = t1 * t1 + t2 * t2;
        // Positive root of a*u^2 + b*u - 1 = 0, where u = w^2.
        let u = (2.0) / (b + (b * b + 4.0 * a).sqrt());
        let f = u.sqrt() / TAU;
        require_finite(f, "bandwidth")?;
        Ok(Frequency::new(f))
    }

    /// Analytic step response for the cascaded stages.
    ///
    /// Both internal states start at `x0`; the input steps to `x1` at `t = 0`.
    ///
    /// Terms: PH-20-013
    pub fn step(
        &self,
        t: Time,
        x0: Dimensionless,
        x1: Dimensionless,
    ) -> Result<Dimensionless, MeasurementError> {
        let tv = t.value();
        require_finite(tv, "time")?;
        require_finite(x0.value(), "x0")?;
        require_finite(x1.value(), "x1")?;
        if tv < 0.0 {
            return Err(MeasurementError::OutOfDomain(
                "step response is defined for t >= 0",
            ));
        }
        let d = self.delay.value();
        if tv <= d {
            return Ok(x0);
        }
        let u = tv - d;
        let t1 = self.tau1.value();
        let t2 = self.tau2.value();
        let x0 = x0.value();
        let x1 = x1.value();
        let kernel = if (t1 - t2).abs() <= 1e-9 * t1.max(t2) {
            let tau = 0.5 * (t1 + t2);
            (1.0 + u / tau) * (-u / tau).exp()
        } else {
            (t1 * (-u / t1).exp() - t2 * (-u / t2).exp()) / (t1 - t2)
        };
        Ok(Dimensionless::new(x1 + (x0 - x1) * kernel))
    }

    /// Analytic sinusoidal steady-state response for `x(t) = sin(omega t)`.
    /// Returns `(gain, lag)` with `lag` in radians (non-negative).
    ///
    /// Terms: PH-20-013
    pub fn sine_gain_phase(
        &self,
        omega: Frequency,
    ) -> Result<(Dimensionless, Dimensionless), MeasurementError> {
        let w = omega.value();
        require_finite(w, "angular frequency")?;
        if w < 0.0 {
            return Err(MeasurementError::InvalidParameter(
                "angular frequency must be non-negative",
            ));
        }
        let w2 = w * w;
        let real = 1.0 - w2 * self.tau1.value() * self.tau2.value();
        let imag = w * (self.tau1.value() + self.tau2.value());
        let gain = 1.0 / real.hypot(imag);
        let lag = imag.atan2(real) + w * self.delay.value();
        Ok((Dimensionless::new(gain), Dimensionless::new(lag)))
    }

    /// Integrates the two-state ODE by classical RK4 from `t = 0`.
    ///
    /// `initial_u` and `initial_y` are the states of the first and second stage
    /// at `t = 0`. Returns the second-stage output at `steps + 1` uniform times.
    ///
    /// Terms: PH-20-013
    pub fn simulate_rk4<F>(
        &self,
        input: F,
        dt: Time,
        initial_u: Dimensionless,
        initial_y: Dimensionless,
        steps: usize,
    ) -> Result<Vec<Dimensionless>, MeasurementError>
    where
        F: Fn(Time) -> Dimensionless,
    {
        let h = dt.value();
        require_finite(h, "time step")?;
        require_finite(initial_u.value(), "initial u")?;
        require_finite(initial_y.value(), "initial y")?;
        if h <= 0.0 {
            return Err(MeasurementError::InvalidParameter(
                "time step must be positive",
            ));
        }
        if steps == 0 {
            return Err(MeasurementError::InvalidParameter(
                "steps must be at least one",
            ));
        }
        let t1 = self.tau1.value();
        let t2 = self.tau2.value();
        let delay = self.delay.value();
        let drive = |t: f64| input(Time::new(t - delay)).value();
        let mut u = initial_u.value();
        let mut y = initial_y.value();
        let mut out = Vec::with_capacity(steps + 1);
        out.push(initial_y);
        for i in 0..steps {
            let t = (i as f64) * h;
            let deriv = |tt: f64, uu: f64, yy: f64| ((drive(tt) - uu) / t1, (uu - yy) / t2);
            let (ku1, ky1) = deriv(t, u, y);
            let (ku2, ky2) = deriv(t + 0.5 * h, u + 0.5 * h * ku1, y + 0.5 * h * ky1);
            let (ku3, ky3) = deriv(t + 0.5 * h, u + 0.5 * h * ku2, y + 0.5 * h * ky2);
            let (ku4, ky4) = deriv(t + h, u + h * ku3, y + h * ky3);
            u += h * (ku1 + 2.0 * ku2 + 2.0 * ku3 + ku4) / 6.0;
            y += h * (ky1 + 2.0 * ky2 + 2.0 * ky3 + ky4) / 6.0;
            if !u.is_finite() || !y.is_finite() {
                return Err(MeasurementError::NonfiniteInput(
                    "RK4 state became non-finite",
                ));
            }
            out.push(Dimensionless::new(y));
        }
        Ok(out)
    }
}
