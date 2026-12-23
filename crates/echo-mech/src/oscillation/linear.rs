//! Damped, forced and resonant linear oscillators.
//!
//! The equation of motion is
//!
//! ```text
//! m x'' + c x' + k x = F0 cos(Omega t)
//! ```
//!
//! with natural frequency `omega = sqrt(k / m)` and damping ratio
//! `zeta = c / (2 sqrt(k m))`. The exact unforced solution is provided in closed
//! form for `zeta < 1`, `zeta = 1` and `zeta > 1`; the time integrator is
//! classical fourth-order Runge-Kutta.
//!
//! For harmonic forcing the steady state is
//!
//! ```text
//! x_p(t) = X cos(Omega t - phi)
//! X = (F0 / m) / sqrt((omega^2 - Omega^2)^2 + (2 zeta omega Omega)^2)
//! phi = atan2(2 zeta omega Omega, omega^2 - Omega^2)
//! ```
//!
//! Displacement resonance exists for `zeta < 1 / sqrt(2)`, at
//! `Omega_r = omega sqrt(1 - 2 zeta^2)`, with peak amplitude
//! `X_max = (F0 / m) / (2 zeta omega^2 sqrt(1 - zeta^2))`. These are textbook
//! results for the driven damped oscillator; the bibliographic details were not
//! re-opened in this task and remain unverified.
//!
//! Terms: PH-03-017, PH-03-018, PH-03-019

use core::f64::consts::FRAC_1_SQRT_2;

use echo_core::units::{Dimensionless, Energy, Force, Length, Mass, Time, Velocity};

use crate::oscillator::SpringConstant;

use super::{
    AngularFrequency, DampingCoefficient, OscillationError, ensure_finite, ensure_positive,
};

/// Classification of a damped linear oscillator by its damping ratio.
///
/// Terms: PH-03-017
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DampingRegime {
    /// `zeta < 1`: decaying oscillations at `omega_d = omega sqrt(1 - zeta^2)`.
    Underdamped,
    /// `zeta = 1`: fastest non-oscillatory return to equilibrium.
    CriticallyDamped,
    /// `zeta > 1`: two real negative decay rates, no oscillation.
    Overdamped,
}

/// A linear mass-spring-damper oscillator.
///
/// Terms: PH-03-017, PH-03-018
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearOscillator {
    /// Mass `m` (kg).
    pub mass: Mass,
    /// Spring constant `k` (N m^-1).
    pub stiffness: SpringConstant,
    /// Viscous damping coefficient `c` (N s m^-1).
    pub damping: DampingCoefficient,
}

impl LinearOscillator {
    /// Creates an oscillator with `m > 0`, `k > 0`, `c >= 0` and finite values.
    ///
    /// # Errors
    ///
    /// Returns an [`OscillationError`] for non-finite or non-positive `m`/`k`
    /// and for negative or non-finite damping.
    ///
    /// Terms: PH-03-017
    pub fn new(
        mass: Mass,
        stiffness: SpringConstant,
        damping: DampingCoefficient,
    ) -> Result<Self, OscillationError> {
        ensure_positive(mass.value(), "mass")?;
        ensure_positive(stiffness.value(), "stiffness")?;
        ensure_finite(damping.value(), "damping")?;
        if damping.value() < 0.0 {
            return Err(OscillationError::OutOfRange { name: "damping" });
        }
        Ok(Self {
            mass,
            stiffness,
            damping,
        })
    }

    /// Undamped natural angular frequency `omega = sqrt(k / m)`.
    ///
    /// Terms: PH-03-017, PH-03-018
    pub fn omega(&self) -> AngularFrequency {
        AngularFrequency::new((self.stiffness.value() / self.mass.value()).sqrt())
    }

    /// Damping ratio `zeta = c / (2 sqrt(k m))`.
    ///
    /// Terms: PH-03-017
    pub fn damping_ratio(&self) -> Dimensionless {
        let denominator = 2.0 * (self.stiffness.value() * self.mass.value()).sqrt();
        Dimensionless::new(self.damping.value() / denominator)
    }

    /// Damping regime from the sign of `c^2 - 4 k m`.
    ///
    /// Terms: PH-03-017
    pub fn regime(&self) -> DampingRegime {
        let (c, k, m) = (
            self.damping.value(),
            self.stiffness.value(),
            self.mass.value(),
        );
        let discriminant = c * c - 4.0 * k * m;
        let scale = 4.0 * k * m;
        if discriminant.abs() <= 1e-12 * scale {
            DampingRegime::CriticallyDamped
        } else if discriminant < 0.0 {
            DampingRegime::Underdamped
        } else {
            DampingRegime::Overdamped
        }
    }

    /// Damped angular frequency `omega_d = omega sqrt(1 - zeta^2)` for
    /// underdamped oscillators; `None` otherwise.
    ///
    /// Terms: PH-03-017
    pub fn damped_frequency(&self) -> Option<AngularFrequency> {
        match self.regime() {
            DampingRegime::Underdamped => {
                let zeta = self.damping_ratio().value();
                Some(AngularFrequency::new(
                    self.omega().value() * (1.0 - zeta * zeta).sqrt(),
                ))
            }
            _ => None,
        }
    }

    /// Total mechanical energy `1/2 m v^2 + 1/2 k x^2`.
    ///
    /// Terms: PH-03-017
    pub fn energy(&self, x: Length, v: Velocity) -> Energy {
        self.mass * v * v * 0.5 + self.stiffness * x * x * 0.5
    }

    /// Exact free solution `(x(t), v(t))` for the three damping regimes.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::NonFinite`] for non-finite `x0`, `v0` or `t`,
    /// and [`OscillationError::OutOfRange`] for negative `t`.
    ///
    /// Terms: PH-03-017
    pub fn analytic_state(
        &self,
        x0: Length,
        v0: Velocity,
        t: Time,
    ) -> Result<(Length, Velocity), OscillationError> {
        let (x0v, v0v, tv) = (x0.value(), v0.value(), t.value());
        ensure_finite(x0v, "x0")?;
        ensure_finite(v0v, "v0")?;
        ensure_finite(tv, "t")?;
        if tv < 0.0 {
            return Err(OscillationError::OutOfRange { name: "t" });
        }
        let omega = self.omega().value();
        let zeta = self.damping_ratio().value();
        let (x, v) = match self.regime() {
            DampingRegime::Underdamped => {
                let decay = zeta * omega;
                let wd = omega * (1.0 - zeta * zeta).sqrt();
                let envelope = (-decay * tv).exp();
                let cos = (wd * tv).cos();
                let sin = (wd * tv).sin();
                let b = (v0v + decay * x0v) / wd;
                let x = envelope * (x0v * cos + b * sin);
                let v = envelope * (v0v * cos - ((decay * v0v + omega * omega * x0v) / wd) * sin);
                (x, v)
            }
            DampingRegime::CriticallyDamped => {
                let envelope = (-omega * tv).exp();
                let b = v0v + omega * x0v;
                let x = envelope * (x0v + b * tv);
                let v = envelope * (v0v - omega * b * tv);
                (x, v)
            }
            DampingRegime::Overdamped => {
                let root = (zeta * zeta - 1.0).sqrt();
                let lambda1 = -zeta * omega + omega * root;
                let lambda2 = -zeta * omega - omega * root;
                let denom = lambda1 - lambda2;
                let a = (v0v - lambda2 * x0v) / denom;
                let b = (lambda1 * x0v - v0v) / denom;
                let e1 = (lambda1 * tv).exp();
                let e2 = (lambda2 * tv).exp();
                let x = a * e1 + b * e2;
                let v = a * lambda1 * e1 + b * lambda2 * e2;
                (x, v)
            }
        };
        Ok((Length::new(x), Velocity::new(v)))
    }

    /// One fourth-order Runge-Kutta step of the unforced damped oscillator.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::NonFinite`] for non-finite state or step.
    ///
    /// Terms: PH-03-017
    pub fn step(
        &self,
        x: Length,
        v: Velocity,
        dt: Time,
    ) -> Result<(Length, Velocity), OscillationError> {
        ensure_finite(x.value(), "x")?;
        ensure_finite(v.value(), "v")?;
        ensure_finite(dt.value(), "dt")?;
        let (m, k, c) = (
            self.mass.value(),
            self.stiffness.value(),
            self.damping.value(),
        );
        let (x1, v1) = rk4_step(
            x.value(),
            v.value(),
            0.0,
            dt.value(),
            m,
            k,
            c,
            0.0,
            0.0,
            false,
        );
        Ok((Length::new(x1), Velocity::new(v1)))
    }
}

/// Steady-state forced response at one drive frequency.
///
/// Terms: PH-03-018, PH-03-019
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteadyState {
    /// Steady-state amplitude `X` (m).
    pub amplitude: Length,
    /// Phase lag `phi` (rad), with `x = X cos(Omega t - phi)`.
    pub phase: Dimensionless,
}

/// A linear oscillator driven by `F0 cos(Omega t)`.
///
/// Terms: PH-03-018, PH-03-019
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForcedOscillator {
    /// Underlying damped oscillator.
    pub oscillator: LinearOscillator,
    /// Drive force amplitude `F0` (N).
    pub drive_amplitude: Force,
}

impl ForcedOscillator {
    /// Creates a forced oscillator with finite drive amplitude.
    ///
    /// # Errors
    ///
    /// Propagates [`LinearOscillator::new`] errors and rejects a non-finite
    /// drive amplitude.
    ///
    /// Terms: PH-03-018
    pub fn new(
        oscillator: LinearOscillator,
        drive_amplitude: Force,
    ) -> Result<Self, OscillationError> {
        ensure_finite(drive_amplitude.value(), "drive_amplitude")?;
        Ok(Self {
            oscillator,
            drive_amplitude,
        })
    }

    /// Undamped natural angular frequency `omega`.
    ///
    /// Terms: PH-03-018
    pub fn omega(&self) -> AngularFrequency {
        self.oscillator.omega()
    }

    /// Damping ratio `zeta`.
    ///
    /// Terms: PH-03-018
    pub fn damping_ratio(&self) -> Dimensionless {
        self.oscillator.damping_ratio()
    }

    /// Steady-state amplitude and phase at drive frequency `drive_frequency`.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::NonFinite`] for a non-finite frequency,
    /// [`OscillationError::OutOfRange`] for a negative frequency or an undamped
    /// oscillator driven exactly at resonance (unbounded amplitude).
    ///
    /// Terms: PH-03-018, PH-03-019
    pub fn steady_state(
        &self,
        drive_frequency: AngularFrequency,
    ) -> Result<SteadyState, OscillationError> {
        let drive = drive_frequency.value();
        ensure_finite(drive, "drive_frequency")?;
        if drive < 0.0 {
            return Err(OscillationError::OutOfRange {
                name: "drive_frequency",
            });
        }
        let omega = self.omega().value();
        let zeta = self.damping_ratio().value();
        let (m, f0) = (self.oscillator.mass.value(), self.drive_amplitude.value());
        let difference = omega * omega - drive * drive;
        let damping_term = 2.0 * zeta * omega * drive;
        let denominator = (difference * difference + damping_term * damping_term).sqrt();
        if denominator == 0.0 {
            return Err(OscillationError::OutOfRange {
                name: "drive_frequency",
            });
        }
        let amplitude = (f0 / m) / denominator;
        let phase = damping_term.atan2(difference);
        Ok(SteadyState {
            amplitude: Length::new(amplitude),
            phase: Dimensionless::new(phase),
        })
    }

    /// Displacement-resonance frequency `omega sqrt(1 - 2 zeta^2)` when it
    /// exists (`zeta < 1 / sqrt(2)`), otherwise `None`.
    ///
    /// Terms: PH-03-019
    pub fn resonance_frequency(&self) -> Result<Option<AngularFrequency>, OscillationError> {
        let zeta = self.damping_ratio().value();
        if zeta < FRAC_1_SQRT_2 {
            let omega = self.omega().value();
            Ok(Some(AngularFrequency::new(
                omega * (1.0 - 2.0 * zeta * zeta).sqrt(),
            )))
        } else {
            Ok(None)
        }
    }

    /// Peak steady-state amplitude at resonance when it exists, otherwise
    /// `None`. Undamped resonance (`zeta = 0`) is unbounded and returns an
    /// error.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::OutOfRange`] for `zeta = 0`.
    ///
    /// Terms: PH-03-019
    pub fn resonance_amplitude(&self) -> Result<Option<Length>, OscillationError> {
        let zeta = self.damping_ratio().value();
        if zeta >= FRAC_1_SQRT_2 {
            return Ok(None);
        }
        if zeta == 0.0 {
            return Err(OscillationError::OutOfRange { name: "damping" });
        }
        let omega = self.omega().value();
        let acceleration_amplitude = self.drive_amplitude.value() / self.oscillator.mass.value();
        let amplitude =
            acceleration_amplitude / (2.0 * zeta * omega * omega * (1.0 - zeta * zeta).sqrt());
        Ok(Some(Length::new(amplitude)))
    }

    /// One fourth-order Runge-Kutta step of
    /// `m x'' + c x' + k x = F0 cos(Omega t)` from absolute time `time`.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::NonFinite`] for non-finite inputs.
    ///
    /// Terms: PH-03-018
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        x: Length,
        v: Velocity,
        time: Time,
        dt: Time,
        drive_frequency: AngularFrequency,
    ) -> Result<(Length, Velocity), OscillationError> {
        ensure_finite(x.value(), "x")?;
        ensure_finite(v.value(), "v")?;
        ensure_finite(time.value(), "time")?;
        ensure_finite(dt.value(), "dt")?;
        ensure_finite(drive_frequency.value(), "drive_frequency")?;
        let (x1, v1) = rk4_step(
            x.value(),
            v.value(),
            time.value(),
            dt.value(),
            self.oscillator.mass.value(),
            self.oscillator.stiffness.value(),
            self.oscillator.damping.value(),
            self.drive_amplitude.value(),
            drive_frequency.value(),
            true,
        );
        Ok((Length::new(x1), Velocity::new(v1)))
    }
}

/// Fourth-order Runge-Kutta step for the (optionally driven) linear oscillator.
#[allow(clippy::too_many_arguments)]
fn rk4_step(
    x: f64,
    v: f64,
    t: f64,
    h: f64,
    m: f64,
    k: f64,
    c: f64,
    f0: f64,
    drive_omega: f64,
    driven: bool,
) -> (f64, f64) {
    let acceleration = |x: f64, v: f64, t: f64| -> f64 {
        let drive = if driven {
            (f0 / m) * (drive_omega * t).cos()
        } else {
            0.0
        };
        drive - (c / m) * v - (k / m) * x
    };
    let k1x = v;
    let k1v = acceleration(x, v, t);
    let half_h = 0.5 * h;
    let k2x = v + half_h * k1v;
    let k2v = acceleration(x + half_h * k1x, v + half_h * k1v, t + half_h);
    let k3x = v + half_h * k2v;
    let k3v = acceleration(x + half_h * k2x, v + half_h * k2v, t + half_h);
    let k4x = v + h * k3v;
    let k4v = acceleration(x + h * k3x, v + h * k3v, t + h);
    let sixth = h / 6.0;
    let x_next = x + sixth * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
    let v_next = v + sixth * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
    (x_next, v_next)
}
