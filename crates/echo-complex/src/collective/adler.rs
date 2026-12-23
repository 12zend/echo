//! The Adler equation for a phase difference under periodic forcing.
//!
//! Terms: PH-19-032
//!
//! Adler equation (Adler 1946, Proc. IRE 34, 351; Pikovsky, Rosenblum & Kurths,
//! *Synchronization*, Cambridge 2001):
//!
//! ```text
//! dφ/dt = Δω − K sin φ,   Δω = ω_d − ω_0,
//! ```
//!
//! where `φ = ψ − θ` is the stimulus phase minus the oscillator phase and
//! `Δω > 0` means the stimulus is faster. For `|Δω| ≤ K` the equation has a
//! stable fixed point `φ* = arcsin(Δω/K)` (with `cos φ* > 0` for `K > 0`).
//! For `|Δω| > K` the phase slips forever with mean angular rate
//! `sign(Δω) √(Δω² − K²)` and beat period
//!
//! ```text
//! T = ∫_0^{2π} dφ / (Δω − K sin φ) = 2π / √(Δω² − K²).
//! ```

use std::f64::consts::TAU;
use std::fmt;

use echo_core::units::{Frequency, Time};

/// Error conditions for the Adler equation.
///
/// Terms: PH-19-032
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AdlerError {
    /// Coupling `K` must be strictly positive.
    NonPositiveCoupling,
    /// A frequency or time value was not finite.
    NonFinite,
    /// A time step was non-positive.
    NonPositiveTimeStep,
}

impl fmt::Display for AdlerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::NonPositiveCoupling => "coupling K must be positive and finite",
            Self::NonFinite => "frequency must be finite",
            Self::NonPositiveTimeStep => "time step must be positive and finite",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for AdlerError {}

/// Adler equation `dφ/dt = Δω − K sin φ`.
///
/// Terms: PH-19-032
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Adler {
    detuning: f64,
    coupling: f64,
}

impl Adler {
    /// Creates the equation from detuning `Δω` and coupling `K` (both rad s⁻¹).
    ///
    /// Terms: PH-19-032
    pub fn new(detuning: Frequency, coupling: Frequency) -> Result<Self, AdlerError> {
        let dw = detuning.value();
        let k = coupling.value();
        if !dw.is_finite() || !k.is_finite() {
            return Err(AdlerError::NonFinite);
        }
        if k <= 0.0 {
            return Err(AdlerError::NonPositiveCoupling);
        }
        Ok(Self {
            detuning: dw,
            coupling: k,
        })
    }

    /// Detuning `Δω` (rad s⁻¹).
    ///
    /// Terms: PH-19-032
    pub fn detuning(&self) -> Frequency {
        Frequency::new(self.detuning)
    }

    /// Coupling strength `K` (rad s⁻¹).
    ///
    /// Terms: PH-19-032
    pub fn coupling(&self) -> Frequency {
        Frequency::new(self.coupling)
    }

    /// Returns true when `|Δω| ≤ K`, i.e. a phase-locked state exists.
    ///
    /// Terms: PH-19-032
    pub fn is_locked(&self) -> bool {
        self.detuning.abs() <= self.coupling
    }

    /// Stable fixed point `φ* = arcsin(Δω/K)` in radians, or `None` when slipping.
    ///
    /// Terms: PH-19-032
    pub fn fixed_point(&self) -> Option<f64> {
        if self.is_locked() {
            Some((self.detuning / self.coupling).clamp(-1.0, 1.0).asin())
        } else {
            None
        }
    }

    /// Mean angular slip rate (rad s⁻¹): zero when locked, otherwise
    /// `sign(Δω) √(Δω² − K²)`.
    ///
    /// Terms: PH-19-032
    pub fn mean_rate(&self) -> Frequency {
        if self.is_locked() {
            Frequency::new(0.0)
        } else {
            let root = (self.detuning * self.detuning - self.coupling * self.coupling).sqrt();
            Frequency::new(self.detuning.signum() * root)
        }
    }

    /// Beat period `2π / √(Δω² − K²)` when slipping, `None` when locked.
    ///
    /// Terms: PH-19-032
    pub fn slip_period(&self) -> Option<Time> {
        if self.is_locked() {
            None
        } else {
            let root = (self.detuning * self.detuning - self.coupling * self.coupling).sqrt();
            Some(Time::new(TAU / root))
        }
    }

    /// Right-hand side `Δω − K sin φ` in rad s⁻¹.
    ///
    /// Terms: PH-19-032
    pub fn derivative(&self, phi_rad: f64) -> Frequency {
        Frequency::new(self.detuning - self.coupling * phi_rad.sin())
    }

    /// One classical RK4 step of size `dt` on the unwrapped phase `φ`.
    ///
    /// Terms: PH-19-032
    pub fn step_rk4(&self, phi_rad: f64, dt: Time) -> Result<f64, AdlerError> {
        let h = dt.value();
        if !h.is_finite() || h <= 0.0 {
            return Err(AdlerError::NonPositiveTimeStep);
        }
        let f = |phi: f64| self.detuning - self.coupling * phi.sin();
        let k1 = f(phi_rad);
        let k2 = f(phi_rad + 0.5 * h * k1);
        let k3 = f(phi_rad + 0.5 * h * k2);
        let k4 = f(phi_rad + h * k3);
        Ok(phi_rad + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
    }

    /// Integrates the unwrapped phase for `steps` RK4 steps of size `dt`.
    ///
    /// Terms: PH-19-032
    pub fn integrate(&self, phi_rad: f64, dt: Time, steps: usize) -> Result<f64, AdlerError> {
        let mut phi = phi_rad;
        for _ in 0..steps {
            phi = self.step_rk4(phi, dt)?;
        }
        Ok(phi)
    }
}
