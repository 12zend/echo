//! Thermoacoustic amplification in a temperature gradient: Rayleigh criterion and a
//! linearly driven acoustic oscillator.
//!
//! An acoustic mode whose heat release `q` is in phase with the pressure `p` has, after
//! linearising the wave equation with a heat-release source,
//!
//! ```text
//! p'' + omega_0^2 p = g p' - 2 beta p'          (g = (gamma - 1) dq/dp)
//! p'' + omega_0^2 p = g q_hat
//! ```
//!
//! with `q_hat` the pressure-equivalent heat release in phase with `p`. The growth rate is
//! `(g - 2 beta)/2`; the Rayleigh integral `integral p q dt` is positive for `g > 0`
//! (Rayleigh 1878, book edition unverified; Rott 1969–1980 and Swift 1988, J. Acoust. Soc.
//! Am. 84, 1145, values unverified).
//!
//! Terms: PH-06-059

use echo_core::units::{Frequency, Pressure, Time};

use super::{EquilibriumError, finite, positive};

/// One time sample of the acoustic oscillator.
///
/// Terms: PH-06-059
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticSample {
    /// Time, s.
    pub time: Time,
    /// Acoustic pressure perturbation, Pa.
    pub pressure: Pressure,
    /// Time derivative of pressure, Pa s^-1.
    pub pressure_rate: f64,
    /// Pressure-equivalent heat release `q = g p`, Pa s^-1.
    pub heat_release: f64,
}

/// Parameters of the linear thermoacoustic mode.
///
/// Terms: PH-06-059
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermoacousticMode {
    /// Angular frequency `omega_0`, rad s^-1.
    pub angular_frequency: f64,
    /// Acoustic damping rate `beta`, s^-1.
    pub damping: f64,
    /// Thermoacoustic coupling `g` at unit drive scale, s^-1.
    pub coupling: f64,
    /// Counterfactual drive scale multiplying `g` (default 1).
    pub drive_scale: f64,
    /// Initial pressure amplitude, Pa.
    pub initial_pressure: Pressure,
}

/// Result of integrating the mode.
///
/// Terms: PH-06-059
#[derive(Debug, Clone, PartialEq)]
pub struct AcousticRun {
    /// Samples in time order.
    pub samples: Vec<AcousticSample>,
    /// Net growth rate `(g - 2 beta)/2` in s^-1.
    pub growth_rate: f64,
}

impl ThermoacousticMode {
    /// Creates a mode from a frequency in hertz and a damping/coupling in s^-1.
    ///
    /// Terms: PH-06-059
    pub fn new(
        frequency: Frequency,
        damping: f64,
        coupling: f64,
        drive_scale: f64,
        initial_pressure: Pressure,
    ) -> Result<Self, EquilibriumError> {
        let f = positive(frequency.value(), "acoustic frequency")?;
        let b = positive(damping, "acoustic damping")?;
        let c = positive(coupling, "thermoacoustic coupling")?;
        let s = finite(drive_scale, "thermoacoustic drive scale")?;
        if s < 0.0 {
            return Err(EquilibriumError::OutOfRange {
                quantity: "thermoacoustic drive scale",
                bound: ">= 0",
            });
        }
        let p0 = finite(initial_pressure.value(), "initial pressure")?;
        Ok(Self {
            angular_frequency: 2.0 * core::f64::consts::PI * f,
            damping: b,
            coupling: c,
            drive_scale: s,
            initial_pressure: Pressure::new(p0),
        })
    }

    /// Effective coupling `g = coupling * drive_scale`, s^-1.
    ///
    /// Terms: PH-06-059
    pub fn effective_coupling(&self) -> f64 {
        self.coupling * self.drive_scale
    }

    /// Analytic growth rate `(g - 2 beta)/2`, s^-1.
    ///
    /// Terms: PH-06-059
    pub fn growth_rate(&self) -> f64 {
        0.5 * (self.effective_coupling() - 2.0 * self.damping)
    }

    /// Integrates the oscillator from `p(0) = initial_pressure`, `p'(0) = 0` by RK4.
    ///
    /// Terms: PH-06-059
    pub fn simulate(&self, dt: Time, steps: usize) -> Result<AcousticRun, EquilibriumError> {
        let h = positive(dt.value(), "time step")?;
        if steps == 0 {
            return Err(EquilibriumError::Invalid { quantity: "steps" });
        }
        let w2 = self.angular_frequency * self.angular_frequency;
        let net = self.effective_coupling() - 2.0 * self.damping;
        let mut p = self.initial_pressure.value();
        let mut v = 0.0;
        let mut samples = Vec::with_capacity(steps + 1);
        let q_factor = self.effective_coupling();
        samples.push(AcousticSample {
            time: Time::new(0.0),
            pressure: Pressure::new(p),
            pressure_rate: v,
            heat_release: q_factor * p,
        });
        for step in 1..=steps {
            let k1p = v;
            let k1v = -w2 * p + net * v;
            let k2p = v + 0.5 * h * k1v;
            let k2v = -w2 * (p + 0.5 * h * k1p) + net * (v + 0.5 * h * k1v);
            let k3p = v + 0.5 * h * k2v;
            let k3v = -w2 * (p + 0.5 * h * k2p) + net * (v + 0.5 * h * k2v);
            let k4p = v + h * k3v;
            let k4v = -w2 * (p + h * k3p) + net * (v + h * k3v);
            p += h * (k1p + 2.0 * k2p + 2.0 * k3p + k4p) / 6.0;
            v += h * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0;
            samples.push(AcousticSample {
                time: Time::new(step as f64 * h),
                pressure: Pressure::new(p),
                pressure_rate: v,
                heat_release: q_factor * p,
            });
        }
        Ok(AcousticRun {
            samples,
            growth_rate: self.growth_rate(),
        })
    }
}
