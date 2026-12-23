//! Parametric excitation: the Mathieu equation
//!
//! ```text
//! x'' + omega0^2 (1 + h cos(gamma t)) x = 0.
//! ```
//!
//! In dimensionless time `tau = omega0 t` with `rho = gamma / omega0`:
//!
//! ```text
//! d^2 x / d tau^2 + (1 + h cos(rho tau)) x = 0,
//! ```
//!
//! which is a Mathieu equation with `a = 4 / rho^2` and `q = -2 h / rho^2`.
//! One drive period is `T_tau = 2 pi / rho`. The 2x2 monodromy matrix over one
//! period maps `(x, dx/dtau)` at `tau = 0` to `tau = T_tau`; its eigenvalues are
//! the Floquet multipliers. With `det = 1`, the solution is stable for
//! `|trace| < 2` and unstable for `|trace| > 2`, with physical growth rate
//! `alpha / T` where `alpha = acosh(|trace| / 2)` and `T = 2 pi / gamma`.
//!
//! For small `h` at primary resonance `gamma = 2 omega0`, perturbation theory
//! gives the growth rate `s ~ h omega0 / 4` (Landau & Lifshitz, Mechanics, the
//! parametric-resonance section; the edition and section number were not
//! re-opened in this task, so the bibliographic detail remains unverified). The
//! numerical Floquet calculation does not rely on that approximation and is
//! valid for finite `h`.
//!
//! Terms: PH-03-047

use core::f64::consts::TAU;

use echo_core::units::{Dimensionless, Length, Time, Velocity};

use super::{AngularFrequency, GrowthRate, OscillationError, ensure_finite, ensure_positive};

/// Number of RK4 substeps per drive period used by [`MathieuOscillator::monodromy`].
const DEFAULT_SUBSTEPS: u32 = 2048;

/// Floquet stability analysis of a Mathieu oscillator.
///
/// Terms: PH-03-047
#[derive(Debug, Clone, PartialEq)]
pub struct FloquetAnalysis {
    /// Monodromy matrix for the dimensionless state `(x, dx/dtau)`, stored
    /// row-major: `[[m00, m01], [m10, m11]]`.
    pub monodromy: [[f64; 2]; 2],
    /// `trace(monodromy)`.
    pub trace: f64,
    /// `det(monodromy)`; equals 1 in exact arithmetic.
    pub determinant: f64,
    /// `true` when `|trace| > 2`.
    pub unstable: bool,
    /// Physical exponential growth rate (s^-1), zero when stable.
    pub growth_rate: GrowthRate,
}

/// A parametrically driven linear oscillator (Mathieu equation).
///
/// Terms: PH-03-047
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MathieuOscillator {
    /// Natural angular frequency `omega0` without modulation (rad s^-1).
    pub omega0: AngularFrequency,
    /// Fractional stiffness modulation depth `h` (dimensionless).
    pub modulation_amplitude: Dimensionless,
    /// Modulation angular frequency `gamma` (rad s^-1).
    pub modulation_frequency: AngularFrequency,
}

impl MathieuOscillator {
    /// Creates a Mathieu oscillator with `omega0 > 0`, `gamma > 0` and finite `h`.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError`] for non-finite parameters or non-positive
    /// frequencies.
    ///
    /// Terms: PH-03-047
    pub fn new(
        omega0: AngularFrequency,
        modulation_amplitude: Dimensionless,
        modulation_frequency: AngularFrequency,
    ) -> Result<Self, OscillationError> {
        ensure_positive(omega0.value(), "omega0")?;
        ensure_positive(modulation_frequency.value(), "modulation_frequency")?;
        ensure_finite(modulation_amplitude.value(), "modulation_amplitude")?;
        Ok(Self {
            omega0,
            modulation_amplitude,
            modulation_frequency,
        })
    }

    /// Dimensionless frequency ratio `rho = gamma / omega0`.
    ///
    /// Terms: PH-03-047
    pub fn frequency_ratio(&self) -> f64 {
        self.modulation_frequency.value() / self.omega0.value()
    }

    /// Monodromy matrix over one drive period using `substeps` RK4 steps per
    /// period.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::OutOfRange`] when `substeps == 0`, or
    /// [`OscillationError::NonFinite`] if the integration produced a non-finite
    /// value.
    ///
    /// Terms: PH-03-047
    pub fn monodromy_with_substeps(
        &self,
        substeps: u32,
    ) -> Result<[[f64; 2]; 2], OscillationError> {
        if substeps == 0 {
            return Err(OscillationError::OutOfRange { name: "substeps" });
        }
        let rho = self.frequency_ratio();
        let h = self.modulation_amplitude.value();
        let period_tau = TAU / rho;
        let dt = period_tau / f64::from(substeps);
        // Two fundamental solutions: columns of the fundamental matrix.
        let mut y1_a = 1.0_f64;
        let mut y2_a = 0.0_f64;
        let mut y1_b = 0.0_f64;
        let mut y2_b = 1.0_f64;
        for step in 0..substeps {
            let tau = f64::from(step) * dt;
            (y1_a, y2_a) = rk4_mathieu_step(y1_a, y2_a, tau, dt, rho, h);
            (y1_b, y2_b) = rk4_mathieu_step(y1_b, y2_b, tau, dt, rho, h);
        }
        let m = [[y1_a, y1_b], [y2_a, y2_b]];
        for row in &m {
            for value in row {
                ensure_finite(*value, "monodromy")?;
            }
        }
        Ok(m)
    }

    /// Monodromy matrix using the default 2048 substeps per period.
    ///
    /// # Errors
    ///
    /// Propagates [`MathieuOscillator::monodromy_with_substeps`].
    ///
    /// Terms: PH-03-047
    pub fn monodromy(&self) -> Result<[[f64; 2]; 2], OscillationError> {
        self.monodromy_with_substeps(DEFAULT_SUBSTEPS)
    }

    /// Floquet stability analysis from the monodromy matrix.
    ///
    /// # Errors
    ///
    /// Propagates [`MathieuOscillator::monodromy`].
    ///
    /// Terms: PH-03-047
    pub fn floquet(&self) -> Result<FloquetAnalysis, OscillationError> {
        let m = self.monodromy()?;
        let trace = m[0][0] + m[1][1];
        let determinant = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let unstable = trace.abs() > 2.0;
        let growth_rate = if unstable {
            let alpha = (0.5 * trace.abs()).acosh();
            let drive_period = TAU / self.modulation_frequency.value();
            GrowthRate::new(alpha / drive_period)
        } else {
            GrowthRate::new(0.0)
        };
        Ok(FloquetAnalysis {
            monodromy: m,
            trace,
            determinant,
            unstable,
            growth_rate,
        })
    }

    /// One RK4 step of the physical equation
    /// `x'' + omega0^2 (1 + h cos(gamma t)) x = 0` from absolute time `time`.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::NonFinite`] for non-finite state, time or
    /// step.
    ///
    /// Terms: PH-03-047
    pub fn step(
        &self,
        x: Length,
        v: Velocity,
        time: Time,
        dt: Time,
    ) -> Result<(Length, Velocity), OscillationError> {
        let xv = x.value();
        let vv = v.value();
        let tv = time.value();
        let h = dt.value();
        ensure_finite(xv, "x")?;
        ensure_finite(vv, "v")?;
        ensure_finite(tv, "time")?;
        ensure_finite(h, "dt")?;
        let omega = self.omega0.value();
        let omega_sq = omega * omega;
        let modulation_depth = self.modulation_amplitude.value();
        let gamma = self.modulation_frequency.value();
        let acceleration =
            |x: f64, t: f64| -omega_sq * (1.0 + modulation_depth * (gamma * t).cos()) * x;
        let k1x = vv;
        let k1v = acceleration(xv, tv);
        let half_h = 0.5 * h;
        let k2x = vv + half_h * k1v;
        let k2v = acceleration(xv + half_h * k1x, tv + half_h);
        let k3x = vv + half_h * k2v;
        let k3v = acceleration(xv + half_h * k2x, tv + half_h);
        let k4x = vv + h * k3v;
        let k4v = acceleration(xv + h * k3x, tv + h);
        let sixth = h / 6.0;
        let x_next = xv + sixth * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
        let v_next = vv + sixth * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        Ok((Length::new(x_next), Velocity::new(v_next)))
    }
}

/// One RK4 step in dimensionless time for the Mathieu equation.
fn rk4_mathieu_step(y1: f64, y2: f64, tau: f64, h_step: f64, rho: f64, h: f64) -> (f64, f64) {
    let acceleration = |y1: f64, tau: f64| -(1.0 + h * (rho * tau).cos()) * y1;
    let k1y1 = y2;
    let k1y2 = acceleration(y1, tau);
    let half = 0.5 * h_step;
    let k2y1 = y2 + half * k1y2;
    let k2y2 = acceleration(y1 + half * k1y1, tau + half);
    let k3y1 = y2 + half * k2y2;
    let k3y2 = acceleration(y1 + half * k2y1, tau + half);
    let k4y1 = y2 + h_step * k3y2;
    let k4y2 = acceleration(y1 + h_step * k3y1, tau + h_step);
    let sixth = h_step / 6.0;
    let y1_next = y1 + sixth * (k1y1 + 2.0 * k2y1 + 2.0 * k3y1 + k4y1);
    let y2_next = y2 + sixth * (k1y2 + 2.0 * k2y2 + 2.0 * k3y2 + k4y2);
    (y1_next, y2_next)
}
