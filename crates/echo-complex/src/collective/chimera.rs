//! Chimera states in non-locally coupled phase oscillators on a ring.
//!
//! Terms: PH-19-033
//!
//! Discrete Kuramoto–Sakaguchi model on a ring (Kuramoto & Battogtokh 2002,
//! Nonlinear Phenom. Complex Syst. 5, 380; Abrams & Strogatz 2004, Phys. Rev.
//! Lett. 93, 174102):
//!
//! ```text
//! dφ_i/dt = ω + (1/(2R)) Σ_{|j−i| ≤ R} sin(φ_j − φ_i − α),
//! ```
//!
//! with indices taken modulo `N` and the sum over `j = i−R, …, i+R` (including
//! `j = i`). `ω` is the common intrinsic angular frequency (rad s⁻¹), `R` the
//! coupling radius in grid sites and `α` the phase lag (rad). The local order
//! parameter is `Z_i = (1/(2r+1)) Σ_{|k|≤r} e^{iφ_{i+k}}` over a chosen local
//! window `r`; `|Z_i| ≈ 1` marks a coherent domain and `|Z_i| ≪ 1` an
//! incoherent domain.
//!
//! Because the coupling kernel is a uniform box of width `2R + 1`, the
//! complex neighbour sum `Σ_{k=−R}^{R} e^{iφ_{i+k}}` is maintained as a
//! sliding window sum in `O(N)` per right-hand-side evaluation (equivalent to
//! the direct sum), so the time integration cost is `O(N)` per RK4 step.

use std::f64::consts::TAU;
use std::fmt;

use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Frequency, Time};

/// Error conditions for the chimera model.
///
/// Terms: PH-19-033
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ChimeraError {
    /// Fewer than two oscillators.
    TooFewOscillators,
    /// Coupling radius must satisfy `1 ≤ R` and `2R + 1 ≤ N`.
    InvalidCouplingRadius,
    /// The initial phase vector length does not match `oscillators`.
    LengthMismatch,
    /// A time step or frequency was not finite; time step must be positive.
    NonPositiveTimeStep,
    /// The local-order window radius must satisfy `1 ≤ r` and `2r + 1 ≤ N`.
    InvalidLocalRadius,
    /// A phase or frequency was not finite.
    NonFinite,
}

impl fmt::Display for ChimeraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::TooFewOscillators => "at least two oscillators are required",
            Self::InvalidCouplingRadius => "coupling radius must satisfy 1 <= R and 2R+1 <= N",
            Self::LengthMismatch => "phase vector length must equal the oscillator count",
            Self::NonPositiveTimeStep => "time step must be positive and finite",
            Self::InvalidLocalRadius => "local radius must satisfy 1 <= r and 2r+1 <= N",
            Self::NonFinite => "phase or frequency must be finite",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for ChimeraError {}

/// Parameters of the non-locally coupled ring.
///
/// Terms: PH-19-033
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChimeraParams {
    /// Number of oscillators `N`.
    pub oscillators: usize,
    /// Coupling radius `R` in grid sites (`1 ≤ R`, `2R + 1 ≤ N`).
    pub coupling_radius: usize,
    /// Phase lag `α` (rad). `α > 0` is a coupling delay.
    pub phase_lag: f64,
    /// Common intrinsic angular frequency `ω` (rad s⁻¹).
    pub angular_frequency: Frequency,
    /// RK4 time step (s).
    pub dt: Time,
}

/// Non-locally coupled ring of phase oscillators.
///
/// Phases are stored unwrapped (not reduced modulo `2π`) so that the exact
/// total-phase relation at `α = 0` can be tested directly.
///
/// Terms: PH-19-033
#[derive(Debug, Clone)]
pub struct Chimera {
    params: ChimeraParams,
    phases: Vec<f64>,
}

impl Chimera {
    /// Creates a ring state from explicit phases (rad, unwrapped).
    ///
    /// Terms: PH-19-033
    pub fn new(params: ChimeraParams, phases: Vec<f64>) -> Result<Self, ChimeraError> {
        if params.oscillators < 2 {
            return Err(ChimeraError::TooFewOscillators);
        }
        let r = params.coupling_radius;
        if r < 1 || 2 * r + 1 > params.oscillators {
            return Err(ChimeraError::InvalidCouplingRadius);
        }
        let dt = params.dt.value();
        let omega = params.angular_frequency.value();
        if !dt.is_finite() || dt <= 0.0 {
            return Err(ChimeraError::NonPositiveTimeStep);
        }
        if !omega.is_finite() || !params.phase_lag.is_finite() {
            return Err(ChimeraError::NonFinite);
        }
        if phases.len() != params.oscillators {
            return Err(ChimeraError::LengthMismatch);
        }
        if phases.iter().any(|p| !p.is_finite()) {
            return Err(ChimeraError::NonFinite);
        }
        Ok(Self { params, phases })
    }

    /// Creates a ring with phases drawn uniformly from `[0, 2π)`.
    ///
    /// Terms: PH-19-033
    pub fn new_random(params: ChimeraParams, seed: u64) -> Result<Self, ChimeraError> {
        let rng = Rng::new(seed, 0);
        let n = params.oscillators;
        if n == 0 || n > u32::MAX as usize {
            return Err(ChimeraError::TooFewOscillators);
        }
        let phases = (0..n)
            .map(|i| TAU * rng.uniform_f64(i as u32, 0, 0))
            .collect();
        Self::new(params, phases)
    }

    /// Current unwrapped phases in radians.
    ///
    /// Terms: PH-19-033
    pub fn phases(&self) -> &[f64] {
        &self.phases
    }

    /// Model parameters.
    ///
    /// Terms: PH-19-033
    pub fn params(&self) -> ChimeraParams {
        self.params
    }

    /// Advances the phases by one RK4 step of size `params.dt`.
    ///
    /// Terms: PH-19-033
    pub fn step(&mut self) -> Result<(), ChimeraError> {
        let n = self.phases.len();
        let h = self.params.dt.value();
        let omega = self.params.angular_frequency.value();
        let r = self.params.coupling_radius;
        let alpha = self.params.phase_lag;

        let mut k1 = vec![0.0; n];
        let mut k2 = vec![0.0; n];
        let mut k3 = vec![0.0; n];
        let mut k4 = vec![0.0; n];
        let mut tmp = vec![0.0; n];

        derivative(&self.phases, r, omega, alpha, &mut k1);
        for i in 0..n {
            tmp[i] = self.phases[i] + 0.5 * h * k1[i];
        }
        derivative(&tmp, r, omega, alpha, &mut k2);
        for i in 0..n {
            tmp[i] = self.phases[i] + 0.5 * h * k2[i];
        }
        derivative(&tmp, r, omega, alpha, &mut k3);
        for i in 0..n {
            tmp[i] = self.phases[i] + h * k3[i];
        }
        derivative(&tmp, r, omega, alpha, &mut k4);
        for i in 0..n {
            self.phases[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        Ok(())
    }

    /// Advances the phases by `steps` RK4 steps.
    ///
    /// Terms: PH-19-033
    pub fn integrate(&mut self, steps: usize) -> Result<(), ChimeraError> {
        for _ in 0..steps {
            self.step()?;
        }
        Ok(())
    }

    /// Local order parameter magnitudes `|Z_i|` over the window
    /// `|k| ≤ radius` (modulo `N`, `2·radius+1` sites including `i`).
    ///
    /// Terms: PH-19-033
    pub fn local_order(&self, radius: usize) -> Result<Vec<Dimensionless>, ChimeraError> {
        let n = self.phases.len();
        if radius < 1 || 2 * radius + 1 > n {
            return Err(ChimeraError::InvalidLocalRadius);
        }
        let inv = 1.0 / (2 * radius + 1) as f64;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut c = 0.0;
            let mut s = 0.0;
            for k in -(radius as isize)..=(radius as isize) {
                let j = (i as isize + k).rem_euclid(n as isize) as usize;
                let (sin, cos) = self.phases[j].sin_cos();
                c += cos;
                s += sin;
            }
            out.push(Dimensionless::new(c.hypot(s) * inv));
        }
        Ok(out)
    }

    /// Global order parameter `|(1/N) Σ_j e^{iφ_j}|`.
    ///
    /// Terms: PH-19-033
    pub fn global_order(&self) -> Dimensionless {
        let n = self.phases.len() as f64;
        let mut c = 0.0;
        let mut s = 0.0;
        for &phi in &self.phases {
            let (sin, cos) = phi.sin_cos();
            c += cos;
            s += sin;
        }
        Dimensionless::new(c.hypot(s) / n)
    }
}

/// Evaluates `dφ_i/dt = ω + (1/(2R)) Σ_{k=−R}^{R} sin(φ_{i+k} − φ_i − α)`
/// using a sliding window complex sum.
fn derivative(phases: &[f64], radius: usize, omega: f64, alpha: f64, out: &mut [f64]) {
    let n = phases.len();
    let inv = 1.0 / (2.0 * radius as f64);
    let mut cos_p = vec![0.0; n];
    let mut sin_p = vec![0.0; n];
    for i in 0..n {
        let (s, c) = phases[i].sin_cos();
        cos_p[i] = c;
        sin_p[i] = s;
    }
    // Initial window for site 0: indices k = −R..=R (modulo N).
    let mut csum = 0.0;
    let mut ssum = 0.0;
    for k in 0..=(2 * radius) {
        let idx = (k + n - radius) % n;
        csum += cos_p[idx];
        ssum += sin_p[idx];
    }
    for i in 0..n {
        let (sin_b, cos_b) = (phases[i] + alpha).sin_cos();
        // Im(e^{−i(φ_i+α)} (csum + i ssum)) = ssum cos_b − csum sin_b.
        out[i] = omega + inv * (ssum * cos_b - csum * sin_b);
        if i + 1 < n {
            let leaving = (i + n - radius) % n;
            let entering = (i + radius + 1) % n;
            csum += cos_p[entering] - cos_p[leaving];
            ssum += sin_p[entering] - sin_p[leaving];
        }
    }
}
