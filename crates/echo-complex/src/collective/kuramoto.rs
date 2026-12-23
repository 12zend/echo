//! Kuramoto phase oscillators and the synchronization transition.
//!
//! Terms: PH-19-008, PH-19-026
//!
//! All-to-all Kuramoto model (Kuramoto 1975; Kuramoto, *Chemical Oscillations,
//! Waves and Turbulence*, Springer 1984):
//!
//! ```text
//! dθ_i/dt = ω_i + (K/N) Σ_j sin(θ_j − θ_i),   r e^{iψ} = (1/N) Σ_j e^{iθ_j}.
//! ```
//!
//! For a symmetric unimodal frequency density `g(ω)` the critical coupling is
//! `K_c = 2 / (π g(0))` (Kuramoto 1984; Strogatz, Physica D 143, 1 (2000)). For a
//! Lorentzian distribution with half-width at half-maximum `γ`,
//! `g(0) = 1/(π γ)`, hence `K_c = 2γ` and the stationary order parameter is
//! `r = √(1 − K_c/K) = √(1 − 2γ/K)` for `K > K_c`. For a Gaussian distribution
//! with standard deviation `σ`, `K_c = 2√(2π) σ / π ≈ 1.5958 σ`.
//!
//! The all-to-all right-hand side is evaluated in `O(N)` per stage through the
//! mean field `r e^{iψ}` (the pairwise sum `Σ_j sin(θ_j − θ_i)` equals
//! `N r sin(ψ − θ_i)`), which is algebraically exact.
//!
//! The Ott–Antonsen reduction for the Lorentzian distribution (Ott & Antonsen,
//! Chaos 18, 037113 (2008)) is `dr/dt = (K/2) r (1 − r²) − γ r`; its nonzero
//! fixed point is the same `√(1 − 2γ/K)`.

use std::f64::consts::{PI, TAU};
use std::fmt;

use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Frequency, Time};

/// Error conditions for the Kuramoto model.
///
/// Terms: PH-19-008, PH-19-026
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KuramotoError {
    /// A distribution width (γ or σ) was non-positive or not finite.
    NonPositiveWidth,
    /// The ensemble or sampled count was zero (or exceeded the RNG index range).
    EmptyEnsemble,
    /// Two phase/frequency arrays had different lengths.
    LengthMismatch,
    /// A time step was non-positive or not finite.
    NonPositiveTimeStep,
    /// A coupling or frequency value was not finite.
    NonFinite,
    /// An initial amplitude outside `[0, 1]` was supplied to the Ott–Antonsen reduction.
    AmplitudeOutOfRange,
}

impl fmt::Display for KuramotoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::NonPositiveWidth => "distribution width must be positive and finite",
            Self::EmptyEnsemble => "ensemble size must be positive",
            Self::LengthMismatch => "phase and frequency arrays must have equal length",
            Self::NonPositiveTimeStep => "time step must be positive and finite",
            Self::NonFinite => "value must be finite",
            Self::AmplitudeOutOfRange => "amplitude must lie in [0, 1]",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for KuramotoError {}

/// Intrinsic angular-frequency distribution `g(ω)` centered at zero.
///
/// `Lorentzian` uses the half-width at half-maximum `γ` (so `g(ω) = γ / (π (ω² + γ²))`).
/// `Gaussian` uses the standard deviation `σ`.
///
/// Terms: PH-19-008, PH-19-026
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FrequencyDistribution {
    /// Cauchy/Lorentzian distribution with half-width at half-maximum `half_width` (rad s⁻¹).
    Lorentzian {
        /// Half-width at half-maximum `γ` (rad s⁻¹).
        half_width: Frequency,
    },
    /// Normal distribution with standard deviation `sigma` (rad s⁻¹).
    Gaussian {
        /// Standard deviation `σ` (rad s⁻¹).
        sigma: Frequency,
    },
}

impl FrequencyDistribution {
    /// Creates a Lorentzian distribution with half-width `half_width`.
    ///
    /// Terms: PH-19-008
    pub fn lorentzian(half_width: Frequency) -> Result<Self, KuramotoError> {
        let d = Self::Lorentzian { half_width };
        d.validate()?;
        Ok(d)
    }

    /// Creates a Gaussian distribution with standard deviation `sigma`.
    ///
    /// Terms: PH-19-008
    pub fn gaussian(sigma: Frequency) -> Result<Self, KuramotoError> {
        let d = Self::Gaussian { sigma };
        d.validate()?;
        Ok(d)
    }

    fn validate(&self) -> Result<(), KuramotoError> {
        let width = match *self {
            Self::Lorentzian { half_width } => half_width.value(),
            Self::Gaussian { sigma } => sigma.value(),
        };
        if !width.is_finite() || width <= 0.0 {
            return Err(KuramotoError::NonPositiveWidth);
        }
        Ok(())
    }

    /// Critical coupling `K_c = 2 / (π g(0))` (rad s⁻¹).
    ///
    /// For the Lorentzian distribution this is `2γ`; for the Gaussian
    /// distribution it is `2√(2π) σ / π ≈ 1.5958 σ`.
    ///
    /// Terms: PH-19-008, PH-19-026
    pub fn critical_coupling(&self) -> Result<Frequency, KuramotoError> {
        self.validate()?;
        let kc = match *self {
            Self::Lorentzian { half_width } => 2.0 * half_width.value(),
            Self::Gaussian { sigma } => {
                // K_c = 2 / (pi * g(0)), g(0) = 1 / (sqrt(2 pi) sigma).
                2.0 * (2.0 * PI).sqrt() / PI * sigma.value()
            }
        };
        Ok(Frequency::new(kc))
    }

    /// Draws `count` intrinsic frequencies from the distribution using the
    /// counter-based generator (deterministic per oscillator index).
    ///
    /// Terms: PH-19-008
    pub fn sample(&self, count: usize, rng: &Rng) -> Result<Vec<Frequency>, KuramotoError> {
        self.validate()?;
        if count == 0 || count > u32::MAX as usize {
            return Err(KuramotoError::EmptyEnsemble);
        }
        let mut out = Vec::with_capacity(count);
        match *self {
            Self::Lorentzian { half_width } => {
                let gamma = half_width.value();
                for i in 0..count {
                    let u = rng.uniform_f64(i as u32, 0, 0);
                    // Inverse CDF: ω = γ tan(π (u − 1/2)). Guard u = 0.
                    let u = if u == 0.0 { f64::MIN_POSITIVE } else { u };
                    let omega = gamma * (PI * (u - 0.5)).tan();
                    out.push(Frequency::new(omega));
                }
            }
            Self::Gaussian { sigma } => {
                let s = sigma.value();
                for i in 0..count {
                    let u1 = rng.uniform_f64(i as u32, 0, 0);
                    let u2 = rng.uniform_f64(i as u32, 0, 1);
                    let u1 = if u1 == 0.0 { f64::MIN_POSITIVE } else { u1 };
                    // Box–Muller transform.
                    let z = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
                    out.push(Frequency::new(s * z));
                }
            }
        }
        Ok(out)
    }
}

/// Stationary order parameter of the Lorentzian Kuramoto model:
/// `r = √(1 − 2γ/K)` for `K > 2γ` and `0` otherwise.
///
/// Terms: PH-19-008
pub fn lorentzian_stationary_order(
    half_width: Frequency,
    coupling: Frequency,
) -> Result<Dimensionless, KuramotoError> {
    let gamma = half_width.value();
    let k = coupling.value();
    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(KuramotoError::NonPositiveWidth);
    }
    if !k.is_finite() {
        return Err(KuramotoError::NonFinite);
    }
    let kc = 2.0 * gamma;
    if k <= kc {
        Ok(Dimensionless::new(0.0))
    } else {
        Ok(Dimensionless::new((1.0 - kc / k).sqrt()))
    }
}

/// Integrates the Ott–Antonsen amplitude equation for a Lorentzian frequency
/// distribution with half-width `half_width`:
///
/// ```text
/// dr/dt = (K/2) r (1 − r²) − γ r
/// ```
///
/// with classical RK4, starting from `initial_r` and returning the amplitude
/// after `steps` steps of size `dt`.
///
/// Terms: PH-19-008, PH-19-026
pub fn integrate_ott_antonsen(
    half_width: Frequency,
    coupling: Frequency,
    initial_r: f64,
    dt: Time,
    steps: usize,
) -> Result<Dimensionless, KuramotoError> {
    let gamma = half_width.value();
    let k = coupling.value();
    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(KuramotoError::NonPositiveWidth);
    }
    if !k.is_finite() {
        return Err(KuramotoError::NonFinite);
    }
    if !initial_r.is_finite() || !(0.0..=1.0).contains(&initial_r) {
        return Err(KuramotoError::AmplitudeOutOfRange);
    }
    let h = dt.value();
    if !h.is_finite() || h <= 0.0 {
        return Err(KuramotoError::NonPositiveTimeStep);
    }
    let f = |r: f64| 0.5 * k * r * (1.0 - r * r) - gamma * r;
    let mut r = initial_r;
    for _ in 0..steps {
        let k1 = f(r);
        let k2 = f(r + 0.5 * h * k1);
        let k3 = f(r + 0.5 * h * k2);
        let k4 = f(r + h * k3);
        r += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    Ok(Dimensionless::new(r))
}

/// Ensemble of all-to-all Kuramoto phase oscillators.
///
/// Terms: PH-19-008, PH-19-026
#[derive(Debug, Clone)]
pub struct KuramotoSystem {
    phases: Vec<f64>,
    omegas: Vec<f64>,
}

impl KuramotoSystem {
    /// Builds a system from initial phases `θ_i` (rad) and intrinsic
    /// frequencies `ω_i` (rad s⁻¹).
    ///
    /// Terms: PH-19-008
    pub fn new(phases: Vec<f64>, frequencies: Vec<Frequency>) -> Result<Self, KuramotoError> {
        if phases.is_empty() || phases.len() != frequencies.len() {
            return Err(if phases.is_empty() {
                KuramotoError::EmptyEnsemble
            } else {
                KuramotoError::LengthMismatch
            });
        }
        let mut omegas = Vec::with_capacity(frequencies.len());
        for (i, phase) in phases.iter().enumerate() {
            if !phase.is_finite() {
                return Err(KuramotoError::NonFinite);
            }
            let w = frequencies[i].value();
            if !w.is_finite() {
                return Err(KuramotoError::NonFinite);
            }
            omegas.push(w);
        }
        Ok(Self { phases, omegas })
    }

    /// Builds a system with phases drawn uniformly from `[0, 2π)` using the
    /// counter-based generator with the given seed.
    ///
    /// Terms: PH-19-008
    pub fn new_random(frequencies: Vec<Frequency>, seed: u64) -> Result<Self, KuramotoError> {
        if frequencies.is_empty() {
            return Err(KuramotoError::EmptyEnsemble);
        }
        if frequencies.len() > u32::MAX as usize {
            return Err(KuramotoError::EmptyEnsemble);
        }
        let rng = Rng::new(seed, 0);
        let mut phases = Vec::with_capacity(frequencies.len());
        for i in 0..frequencies.len() {
            phases.push(TAU * rng.uniform_f64(i as u32, 0, 0));
        }
        Self::new(phases, frequencies)
    }

    /// Number of oscillators.
    ///
    /// Terms: PH-19-008
    pub fn len(&self) -> usize {
        self.phases.len()
    }

    /// Returns true when the ensemble is empty (it never is after construction).
    ///
    /// Terms: PH-19-008
    pub fn is_empty(&self) -> bool {
        self.phases.is_empty()
    }

    /// Current phases `θ_i` in radians.
    ///
    /// Terms: PH-19-008
    pub fn phases(&self) -> &[f64] {
        &self.phases
    }

    /// Order parameter `r = |(1/N) Σ_j e^{iθ_j}|`.
    ///
    /// Terms: PH-19-008, PH-19-026
    pub fn order_parameter(&self) -> Dimensionless {
        let (r, _) = mean_field(&self.phases);
        Dimensionless::new(r)
    }

    /// Phase `ψ = arg((1/N) Σ_j e^{iθ_j})` of the order parameter in `(−π, π]` radians.
    ///
    /// Terms: PH-19-008
    pub fn order_phase(&self) -> f64 {
        let (_, psi) = mean_field(&self.phases);
        psi
    }

    /// Advances the phases by one classical RK4 step of size `dt` using the
    /// exact `O(N)` mean-field right-hand side.
    ///
    /// Terms: PH-19-008, PH-19-026
    pub fn step(&mut self, coupling: Frequency, dt: Time) -> Result<(), KuramotoError> {
        let k = coupling.value();
        if !k.is_finite() {
            return Err(KuramotoError::NonFinite);
        }
        let h = dt.value();
        if !h.is_finite() || h <= 0.0 {
            return Err(KuramotoError::NonPositiveTimeStep);
        }
        let n = self.phases.len();
        let mut tmp = vec![0.0; n];
        let k1 = derivative_mean_field(&self.phases, &self.omegas, k);
        for i in 0..n {
            tmp[i] = self.phases[i] + 0.5 * h * k1[i];
        }
        let k2 = derivative_mean_field(&tmp, &self.omegas, k);
        for i in 0..n {
            tmp[i] = self.phases[i] + 0.5 * h * k2[i];
        }
        let k3 = derivative_mean_field(&tmp, &self.omegas, k);
        for i in 0..n {
            tmp[i] = self.phases[i] + h * k3[i];
        }
        let k4 = derivative_mean_field(&tmp, &self.omegas, k);
        for i in 0..n {
            let next = self.phases[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            self.phases[i] = next.rem_euclid(TAU);
        }
        Ok(())
    }

    /// Advances the phases by `steps` RK4 steps.
    ///
    /// Terms: PH-19-008
    pub fn integrate(
        &mut self,
        coupling: Frequency,
        dt: Time,
        steps: usize,
    ) -> Result<(), KuramotoError> {
        for _ in 0..steps {
            self.step(coupling, dt)?;
        }
        Ok(())
    }
}

/// Mean field `(r, ψ)` of a phase array.
fn mean_field(phases: &[f64]) -> (f64, f64) {
    let n = phases.len() as f64;
    let mut c = 0.0;
    let mut s = 0.0;
    for &th in phases {
        let (sin, cos) = th.sin_cos();
        c += cos;
        s += sin;
    }
    c /= n;
    s /= n;
    (c.hypot(s), s.atan2(c))
}

/// `dθ_i/dt = ω_i + K r sin(ψ − θ_i)` for all oscillators.
fn derivative_mean_field(phases: &[f64], omegas: &[f64], coupling: f64) -> Vec<f64> {
    let (r, psi) = mean_field(phases);
    let mut out = Vec::with_capacity(phases.len());
    for (i, &th) in phases.iter().enumerate() {
        out.push(omegas[i] + coupling * r * (psi - th).sin());
    }
    out
}
