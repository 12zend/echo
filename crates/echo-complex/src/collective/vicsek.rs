//! The Vicsek model of self-propelled particles with alignment noise.
//!
//! Terms: PH-19-009 (includes flocking PH-19-010)
//!
//! Synchronous update (Vicsek, Czirok, Ben-Jacob, Cohen & Shochet 1995,
//! Phys. Rev. Lett. 75, 1226):
//!
//! ```text
//! θ_i(t+1) = arg( Σ_{|x_j−x_i| ≤ r_0} e^{iθ_j(t)} ) + η ξ_i(t),
//! x_i(t+1) = x_i(t) + v_0 (cos θ_i(t+1), sin θ_i(t+1)) Δt,
//! ```
//!
//! with periodic boundaries and `ξ_i` uniform in `[−1, 1]`, so the angular
//! noise is uniform in `[−η, η]` (η in radians). The order parameter is
//! `v_a = |Σ_i v_i| / (N v_0) = |Σ_i e^{iθ_i}| / N`.
//!
//! All random numbers come from the counter-based generator
//! (`echo_core::rng::Rng`): geometry uses stream 0 and the per-step noise uses
//! stream 1 with `sample_index = step`, so results are deterministic and
//! independent of evaluation order.

use std::f64::consts::TAU;
use std::fmt;

use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Length, Time, Velocity};

/// Error conditions for the Vicsek model.
///
/// Terms: PH-19-009
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VicsekError {
    /// The particle count must be positive.
    EmptyFlock,
    /// Box length, interaction radius, time step or speed must be positive and finite.
    NonPositiveParameter,
    /// Noise amplitude must be finite and non-negative.
    InvalidNoise,
}

impl fmt::Display for VicsekError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::EmptyFlock => "particle count must be positive",
            Self::NonPositiveParameter => {
                "box length, radius, speed and time step must be positive and finite"
            }
            Self::InvalidNoise => "noise amplitude must be finite and non-negative",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for VicsekError {}

/// Parameters of a Vicsek flock.
///
/// Terms: PH-19-009
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VicsekParams {
    /// Number of particles `N`.
    pub count: usize,
    /// Side length `L` of the periodic square box (m).
    pub box_length: Length,
    /// Constant speed `v_0` (m s⁻¹).
    pub speed: Velocity,
    /// Interaction radius `r_0` (m).
    pub interaction_radius: Length,
    /// Noise amplitude `η` (rad); the noise is uniform in `[−η, η]`.
    pub noise_amplitude: f64,
    /// Time step `Δt` (s).
    pub dt: Time,
}

/// Vicsek flock on a periodic square box.
///
/// Terms: PH-19-009
#[derive(Debug, Clone)]
pub struct Vicsek {
    params: VicsekParams,
    x: Vec<f64>,
    y: Vec<f64>,
    theta: Vec<f64>,
    step: u32,
    rng: Rng,
}

impl Vicsek {
    /// Creates a flock with uniform random positions and directions driven by `seed`.
    ///
    /// Terms: PH-19-009
    pub fn new(params: VicsekParams, seed: u64) -> Result<Self, VicsekError> {
        if params.count == 0 || params.count > u32::MAX as usize {
            return Err(VicsekError::EmptyFlock);
        }
        let l = params.box_length.value();
        let v0 = params.speed.value();
        let r0 = params.interaction_radius.value();
        let dt = params.dt.value();
        if !l.is_finite()
            || l <= 0.0
            || !v0.is_finite()
            || v0 <= 0.0
            || !r0.is_finite()
            || r0 <= 0.0
            || !dt.is_finite()
            || dt <= 0.0
        {
            return Err(VicsekError::NonPositiveParameter);
        }
        if !params.noise_amplitude.is_finite() || params.noise_amplitude < 0.0 {
            return Err(VicsekError::InvalidNoise);
        }
        let rng = Rng::new(seed, 0);
        let n = params.count;
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut theta = Vec::with_capacity(n);
        for i in 0..n {
            let i = i as u32;
            x.push(l * rng.uniform_f64(i, 0, 0));
            y.push(l * rng.uniform_f64(i, 0, 1));
            theta.push(TAU * rng.uniform_f64(i, 0, 2));
        }
        Ok(Self {
            params,
            x,
            y,
            theta,
            step: 0,
            rng: Rng::new(seed, 1),
        })
    }

    /// Model parameters.
    ///
    /// Terms: PH-19-009
    pub fn params(&self) -> VicsekParams {
        self.params
    }

    /// Number of particles.
    ///
    /// Terms: PH-19-009
    pub fn len(&self) -> usize {
        self.x.len()
    }

    /// Returns true when the flock is empty (it never is after construction).
    ///
    /// Terms: PH-19-009
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Number of elapsed steps.
    ///
    /// Terms: PH-19-009
    pub fn step_count(&self) -> u32 {
        self.step
    }

    /// Current particle positions `(x, y)` in metres, wrapped into `[0, L)`.
    ///
    /// Terms: PH-19-009
    pub fn positions(&self) -> Vec<(Length, Length)> {
        self.x
            .iter()
            .zip(&self.y)
            .map(|(&x, &y)| (Length::new(x), Length::new(y)))
            .collect()
    }

    /// Current heading angles `θ_i` in radians, wrapped into `[0, 2π)`.
    ///
    /// Terms: PH-19-009
    pub fn angles(&self) -> &[f64] {
        &self.theta
    }

    /// Order parameter `v_a = |Σ_i e^{iθ_i}| / N` (in `[0, 1]`).
    ///
    /// Terms: PH-19-009
    pub fn order_parameter(&self) -> Dimensionless {
        let n = self.theta.len() as f64;
        let mut c = 0.0;
        let mut s = 0.0;
        for &th in &self.theta {
            let (sin, cos) = th.sin_cos();
            c += cos;
            s += sin;
        }
        Dimensionless::new(c.hypot(s) / n)
    }

    /// Performs one synchronous Vicsek update (align with neighbours, add noise,
    /// then move with the new heading).
    ///
    /// Terms: PH-19-009
    pub fn step(&mut self) {
        let n = self.x.len();
        let l = self.params.box_length.value();
        let v0 = self.params.speed.value();
        let r0_sq = self.params.interaction_radius.value().powi(2);
        let dt = self.params.dt.value();
        let eta = self.params.noise_amplitude;

        let cos_t: Vec<f64> = self.theta.iter().map(|t| t.cos()).collect();
        let sin_t: Vec<f64> = self.theta.iter().map(|t| t.sin()).collect();

        let mut new_theta = vec![0.0; n];
        for (i, slot) in new_theta.iter_mut().enumerate() {
            let mut sum_c = 0.0;
            let mut sum_s = 0.0;
            let xi = self.x[i];
            let yi = self.y[i];
            for j in 0..n {
                let mut dx = self.x[j] - xi;
                let mut dy = self.y[j] - yi;
                dx -= l * (dx / l).round();
                dy -= l * (dy / l).round();
                if dx * dx + dy * dy <= r0_sq {
                    sum_c += cos_t[j];
                    sum_s += sin_t[j];
                }
            }
            let mean = sum_s.atan2(sum_c);
            let noise = if eta == 0.0 {
                0.0
            } else {
                let u = self.rng.uniform_f64(i as u32, self.step, 0);
                eta * (2.0 * u - 1.0)
            };
            *slot = (mean + noise).rem_euclid(TAU);
        }

        for (i, &th) in new_theta.iter().enumerate() {
            self.x[i] = (self.x[i] + v0 * dt * th.cos()).rem_euclid(l);
            self.y[i] = (self.y[i] + v0 * dt * th.sin()).rem_euclid(l);
        }
        self.theta = new_theta;
        self.step = self.step.saturating_add(1);
    }
}
