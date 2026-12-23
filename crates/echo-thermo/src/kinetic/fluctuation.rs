//! Equilibrium fluctuations (PH-06-016) and small-system work fluctuations
//! (PH-06-061).
//!
//! Equilibrium formulas (canonical ensemble, T1 tier of PH-06-016):
//!
//! - Energy variance: `< (Delta E)^2 > = k_B T^2 C_V` (Einstein 1910).
//! - Harmonic oscillator position variance: `< x^2 > = k_B T / kappa`.
//! - Ideal-gas number variance in a subvolume: `< (Delta N)^2 > = < N >` (Poisson).
//! - Density fluctuation variance in volume `V`: `< (Delta N)^2 > = k_B T kappa_T n^2 V`.
//!
//! For PH-06-061 we simulate an overdamped particle in a dragged harmonic trap
//! with a time-dependent center and stiffness, following the Langevin equation
//!
//! ```text
//! dx = -(1/gamma) dU/dx dt + sqrt(2 k_B T / gamma) dW,
//! U(x, t) = (1/2) kappa(t) (x - c(t))^2.
//! ```
//!
//! The stochastic relaxation step uses the exact Ornstein-Uhlenbeck transition
//! kernel for a fixed harmonic trap, which satisfies detailed balance with respect
//! to the Boltzmann distribution. A protocol is split into Hamiltonian quenches
//! (which do work `U_new(x) - U_old(x)`) and relaxation steps; the time-reversed
//! protocol reverses this order. With this splitting the Jarzynski equality and
//! the Crooks relation hold exactly for the discrete protocol (no time-step bias).
//!
//! References (book details unverified here): Jarzynski 1997 PRL 78, 2690;
//! Crooks 1999 PRE 60, 2721; van Zon & Cohen 2003 PRL 91, 110601.
//!
//! Terms: PH-06-016, PH-06-061

use echo_core::rng::Rng;
use echo_core::units::{Area, Energy, Length, Temperature, Time, Volume};

use super::distribution::standard_normal;
use super::{
    BOLTZMANN, DragCoefficient, EnergyVariance, HeatCapacity, IsothermalCompressibility,
    KineticError, NumberDensity, Stiffness, positive,
};

/// Canonical energy variance `< (Delta E)^2 > = k_B T^2 C_V`.
///
/// Terms: PH-06-016
pub fn canonical_energy_variance(
    temperature: Temperature,
    heat_capacity: HeatCapacity,
) -> Result<EnergyVariance, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let cv = positive(heat_capacity.value(), "heat capacity")?;
    Ok(EnergyVariance::new(BOLTZMANN * t * t * cv))
}

/// Standard deviation of canonical energy fluctuations, `sqrt(k_B T^2 C_V)`.
///
/// Terms: PH-06-016
pub fn canonical_energy_fluctuation(
    temperature: Temperature,
    heat_capacity: HeatCapacity,
) -> Result<Energy, KineticError> {
    let variance = canonical_energy_variance(temperature, heat_capacity)?.value();
    Ok(Energy::new(variance.sqrt()))
}

/// Harmonic oscillator position variance `< x^2 > = k_B T / kappa`.
///
/// Terms: PH-06-016
pub fn harmonic_position_variance(
    temperature: Temperature,
    stiffness: Stiffness,
) -> Result<Area, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let k = positive(stiffness.value(), "stiffness")?;
    Ok(Area::new(BOLTZMANN * t / k))
}

/// Variance of the particle number of an ideal gas (`Poisson`, equal to the mean).
///
/// Terms: PH-06-016
pub fn ideal_gas_number_variance(mean_number: f64) -> Result<f64, KineticError> {
    if mean_number.is_finite() && mean_number >= 0.0 {
        Ok(mean_number)
    } else {
        Err(KineticError::OutOfRange {
            quantity: "mean particle number",
            bound: "finite and >= 0",
        })
    }
}

/// Number fluctuation variance in a volume `V` for a fluid of isothermal
/// compressibility `kappa_T` and number density `n`:
///
/// `< (Delta N)^2 > = k_B T kappa_T n^2 V`.
///
/// For an ideal gas `kappa_T = 1/p` and `n = p/(k_B T)`, this reduces to `N = nV`.
///
/// Terms: PH-06-016
pub fn number_fluctuation_variance_in_volume(
    temperature: Temperature,
    compressibility: IsothermalCompressibility,
    number_density: NumberDensity,
    volume: Volume,
) -> Result<f64, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let kappa = positive(compressibility.value(), "isothermal compressibility")?;
    let n = positive(number_density.value(), "number density")?;
    let v = positive(volume.value(), "volume")?;
    Ok(BOLTZMANN * t * kappa * n * n * v)
}

/// A one-dimensional harmonic trap `U(x) = (1/2) k (x - c)^2`.
///
/// Terms: PH-06-061
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarmonicTrap {
    /// Spring constant, N/m.
    pub stiffness: Stiffness,
    /// Trap center, m.
    pub center: Length,
}

impl HarmonicTrap {
    /// Creates a harmonic trap with positive stiffness.
    ///
    /// Terms: PH-06-061
    pub fn new(stiffness: Stiffness, center: Length) -> Result<Self, KineticError> {
        positive(stiffness.value(), "trap stiffness")?;
        if !center.value().is_finite() {
            return Err(KineticError::OutOfRange {
                quantity: "trap center",
                bound: "finite",
            });
        }
        Ok(Self { stiffness, center })
    }

    /// Potential energy at position `x`.
    ///
    /// Terms: PH-06-061
    pub fn potential(&self, x: Length) -> Result<Energy, KineticError> {
        let dx = x.value() - self.center.value();
        if !dx.is_finite() {
            return Err(KineticError::OutOfRange {
                quantity: "position",
                bound: "finite",
            });
        }
        let k = positive(self.stiffness.value(), "trap stiffness")?;
        Ok(Energy::new(0.5 * k * dx * dx))
    }
}

/// Result of the Jarzynski estimator `< exp(-beta W) >` over sampled work values.
///
/// Terms: PH-06-061
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JarzynskiEstimate {
    /// Sample mean of `exp(-W / (k_B T))`.
    pub exponential_mean: f64,
    /// Standard error of `exponential_mean` (unbiased sample standard deviation / sqrt(N)).
    pub exponential_standard_error: f64,
    /// Free-energy estimate `-k_B T ln(exponential_mean)`.
    pub free_energy: Energy,
    /// Standard error of `free_energy` propagated by the delta method.
    pub free_energy_standard_error: Energy,
}

/// Computes the Jarzynski estimator from sampled work values.
///
/// The work values must come from a protocol starting in equilibrium at
/// temperature `temperature`. Returns [`KineticError::InvalidInput`] for an
/// empty slice and [`KineticError::OutOfRange`] for non-positive temperature.
///
/// Terms: PH-06-061
pub fn jarzynski_estimate(
    works: &[Energy],
    temperature: Temperature,
) -> Result<JarzynskiEstimate, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    if works.is_empty() {
        return Err(KineticError::InvalidInput {
            reason: "at least one work sample is required",
        });
    }
    let beta = 1.0 / (BOLTZMANN * t);
    let n = works.len();
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for w in works {
        let x = (-beta * w.value()).exp();
        sum += x;
        sum_sq += x * x;
    }
    let mean = sum / n as f64;
    let variance = if n > 1 {
        ((sum_sq / n as f64) - mean * mean).max(0.0) * (n as f64) / ((n - 1) as f64)
    } else {
        0.0
    };
    let se = (variance / n as f64).sqrt();
    let free_energy = -BOLTZMANN * t * mean.ln();
    let free_energy_se = if mean > 0.0 {
        BOLTZMANN * t * se / mean
    } else {
        f64::INFINITY
    };
    Ok(JarzynskiEstimate {
        exponential_mean: mean,
        exponential_standard_error: se,
        free_energy: Energy::new(free_energy),
        free_energy_standard_error: Energy::new(free_energy_se),
    })
}

/// Free-energy difference between two harmonic traps in one dimension:
/// `Delta F = (1/2) k_B T ln(k_final / k_initial)`.
///
/// The trap center does not enter the partition function of a harmonic trap.
///
/// Terms: PH-06-061
pub fn harmonic_free_energy_difference(
    initial_stiffness: Stiffness,
    final_stiffness: Stiffness,
    temperature: Temperature,
) -> Result<Energy, KineticError> {
    let ki = positive(initial_stiffness.value(), "initial stiffness")?;
    let kf = positive(final_stiffness.value(), "final stiffness")?;
    let t = positive(temperature.value(), "temperature")?;
    Ok(Energy::new(0.5 * BOLTZMANN * t * (kf / ki).ln()))
}

/// Overdamped Langevin dynamics in a harmonic trap.
///
/// Terms: PH-06-061
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverdampedHarmonic {
    /// Bath temperature, K.
    pub temperature: Temperature,
    /// Friction coefficient gamma, kg/s.
    pub friction: DragCoefficient,
}

impl OverdampedHarmonic {
    /// Creates an overdamped harmonic-trap simulator.
    ///
    /// Terms: PH-06-061
    pub fn new(temperature: Temperature, friction: DragCoefficient) -> Result<Self, KineticError> {
        positive(temperature.value(), "temperature")?;
        positive(friction.value(), "friction coefficient")?;
        Ok(Self {
            temperature,
            friction,
        })
    }

    /// Samples an equilibrium position in `trap` from a standard normal variate `z`.
    ///
    /// Terms: PH-06-061
    pub fn equilibrium_position(&self, trap: HarmonicTrap, z: f64) -> Result<Length, KineticError> {
        let t = positive(self.temperature.value(), "temperature")?;
        let k = positive(trap.stiffness.value(), "trap stiffness")?;
        Ok(Length::new(
            trap.center.value() + (BOLTZMANN * t / k).sqrt() * z,
        ))
    }

    /// Exact Ornstein-Uhlenbeck relaxation step in `trap` over `dt` with
    /// standard normal variate `z`.
    ///
    /// `x' = c + (x - c) exp(-k dt / gamma)
    ///      + sqrt(k_B T / k * (1 - exp(-2 k dt / gamma))) z`.
    ///
    /// Terms: PH-06-061
    pub fn relax(
        &self,
        x: Length,
        trap: HarmonicTrap,
        dt: Time,
        z: f64,
    ) -> Result<Length, KineticError> {
        let t = positive(self.temperature.value(), "temperature")?;
        let gamma = positive(self.friction.value(), "friction coefficient")?;
        let k = positive(trap.stiffness.value(), "trap stiffness")?;
        let dt_s = dt.value();
        if !(dt_s.is_finite() && dt_s >= 0.0) {
            return Err(KineticError::OutOfRange {
                quantity: "time step",
                bound: "finite and >= 0",
            });
        }
        let decay = (-k * dt_s / gamma).exp();
        let var_factor = -(-2.0 * k * dt_s / gamma).exp_m1();
        let sigma = (BOLTZMANN * t / k * var_factor).sqrt();
        let dx = x.value() - trap.center.value();
        Ok(Length::new(trap.center.value() + decay * dx + sigma * z))
    }

    /// Work done by changing the trap parameters from `from` to `to` at fixed `x`:
    /// `W = U_to(x) - U_from(x)`.
    ///
    /// Terms: PH-06-061
    pub fn quench_work(
        &self,
        x: Length,
        from: HarmonicTrap,
        to: HarmonicTrap,
    ) -> Result<Energy, KineticError> {
        let u_from = from.potential(x)?;
        let u_to = to.potential(x)?;
        Ok(Energy::new(u_to.value() - u_from.value()))
    }

    /// Simulates forward protocol trajectories returning the work of each.
    ///
    /// `traps` lists the trap parameters at the start and after each protocol
    /// step. At each step the trap is quenched from `traps[i-1]` to `traps[i]`
    /// (work is recorded at the current position) and the particle then relaxes
    /// for `dt` in `traps[i]`.
    ///
    /// Counter use: pixel = trajectory index, sample index 0 for the initial
    /// equilibrium draw and 1.. for relaxation steps, dimension 0.
    ///
    /// Terms: PH-06-061
    pub fn simulate_forward_work(
        &self,
        traps: &[HarmonicTrap],
        dt: Time,
        trajectories: u32,
        seed: u64,
    ) -> Result<Vec<Energy>, KineticError> {
        if traps.is_empty() {
            return Err(KineticError::InvalidInput {
                reason: "trap schedule must not be empty",
            });
        }
        if trajectories == 0 {
            return Err(KineticError::InvalidInput {
                reason: "trajectory count must be positive",
            });
        }
        let _ = positive(dt.value(), "time step")?;
        let rng = Rng::new(seed, 0);
        let mut works = Vec::with_capacity(trajectories as usize);
        for traj in 0..trajectories {
            let z0 = standard_normal(&rng, traj, 0, 0);
            let mut x = self.equilibrium_position(traps[0], z0)?;
            let mut w = 0.0;
            for i in 1..traps.len() {
                w += self.quench_work(x, traps[i - 1], traps[i])?.value();
                let z = standard_normal(&rng, traj, i as u32, 0);
                x = self.relax(x, traps[i], dt, z)?;
            }
            works.push(Energy::new(w));
        }
        Ok(works)
    }

    /// Simulates the time-reversed protocol trajectories returning each work.
    ///
    /// This is the order reversal of [`Self::simulate_forward_work`]: the
    /// particle starts in equilibrium in the final trap, then for each step
    /// relaxes in the current trap and afterwards quenches to the previous trap
    /// (recording work at the relaxed position).
    ///
    /// Terms: PH-06-061
    pub fn simulate_reverse_work(
        &self,
        traps: &[HarmonicTrap],
        dt: Time,
        trajectories: u32,
        seed: u64,
    ) -> Result<Vec<Energy>, KineticError> {
        if traps.is_empty() {
            return Err(KineticError::InvalidInput {
                reason: "trap schedule must not be empty",
            });
        }
        if trajectories == 0 {
            return Err(KineticError::InvalidInput {
                reason: "trajectory count must be positive",
            });
        }
        let _ = positive(dt.value(), "time step")?;
        let rng = Rng::new(seed, 0);
        let mut works = Vec::with_capacity(trajectories as usize);
        let last = traps.len() - 1;
        for traj in 0..trajectories {
            let z0 = standard_normal(&rng, traj, 0, 0);
            let mut x = self.equilibrium_position(traps[last], z0)?;
            let mut w = 0.0;
            for step in 0..last {
                let i = last - 1 - step;
                let z = standard_normal(&rng, traj, (step + 1) as u32, 0);
                x = self.relax(x, traps[i + 1], dt, z)?;
                w += self.quench_work(x, traps[i + 1], traps[i])?.value();
            }
            works.push(Energy::new(w));
        }
        Ok(works)
    }
}
