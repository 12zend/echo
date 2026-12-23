//! Collision kernels and the discretised Smoluchowski coagulation equation.
//!
//! Bins are indexed by integer monomer number `k = 1..K` (bin index `i` holds
//! clusters of mass `m_i = i + 1` monomers). The discrete Smoluchowski equation is
//!
//! `dn_k/dt = ½ Σ_{i+j=k} K_ij n_i n_j − n_k Σ_j K_kj n_j`.
//!
//! With integer mass bins the total mass `Σ_k k n_k` is conserved exactly by the
//! untruncated equation because `m_{i+j} = m_i + m_j`. Clusters that would land
//! above bin `K` are truncated; choose `K` large enough that the tail is negligible.
//!
//! Terms: PH-23-002, PH-23-003

use echo_core::units::{Frequency, Length, Temperature, Time};

use super::{
    BOLTZMANN, CollisionKernel, ColloidError, ColloidResult, DynamicViscosity, NumberDensity,
    require_non_negative, require_positive,
};

/// Result of integrating the discretised Smoluchowski equation.
///
/// Terms: PH-23-002
#[derive(Debug, Clone, PartialEq)]
pub struct SmoluchowskiTrajectory {
    /// Times at which `bins` was recorded (length `steps + 1`).
    pub times: Vec<Time>,
    /// Number densities per bin at each recorded time (outer index = step,
    /// inner index = bin `k = 1..K`).
    pub bins: Vec<Vec<NumberDensity>>,
}

impl SmoluchowskiTrajectory {
    /// Number densities of the last recorded step.
    ///
    /// Terms: PH-23-002
    pub fn final_bins(&self) -> &[NumberDensity] {
        self.bins.last().map_or(&[], Vec::as_slice)
    }

    /// Total particle number density `Σ_k n_k` at the recorded step.
    ///
    /// Terms: PH-23-002
    pub fn total_number(&self, step: usize) -> Option<NumberDensity> {
        self.bins
            .get(step)
            .map(|bins| NumberDensity::new(bins.iter().map(|n| n.value()).sum()))
    }

    /// Total monomer-equivalent mass density `Σ_k k n_k` at the recorded step.
    ///
    /// Terms: PH-23-002
    pub fn total_mass(&self, step: usize) -> Option<NumberDensity> {
        self.bins.get(step).map(|bins| {
            let mass: f64 = bins
                .iter()
                .enumerate()
                .map(|(i, n)| (i + 1) as f64 * n.value())
                .sum();
            NumberDensity::new(mass)
        })
    }
}

/// Perikinetic (Brownian) collision kernel for two spheres of radii `r_i`, `r_j`:
///
/// `K_ij = (2 k_B T / (3 μ)) (1/r_i + 1/r_j) (r_i + r_j)`.
///
/// For equal radii this is `8 k_B T / (3 μ)`. Smoluchowski (1917); source text not
/// checked (unverified).
///
/// Terms: PH-23-003
pub fn perikinetic_kernel(
    radius_i: Length,
    radius_j: Length,
    temperature: Temperature,
    viscosity: DynamicViscosity,
) -> ColloidResult<CollisionKernel> {
    let ri = require_positive(radius_i.value(), "radius_i")?;
    let rj = require_positive(radius_j.value(), "radius_j")?;
    let t = require_positive(temperature.value(), "temperature")?;
    let mu = require_positive(viscosity.value(), "viscosity")?;
    let k = 2.0 * BOLTZMANN * t / (3.0 * mu) * (1.0 / ri + 1.0 / rj) * (ri + rj);
    Ok(CollisionKernel::new(k))
}

/// Shear-induced orthokinetic collision kernel for two spheres:
/// `K_ij = (4/3) G (r_i + r_j)³`.
///
/// `G` is the shear rate in s^-1. Smoluchowski (1917); source text not checked
/// (unverified).
///
/// Terms: PH-23-002
pub fn shear_kernel(
    radius_i: Length,
    radius_j: Length,
    shear_rate: Frequency,
) -> ColloidResult<CollisionKernel> {
    let ri = require_positive(radius_i.value(), "radius_i")?;
    let rj = require_positive(radius_j.value(), "radius_j")?;
    let g = require_non_negative(shear_rate.value(), "shear rate")?;
    let sum = ri + rj;
    Ok(CollisionKernel::new(4.0 / 3.0 * g * sum * sum * sum))
}

/// Integrates the discrete Smoluchowski equation with classical fourth-order
/// Runge–Kutta on integer-mass bins.
///
/// `kernel(i, j)` returns the collision kernel for bins `i` and `j` (0-based
/// bin indices, masses `i+1` and `j+1`). `dt` is positive; `steps` is the number
/// of time steps.
///
/// Terms: PH-23-002
pub fn integrate_smoluchowski<F>(
    initial: &[NumberDensity],
    kernel: F,
    dt: Time,
    steps: usize,
) -> ColloidResult<SmoluchowskiTrajectory>
where
    F: Fn(usize, usize) -> ColloidResult<CollisionKernel>,
{
    if initial.is_empty() {
        return Err(ColloidError::InvalidInput {
            quantity: "initial",
            reason: "at least one bin is required",
        });
    }
    let step_dt = require_positive(dt.value(), "time step")?;
    let bins = initial.len();
    let mut n = Vec::with_capacity(bins);
    for &value in initial {
        n.push(require_non_negative(value.value(), "number density")?);
    }

    let mut kernel_matrix = Vec::with_capacity(bins * bins);
    for i in 0..bins {
        for j in 0..bins {
            let k = kernel(i, j)?.value();
            if !k.is_finite() || k < 0.0 {
                return Err(ColloidError::InvalidInput {
                    quantity: "collision kernel",
                    reason: "must be finite and >= 0",
                });
            }
            kernel_matrix.push(k);
        }
    }

    let mut times = Vec::with_capacity(steps + 1);
    let mut history = Vec::with_capacity(steps + 1);
    times.push(Time::new(0.0));
    history.push(
        n.iter()
            .map(|&value| NumberDensity::new(value))
            .collect::<Vec<_>>(),
    );

    for step in 0..steps {
        let k1 = smoluchowski_rhs(&n, &kernel_matrix, bins);
        let n2: Vec<f64> = n
            .iter()
            .zip(&k1)
            .map(|(&value, &slope)| value + 0.5 * step_dt * slope)
            .collect();
        let k2 = smoluchowski_rhs(&n2, &kernel_matrix, bins);
        let n3: Vec<f64> = n
            .iter()
            .zip(&k2)
            .map(|(&value, &slope)| value + 0.5 * step_dt * slope)
            .collect();
        let k3 = smoluchowski_rhs(&n3, &kernel_matrix, bins);
        let n4: Vec<f64> = n
            .iter()
            .zip(&k3)
            .map(|(&value, &slope)| value + step_dt * slope)
            .collect();
        let k4 = smoluchowski_rhs(&n4, &kernel_matrix, bins);

        for i in 0..bins {
            n[i] += step_dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            if !n[i].is_finite() {
                return Err(ColloidError::OutOfRange {
                    quantity: "number density",
                    range: "time step too large: integration produced non-finite values",
                });
            }
        }
        times.push(Time::new(step_dt * (step + 1) as f64));
        history.push(
            n.iter()
                .map(|&value| NumberDensity::new(value))
                .collect::<Vec<_>>(),
        );
    }

    Ok(SmoluchowskiTrajectory {
        times,
        bins: history,
    })
}

/// Right-hand side of the discrete Smoluchowski equation for integer mass bins.
fn smoluchowski_rhs(n: &[f64], kernel_matrix: &[f64], bins: usize) -> Vec<f64> {
    let mut dn = vec![0.0; bins];
    for (i, &ni) in n.iter().enumerate() {
        let row = &kernel_matrix[i * bins..(i + 1) * bins];
        let loss: f64 = row.iter().zip(n).map(|(&kij, &nj)| kij * nj).sum();
        dn[i] -= ni * loss;
        for (j, &nj) in n.iter().enumerate() {
            let sum_index = i + j + 2; // monomer masses are i+1 and j+1
            if sum_index <= bins {
                dn[sum_index - 1] += 0.5 * row[j] * ni * nj;
            }
        }
    }
    dn
}
