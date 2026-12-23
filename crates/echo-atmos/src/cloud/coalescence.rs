//! Stochastic collision-coalescence on a mass grid (discrete stochastic collection
//! equation).
//!
//! For bins i, j the collision rate per unit volume is Γ_ij = K(m_i, m_j) n_i n_j
//! (i < j) and Γ_ii = ½ K(m_i, m_i) n_i². Each collision removes its two drops and adds
//! one drop of mass m_i + m_j. That drop is shared between the two neighbouring bins
//! k ≤ k+1 so that number and mass are both conserved (Kovetz & Olund 1969 type
//! linear partitioning; unverified against the text). Then
//!
//! - total mass Σ m_k n_k is conserved exactly by the discrete scheme;
//! - the discrete number obeys dN/dt = −½ Σ K_ij n_i n_j exactly.
//!
//! For the Golovin kernel K = a (m₁ + m₂) (Golovin 1963; unverified against the text),
//! the mass M is conserved, so dN/dt = −a M N and N(t) = N(0) exp(−a M t) exactly for the
//! discrete scheme. Moments: d(M₂)/dt = 2 a M M₂ in the continuum.
//!
//! Terms: PH-09-018, PH-09-015

use echo_core::units::{Density, Dim, Dimensionless, Mass, Quantity, Time};
use typenum::consts::{N1, N3, P2, P3, Z0};

use super::{CloudError, NumberDensity};

/// Collision coefficient K (m³ s⁻¹).
pub type CollisionCoefficient = Quantity<Dim<P3, Z0, N1, Z0, Z0, Z0, Z0>>;
/// Mass-kernel rate a for K = a (m₁ + m₂) (m³ kg⁻¹ s⁻¹).
pub type MassKernelRate = Quantity<Dim<P3, N1, N1, Z0, Z0, Z0, Z0>>;
/// Second mass moment per volume Σ m² n (kg² m⁻³).
pub type SecondMassMoment = Quantity<Dim<N3, P2, Z0, Z0, Z0, Z0, Z0>>;

/// Mass-fraction floor applied after each step (see `step_rk4`).
const FLOOR: f64 = 1e-20;

/// A collision kernel K(m₁, m₂).
pub trait CollisionKernel {
    /// Coefficient K(m₁, m₂) (m³ s⁻¹). Must be symmetric and non-negative.
    fn coefficient(&self, m1: Mass, m2: Mass) -> CollisionCoefficient;
}

/// Golovin's kernel K = a (m₁ + m₂) (Golovin 1963; unverified against the text).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GolovinKernel {
    /// Rate a (m³ kg⁻¹ s⁻¹).
    pub rate: MassKernelRate,
}

impl CollisionKernel for GolovinKernel {
    fn coefficient(&self, m1: Mass, m2: Mass) -> CollisionCoefficient {
        CollisionCoefficient::new(self.rate.value() * (m1.value() + m2.value()))
    }
}

/// Geometric mass grid x_k = x_0 · ratio^k.
///
/// Terms: PH-09-018
#[derive(Debug, Clone, PartialEq)]
pub struct MassGrid {
    masses: Vec<f64>,
}

impl MassGrid {
    /// Builds `count` bins from `smallest` with a constant mass ratio.
    ///
    /// # Errors
    /// Returns [`CloudError::NonPositive`] for a non-positive mass, and
    /// [`CloudError::OutOfRange`] when the ratio is not above 1 or there are fewer than
    /// two bins.
    ///
    /// Terms: PH-09-018
    pub fn geometric(
        smallest: Mass,
        ratio: Dimensionless,
        count: usize,
    ) -> Result<Self, CloudError> {
        if super::not_positive(smallest.value()) {
            return Err(CloudError::NonPositive {
                quantity: "smallest mass",
            });
        }
        if super::not_above(ratio.value(), 1.0) {
            return Err(CloudError::OutOfRange {
                quantity: "mass ratio",
                detail: "must be above 1",
            });
        }
        if count < 2 {
            return Err(CloudError::OutOfRange {
                quantity: "bin count",
                detail: "at least two bins are needed",
            });
        }
        let x0 = smallest.value();
        let masses = (0..count)
            .map(|k| x0 * ratio.value().powi(k as i32))
            .collect();
        Ok(Self { masses })
    }

    /// Bin masses (kg), smallest first.
    #[must_use]
    pub fn masses(&self) -> Vec<Mass> {
        self.masses.iter().map(|&m| Mass::new(m)).collect()
    }

    /// Number of bins.
    #[must_use]
    pub fn len(&self) -> usize {
        self.masses.len()
    }

    /// True when the grid has no bins (never the case for a grid built by `geometric`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.masses.is_empty()
    }
}

/// A binned drop spectrum: number density per bin.
///
/// Terms: PH-09-018
#[derive(Debug, Clone, PartialEq)]
pub struct BinnedSpectrum {
    grid: MassGrid,
    numbers: Vec<f64>,
}

impl BinnedSpectrum {
    /// Builds a spectrum with one number density per bin.
    ///
    /// # Errors
    /// Returns [`CloudError::OutOfRange`] when the length differs from the grid or a
    /// number density is negative.
    ///
    /// Terms: PH-09-018
    pub fn new(grid: MassGrid, numbers: &[NumberDensity]) -> Result<Self, CloudError> {
        if numbers.len() != grid.len() {
            return Err(CloudError::OutOfRange {
                quantity: "numbers",
                detail: "length must match the mass grid",
            });
        }
        let values: Vec<f64> = numbers.iter().map(|n| n.value()).collect();
        if values.iter().any(|&n| super::negative(n)) {
            return Err(CloudError::OutOfRange {
                quantity: "number density",
                detail: "must be zero or positive",
            });
        }
        Ok(Self {
            grid,
            numbers: values,
        })
    }

    /// The mass grid.
    #[must_use]
    pub fn grid(&self) -> &MassGrid {
        &self.grid
    }

    /// Number density per bin.
    #[must_use]
    pub fn numbers(&self) -> Vec<NumberDensity> {
        self.numbers
            .iter()
            .map(|&n| NumberDensity::new(n))
            .collect()
    }

    /// Total number density N = Σ n_k.
    #[must_use]
    pub fn total_number(&self) -> NumberDensity {
        NumberDensity::new(self.numbers.iter().sum())
    }

    /// Total mass density M = Σ m_k n_k (kg m⁻³).
    #[must_use]
    pub fn total_mass(&self) -> Density {
        Density::new(
            self.grid
                .masses
                .iter()
                .zip(&self.numbers)
                .map(|(m, n)| m * n)
                .sum(),
        )
    }

    /// Second mass moment Σ m_k² n_k.
    #[must_use]
    pub fn second_mass_moment(&self) -> SecondMassMoment {
        SecondMassMoment::new(
            self.grid
                .masses
                .iter()
                .zip(&self.numbers)
                .map(|(m, n)| m * m * n)
                .sum(),
        )
    }

    /// Time tendency dn/dt of every bin, from the discrete stochastic collection equation.
    ///
    /// # Errors
    /// Returns [`CloudError::OutOfRange`] when a collision of two populated bins produces
    /// a drop heavier than the largest bin (the mass would leave the grid).
    ///
    /// Terms: PH-09-018
    pub fn tendency<K: CollisionKernel>(&self, kernel: &K) -> Result<Vec<f64>, CloudError> {
        let m = &self.grid.masses;
        let k_bins = m.len();
        let top = m[k_bins - 1];
        let mut dn = vec![0.0; k_bins];
        for i in 0..k_bins {
            for j in i..k_bins {
                let (ni, nj) = (self.numbers[i], self.numbers[j]);
                if ni <= 0.0 || nj <= 0.0 {
                    continue;
                }
                let kij = kernel.coefficient(Mass::new(m[i]), Mass::new(m[j])).value();
                let gamma = if i == j {
                    0.5 * kij * ni * ni
                } else {
                    kij * ni * nj
                };
                if gamma == 0.0 {
                    // Underflow: the collision rate is below the smallest double, so the
                    // pair contributes nothing that could be represented.
                    continue;
                }
                let merged = m[i] + m[j];
                if merged > top {
                    return Err(CloudError::OutOfRange {
                        quantity: "merged drop mass",
                        detail: "the mass grid must extend above the largest merged drop",
                    });
                }
                if i == j {
                    dn[i] -= 2.0 * gamma;
                } else {
                    dn[i] -= gamma;
                    dn[j] -= gamma;
                }
                let k = bin_below(m, merged);
                let b = (merged - m[k]) / (m[k + 1] - m[k]);
                dn[k] += gamma * (1.0 - b);
                dn[k + 1] += gamma * b;
            }
        }
        Ok(dn)
    }

    /// Advances the spectrum by `dt` with classical Runge-Kutta (fourth order).
    ///
    /// # Errors
    /// Returns [`CloudError::NonPositive`] for a non-positive `dt`, and propagates the
    /// errors of [`BinnedSpectrum::tendency`].
    ///
    /// Terms: PH-09-018
    pub fn step_rk4<K: CollisionKernel>(&mut self, kernel: &K, dt: Time) -> Result<(), CloudError> {
        let h = dt.value();
        if super::not_positive(h) {
            return Err(CloudError::NonPositive {
                quantity: "time step",
            });
        }
        let n0 = self.numbers.clone();
        let k1 = self.tendency(kernel)?;
        self.set_numbers(&n0, &k1, 0.5 * h);
        let k2 = self.tendency(kernel)?;
        self.set_numbers(&n0, &k2, 0.5 * h);
        let k3 = self.tendency(kernel)?;
        self.set_numbers(&n0, &k3, h);
        let k4 = self.tendency(kernel)?;
        for (i, n) in self.numbers.iter_mut().enumerate() {
            *n = n0[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        // Numerical floor: a bin whose mass fraction n_k m_k / M falls below FLOOR is set
        // to zero. Without it, the tails that the explicit step produces (mass fraction
        // about 10⁻³³ per step) keep spreading up the grid, one bin per step, and reach
        // the top bin. The mass removed per step is below FLOOR (times the number of bins)
        // of the total mass.
        let total_mass: f64 = self.grid.masses.iter().zip(&n0).map(|(m, n)| m * n).sum();
        for (n, m) in self.numbers.iter_mut().zip(&self.grid.masses) {
            if *n * m < FLOOR * total_mass {
                *n = 0.0;
            }
        }
        Ok(())
    }

    fn set_numbers(&mut self, base: &[f64], slope: &[f64], h: f64) {
        for (i, n) in self.numbers.iter_mut().enumerate() {
            *n = base[i] + h * slope[i];
        }
    }
}

/// Index k with m[k] ≤ mass < m[k+1]. The caller guarantees mass < top bin.
fn bin_below(m: &[f64], mass: f64) -> usize {
    let mut lo = 0;
    let mut hi = m.len() - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if m[mid] <= mass {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}
