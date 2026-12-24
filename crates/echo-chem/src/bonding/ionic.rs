//! Ionic bonding: point-charge Coulomb energy, Madelung sum and Born–Landé lattice energy.
//!
//! For a rock-salt (NaCl) crystal the Madelung constant is
//! `M = 1.747564594633...` (Madelung 1918; value as tabulated in Kittel, Introduction to
//! Solid State Physics; unverified text). The Evjen neutral-cube sum converges to it.
//!
//! Born–Landé lattice energy per mole of formula units:
//! `U = −N_A M z² e² / (4π ε₀ r₀) (1 − 1/n)`, with Born exponent `n`.
//! Potential `U(r) = −A/r + A r₀^{n−1}/(n rⁿ)` with `A = N_A M z² e² / (4π ε₀)`.
//!
//! Terms: PH-11-003

use super::{
    AVOGADRO, BondingResult, ELEMENTARY_CHARGE, MolarEnergy, VACUUM_PERMITTIVITY, positive,
};
use echo_core::units::Length;

/// Rock-salt Madelung constant from the Evjen cube sum of half-order `max_index`.
///
/// Points on the cube faces, edges and corners get 1/2, 1/4 and 1/8 weight. The sum is over
/// an alternating simple-cubic charge lattice with nearest-neighbour distance one.
///
/// # Errors
///
/// Returns an error when `max_index < 1`.
///
/// Terms: PH-11-003
pub fn madelung_nacl_evjen(max_index: usize) -> BondingResult<f64> {
    if max_index < 1 {
        return Err(super::BondingError::InvalidInput(
            "Evjen cube index must be at least 1",
        ));
    }
    let n = max_index as i32;
    let mut sum = 0.0_f64;
    for i in -n..=n {
        let wi = if i.abs() == n { 0.5 } else { 1.0 };
        for j in -n..=n {
            let wj = if j.abs() == n { 0.5 } else { 1.0 };
            for k in -n..=n {
                if i == 0 && j == 0 && k == 0 {
                    continue;
                }
                let wk = if k.abs() == n { 0.5 } else { 1.0 };
                let r = f64::from(i * i + j * j + k * k).sqrt();
                let sign = if (i + j + k).rem_euclid(2) == 0 {
                    1.0
                } else {
                    -1.0
                };
                // Nearest neighbours are negative, so the sum is -M.
                sum += sign * wi * wj * wk / r;
            }
        }
    }
    Ok(-sum)
}

/// Rock-salt ionic crystal with a Born–Landé repulsion.
///
/// Terms: PH-11-003
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockSalt {
    nearest_neighbor: f64,
    madelung: f64,
    born_exponent: f64,
    charge_number: f64,
}

impl RockSalt {
    /// Builds the crystal model.
    ///
    /// # Errors
    ///
    /// Returns an error for non-positive/non-finite `nearest_neighbor`, `madelung` or
    /// `charge_number`, or a Born exponent not greater than 1.
    ///
    /// Terms: PH-11-003
    pub fn new(
        nearest_neighbor: Length,
        madelung: f64,
        born_exponent: f64,
        charge_number: f64,
    ) -> BondingResult<Self> {
        let r0 = positive(
            nearest_neighbor.value(),
            "nearest-neighbour distance must be positive",
        )?;
        let m = positive(madelung, "Madelung constant must be positive")?;
        let n = positive(born_exponent, "Born exponent must be positive")?;
        if n <= 1.0 {
            return Err(super::BondingError::InvalidInput(
                "Born exponent must be greater than 1",
            ));
        }
        let z = positive(charge_number, "charge number must be positive")?;
        Ok(Self {
            nearest_neighbor: r0,
            madelung: m,
            born_exponent: n,
            charge_number: z,
        })
    }

    /// Builds a NaCl-like crystal using the Evjen Madelung sum (index 24).
    ///
    /// # Errors
    ///
    /// Propagates input errors of [`RockSalt::new`].
    ///
    /// Terms: PH-11-003
    pub fn nacl(nearest_neighbor: Length, born_exponent: f64) -> BondingResult<Self> {
        let m = madelung_nacl_evjen(24)?;
        Self::new(nearest_neighbor, m, born_exponent, 1.0)
    }

    /// Nearest-neighbour distance `r₀`, m.
    ///
    /// Terms: PH-11-003
    #[must_use]
    pub fn nearest_neighbor(&self) -> Length {
        Length::new(self.nearest_neighbor)
    }

    /// Madelung constant.
    ///
    /// Terms: PH-11-003
    #[must_use]
    pub fn madelung(&self) -> f64 {
        self.madelung
    }

    /// Born exponent `n`.
    ///
    /// Terms: PH-11-003
    #[must_use]
    pub fn born_exponent(&self) -> f64 {
        self.born_exponent
    }

    fn coefficient(&self) -> f64 {
        AVOGADRO
            * self.madelung
            * self.charge_number
            * self.charge_number
            * ELEMENTARY_CHARGE
            * ELEMENTARY_CHARGE
            / (4.0 * std::f64::consts::PI * VACUUM_PERMITTIVITY)
    }

    /// Lattice energy at the equilibrium spacing, J mol⁻¹ (negative).
    ///
    /// # Errors
    ///
    /// Returns an error if the computed value is not finite.
    ///
    /// Terms: PH-11-003
    pub fn lattice_energy(&self) -> BondingResult<MolarEnergy> {
        let a = self.coefficient();
        let u = -a / self.nearest_neighbor * (1.0 - 1.0 / self.born_exponent);
        Ok(MolarEnergy::new(super::finite(
            u,
            "lattice energy is not finite",
        )?))
    }

    /// Lattice potential `U(r)`, J mol⁻¹, with the repulsive term fixed at `r₀`.
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive or non-finite spacing.
    ///
    /// Terms: PH-11-003
    pub fn potential(&self, spacing: Length) -> BondingResult<MolarEnergy> {
        let r = positive(spacing.value(), "spacing must be positive")?;
        let a = self.coefficient();
        let n = self.born_exponent;
        let repulsive = a * self.nearest_neighbor.powf(n - 1.0) / (n * r.powf(n));
        let u = -a / r + repulsive;
        Ok(MolarEnergy::new(super::finite(
            u,
            "lattice potential is not finite",
        )?))
    }

    /// Attractive Coulomb energy of one unlike nearest-neighbour pair (molar), J mol⁻¹.
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive or non-finite distance.
    ///
    /// Terms: PH-11-003
    pub fn pair_coulomb_energy(&self, distance: Length) -> BondingResult<MolarEnergy> {
        let r = positive(distance.value(), "distance must be positive")?;
        let z2 = self.charge_number * self.charge_number;
        let u = -AVOGADRO * z2 * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE
            / (4.0 * std::f64::consts::PI * VACUUM_PERMITTIVITY * r);
        Ok(MolarEnergy::new(u))
    }
}
