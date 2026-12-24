//! Lennard-Jones (12-6) intermolecular potential.
//!
//! `U(r) = 4 ε [(σ/r)¹² − (σ/r)⁶]`, force `F = -dU/dr`.
//! Minimum at `r_min = 2^{1/6} σ`; zero crossing at `r = σ`; well depth `-ε`.
//! (Hirschfelder, Curtiss & Bird, Molecular Theory of Gases and Liquids, 1954; unverified text.)
//!
//! Terms: PH-11-001, PH-11-006

use echo_core::units::{Energy, Force, Length};

use super::{BondingResult, positive};

/// A Lennard-Jones pair potential.
///
/// Terms: PH-11-001, PH-11-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LennardJones {
    epsilon: f64,
    sigma: f64,
}

impl LennardJones {
    /// Builds the potential from well depth `epsilon` (J) and zero-crossing distance `sigma` (m).
    ///
    /// # Errors
    ///
    /// Returns [`super::BondingError::InvalidInput`] for non-positive or non-finite inputs.
    ///
    /// Terms: PH-11-006
    pub fn new(epsilon: Energy, sigma: Length) -> BondingResult<Self> {
        Ok(Self {
            epsilon: positive(epsilon.value(), "epsilon must be positive")?,
            sigma: positive(sigma.value(), "sigma must be positive")?,
        })
    }

    /// Well depth `ε`, J.
    ///
    /// Terms: PH-11-006
    #[must_use]
    pub fn epsilon(&self) -> Energy {
        Energy::new(self.epsilon)
    }

    /// Zero-crossing distance `σ`, m.
    ///
    /// Terms: PH-11-006
    #[must_use]
    pub fn sigma(&self) -> Length {
        Length::new(self.sigma)
    }

    /// Analytic minimum position `r_min = 2^{1/6} σ`, m.
    ///
    /// Terms: PH-11-006
    #[must_use]
    pub fn minimum_separation(&self) -> Length {
        Length::new(self.sigma * 2.0_f64.powf(1.0 / 6.0))
    }

    /// Potential energy `U(r)`, J.
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive or non-finite separation.
    ///
    /// Terms: PH-11-006
    pub fn potential(&self, separation: Length) -> BondingResult<Energy> {
        let r = positive(separation.value(), "separation must be positive")?;
        let s = self.sigma / r;
        let s6 = s.powi(6);
        Ok(Energy::new(4.0 * self.epsilon * (s6 * s6 - s6)))
    }

    /// Force `F = -dU/dr`, N (positive is repulsive).
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive or non-finite separation.
    ///
    /// Terms: PH-11-006
    pub fn force(&self, separation: Length) -> BondingResult<Force> {
        let r = positive(separation.value(), "separation must be positive")?;
        let s = self.sigma / r;
        let s6 = s.powi(6);
        Ok(Force::new(24.0 * self.epsilon / r * (2.0 * s6 * s6 - s6)))
    }
}
