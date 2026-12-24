//! Morse potential for covalent bonds.
//!
//! `U(r) = D_e (1 - exp(-a (r - r_e)))²`, with force `F = -dU/dr` (positive repulsive).
//! The width `a` follows from the small-amplitude vibrational frequency:
//! `ω = a sqrt(2 D_e / μ)` (Morse 1929, Phys. Rev. 34, 57; unverified text).
//!
//! Terms: PH-11-001, PH-11-002

use std::f64::consts::TAU;

use echo_core::units::{Energy, Force, Frequency, InverseLength, Length, Mass};

use super::{BondingResult, LIGHT_SPEED, positive};

/// A diatomic Morse bond.
///
/// Terms: PH-11-001, PH-11-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MorseBond {
    depth: f64,
    equilibrium: f64,
    width: f64,
}

impl MorseBond {
    /// Builds a Morse bond from well depth `D_e`, equilibrium separation `r_e` and width `a`.
    ///
    /// # Errors
    ///
    /// Returns [`super::BondingError::InvalidInput`] for non-positive or non-finite inputs.
    ///
    /// Terms: PH-11-002
    pub fn new(depth: Energy, equilibrium: Length, width: InverseLength) -> BondingResult<Self> {
        Ok(Self {
            depth: positive(depth.value(), "Morse depth must be positive")?,
            equilibrium: positive(equilibrium.value(), "Morse equilibrium must be positive")?,
            width: positive(width.value(), "Morse width must be positive")?,
        })
    }

    /// Builds a Morse bond whose small-amplitude frequency matches `wavenumber` (m⁻¹).
    ///
    /// The relation is `a = 2π c ν̃ sqrt(μ / (2 D_e))`, where `μ` is the reduced mass.
    ///
    /// # Errors
    ///
    /// Returns an error for non-positive or non-finite inputs.
    ///
    /// Terms: PH-11-002
    pub fn from_spectroscopy(
        depth: Energy,
        equilibrium: Length,
        wavenumber: InverseLength,
        reduced_mass: Mass,
    ) -> BondingResult<Self> {
        let d = positive(depth.value(), "Morse depth must be positive")?;
        let re = positive(equilibrium.value(), "Morse equilibrium must be positive")?;
        let nu = positive(wavenumber.value(), "wavenumber must be positive")?;
        let mu = positive(reduced_mass.value(), "reduced mass must be positive")?;
        let omega = TAU * LIGHT_SPEED * nu;
        let a = omega * (mu / (2.0 * d)).sqrt();
        Self::new(Energy::new(d), Length::new(re), InverseLength::new(a))
    }

    /// Well depth `D_e`, J (positive).
    ///
    /// Terms: PH-11-002
    #[must_use]
    pub fn depth(&self) -> Energy {
        Energy::new(self.depth)
    }

    /// Equilibrium separation `r_e`, m.
    ///
    /// Terms: PH-11-002
    #[must_use]
    pub fn equilibrium(&self) -> Length {
        Length::new(self.equilibrium)
    }

    /// Width `a`, m⁻¹.
    ///
    /// Terms: PH-11-002
    #[must_use]
    pub fn width(&self) -> InverseLength {
        InverseLength::new(self.width)
    }

    /// Potential energy `U(r)`, J per bond.
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive or non-finite separation.
    ///
    /// Terms: PH-11-002
    pub fn potential(&self, separation: Length) -> BondingResult<Energy> {
        let r = positive(separation.value(), "separation must be positive")?;
        let x = 1.0 - (-self.width * (r - self.equilibrium)).exp();
        Ok(Energy::new(self.depth * x * x))
    }

    /// Force `F = -dU/dr`, N (positive is repulsive).
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive or non-finite separation.
    ///
    /// Terms: PH-11-002
    pub fn force(&self, separation: Length) -> BondingResult<Force> {
        let r = positive(separation.value(), "separation must be positive")?;
        let e = (-self.width * (r - self.equilibrium)).exp();
        Ok(Force::new(-2.0 * self.depth * self.width * (1.0 - e) * e))
    }

    /// Small-amplitude angular frequency `ω = a sqrt(2 D_e / μ)`, rad s⁻¹.
    ///
    /// Stored as [`Frequency`] with the value in rad s⁻¹ (rad is dimensionless).
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive or non-finite reduced mass.
    ///
    /// Terms: PH-11-002
    pub fn angular_frequency(&self, reduced_mass: Mass) -> BondingResult<Frequency> {
        let mu = positive(reduced_mass.value(), "reduced mass must be positive")?;
        Ok(Frequency::new(self.width * (2.0 * self.depth / mu).sqrt()))
    }
}
