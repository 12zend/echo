//! Hydrogen bond potential: a shifted radial Morse well modulated by a directional factor.
//!
//! `U(r, θ) = D_e (e^{-2a(r-r_e)} − 2 e^{-a(r-r_e)}) cos²θ` for `|θ| < π/2`
//! (`θ` is the deviation from a linear O–H···O arrangement), and zero beyond.
//! The well minimum is `−D_e` at `r = r_e, θ = 0`, and `U → 0` at large separation.
//! The width `a` is tied to the O···O stretch wavenumber with the same relation as a
//! Morse bond.
//!
//! Typical water hydrogen-bond energy is about 20 kJ mol⁻¹ (Jeffrey, An Introduction to
//! Hydrogen Bonding, 1997; unverified text).
//!
//! Terms: PH-11-005

use std::f64::consts::TAU;

use echo_core::units::{Dimensionless, Energy, Force, Frequency, InverseLength, Length, Mass};

use super::{BondingResult, LIGHT_SPEED, positive};

/// A directional hydrogen-bond well.
///
/// Terms: PH-11-005
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydrogenBond {
    depth: f64,
    equilibrium: f64,
    width: f64,
}

impl HydrogenBond {
    /// Builds the well from depth `D_e` (J per bond), equilibrium separation `r_e` and width `a`.
    ///
    /// # Errors
    ///
    /// Returns an error for non-positive or non-finite inputs.
    ///
    /// Terms: PH-11-005
    pub fn new(depth: Energy, equilibrium: Length, width: InverseLength) -> BondingResult<Self> {
        Ok(Self {
            depth: positive(depth.value(), "hydrogen-bond depth must be positive")?,
            equilibrium: positive(
                equilibrium.value(),
                "hydrogen-bond distance must be positive",
            )?,
            width: positive(width.value(), "hydrogen-bond width must be positive")?,
        })
    }

    /// Builds the well whose small-amplitude O···O stretch matches `wavenumber`.
    ///
    /// # Errors
    ///
    /// Returns an error for non-positive or non-finite inputs.
    ///
    /// Terms: PH-11-005
    pub fn from_spectroscopy(
        depth: Energy,
        equilibrium: Length,
        wavenumber: InverseLength,
        reduced_mass: Mass,
    ) -> BondingResult<Self> {
        let d = positive(depth.value(), "hydrogen-bond depth must be positive")?;
        let re = positive(
            equilibrium.value(),
            "hydrogen-bond distance must be positive",
        )?;
        let nu = positive(wavenumber.value(), "wavenumber must be positive")?;
        let mu = positive(reduced_mass.value(), "reduced mass must be positive")?;
        let omega = TAU * LIGHT_SPEED * nu;
        let a = omega * (mu / (2.0 * d)).sqrt();
        Self::new(Energy::new(d), Length::new(re), InverseLength::new(a))
    }

    /// Depth at linear orientation, J per bond.
    ///
    /// Terms: PH-11-005
    #[must_use]
    pub fn depth(&self) -> Energy {
        Energy::new(self.depth)
    }

    /// Equilibrium O···O separation, m.
    ///
    /// Terms: PH-11-005
    #[must_use]
    pub fn equilibrium(&self) -> Length {
        Length::new(self.equilibrium)
    }

    /// Width `a`, m⁻¹.
    ///
    /// Terms: PH-11-005
    #[must_use]
    pub fn width(&self) -> InverseLength {
        InverseLength::new(self.width)
    }

    /// Directional factor `cos²θ` for a deviation `θ` from linear, clamped to zero at ≥ 90°.
    ///
    /// `angle` is in radians stored in a dimensionless quantity.
    ///
    /// # Errors
    ///
    /// Returns an error for a non-finite angle.
    ///
    /// Terms: PH-11-005
    pub fn orientation_factor(angle: Dimensionless) -> BondingResult<f64> {
        let theta = angle.value();
        if !theta.is_finite() {
            return Err(super::BondingError::InvalidInput("angle must be finite"));
        }
        if theta.abs() >= std::f64::consts::FRAC_PI_2 {
            return Ok(0.0);
        }
        let c = theta.cos();
        Ok(c * c)
    }

    /// Potential energy `U(r, θ)`, J per bond (negative at the well minimum).
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive separation or non-finite angle.
    ///
    /// Terms: PH-11-005
    pub fn potential(&self, separation: Length, angle: Dimensionless) -> BondingResult<Energy> {
        let r = positive(separation.value(), "separation must be positive")?;
        let factor = Self::orientation_factor(angle)?;
        let u = (-self.width * (r - self.equilibrium)).exp();
        Ok(Energy::new(self.depth * (u * u - 2.0 * u) * factor))
    }

    /// Radial force `F_r = -∂U/∂r`, N (positive is repulsive).
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive separation or non-finite angle.
    ///
    /// Terms: PH-11-005
    pub fn radial_force(&self, separation: Length, angle: Dimensionless) -> BondingResult<Force> {
        let r = positive(separation.value(), "separation must be positive")?;
        let factor = Self::orientation_factor(angle)?;
        let u = (-self.width * (r - self.equilibrium)).exp();
        Ok(Force::new(
            2.0 * self.width * self.depth * u * (u - 1.0) * factor,
        ))
    }

    /// Small-amplitude angular frequency at linear orientation, rad s⁻¹.
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive or non-finite reduced mass.
    ///
    /// Terms: PH-11-005
    pub fn angular_frequency(&self, reduced_mass: Mass) -> BondingResult<Frequency> {
        let mu = positive(reduced_mass.value(), "reduced mass must be positive")?;
        Ok(Frequency::new(self.width * (2.0 * self.depth / mu).sqrt()))
    }
}
