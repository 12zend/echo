//! One-step Arrhenius reaction in nondimensional form, and its large-Zeldovich-number limit.
//!
//! Nondimensional model (constant density, unity Lewis number, fuel `Y = 1 − θ`):
//!
//! ```text
//! θ'' − S θ' + ω(θ) = 0,      ω(θ) = A (1 − θ) exp(β (θ − 1))
//! ```
//!
//! `θ` is the reduced temperature (0 unburned, 1 burned), `S` the flame speed in units of
//! the reference speed, `β` the Zeldovich number (a nondimensional activation energy) and
//! `A` the prefactor. The planar flame is a heteroclinic orbit from `θ = 0` at `x = −∞`
//! to `θ = 1` at `x = +∞`.
//!
//! Zeldovich–Frank-Kamenetskii (ZFK) limit: multiplying the equation by `θ'` and
//! integrating over the flame gives `S² = 2 ∫₀¹ ω(θ) dθ` at leading order in `1/β`
//! (the reaction is confined to a layer `1 − θ ~ 1/β`). With the exponential integral
//! `∫₀¹ A s e^{−β s} ds ≈ A/β²`, the ZFK flame speed is `S_ZFK = √(2A) / β`.
//! Derivation: Zeldovich & Frank-Kamenetskii (1938); Williams, *Combustion Theory* (2nd ed.),
//! §5. The text of the book is not checked in this run (unverified).
//!
//! Terms: PH-12-002

use super::PremixedError;

/// One-step Arrhenius reaction in nondimensional form.
///
/// Terms: PH-12-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OneStepReaction {
    /// Zeldovich number β (dimensionless, positive).
    beta: f64,
    /// Prefactor A (dimensionless, positive).
    prefactor: f64,
}

impl OneStepReaction {
    /// Creates a reaction. Both `beta` and `prefactor` must be finite and positive.
    ///
    /// Terms: PH-12-002
    pub fn new(beta: f64, prefactor: f64) -> Result<Self, PremixedError> {
        if !(beta.is_finite() && beta > 0.0) {
            return Err(PremixedError::InvalidParameter(
                "beta must be finite and positive",
            ));
        }
        if !(prefactor.is_finite() && prefactor > 0.0) {
            return Err(PremixedError::InvalidParameter(
                "prefactor must be finite and positive",
            ));
        }
        Ok(Self { beta, prefactor })
    }

    /// Reaction with `A = β² / 2`, so that the ZFK flame speed is exactly 1 for every β.
    ///
    /// Terms: PH-12-002
    pub fn with_unit_zfk_speed(beta: f64) -> Result<Self, PremixedError> {
        Self::new(beta, 0.5 * beta * beta)
    }

    /// Zeldovich number β.
    ///
    /// Terms: PH-12-002
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Prefactor A.
    ///
    /// Terms: PH-12-002
    pub fn prefactor(&self) -> f64 {
        self.prefactor
    }

    /// Reaction rate `ω(θ) = A (1 − θ) exp(β (θ − 1))`.
    ///
    /// Terms: PH-12-002
    pub fn rate(&self, theta: f64) -> f64 {
        self.prefactor * (1.0 - theta) * (self.beta * (theta - 1.0)).exp()
    }

    /// Derivative `dω/dθ = A e^{β(θ−1)} (β (1 − θ) − 1)`.
    ///
    /// Terms: PH-12-002
    pub fn rate_derivative(&self, theta: f64) -> f64 {
        self.prefactor * (self.beta * (theta - 1.0)).exp() * (self.beta * (1.0 - theta) - 1.0)
    }

    /// ZFK flame speed `√(2A) / β` (leading order in `1/β`, nondimensional).
    ///
    /// Terms: PH-12-002
    pub fn zfk_speed(&self) -> f64 {
        (2.0 * self.prefactor).sqrt() / self.beta
    }
}
