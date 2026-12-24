//! Terzaghi one-dimensional consolidation, series solution (card PH-13-028, ground settlement).
//!
//! A saturated clay layer of thickness `H` is loaded by a uniform stress increase `Δσ`. Water
//! drains through one face (the drainage length is `H_dr`), and the excess pore pressure `u` obeys
//! the diffusion equation `∂u/∂t = c_v ∂²u/∂z²`. With the time factor `T = c_v t / H_dr²`, the
//! average degree of consolidation is
//!
//! `U(T) = 1 − Σ_{m≥0} (2 / M_m²) exp(−M_m² T)`, with `M_m = (2m + 1) π / 2`,
//!
//! and the settlement is `s(t) = m_v Δσ H U(T)`, where `m_v` is the coefficient of volume
//! compressibility.
//!
//! Source: Terzaghi, K. (1943), *Theoretical Soil Mechanics*. Unverified: the text was not opened
//! for this implementation. The series is the standard solution of the boundary problem with a
//! free-draining face and an impermeable base.
//!
//! Terms: PH-13-028

use echo_core::units::{Dimensionless, Length, Pressure, Time};

use super::{AreaPerTime, Compressibility, SlopeError, check_positive};

/// Largest number of series terms summed. The sum stops earlier once a term is negligible.
const MAX_TERMS: usize = 1_000_000;

/// Average degree of consolidation `U(T)` at time factor `T`, from the series.
///
/// # Errors
///
/// Returns [`SlopeError`] when the time factor is negative or not finite.
///
/// Terms: PH-13-028
pub fn average_degree(time_factor: f64) -> Result<Dimensionless, SlopeError> {
    if !(time_factor.is_finite() && time_factor >= 0.0) {
        return Err(SlopeError(
            "time factor must be finite and not negative".into(),
        ));
    }
    if time_factor == 0.0 {
        return Ok(Dimensionless::new(0.0));
    }
    let mut tail = 0.0;
    for m in 0..MAX_TERMS {
        let big_m = (2 * m + 1) as f64 * std::f64::consts::FRAC_PI_2;
        let term = 2.0 / (big_m * big_m) * (-big_m * big_m * time_factor).exp();
        tail += term;
        if term < 1e-18 && m > 0 {
            break;
        }
    }
    Ok(Dimensionless::new(1.0 - tail))
}

/// A single-drainage Terzaghi layer.
///
/// Terms: PH-13-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Consolidation {
    /// Coefficient of consolidation `c_v` (m² s⁻¹).
    pub coefficient: AreaPerTime,
    /// Drainage length `H_dr` (m), the distance the water travels to a free face.
    pub drainage_length: Length,
}

impl Consolidation {
    /// Creates the layer after checking that the coefficient and the drainage length are positive.
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when either value is not positive.
    ///
    /// Terms: PH-13-028
    pub fn new(coefficient: AreaPerTime, drainage_length: Length) -> Result<Self, SlopeError> {
        check_positive("coefficient of consolidation", coefficient.value())?;
        check_positive("drainage length", drainage_length.value())?;
        Ok(Self {
            coefficient,
            drainage_length,
        })
    }

    /// Time factor `T = c_v t / H_dr²`.
    ///
    /// Terms: PH-13-028
    pub fn time_factor(&self, t: Time) -> Dimensionless {
        let h = self.drainage_length.value();
        Dimensionless::new(self.coefficient.value() * t.value() / (h * h))
    }

    /// Average degree of consolidation `U` at time `t`.
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when the time is negative.
    ///
    /// Terms: PH-13-028
    pub fn degree_at(&self, t: Time) -> Result<Dimensionless, SlopeError> {
        if !(t.value().is_finite() && t.value() >= 0.0) {
            return Err(SlopeError("time must be finite and not negative".into()));
        }
        average_degree(self.time_factor(t).value())
    }

    /// Settlement `s(t) = m_v Δσ H U(T)` of a layer of thickness `thickness` loaded by `stress`.
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when the thickness, stress or compressibility is not positive, or the
    /// time is negative.
    ///
    /// Terms: PH-13-028
    pub fn settlement(
        &self,
        thickness: Length,
        stress: Pressure,
        compressibility: Compressibility,
        t: Time,
    ) -> Result<Length, SlopeError> {
        check_positive("layer thickness", thickness.value())?;
        check_positive("stress increase", stress.value())?;
        check_positive("compressibility", compressibility.value())?;
        let u = self.degree_at(t)?.value();
        Ok(Length::new(
            compressibility.value() * stress.value() * thickness.value() * u,
        ))
    }
}
