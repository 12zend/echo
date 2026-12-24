//! Factor of safety of an infinite slope (card PH-13-016, tier T1).
//!
//! The slip surface is a plane parallel to the ground at the depth `z`. With the slope angle `β`,
//! the effective cohesion `c'`, the effective friction angle `φ'`, the unit weight `γ` and the pore
//! pressure `u` on the slip plane:
//!
//! `FS = [c' + (γ z cos²β − u) tan φ'] / (γ z sin β cos β)`
//!
//! Source: Taylor, D. W. (1948), *Fundamentals of Soil Mechanics*. Unverified: the text was not
//! opened for this implementation. The formula is the force balance on the plane.
//!
//! Sign convention: `β > 0` is a downslope gradient, `u ≥ 0` is the pore pressure (positive in the
//! direction of the water pressure). `FS > 1` is stable and `FS < 1` is unstable.
//!
//! Terms: PH-13-016

use echo_core::units::{Dimensionless, Length, Pressure};

use super::{SlopeError, UnitWeight, check_non_negative, check_positive};

/// Soil strength and unit weight of an infinite slope.
///
/// Terms: PH-13-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InfiniteSlope {
    /// Effective cohesion `c'` (Pa). Zero for a cohesionless sand.
    pub cohesion: Pressure,
    /// Effective friction angle `φ'` (rad), in `[0, π/2)`.
    pub friction_angle: f64,
    /// Unit weight `γ` of the moist or saturated soil (N m⁻³).
    pub unit_weight: UnitWeight,
}

impl InfiniteSlope {
    /// Creates the strength model after checking its range.
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when the cohesion is negative, the friction angle is outside
    /// `[0, π/2)`, or the unit weight is not positive.
    ///
    /// Terms: PH-13-016
    pub fn new(
        cohesion: Pressure,
        friction_angle: f64,
        unit_weight: UnitWeight,
    ) -> Result<Self, SlopeError> {
        check_non_negative("cohesion", cohesion.value())?;
        if !(0.0..std::f64::consts::FRAC_PI_2).contains(&friction_angle) {
            return Err(SlopeError("friction angle must be in [0, pi/2)".into()));
        }
        check_positive("unit weight", unit_weight.value())?;
        Ok(Self {
            cohesion,
            friction_angle,
            unit_weight,
        })
    }

    /// Factor of safety of the plane at depth `depth` in a slope of angle `slope_angle` with pore
    /// pressure `pore_pressure` on the slip plane.
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when the slope angle is not in `(0, π/2)`, the depth is not positive,
    /// or the pore pressure is negative.
    ///
    /// Terms: PH-13-016
    pub fn factor_of_safety(
        &self,
        slope_angle: f64,
        depth: Length,
        pore_pressure: Pressure,
    ) -> Result<Dimensionless, SlopeError> {
        if !(slope_angle > 0.0 && slope_angle < std::f64::consts::FRAC_PI_2) {
            return Err(SlopeError("slope angle must be in (0, pi/2)".into()));
        }
        check_positive("depth", depth.value())?;
        check_non_negative("pore pressure", pore_pressure.value())?;
        let gamma = self.unit_weight.value();
        let z = depth.value();
        let (sin_b, cos_b) = slope_angle.sin_cos();
        let numerator = self.cohesion.value()
            + (gamma * z * cos_b * cos_b - pore_pressure.value()) * self.friction_angle.tan();
        let denominator = gamma * z * sin_b * cos_b;
        Ok(Dimensionless::new(numerator / denominator))
    }
}
