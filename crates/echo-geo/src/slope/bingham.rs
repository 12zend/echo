//! Uniform Bingham flow down an incline, a one-dimensional debris flow (card PH-13-017, tier T1).
//!
//! A layer of depth `h` flows down a plane of angle `θ`. The shear stress at height `y` above the
//! bed is `τ(y) = ρ g sin θ (h − y)`. The Bingham fluid has the yield stress `τ_y` and the plastic
//! viscosity `μ`, with `τ = τ_y + μ du/dy` above the yield.
//!
//! - The yield depth (the thickness of the plug that does not shear) is `h_y = τ_y / (ρ g sin θ)`.
//! - With `h_s = h − h_y`, the shear zone is `0 ≤ y ≤ h_s`, and the velocity there is
//!   `u(y) = (ρ g sin θ / μ) (h_s y − y²/2)`.
//! - The plug `h_s ≤ y ≤ h` moves at the constant velocity `u_p = (ρ g sin θ / μ) h_s² / 2`.
//! - If `h ≤ h_y` the layer does not move.
//! - The flux per unit width is `q = (ρ g sin θ / μ)(h_s³/3 + h_s² h_y / 2)`.
//!
//! The derivation is the momentum balance on the layer and the Bingham rheology, the card's T1
//! model. Unverified: no literature source for the Bingham parameters was opened for this
//! implementation (the card cites Iverson 1997, not checked).
//!
//! Terms: PH-13-017

use echo_core::units::{Acceleration, Density, Length, Pressure, Velocity};

use super::{AreaPerTime, DynamicViscosity, SlopeError, check_non_negative, check_positive};

/// A uniform Bingham layer on a plane.
///
/// Terms: PH-13-017
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinghamFlow {
    /// Density `ρ` of the mixture (kg m⁻³).
    pub density: Density,
    /// Gravitational acceleration `g`.
    pub gravity: Acceleration,
    /// Slope angle `θ` (rad), in `(0, π/2)`.
    pub slope_angle: f64,
    /// Yield stress `τ_y` (Pa), not negative.
    pub yield_stress: Pressure,
    /// Plastic viscosity `μ` (Pa s), positive.
    pub viscosity: DynamicViscosity,
}

impl BinghamFlow {
    /// Creates the flow after checking the parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when the density, gravity or viscosity is not positive, the yield
    /// stress is negative, or the angle is outside `(0, π/2)`.
    ///
    /// Terms: PH-13-017
    pub fn new(
        density: Density,
        gravity: Acceleration,
        slope_angle: f64,
        yield_stress: Pressure,
        viscosity: DynamicViscosity,
    ) -> Result<Self, SlopeError> {
        check_positive("density", density.value())?;
        check_positive("gravity", gravity.value())?;
        check_positive("viscosity", viscosity.value())?;
        check_non_negative("yield stress", yield_stress.value())?;
        if !(slope_angle > 0.0 && slope_angle < std::f64::consts::FRAC_PI_2) {
            return Err(SlopeError("slope angle must be in (0, pi/2)".into()));
        }
        Ok(Self {
            density,
            gravity,
            slope_angle,
            yield_stress,
            viscosity,
        })
    }

    /// Driving stress gradient `ρ g sin θ` (Pa m⁻¹).
    fn driving(&self) -> f64 {
        self.density.value() * self.gravity.value() * self.slope_angle.sin()
    }

    /// Thickness of the plug `h_y = τ_y / (ρ g sin θ)`, the depth below which the layer stops.
    ///
    /// Terms: PH-13-017
    pub fn yield_depth(&self) -> Length {
        Length::new(self.yield_stress.value() / self.driving())
    }

    /// Velocity at height `height` above the bed in a layer of depth `depth` (zero when the layer
    /// is at or below the yield depth).
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when the height is outside `[0, depth]` or the depth is negative.
    ///
    /// Terms: PH-13-017
    pub fn velocity(&self, depth: Length, height: Length) -> Result<Velocity, SlopeError> {
        let (h, y) = (depth.value(), height.value());
        if !(h.is_finite() && h >= 0.0) {
            return Err(SlopeError("depth must be finite and not negative".into()));
        }
        if !(0.0..=h).contains(&y) {
            return Err(SlopeError("height must lie in [0, depth]".into()));
        }
        let h_y = self.yield_depth().value();
        if h <= h_y {
            return Ok(Velocity::new(0.0));
        }
        let h_s = h - h_y;
        let k = self.driving() / self.viscosity.value();
        let u = if y <= h_s {
            k * (h_s * y - y * y / 2.0)
        } else {
            k * h_s * h_s / 2.0
        };
        Ok(Velocity::new(u))
    }

    /// Flux per unit width `q = ∫₀ʰ u dy` of the layer.
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when the depth is negative.
    ///
    /// Terms: PH-13-017
    pub fn flux_per_width(&self, depth: Length) -> Result<AreaPerTime, SlopeError> {
        let h = depth.value();
        if !(h.is_finite() && h >= 0.0) {
            return Err(SlopeError("depth must be finite and not negative".into()));
        }
        let h_y = self.yield_depth().value();
        if h <= h_y {
            return Ok(AreaPerTime::new(0.0));
        }
        let h_s = h - h_y;
        let k = self.driving() / self.viscosity.value();
        Ok(AreaPerTime::new(
            k * (h_s.powi(3) / 3.0 + h_s * h_s * h_y / 2.0),
        ))
    }
}
