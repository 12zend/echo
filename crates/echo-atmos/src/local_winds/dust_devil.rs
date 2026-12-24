//! Rankine vortex model of a dust devil (PH-09-052, T1).
//!
//! Tangential velocity `v_theta(r) = Gamma r / (2 pi R^2)` for `r <= R` and
//! `Gamma / (2 pi r)` outside, where `v_R = Gamma / (2 pi R)`. Cyclostrophic balance
//! `dp/dr = rho v_theta^2 / r` gives the pressure deficit relative to the far field:
//!
//! - `Delta p(r) = rho v_R^2 (1 - (r/R)^2 / 2)` for `r <= R`
//! - `Delta p(r) = rho v_R^2 (R/r)^2 / 2` for `r > R`
//!
//! so the centre deficit is `rho v_R^2` (card PH-09-052; derived check in the card).

use std::f64::consts::PI;

use echo_core::units::{Density, Length, Pressure, Velocity};

use super::{Circulation, LocalWindError, non_negative, positive};

/// Rankine vortex with circulation, core radius and air density.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RankineVortex {
    /// Circulation `Gamma`, m^2 s^-1 (signed: positive counterclockwise).
    pub circulation: Circulation,
    /// Core radius `R`, m.
    pub core_radius: Length,
    /// Air density, kg m^-3.
    pub density: Density,
}

impl RankineVortex {
    /// Checks that the vortex parameters are in range.
    ///
    /// Terms: PH-09-052
    pub fn validate(&self) -> Result<(), LocalWindError> {
        let _ = super::finite("circulation", self.circulation.value())?;
        positive("core radius", self.core_radius.value())?;
        positive("air density", self.density.value())?;
        Ok(())
    }

    /// Peak tangential velocity at the core radius `v_R = Gamma / (2 pi R)`, m s^-1.
    ///
    /// Terms: PH-09-052
    pub fn peak_velocity(&self) -> Result<Velocity, LocalWindError> {
        self.validate()?;
        Ok(Velocity::new(
            self.circulation.value() / (2.0 * PI * self.core_radius.value()),
        ))
    }

    /// Tangential velocity at radius `r`, m s^-1 (positive counterclockwise for Gamma > 0).
    ///
    /// Terms: PH-09-052
    pub fn tangential_velocity(&self, radius: Length) -> Result<Velocity, LocalWindError> {
        self.validate()?;
        let r = non_negative("radius", radius.value())?;
        let big_r = self.core_radius.value();
        let gamma = self.circulation.value();
        if r <= big_r {
            Ok(Velocity::new(gamma * r / (2.0 * PI * big_r * big_r)))
        } else {
            Ok(Velocity::new(gamma / (2.0 * PI * r)))
        }
    }

    /// Pressure deficit relative to the far field `p_inf - p(r)`, Pa.
    ///
    /// Terms: PH-09-052
    pub fn pressure_deficit(&self, radius: Length) -> Result<Pressure, LocalWindError> {
        self.validate()?;
        let r = non_negative("radius", radius.value())?;
        let big_r = self.core_radius.value();
        let v_r = self.circulation.value() / (2.0 * PI * big_r);
        let rho = self.density.value();
        let value = if r <= big_r {
            rho * v_r * v_r * (1.0 - 0.5 * (r / big_r) * (r / big_r))
        } else {
            0.5 * rho * v_r * v_r * (big_r / r) * (big_r / r)
        };
        Ok(Pressure::new(value))
    }
}

/// Dust column concentration proxy as a function of radius and height, kg m^-3.
///
/// A compact visual model: dust is lifted in the core and decays with height and radius.
/// `base_concentration` is in kg m^-3; `column_height` in m.
///
/// Terms: PH-09-052
pub fn dust_concentration(
    vortex: &RankineVortex,
    radius: Length,
    height: Length,
    base_concentration: f64,
    column_height: Length,
) -> Result<f64, LocalWindError> {
    let r = non_negative("radius", radius.value())?;
    let z = non_negative("height", height.value())?;
    let base = non_negative("base concentration", base_concentration)?;
    let h = positive("column height", column_height.value())?;
    vortex.validate()?;
    let big_r = vortex.core_radius.value();
    let radial = (-0.5 * (r / (1.5 * big_r)).powi(2)).exp();
    let vertical = (-z / h).exp();
    Ok(base * radial * vertical)
}
