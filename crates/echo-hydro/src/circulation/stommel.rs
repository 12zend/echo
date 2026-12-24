//! Stommel (1948) wind-driven gyre in a rectangular basin, wide-basin limit (PH-10-002 T1,
//! PH-10-001).
//!
//! Vorticity balance with linear bottom friction `r` (Stommel, 1948, *Trans. AGU* 29,
//! 202–208; the text is unverified here):
//!
//! `beta psi_x = F(x, y) - r nabla^2 psi`, with `F = curl(tau) / rho_0`, and
//! `u = -psi_y`, `v = psi_x`.
//!
//! For the wind curl `F = F0 sin(pi y / L)` on the basin `0 <= x, y <= L`, the solution with
//! `psi = 0` on the eastern and western walls is the sum of the Sverdrup interior and a
//! western boundary layer of width `delta = r / beta`:
//!
//! `psi(x, y) = (F0 / beta) sin(pi y / L) [ (x - L) + L exp(-x / delta) ]`.
//!
//! The solution neglects `d^2 psi / dy^2` and the meridional boundary layers. The
//! neglected term is smaller by `(pi delta / L)^2`, so the closed form is accurate for
//! `delta / L` small. [`StommelGyre::new`] rejects `delta > 0.2 L`. This limit is the
//! working choice of this module, not a physical constant.
//!
//! Terms: PH-10-002, PH-10-001

use core::f64::consts::PI;

use echo_core::units::{Acceleration, Frequency, Length, Velocity};

use super::{Beta, CirculationError, require_positive};
use crate::shallow_water::UnitDischarge;

/// Largest ratio `delta / L` for which the wide-basin closed form is used.
const MAX_BOUNDARY_LAYER_RATIO: f64 = 0.2;

/// Stommel gyre with `F = F0 sin(pi y / L)` on a square basin of side `L`.
///
/// Terms: PH-10-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StommelGyre {
    length: f64,
    beta: f64,
    friction: f64,
    curl_over_rho: f64,
}

impl StommelGyre {
    /// Creates the gyre from the basin side `length`, `beta`, the friction rate `friction`
    /// (`r`, in `s^-1`), and the amplitude `curl_over_rho` (`F0 = curl(tau) / rho_0`, in
    /// `m s^-2`).
    ///
    /// Returns [`CirculationError::OutOfRange`] when `delta = r / beta` exceeds
    /// `0.2 L`.
    ///
    /// Terms: PH-10-002
    pub fn new(
        length: Length<f64>,
        beta: Beta<f64>,
        friction: Frequency<f64>,
        curl_over_rho: Acceleration<f64>,
    ) -> Result<Self, CirculationError> {
        require_positive(length.value())?;
        require_positive(beta.value())?;
        require_positive(friction.value())?;
        let gyre = Self {
            length: length.value(),
            beta: beta.value(),
            friction: friction.value(),
            curl_over_rho: curl_over_rho.value(),
        };
        if gyre.boundary_layer_width_m() > MAX_BOUNDARY_LAYER_RATIO * gyre.length {
            return Err(CirculationError::OutOfRange);
        }
        Ok(gyre)
    }

    /// Western boundary-layer width `delta = r / beta`.
    ///
    /// Terms: PH-10-002
    pub fn boundary_layer_width(&self) -> Length<f64> {
        Length::new(self.boundary_layer_width_m())
    }

    fn boundary_layer_width_m(&self) -> f64 {
        self.friction / self.beta
    }

    /// Streamfunction `psi(x, y)`, with `x` and `y` in `[0, L]`.
    ///
    /// Terms: PH-10-002
    pub fn streamfunction(&self, x: Length<f64>, y: Length<f64>) -> UnitDischarge<f64> {
        let (x, y) = (x.value(), y.value());
        let delta = self.boundary_layer_width_m();
        let amp = self.curl_over_rho / self.beta;
        let shape = (x - self.length) + self.length * (-x / delta).exp();
        UnitDischarge::new(amp * (PI * y / self.length).sin() * shape)
    }

    /// Meridional velocity `v = psi_x` at `(x, y)`.
    ///
    /// Terms: PH-10-002
    pub fn meridional_velocity(&self, x: Length<f64>, y: Length<f64>) -> Velocity<f64> {
        let (x, y) = (x.value(), y.value());
        let delta = self.boundary_layer_width_m();
        let amp = self.curl_over_rho / self.beta;
        let factor = 1.0 - (self.length / delta) * (-x / delta).exp();
        Velocity::new(amp * (PI * y / self.length).sin() * factor)
    }
}
