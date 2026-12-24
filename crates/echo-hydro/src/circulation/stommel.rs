//! Stommel (1948) wind-driven gyre, exact separable solution (PH-10-002 T1, PH-10-001).
//!
//! Barotropic vorticity balance with linear bottom friction `r` (Stommel, 1948,
//! *Trans. AGU* 29, 202–208; the text is unverified here), written with the volume
//! streamfunction `psi` (`V = psi_x`, `U = -psi_y`, per unit width):
//!
//! `beta psi_x = F(x, y) - r nabla^2 psi`, with `F = curl(tau) / rho_0` (units `m s^-2`).
//!
//! For the sinusoidal forcing `F = F0 sin(k y)`, `k = pi / L`, on the square basin
//! `0 <= x, y <= L`, write `psi = G(x) sin(k y)`. Then `G` satisfies the linear ODE
//! `r G'' + beta G' - r k^2 G = F0`, with `G(0) = G(L) = 0`. The solution is
//!
//! `G(x) = -F0 / (r k^2) + A exp(m_+ x) + B exp(m_- x)`,
//!
//! with `m_{+-} = (-beta +- sqrt(beta^2 + 4 r^2 k^2)) / (2 r)`. The root `m_+` is small,
//! and `m_-` is close to `-beta / r`, so the western boundary layer has width
//! `delta = r / beta`. The solution is exact for the basin, including the meridional
//! friction term `r psi_yy`. The interior limit `r -> 0` is the Sverdrup balance
//! `psi = (F0 / beta) (x - L) sin(k y)`.
//!
//! Terms: PH-10-002, PH-10-001

use echo_core::units::{Acceleration, Frequency, Length};

use super::{Beta, CirculationError, VolumeFlux, require_positive};
use crate::shallow_water::UnitDischarge;

/// Stommel gyre with `F = F0 sin(pi y / L)` on a square basin of side `L`.
///
/// Terms: PH-10-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StommelGyre {
    k: f64,
    beta: f64,
    friction: f64,
    f0: f64,
    /// Smaller-magnitude root `m_+` (small and positive).
    m_plus: f64,
    /// Large-magnitude root `m_-` (negative, close to `-beta / r`).
    m_minus: f64,
    /// Coefficient `A` of `exp(m_+ x)`.
    a: f64,
    /// Coefficient `B` of `exp(m_- x)`.
    b: f64,
}

impl StommelGyre {
    /// Creates the gyre from the basin side `length`, `beta`, the friction rate `friction`
    /// (`r`, in `s^-1`), and the amplitude `curl_over_rho` (`F0 = curl(tau) / rho_0`, in
    /// `m s^-2`).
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
        let (l, beta, r, f0) = (
            length.value(),
            beta.value(),
            friction.value(),
            curl_over_rho.value(),
        );
        let k = std::f64::consts::PI / l;
        let disc = (beta * beta + 4.0 * r * r * k * k).sqrt();
        // m_+ m_- = -k^2 is used to avoid cancellation for small r.
        let m_plus = 2.0 * r * k * k / (beta + disc);
        let m_minus = -(beta + disc) / (2.0 * r);
        let particular = -f0 / (r * k * k);
        // G(0) = 0 and G(L) = 0 for G = G_p + A e^{m+ x} + B e^{m- x}.
        let s = -particular;
        let e_plus = (m_plus * l).exp();
        let e_minus = (m_minus * l).exp();
        let b = s * (1.0 - e_plus) / (e_minus - e_plus);
        let a = s - b;
        Ok(Self {
            k,
            beta,
            friction: r,
            f0,
            m_plus,
            m_minus,
            a,
            b,
        })
    }

    /// Western boundary-layer width `delta = r / beta`.
    ///
    /// Terms: PH-10-002
    pub fn boundary_layer_width(&self) -> Length<f64> {
        Length::new(self.friction / self.beta)
    }

    /// The e-folding width `-1 / m_-` of the boundary layer, which tends to `delta` when
    /// `k delta << 1`.
    ///
    /// Terms: PH-10-002
    pub fn boundary_layer_decay_length(&self) -> Length<f64> {
        Length::new(-1.0 / self.m_minus)
    }

    /// Zonal profile `G(x)` of the streamfunction.
    fn g(&self, x: f64) -> f64 {
        -self.f0 / (self.friction * self.k * self.k)
            + self.a * (self.m_plus * x).exp()
            + self.b * (self.m_minus * x).exp()
    }

    /// Zonal derivative `G'(x)` (the meridional transport profile).
    fn g_prime(&self, x: f64) -> f64 {
        self.a * self.m_plus * (self.m_plus * x).exp()
            + self.b * self.m_minus * (self.m_minus * x).exp()
    }

    /// Volume streamfunction `psi(x, y) = G(x) sin(k y)`, with `x` and `y` in `[0, L]`.
    ///
    /// Terms: PH-10-002
    pub fn streamfunction(&self, x: Length<f64>, y: Length<f64>) -> VolumeFlux<f64> {
        VolumeFlux::new(self.g(x.value()) * (self.k * y.value()).sin())
    }

    /// Meridional transport per unit width `V = psi_x` at `(x, y)`.
    ///
    /// Terms: PH-10-002
    pub fn meridional_transport(&self, x: Length<f64>, y: Length<f64>) -> UnitDischarge<f64> {
        UnitDischarge::new(self.g_prime(x.value()) * (self.k * y.value()).sin())
    }

    /// Sverdrup interior meridional transport `V_I = (F0 / beta) sin(k y)` per unit width,
    /// the `r -> 0` limit of [`StommelGyre::meridional_transport`] away from the western
    /// layer.
    ///
    /// Terms: PH-10-002
    pub fn sverdrup_interior_transport(&self, y: Length<f64>) -> UnitDischarge<f64> {
        UnitDischarge::new(self.f0 / self.beta * (self.k * y.value()).sin())
    }
}
