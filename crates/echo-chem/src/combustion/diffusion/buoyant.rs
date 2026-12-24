//! Buoyancy-accelerated jet and its similarity solution (PH-12-004).
//!
//! Model: a plug flow `u(z)` that is uniform across the jet, constant density, constant
//! diffusivity `D`, no axial diffusion, and an infinitely fast reaction (Burke–Schumann).
//!
//! - Acceleration: `u(z)² = U0² + 2 g_eff z`, with `g_eff = g (T_f/T_∞ − 1)`. The form is the
//!   standard buoyant acceleration of a hot gas column; the source text was not checked in this
//!   run (unverified).
//! - Continuity gives the radial velocity `v = −(r/2) du/dz`. Mass conservation of the jet,
//!   `u R² = U0 a²`, gives the radius `R(z) = a √(U0/u)`.
//! - With `ξ = r/R(z)` and `τ = D z/(U0 a²)`, the drift terms of `u ∂_z` and `v ∂_r` cancel
//!   exactly, and the equation becomes the constant-coefficient diffusion of the uniform jet.
//!   So `Z(r, z) = Z_sim(r/R(z), τ(z))` exactly, with the same `Z_sim` as the uniform jet
//!   (Roper-type similarity transform; derived here, checked numerically in the tests).
//!
//! Consequences: the fuel flux `∫ 2π r u Z dr = π a² U0` is conserved; the flame tip on the axis
//! is at `L_f = τ_f U0 a²/D`, which does not depend on the buoyancy; the flame sheet narrows as
//! `R(z)` decreases.
//!
//! Validity: the axial diffusion is neglected, which needs a large local Péclet number
//! `Pe(z) = u(z) R(z) / D = a √(U0 u(z)) / D`. Heights with `Pe < PECLET_MIN` are refused.
//! The threshold `PECLET_MIN = 10` is a heuristic (unverified).
//!
//! Terms: PH-12-004

use echo_core::units::{Acceleration, Dimensionless, Length, Temperature, Velocity};

use super::hankel::SimilarityTable;
use super::mixture::similarity_mixture_fraction;
use super::{DiffusionError, Diffusivity, positive};

/// Standard acceleration of gravity, m s⁻² (exact by definition; unverified text).
pub const STANDARD_GRAVITY: f64 = 9.806_65;

/// Smallest local Péclet number at which the model is used (heuristic, unverified).
pub const PECLET_MIN: f64 = 10.0;

/// A circular jet of fuel with inlet velocity `U0`, accelerated by buoyancy.
///
/// Terms: PH-12-004
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuoyantJet {
    radius: f64,
    u0: f64,
    diffusivity: f64,
    g_eff: f64,
}

impl BuoyantJet {
    /// Creates a jet. `g_eff = g (T_f/T_∞ − 1)` with the gas temperature `t_flame` and the ambient
    /// temperature `t_ambient`; `t_flame ≥ t_ambient` is required.
    ///
    /// Terms: PH-12-004
    pub fn new(
        radius: Length,
        u0: Velocity,
        diffusivity: Diffusivity,
        t_flame: Temperature,
        t_ambient: Temperature,
    ) -> Result<Self, DiffusionError> {
        let radius = positive("radius", radius.value())?;
        let u0 = positive("u0", u0.value())?;
        let diffusivity = positive("diffusivity", diffusivity.value())?;
        let tf = positive("t_flame", t_flame.value())?;
        let ta = positive("t_ambient", t_ambient.value())?;
        if tf < ta {
            return Err(DiffusionError::OutOfRange {
                quantity: "t_flame",
                value: tf,
            });
        }
        Ok(Self {
            radius,
            u0,
            diffusivity,
            g_eff: STANDARD_GRAVITY * (tf / ta - 1.0),
        })
    }

    /// Effective buoyant acceleration `g_eff = g (T_f/T_∞ − 1)`.
    ///
    /// Terms: PH-12-004
    pub fn effective_gravity(&self) -> Acceleration {
        Acceleration::new(self.g_eff)
    }

    fn z_checked(z: Length) -> Result<f64, DiffusionError> {
        let z = z.value();
        if !(z.is_finite() && z >= 0.0) {
            return Err(DiffusionError::OutOfRange {
                quantity: "z",
                value: z,
            });
        }
        Ok(z)
    }

    /// Jet velocity `u(z) = √(U0² + 2 g_eff z)`.
    ///
    /// Terms: PH-12-004
    pub fn velocity(&self, z: Length) -> Result<Velocity, DiffusionError> {
        let z = Self::z_checked(z)?;
        Ok(Velocity::new(
            (self.u0 * self.u0 + 2.0 * self.g_eff * z).sqrt(),
        ))
    }

    /// Jet radius `R(z) = a √(U0 / u(z))` from `u R² = U0 a²`.
    ///
    /// Terms: PH-12-004
    pub fn radius(&self, z: Length) -> Result<Length, DiffusionError> {
        let u = self.velocity(z)?.value();
        Ok(Length::new(self.radius * (self.u0 / u).sqrt()))
    }

    /// Similarity time `τ(z) = D z / (U0 a²)`.
    ///
    /// Terms: PH-12-004
    pub fn tau(&self, z: Length) -> Result<Dimensionless, DiffusionError> {
        let z = Self::z_checked(z)?;
        Ok(Dimensionless::new(
            self.diffusivity * z / (self.u0 * self.radius * self.radius),
        ))
    }

    /// Local Péclet number `Pe(z) = u(z) R(z) / D = a √(U0 u(z)) / D`.
    ///
    /// Terms: PH-12-004
    pub fn peclet(&self, z: Length) -> Result<Dimensionless, DiffusionError> {
        let u = self.velocity(z)?.value();
        Ok(Dimensionless::new(
            self.radius * (self.u0 * u).sqrt() / self.diffusivity,
        ))
    }

    /// Flame-tip height on the axis, `L_f = τ_f U0 a² / D` with `τ_f = 1/(4 ln(1/(1 − Z_st)))`.
    /// It does not depend on the buoyancy.
    ///
    /// Terms: PH-12-004
    pub fn flame_height(&self, z_st: Dimensionless) -> Result<Length, DiffusionError> {
        let zs = z_st.value();
        if !(zs > 0.0 && zs < 1.0) {
            return Err(DiffusionError::OutOfRange {
                quantity: "z_st",
                value: zs,
            });
        }
        let tau_f = 1.0 / (4.0 * (1.0 / (1.0 - zs)).ln());
        Ok(Length::new(
            tau_f * self.u0 * self.radius * self.radius / self.diffusivity,
        ))
    }

    fn check_peclet(&self, z: Length) -> Result<(), DiffusionError> {
        let pe = self.peclet(z)?.value();
        if pe < PECLET_MIN {
            return Err(DiffusionError::OutOfRange {
                quantity: "peclet",
                value: pe,
            });
        }
        Ok(())
    }

    /// Mixture fraction at radius `r` and height `z`, refused where `Pe < PECLET_MIN`.
    ///
    /// Terms: PH-12-004
    pub fn mixture_fraction(&self, r: Length, z: Length) -> Result<Dimensionless, DiffusionError> {
        self.check_peclet(z)?;
        let tau = self.tau(z)?.value();
        let xi = r.value().abs() / self.radius(z)?.value();
        Ok(Dimensionless::new(similarity_mixture_fraction(
            xi, tau, 0.05,
        )?))
    }

    /// Radius of the flame sheet `Z = Z_st` at height `z` (by bisection on the similarity
    /// solution). Refused above the flame tip and where `Pe < PECLET_MIN`.
    ///
    /// Terms: PH-12-004
    pub fn sheet_radius(&self, z: Length, z_st: Dimensionless) -> Result<Length, DiffusionError> {
        self.check_peclet(z)?;
        let tau = self.tau(z)?.value();
        let zs = z_st.value();
        let f = |xi: f64| similarity_mixture_fraction(xi, tau, 0.02).map(|v| v - zs);
        let mut lo = 0.0;
        let mut hi = 40.0;
        if f(lo)? < 0.0 {
            return Err(DiffusionError::OutOfRange {
                quantity: "z above the flame tip",
                value: z.value(),
            });
        }
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if f(mid)? > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(Length::new(0.5 * (lo + hi) * self.radius(z)?.value()))
    }

    /// Similarity table row `Z(ξ, τ(z))` on the table grid, refused where `Pe < PECLET_MIN`.
    ///
    /// Terms: PH-12-004
    pub fn row(&self, table: &SimilarityTable, z: Length) -> Result<Vec<f64>, DiffusionError> {
        self.check_peclet(z)?;
        table.row(self.tau(z)?.value())
    }
}
