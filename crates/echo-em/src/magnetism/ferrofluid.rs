//! Langevin ferrofluid magnetization and the linear Rosensweig instability.
//!
//! Langevin magnetization (Rosensweig, *Ferrohydrodynamics*, Cambridge UP, 1985;
//! edition unverified): `M = M_s L(xi)`, `xi = mu0 m H / (k_B T)`,
//! `chi_0 = mu0 n m^2 / (3 k_B T)`.
//!
//! Deep-layer, normal-field linear stability (Cowley & Rosensweig, *J. Fluid Mech.*
//! 30 (1967) 671; equations unverified): with `r_0 = sqrt(mu_c mu_t)/mu0` and
//! `k_c = sqrt(rho g / sigma)`, the neutral curve is
//! `sigma k^2 + rho g - mu0 M^2 k / (1 + 1/r_0) = 0`, so
//! `mu0 M_c^2 = 2 (1 + 1/r_0) sqrt(rho g sigma)` and the critical wavenumber is
//! `k_c = sqrt(rho g / sigma)`. The squared surface-wave frequency is
//! `omega^2 = (k/rho) [sigma k^2 + rho g - mu0 M^2 k / (1 + 1/r_0)]`.
//!
//! Terms: PH-07-071

use echo_core::units::{Density, InverseLength, Length, Temperature};

use crate::plasma::NumberDensity;
use crate::plasma::constants::{BOLTZMANN, MU_0};

use super::positive;
use super::thermal::langevin;
use super::{
    AngularFrequencySquared, MagneticDipoleMoment, MagneticFieldStrength, MagnetismError,
    Magnetization, SurfaceTension, ensure_finite,
};

/// Langevin magnetization `M = M_s L(mu0 m H / (k_B T))`, A m^-1.
///
/// `m` is the magnetic moment of one particle and `n` is not used here (only `M_s`).
///
/// Terms: PH-07-071
pub fn langevin_magnetization(
    saturation: Magnetization,
    particle_moment: MagneticDipoleMoment,
    field: MagneticFieldStrength,
    temperature: Temperature,
) -> Result<Magnetization, MagnetismError> {
    if !positive(saturation.value()) || !positive(temperature.value()) {
        return Err(MagnetismError::InvalidParameter(
            "saturation or temperature",
        ));
    }
    ensure_finite(particle_moment.value(), "particle_moment")?;
    ensure_finite(field.value(), "field")?;
    let xi = MU_0 * particle_moment.value() * field.value() / (BOLTZMANN * temperature.value());
    Ok(Magnetization::new(saturation.value() * langevin(xi)))
}

/// Low-field Langevin susceptibility `chi_0 = mu0 n m^2 / (3 k_B T)`, dimensionless.
///
/// Terms: PH-07-071
pub fn initial_susceptibility(
    n: NumberDensity,
    particle_moment: MagneticDipoleMoment,
    temperature: Temperature,
) -> Result<f64, MagnetismError> {
    if !positive(n.value()) || !positive(temperature.value()) {
        return Err(MagnetismError::InvalidParameter("n or temperature"));
    }
    ensure_finite(particle_moment.value(), "particle_moment")?;
    Ok(
        MU_0 * n.value() * particle_moment.value().powi(2)
            / (3.0 * BOLTZMANN * temperature.value()),
    )
}

/// Parameters of a ferrofluid layer (non-viscous, deep layer).
///
/// `r0` is the dimensionless ratio `sqrt(mu_c mu_t) / mu0` from the card.
///
/// Terms: PH-07-071
#[derive(Debug, Clone, Copy)]
pub struct FerrofluidSurface {
    density: Density,
    gravity: echo_core::units::Acceleration,
    surface_tension: SurfaceTension,
    r0: f64,
}

impl FerrofluidSurface {
    /// Validates positive density, gravity, surface tension and `r0 > 0`.
    ///
    /// Terms: PH-07-071
    pub fn new(
        density: Density,
        gravity: echo_core::units::Acceleration,
        surface_tension: SurfaceTension,
        r0: f64,
    ) -> Result<Self, MagnetismError> {
        if !positive(density.value())
            || !positive(gravity.value())
            || !positive(surface_tension.value())
            || !positive(r0)
            || !r0.is_finite()
        {
            return Err(MagnetismError::InvalidParameter(
                "density, gravity, surface_tension or r0",
            ));
        }
        Ok(Self {
            density,
            gravity,
            surface_tension,
            r0,
        })
    }

    /// Capillary length `sqrt(sigma / (rho g))`, m.
    ///
    /// Terms: PH-07-071
    pub fn capillary_length(&self) -> Length {
        Length::new(
            (self.surface_tension.value() / (self.density.value() * self.gravity.value())).sqrt(),
        )
    }

    /// Critical wavenumber `k_c = sqrt(rho g / sigma)`, m^-1.
    ///
    /// Terms: PH-07-071
    pub fn critical_wavenumber(&self) -> InverseLength {
        InverseLength::new(
            (self.density.value() * self.gravity.value() / self.surface_tension.value()).sqrt(),
        )
    }

    /// Critical magnetization `M_c = sqrt(2 (1 + 1/r0) sqrt(rho g sigma) / mu0)`, A m^-1.
    ///
    /// Terms: PH-07-071
    pub fn critical_magnetization(&self) -> Magnetization {
        let rg_sigma =
            (self.density.value() * self.gravity.value() * self.surface_tension.value()).sqrt();
        Magnetization::new((2.0 * (1.0 + 1.0 / self.r0) * rg_sigma / MU_0).sqrt())
    }

    /// Squared angular frequency `omega^2(k)` of the surface mode, rad^2 s^-2.
    ///
    /// Negative values mark instability; the growth rate is `sqrt(-omega^2)`.
    ///
    /// Terms: PH-07-071
    pub fn growth_rate_squared(
        &self,
        k: InverseLength,
        magnetization: Magnetization,
    ) -> Result<AngularFrequencySquared, MagnetismError> {
        if !positive(k.value()) || !k.value().is_finite() {
            return Err(MagnetismError::InvalidParameter("k"));
        }
        ensure_finite(magnetization.value(), "magnetization")?;
        let kk = k.value();
        let m = magnetization.value();
        let rho = self.density.value();
        let sigma = self.surface_tension.value();
        let g = self.gravity.value();
        let bracket = sigma * kk * kk + rho * g - MU_0 * m * m * kk / (1.0 + 1.0 / self.r0);
        Ok(AngularFrequencySquared::new(kk * bracket / rho))
    }

    /// Most unstable wavenumber for a given magnetization above `M_c`, m^-1.
    ///
    /// Solves `3 sigma k^2 - 2 A k + rho g = 0` with
    /// `A = mu0 M^2 / (1 + 1/r0)` and returns the larger root.
    /// Returns `NoEquilibrium` when the fluid is linearly stable everywhere.
    ///
    /// Terms: PH-07-071
    pub fn most_unstable_wavenumber(
        &self,
        magnetization: Magnetization,
    ) -> Result<InverseLength, MagnetismError> {
        let sigma = self.surface_tension.value();
        let rho = self.density.value();
        let g = self.gravity.value();
        let a = MU_0 * magnetization.value().powi(2) / (1.0 + 1.0 / self.r0);
        let disc = 4.0 * a * a - 12.0 * sigma * rho * g;
        if disc < 0.0 {
            return Err(MagnetismError::NoEquilibrium);
        }
        let k = (2.0 * a + disc.sqrt()) / (6.0 * sigma);
        Ok(InverseLength::new(k))
    }
}
