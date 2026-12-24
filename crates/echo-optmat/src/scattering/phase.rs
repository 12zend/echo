//! General scattering, Henyey–Greenstein phase function, forward and backward scattering.
//!
//! `p_HG(theta) = (1 - g^2) / (4 pi (1 + g^2 - 2 g cos theta)^(3/2))` (Henyey & Greenstein
//! 1941, *Astrophys. J.* 93, 70), normalized so that `integral p dOmega = 1`.
//!
//! Terms: PH-08-012, PH-08-019, PH-08-020

use echo_core::units::{InverseLength, Length};

use super::{ScatteringError, check_positive, invalid};

fn check_g(g: f64) -> Result<(), ScatteringError> {
    if g.is_finite() && g > -1.0 && g < 1.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "asymmetry parameter g must be in (-1, 1), got {g}"
        )))
    }
}

fn check_mu(mu: f64) -> Result<(), ScatteringError> {
    if mu.is_finite() && (-1.0..=1.0).contains(&mu) {
        Ok(())
    } else {
        Err(invalid(format!(
            "cosine of scattering angle must be in [-1, 1], got {mu}"
        )))
    }
}

/// Henyey–Greenstein phase function `p(mu, g)` in sr^-1, normalized to integrate to one over
/// the sphere.
///
/// `mu` is `cos theta`, `g` is the asymmetry parameter in `(-1, 1)`. `g > 0` is forward
/// scattering (PH-08-019), `g < 0` backward scattering (PH-08-020).
///
/// Terms: PH-08-012, PH-08-019, PH-08-020
pub fn henyey_greenstein(mu: f64, g: f64) -> Result<f64, ScatteringError> {
    check_g(g)?;
    check_mu(mu)?;
    let denom = 1.0 + g * g - 2.0 * g * mu;
    Ok((1.0 - g * g) / (4.0 * std::f64::consts::PI * denom.powf(1.5)))
}

/// Fraction of the Henyey–Greenstein phase function scattered into the forward hemisphere
/// (`mu = cos theta > 0`).
///
/// Closed form of `2 pi integral_0^1 p(mu, g) dmu`:
/// `(1 - g^2)/(2g) [1/(1-g) - 1/sqrt(1+g^2)]`, with the limit `1/2` at `g = 0`.
///
/// Terms: PH-08-019, PH-08-020
pub fn hg_forward_fraction(g: f64) -> Result<f64, ScatteringError> {
    check_g(g)?;
    if g.abs() < 1e-8 {
        return Ok(0.5 + 0.75 * g);
    }
    let forward = (1.0 - g * g) / (2.0 * g) * (1.0 / (1.0 - g) - 1.0 / (1.0 + g * g).sqrt());
    Ok(forward.clamp(0.0, 1.0))
}

/// Fraction of the Henyey–Greenstein phase function scattered into the backward hemisphere
/// (`mu = cos theta < 0`), `1 - hg_forward_fraction(g)`.
///
/// Terms: PH-08-020
pub fn hg_backward_fraction(g: f64) -> Result<f64, ScatteringError> {
    Ok(1.0 - hg_forward_fraction(g)?)
}

/// A homogeneous scattering and absorbing medium.
///
/// Terms: PH-08-012, PH-08-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Medium {
    /// Scattering coefficient `sigma_s` (m^-1).
    ///
    /// Terms: PH-08-012
    pub scattering: InverseLength,
    /// Absorption coefficient `sigma_a` (m^-1).
    ///
    /// Terms: PH-08-028
    pub absorption: InverseLength,
}

impl Medium {
    /// Creates a medium and rejects negative or non-finite coefficients.
    ///
    /// Terms: PH-08-012, PH-08-028
    pub fn new(
        scattering: InverseLength,
        absorption: InverseLength,
    ) -> Result<Self, ScatteringError> {
        check_coefficient(scattering.value(), "scattering coefficient")?;
        check_coefficient(absorption.value(), "absorption coefficient")?;
        Ok(Self {
            scattering,
            absorption,
        })
    }

    /// Extinction coefficient `sigma_t = sigma_s + sigma_a` (m^-1).
    ///
    /// Terms: PH-08-012
    pub fn extinction(&self) -> InverseLength {
        InverseLength::new(self.scattering.value() + self.absorption.value())
    }

    /// Single-scattering albedo `omega_0 = sigma_s / (sigma_s + sigma_a)`.
    ///
    /// Terms: PH-08-012
    pub fn single_scattering_albedo(&self) -> Result<f64, ScatteringError> {
        let total = self.extinction().value();
        if total <= 0.0 {
            return Err(invalid("medium has zero extinction"));
        }
        Ok(self.scattering.value() / total)
    }

    /// Optical depth `tau = sigma_t * length` (dimensionless).
    ///
    /// Terms: PH-08-028
    pub fn optical_depth(&self, length: Length) -> Result<f64, ScatteringError> {
        let l = length.value();
        if !(l.is_finite() && l >= 0.0) {
            return Err(invalid(format!("length must be >= 0, got {l}")));
        }
        Ok(self.extinction().value() * l)
    }

    /// Direct transmittance `exp(-tau)` over `length` (dimensionless).
    ///
    /// Terms: PH-08-028
    pub fn transmittance(&self, length: Length) -> Result<f64, ScatteringError> {
        Ok((-self.optical_depth(length)?).exp())
    }
}

fn check_coefficient(value: f64, name: &str) -> Result<(), ScatteringError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name} must be finite and >= 0, got {value}"
        )))
    }
}

/// Converts a positive scattering cross section to a coefficient at number density `n`
/// (m^-3). `sigma_s = n sigma` in m^-1.
///
/// Terms: PH-08-012
pub fn coefficient_from_cross_section(
    cross_section_m2: f64,
    number_density_per_m3: f64,
) -> Result<InverseLength, ScatteringError> {
    check_positive(cross_section_m2, "cross section")?;
    check_positive(number_density_per_m3, "number density")?;
    Ok(InverseLength::new(cross_section_m2 * number_density_per_m3))
}
