//! Bulk output of a droplet population: number density, effective radius, visible
//! extinction and liquid water content.
//!
//! With the radius moments M_k = Σ n r^k:
//! - N = M₀ (number density)
//! - r_eff = M₃ / M₂ (effective radius)
//! - β_ext = Q_ext π M₂ (visible extinction), with Q_ext = 2 for droplets much larger
//!   than the wavelength (the extinction paradox limit; van de Hulst 1957, unverified
//!   against the text). Q_ext depends on size near 1 µm, so this is an approximation
//!   for small droplets, and it is stated as a limit.
//! - LWC = (4/3) π ρ_w M₃
//!
//! Terms: PH-09-015

use echo_core::units::{Density, InverseLength, Length};

use super::{CloudError, NumberDensity};

/// Extinction efficiency Q_ext of droplets in the geometric-optics limit.
const GEOMETRIC_EXTINCTION_EFFICIENCY: f64 = 2.0;

/// Bulk summary of a droplet population.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropSummary {
    /// Number density N.
    pub number_density: NumberDensity,
    /// Effective radius r_eff = M₃ / M₂.
    pub effective_radius: Length,
    /// Visible extinction coefficient β_ext (m⁻¹).
    pub visible_extinction: InverseLength,
    /// Liquid water content (kg m⁻³).
    pub liquid_water_content: Density,
}

/// Summarizes `(radius, number density)` samples. `liquid_density` is ρ_w.
///
/// # Errors
/// Returns [`CloudError::OutOfRange`] for a negative number density or radius.
///
/// Terms: PH-09-015
pub fn summarize(
    samples: &[(Length, NumberDensity)],
    liquid_density: Density,
) -> Result<DropSummary, CloudError> {
    let mut m0 = 0.0;
    let mut m2 = 0.0;
    let mut m3 = 0.0;
    for (r, n) in samples {
        let (r, n) = (r.value(), n.value());
        if super::negative(n) || super::negative(r) {
            return Err(CloudError::OutOfRange {
                quantity: "radius or number density",
                detail: "must be zero or positive",
            });
        }
        m0 += n;
        m2 += n * r * r;
        m3 += n * r * r * r;
    }
    let r_eff = if m2 > 0.0 { m3 / m2 } else { 0.0 };
    let beta = GEOMETRIC_EXTINCTION_EFFICIENCY * std::f64::consts::PI * m2;
    let lwc = 4.0 / 3.0 * std::f64::consts::PI * liquid_density.value() * m3;
    Ok(DropSummary {
        number_density: NumberDensity::new(m0),
        effective_radius: Length::new(r_eff),
        visible_extinction: InverseLength::new(beta),
        liquid_water_content: Density::new(lwc),
    })
}
