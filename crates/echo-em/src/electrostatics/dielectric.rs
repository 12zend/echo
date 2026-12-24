//! Linear dielectric polarization in a uniform external field.
//!
//! Terms: PH-07-003

use echo_core::units::{Area, Length};

use super::{
    Capacitance, ElectricField, ElectricFluxDensity, ElectrostaticsError, Polarization,
    SurfaceChargeDensity, finite, positive,
};
use crate::plasma::constants::EPSILON_0;

/// Fields inside a linear dielectric slab normal to an applied field.
///
/// Terms: PH-07-003
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlabFields {
    /// Field inside the dielectric, `E_in = E₀ / ε_r`, V m⁻¹.
    pub e_in: ElectricField<f64>,
    /// Electric flux density, `D = ε₀ ε_r E_in = ε₀ E₀`, C m⁻².
    pub flux: ElectricFluxDensity<f64>,
    /// Polarization, `P = ε₀ (ε_r − 1) E_in`, C m⁻².
    pub polarization: Polarization<f64>,
    /// Magnitude of the bound surface charge density on each face, `|σ_b| = |P|`, C m⁻².
    pub bound_surface_charge: SurfaceChargeDensity<f64>,
}

/// Linear dielectric response of a slab filling a parallel-plate gap in a perpendicular
/// external field `E₀` in vacuum.
///
/// Continuity of the normal component of `D` gives `E_in = E₀ / ε_r`; linear response
/// gives `P = ε₀ (ε_r − 1) E_in`.
///
/// Terms: PH-07-003
pub fn slab_fields(
    applied_field: ElectricField<f64>,
    eps_r: f64,
) -> Result<SlabFields, ElectrostaticsError> {
    let e0 = finite(applied_field.value(), "applied field must be finite")?;
    let eps_r = check_eps_r(eps_r)?;
    let e_in = e0 / eps_r;
    let d = EPSILON_0 * eps_r * e_in;
    let p = EPSILON_0 * (eps_r - 1.0) * e_in;
    Ok(SlabFields {
        e_in: ElectricField::new(e_in),
        flux: ElectricFluxDensity::new(d),
        polarization: Polarization::new(p),
        bound_surface_charge: SurfaceChargeDensity::new(p),
    })
}

/// Polarization `P = ε₀ (ε_r − 1) E` of a linear isotropic dielectric.
///
/// Terms: PH-07-003
pub fn polarization(
    field: ElectricField<f64>,
    eps_r: f64,
) -> Result<Polarization<f64>, ElectrostaticsError> {
    let e = finite(field.value(), "field must be finite")?;
    let eps_r = check_eps_r(eps_r)?;
    Ok(Polarization::new(EPSILON_0 * (eps_r - 1.0) * e))
}

/// Parallel-plate capacitance `C = ε₀ ε_r A / d`.
///
/// Terms: PH-07-003, PH-07-005, PH-07-047
pub fn parallel_plate_capacitance(
    area: Area<f64>,
    gap: Length<f64>,
    eps_r: f64,
) -> Result<Capacitance<f64>, ElectrostaticsError> {
    let a = positive(area.value(), "area must be positive")?;
    let d = positive(gap.value(), "gap must be positive")?;
    let eps_r = check_eps_r(eps_r)?;
    Ok(Capacitance::new(EPSILON_0 * eps_r * a / d))
}

fn check_eps_r(eps_r: f64) -> Result<f64, ElectrostaticsError> {
    if eps_r.is_finite() && eps_r >= 1.0 {
        Ok(eps_r)
    } else {
        Err(ElectrostaticsError::InvalidParameter(
            "relative permittivity must be >= 1",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_slab_values() {
        let s = slab_fields(ElectricField::new(1.0e6), 4.0).unwrap();
        assert!((s.e_in.value() / 0.25e6 - 1.0).abs() < 1e-12);
        let expected_p = EPSILON_0 * 3.0 * 0.25e6;
        assert!((s.polarization.value() / expected_p - 1.0).abs() < 1e-12);
        assert!((expected_p / 6.64e-6 - 1.0).abs() < 0.01);
        let balance = s.flux.value() - s.polarization.value();
        assert!((balance / (EPSILON_0 * s.e_in.value()) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rejects_unphysical_permittivity() {
        assert!(slab_fields(ElectricField::new(1.0), 0.5).is_err());
        assert!(parallel_plate_capacitance(Area::new(1.0), Length::new(0.0), 4.0).is_err());
    }
}
