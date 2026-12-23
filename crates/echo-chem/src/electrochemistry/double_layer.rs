//! Electric double layer: Helmholtz, Gouy–Chapman and Gouy–Chapman–Stern models.
//!
//! Symmetric 1:1 electrolyte with ionic strength `I = c` (mol m⁻³). The bulk number
//! density of each ion is `n₀ = N_A c`. The dimensionless potential is `eψ/(k_B T)`.
//!
//! - Debye length: `λ_D = [ε kT / (2 N_A e² c)]^{1/2}`.
//! - Gouy–Chapman surface charge: `σ = −√(8 ε kT n₀) sinh(eψ₀ / 2kT)` (the diffuse charge).
//! - Diffuse-layer capacitance: `C_D = (ε/λ_D) cosh(eψ_d / 2kT)`.
//! - Helmholtz (compact) layer: `C_H = ε_r ε₀ / d`.
//! - Series: `1/C = 1/C_H + 1/C_D`.
//!
//! The surface charge functions return the diffuse-layer charge `σ_d`; the electrode
//! carries the opposite charge `σ_M = −σ_d`.
//!
//! Terms: PH-24-010

use echo_core::units::{Length, Temperature};

use super::constants::{AVOGADRO, BOLTZMANN, ELEMENTARY_CHARGE, VACUUM_PERMITTIVITY};
use super::units::{CapacitancePerArea, Concentration, SurfaceChargeDensity, Voltage};
use super::{ElectrochemError, ElectrochemResult};

/// Debye length for a 1:1 electrolyte of molar concentration `c` (mol m⁻³) in a medium of
/// relative permittivity `eps_r`.
///
/// Terms: PH-24-010
pub fn debye_length(eps_r: f64, t: Temperature, c: Concentration) -> ElectrochemResult<Length> {
    check_permittivity_and_concentration(eps_r, c.value())?;
    let eps = eps_r * VACUUM_PERMITTIVITY;
    let kt = BOLTZMANN * t.value();
    let lambda =
        (eps * kt / (2.0 * AVOGADRO * c.value() * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE)).sqrt();
    Ok(Length::new(lambda))
}

/// Helmholtz (compact) layer capacitance per area, `C_H = ε_r ε₀ / d`.
///
/// Terms: PH-24-010
pub fn helmholtz_capacitance(eps_r: f64, d: Length) -> ElectrochemResult<CapacitancePerArea> {
    if !(eps_r > 0.0 && eps_r.is_finite()) {
        return Err(ElectrochemError::InvalidInput(
            "relative permittivity must be > 0",
        ));
    }
    if !(d.value() > 0.0 && d.value().is_finite()) {
        return Err(ElectrochemError::InvalidInput("layer distance must be > 0"));
    }
    Ok(CapacitancePerArea::new(
        eps_r * VACUUM_PERMITTIVITY / d.value(),
    ))
}

/// Gouy–Chapman diffuse-layer charge density `σ_d` (C m⁻²) at surface potential `ψ₀`.
///
/// `σ_d = −√(8 ε kT n₀) sinh(eψ₀ / 2kT)` with `n₀ = N_A c`. The electrode carries
/// `−σ_d`. The sign follows the potential: the diffuse charge is opposite in sign to ψ₀.
///
/// Terms: PH-24-010
pub fn gouy_chapman_surface_charge(
    eps_r: f64,
    t: Temperature,
    c: Concentration,
    psi0: Voltage,
) -> ElectrochemResult<SurfaceChargeDensity> {
    check_permittivity_and_concentration(eps_r, c.value())?;
    let eps = eps_r * VACUUM_PERMITTIVITY;
    let kt = BOLTZMANN * t.value();
    let n0 = AVOGADRO * c.value();
    let x = ELEMENTARY_CHARGE * psi0.value() / (2.0 * kt);
    Ok(SurfaceChargeDensity::new(
        -(8.0 * eps * kt * n0).sqrt() * x.sinh(),
    ))
}

/// Gouy–Chapman diffuse-layer capacitance per area, `C_D = (ε/λ_D) cosh(eψ_d/2kT)`.
///
/// Terms: PH-24-010
pub fn gouy_chapman_capacitance(
    eps_r: f64,
    t: Temperature,
    c: Concentration,
    psi_d: Voltage,
) -> ElectrochemResult<CapacitancePerArea> {
    let lambda = debye_length(eps_r, t, c)?.value();
    let eps = eps_r * VACUUM_PERMITTIVITY;
    let x = ELEMENTARY_CHARGE * psi_d.value() / (2.0 * BOLTZMANN * t.value());
    Ok(CapacitancePerArea::new(eps / lambda * x.cosh()))
}

/// Series combination of two layers: `1/C = 1/C_1 + 1/C_2`.
///
/// Terms: PH-24-010
pub fn series_capacitance(c1: CapacitancePerArea, c2: CapacitancePerArea) -> CapacitancePerArea {
    CapacitancePerArea::new(1.0 / (1.0 / c1.value() + 1.0 / c2.value()))
}

fn check_permittivity_and_concentration(eps_r: f64, c: f64) -> ElectrochemResult<()> {
    if !(eps_r > 0.0 && eps_r.is_finite()) {
        return Err(ElectrochemError::InvalidInput(
            "relative permittivity must be > 0",
        ));
    }
    if !(c > 0.0 && c.is_finite()) {
        return Err(ElectrochemError::InvalidInput(
            "electrolyte concentration must be > 0",
        ));
    }
    Ok(())
}
