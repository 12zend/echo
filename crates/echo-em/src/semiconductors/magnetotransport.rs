//! Quantum Hall plateaus, Landau levels, anisotropic magnetoresistance and
//! Julliere tunnel magnetoresistance.
//!
//! References: von Klitzing, Dorda & Pepper (1980); Ashcroft & Mermin,
//! *Solid State Physics* (1976); McGuire & Potter, IEEE Trans. Magn. 11 (1975);
//! Julliere, Phys. Lett. A 54 (1975) 225. Bibliographic details unverified.
//!
//! Terms: PH-07-040, PH-07-041, PH-07-042

use echo_core::units::{Energy, Frequency};

use super::{
    CarrierDensity, ELECTRON_MASS, ELEMENTARY_CHARGE, HBAR, MagneticFluxDensity, Mobility, PLANCK,
    Resistance, Resistivity, SemiconductorError, SheetDensity,
};

/// Filling factor `nu = n_s h / (e B) + offset`.
///
/// `offset = 0` is the physical filling factor. A non-zero offset is the
/// counterfactual shift that moves the plateau positions.
///
/// Terms: PH-07-040
pub fn filling_factor(
    sheet_density: SheetDensity,
    field: MagneticFluxDensity,
    offset: f64,
) -> Result<f64, SemiconductorError> {
    let ns = sheet_density.value();
    let b = field.value();
    if !(ns.is_finite() && ns > 0.0) {
        return Err(SemiconductorError::InvalidInput("sheet density"));
    }
    if !(b.is_finite() && b > 0.0) {
        return Err(SemiconductorError::InvalidInput("magnetic field"));
    }
    if !offset.is_finite() {
        return Err(SemiconductorError::InvalidInput("filling offset"));
    }
    Ok(ns * PLANCK / (ELEMENTARY_CHARGE * b) + offset)
}

/// Hall resistance `rho_xy = h / (nu e^2)` for filling `nu > 0`, in ohms.
///
/// Terms: PH-07-040
pub fn hall_resistance(filling: f64) -> Result<Resistance, SemiconductorError> {
    if !(filling.is_finite() && filling > 0.0) {
        return Err(SemiconductorError::InvalidInput("filling factor"));
    }
    Ok(Resistance::new(
        PLANCK / (filling * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE),
    ))
}

/// Quantized plateau Hall resistance using the nearest integer filling `nu_int >= 1`.
///
/// Returns [`SemiconductorError::OutsideDomain`] when the filling factor is too small
/// for the lowest plateau.
///
/// Terms: PH-07-040
pub fn plateau_resistance(
    sheet_density: SheetDensity,
    field: MagneticFluxDensity,
    offset: f64,
) -> Result<Resistance, SemiconductorError> {
    let filling = filling_factor(sheet_density, field, offset)?;
    let integer = filling.abs().round();
    if integer < 1.0 {
        return Err(SemiconductorError::OutsideDomain(
            "filling factor below the first plateau",
        ));
    }
    hall_resistance(integer)
}

/// Cyclotron angular frequency `omega_c = e B / (m_ratio m_e)` in rad s^-1 (stored in a `Frequency`).
///
/// Terms: PH-07-040
pub fn cyclotron_angular_frequency(
    field: MagneticFluxDensity,
    effective_mass_ratio: f64,
) -> Result<Frequency, SemiconductorError> {
    let b = field.value();
    if !(b.is_finite() && b > 0.0) {
        return Err(SemiconductorError::InvalidInput("magnetic field"));
    }
    if !(effective_mass_ratio.is_finite() && effective_mass_ratio > 0.0) {
        return Err(SemiconductorError::InvalidInput("effective mass ratio"));
    }
    Ok(Frequency::new(
        ELEMENTARY_CHARGE * b / (effective_mass_ratio * ELECTRON_MASS),
    ))
}

/// Landau level energy `E_n = hbar omega_c (n + 1/2)`.
///
/// Terms: PH-07-040
pub fn landau_level(
    level: u32,
    field: MagneticFluxDensity,
    effective_mass_ratio: f64,
) -> Result<Energy, SemiconductorError> {
    let omega = cyclotron_angular_frequency(field, effective_mass_ratio)?.value();
    Ok(Energy::new(HBAR * omega * (f64::from(level) + 0.5)))
}

/// Anisotropic magnetoresistance `rho(theta) = rho_perp + (rho_parallel - rho_perp) cos^2 theta`.
///
/// `theta` is the angle between magnetization and current in radians.
///
/// Terms: PH-07-041
pub fn amr_resistivity(
    theta_rad: f64,
    rho_perp: Resistivity,
    rho_parallel: Resistivity,
) -> Result<Resistivity, SemiconductorError> {
    if !theta_rad.is_finite() {
        return Err(SemiconductorError::InvalidInput("angle"));
    }
    let rp = rho_perp.value();
    let rl = rho_parallel.value();
    if !(rp.is_finite() && rp > 0.0 && rl.is_finite() && rl > 0.0) {
        return Err(SemiconductorError::InvalidInput("resistivity"));
    }
    let c = theta_rad.cos();
    Ok(Resistivity::new(rp + (rl - rp) * c * c))
}

/// AMR ratio `(rho_parallel - rho_perp) / rho_perp`.
///
/// Terms: PH-07-041
pub fn amr_ratio(
    rho_perp: Resistivity,
    rho_parallel: Resistivity,
) -> Result<f64, SemiconductorError> {
    let rp = rho_perp.value();
    let rl = rho_parallel.value();
    if !(rp.is_finite() && rp > 0.0 && rl.is_finite() && rl > 0.0) {
        return Err(SemiconductorError::InvalidInput("resistivity"));
    }
    Ok((rl - rp) / rp)
}

/// Low-field two-carrier Drude magnetoresistance factor `rho_xx(B) / rho_xx(0)`.
///
/// With `a = n_e mu_e`, `b = n_h mu_h` (density times mobility):
/// `Delta rho / rho_0 = B^2 [n_e n_h mu_e mu_h (mu_e + mu_h)^2 / (n_e mu_e + n_h mu_h)^2]`.
/// The single-carrier limit (`n_h = 0` or `n_e = 0`) gives zero, as required.
///
/// Terms: PH-07-041
pub fn two_carrier_low_field_factor(
    field: MagneticFluxDensity,
    electron_density: CarrierDensity,
    hole_density: CarrierDensity,
    electron_mobility: Mobility,
    hole_mobility: Mobility,
) -> Result<f64, SemiconductorError> {
    let b = field.value();
    if !(b.is_finite() && b >= 0.0) {
        return Err(SemiconductorError::InvalidInput("magnetic field"));
    }
    let n = electron_density.value();
    let p = hole_density.value();
    let mun = electron_mobility.value();
    let mup = hole_mobility.value();
    if !(n.is_finite() && n >= 0.0 && p.is_finite() && p >= 0.0) {
        return Err(SemiconductorError::InvalidInput("carrier density"));
    }
    if !(mun.is_finite() && mun >= 0.0 && mup.is_finite() && mup >= 0.0) {
        return Err(SemiconductorError::InvalidInput("mobility"));
    }
    let a = n * mun;
    let bterm = p * mup;
    let denom = a + bterm;
    if denom <= 0.0 {
        return Err(SemiconductorError::OutsideDomain("no conducting carriers"));
    }
    let coeff = n * p * mun * mup * (mun + mup) * (mun + mup) / (denom * denom);
    Ok(1.0 + coeff * b * b)
}

/// Julliere tunnel magnetoresistance ratio `(R_AP - R_P) / R_P = 2 P1 P2 / (1 - P1 P2)`.
///
/// Returns [`SemiconductorError::OutsideDomain`] when `P1 P2` is too close to 1.
///
/// Terms: PH-07-042
pub fn julliere_tmr(p1: f64, p2: f64) -> Result<f64, SemiconductorError> {
    if !(p1.is_finite() && p2.is_finite()) {
        return Err(SemiconductorError::InvalidInput("spin polarization"));
    }
    if !(p1.abs() <= 1.0 && p2.abs() <= 1.0) {
        return Err(SemiconductorError::OutsideDomain(
            "spin polarization outside [-1, 1]",
        ));
    }
    let prod = p1 * p2;
    if (1.0 - prod).abs() < 1e-12 {
        return Err(SemiconductorError::OutsideDomain(
            "polarizations at the singular limit",
        ));
    }
    Ok(2.0 * prod / (1.0 - prod))
}

/// Normalized tunnel conductance `G(theta) / G_P` from the Julliere two-current form.
///
/// `G(theta) = (G_P + G_AP)/2 + (G_P - G_AP)/2 cos(theta)` with
/// `G_AP / G_P = (1 - P1 P2)/(1 + P1 P2)`.
///
/// Terms: PH-07-042
pub fn tunnel_conductance_normalized(
    theta_rad: f64,
    p1: f64,
    p2: f64,
) -> Result<f64, SemiconductorError> {
    if !theta_rad.is_finite() {
        return Err(SemiconductorError::InvalidInput("angle"));
    }
    let prod = p1 * p2;
    if !(p1.is_finite() && p2.is_finite()) || !(p1.abs() <= 1.0 && p2.abs() <= 1.0) {
        return Err(SemiconductorError::InvalidInput("spin polarization"));
    }
    if (1.0 + prod).abs() < 1e-12 {
        return Err(SemiconductorError::OutsideDomain(
            "polarizations at the singular limit",
        ));
    }
    let gap_ratio = (1.0 - prod) / (1.0 + prod);
    Ok(0.5 * (1.0 + gap_ratio) + 0.5 * (1.0 - gap_ratio) * theta_rad.cos())
}
