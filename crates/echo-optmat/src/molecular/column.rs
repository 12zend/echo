//! Molecular column and Rayleigh optical depth of a vertical air column.
//!
//! Terms: PH-08-013, PH-08-024
//!
//! `τ_R(λ) = σ(λ) · N_col`, with `N_col = p N_A / (m_a g)` (Bodhaine et al. 1999, Eq. 25).
//!
//! Sources:
//! - Gravity: List (1968) formula as quoted in Bodhaine et al. (1999), Eqs. (10)–(11). Bodhaine
//!   gives `g` in cm s⁻², with `z` in metres; this module returns SI (m s⁻²).
//! - Effective column altitude `z_c = 0.73737 z + 5517.56 m` (Bodhaine Eq. 26).
//! - Mean molecular mass of dry air `m_a = 15.0556 f_CO₂ + 28.9595 g mol⁻¹` (Bodhaine Eq. 17 and
//!   text), where `f_CO₂` is the volume fraction.
//! - Avogadro constant `N_A = 6.022 140 76 × 10²³ mol⁻¹`, exact in the SI (BIPM, SI Brochure 9th
//!   ed., 2019). Bodhaine used 6.022 136 7 × 10²³ (CODATA 1998); the difference is 1 × 10⁻⁶ relative.

use echo_core::units::{Area, Dim, Length, Pressure, Quantity};
use typenum::consts::{N2, Z0};

/// Column number density (molecules m⁻², i.e. `L⁻²`).
///
/// Terms: PH-08-024
pub type ColumnDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Avogadro constant (mol⁻¹), exact by the SI definition.
pub const AVOGADRO: f64 = 6.022_140_76e23;

/// Standard gravity used by the List (1968) formula at sea level (cm s⁻²), Bodhaine Eq. (11) `g0`.
const G0_CM_S2: f64 = 980.616_0;

/// Gravitational acceleration at altitude `altitude` and latitude `latitude_rad` (m s⁻²).
///
/// Bodhaine et al. (1999) Eqs. (10)–(11) (List 1968): the sea-level value with latitude
/// dependence, then a cubic in altitude.
///
/// Terms: PH-08-024
pub fn gravity(altitude: Length, latitude_rad: f64) -> f64 {
    let z = altitude.value();
    let c2 = (2.0 * latitude_rad).cos();
    let g0 = G0_CM_S2 * (1.0 - 0.002_637_3 * c2 + 0.000_005_9 * c2 * c2);
    let g_cm = g0 - (3.085_462_3e-4 + 2.27e-7 * c2) * z + (7.254e-11 + 1.0e-13 * c2) * z * z
        - (1.517e-17 + 6.0e-20 * c2) * z * z * z;
    g_cm / 100.0
}

/// Mean molecular mass of dry air (kg mol⁻¹) for a CO₂ volume fraction.
///
/// Terms: PH-08-024
pub fn dry_air_molar_mass(co2_fraction: f64) -> f64 {
    (28.959_5 + 15.055_6 * co2_fraction) * 1e-3
}

/// Number of air molecules per unit area (m⁻²) in the vertical column above a site at
/// `surface_pressure` and `altitude`, using the effective mass-weighted gravity (Bodhaine Eqs. 25–26).
///
/// Terms: PH-08-024
pub fn column_number_density(
    surface_pressure: Pressure,
    altitude: Length,
    latitude_rad: f64,
    co2_fraction: f64,
) -> ColumnDensity {
    let z_c = 0.737_37 * altitude.value() + 5517.56;
    let g = gravity(Length::new(z_c), latitude_rad);
    let m_a = dry_air_molar_mass(co2_fraction);
    let n_col = surface_pressure.value() * AVOGADRO / (m_a * g);
    ColumnDensity::new(n_col)
}

/// Rayleigh optical depth of the column for a per-molecule cross section `sigma`.
///
/// Terms: PH-08-024
pub fn rayleigh_optical_depth(
    sigma: Area,
    surface_pressure: Pressure,
    altitude: Length,
    latitude_rad: f64,
    co2_fraction: f64,
) -> f64 {
    sigma.value()
        * column_number_density(surface_pressure, altitude, latitude_rad, co2_fraction).value()
}
