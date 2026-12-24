//! Cosmic-ray air shower longitudinal development (PH-02-053).
//!
//! T0 Heitler model: `N_max = E_0 / E_c` and `X_max = X_0 ln(E_0 / E_c)`.
//! T1 Gaisser–Hillas shape:
//! `N(X) = N_max [(X - X_1)/(X_max - X_1)]^((X_max - X_1)/λ) exp((X_max - X)/λ)`
//! with `X_1 = 0`. Mass depths are SI `f64` in kg m⁻² (1 g cm⁻² = 10 kg m⁻²).
//! Air values from the card: `X_0 = 36.6 g cm⁻²`, `E_c = 81 MeV`,
//! vertical sea-level depth `1033 g cm⁻²`, `λ = 70 g cm⁻²` (not checked).
//!
//! Terms: PH-02-053

use echo_core::units::Energy;

use crate::radiation::MEV_IN_J;

/// Air radiation length `X_0 = 36.6 g cm⁻²` in kg m⁻² (card value, not checked).
///
/// Terms: PH-02-053
pub const AIR_RADIATION_LENGTH_KG_M2: f64 = 366.0;

/// Air critical energy `E_c = 81 MeV` (J), card value (not checked).
///
/// Terms: PH-02-053
pub fn air_critical_energy() -> Energy {
    Energy::new(81.0 * MEV_IN_J)
}

/// Vertical sea-level atmospheric depth `1033 g cm⁻²` in kg m⁻² (not checked).
///
/// Terms: PH-02-053
pub const SEA_LEVEL_VERTICAL_DEPTH_KG_M2: f64 = 10_330.0;

/// Gaisser–Hillas absorption length `λ = 70 g cm⁻²` in kg m⁻² (not checked).
///
/// Terms: PH-02-053
pub const AIR_ABSORPTION_LENGTH_KG_M2: f64 = 700.0;

/// Heitler maximum particle count `N_max = E_0 / E_c`.
///
/// Terms: PH-02-053
pub fn heitler_nmax(primary: Energy, critical: Energy) -> f64 {
    if critical.value() <= 0.0 {
        return 0.0;
    }
    primary.value() / critical.value()
}

/// Heitler depth of maximum `X_max = X_0 ln(E_0 / E_c)` in kg m⁻².
///
/// Returns zero when `E_0 <= E_c`.
///
/// Terms: PH-02-053
pub fn heitler_xmax(primary: Energy, critical: Energy, radiation_length: f64) -> f64 {
    if primary.value() <= critical.value() || critical.value() <= 0.0 {
        return 0.0;
    }
    radiation_length * (primary.value() / critical.value()).ln()
}

/// Slant atmospheric depth `X_vertical / cos θ` in kg m⁻².
///
/// Terms: PH-02-053
pub fn slant_depth(vertical_depth: f64, zenith_rad: f64) -> f64 {
    let c = zenith_rad.cos();
    if c > 0.0 {
        vertical_depth / c
    } else {
        f64::INFINITY
    }
}

/// Gaisser–Hillas particle number `N(X)` at slant mass depth `depth` (kg m⁻²).
///
/// Uses `X_1 = 0`. Returns zero for non-positive depths or when
/// `E_0 <= E_c`.
///
/// Terms: PH-02-053
pub fn gaisser_hillas(
    primary: Energy,
    critical: Energy,
    radiation_length: f64,
    absorption_length: f64,
    depth: f64,
) -> f64 {
    let xmax = heitler_xmax(primary, critical, radiation_length);
    if !xmax.is_finite()
        || !depth.is_finite()
        || !absorption_length.is_finite()
        || xmax <= 0.0
        || depth <= 0.0
        || absorption_length <= 0.0
    {
        return 0.0;
    }
    let nmax = heitler_nmax(primary, critical);
    let power = xmax / absorption_length;
    let u = depth / xmax;
    nmax * u.powf(power) * ((xmax - depth) / absorption_length).exp()
}

/// Heitler splitting length `X_0 ln 2` in kg m⁻².
///
/// Each particle splits into two with half energy per splitting length, so the
/// particle count doubles and the energy halves; this gives the same `X_max`
/// and `N_max` as the Heitler closed form.
///
/// Terms: PH-02-053
pub fn splitting_length(radiation_length: f64) -> f64 {
    radiation_length * std::f64::consts::LN_2
}
