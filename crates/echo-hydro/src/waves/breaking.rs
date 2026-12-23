//! Breaking judgement for surface waves (a yes/no decision only, no breaking dynamics).
//!
//! Deep-water limit: the steepness `H / L` at which the crest becomes a 120° corner, the
//! Stokes/Michell limit, about `0.142` (Michell 1893; the value is not verified against the text).
//! Shoaling surf similarity `xi = tan(beta) / sqrt(H / L0)` with the Battjes (1974) bands
//! `xi < 0.4` spilling, `0.4 <= xi <= 2.0` plunging, `xi > 2.0` surging (not verified).
//! These are empirical thresholds. They are arguments in the judgement functions, not hidden constants.
//!
//! Terms: PH-05-038

use echo_core::units::{Dimensionless, Length};

/// Deep-water Michell steepness limit `(H / L)_max`, quoted value (unverified).
///
/// Used only as the documented default for callers; the judgement functions take the threshold.
///
/// Terms: PH-05-038
pub const MICHELL_DEEP_STEEPNESS: f64 = 0.142;

/// Whether a deep-water wave of height `height` and wavelength `wavelength` breaks, judged by
/// `H / L >= threshold`.
///
/// Terms: PH-05-038 (T0)
pub fn deep_water_breaks(
    height: Length<f64>,
    wavelength: Length<f64>,
    threshold: Dimensionless<f64>,
) -> bool {
    height.value() / wavelength.value() >= threshold.value()
}

/// Shoaling surf-similarity parameter `xi = tan(beta) / sqrt(H / L0)`.
///
/// `beta` is the beach slope (rad), `H` the wave height at the slope, `L0` the deep-water
/// wavelength.
///
/// Terms: PH-05-038 (T1)
pub fn surf_similarity(beach_slope: f64, height: Length<f64>, deep_wavelength: Length<f64>) -> f64 {
    beach_slope.tan() / (height.value() / deep_wavelength.value()).sqrt()
}

/// Breaker type in the Battjes (1974) classification.
///
/// Terms: PH-05-038 (T1)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakerType {
    /// `xi < 0.4`: foam spills down the front.
    Spilling,
    /// `0.4 <= xi <= 2.0`: the crest curls over and plunges.
    Plunging,
    /// `xi > 2.0`: the wave surges up the slope without breaking the crest.
    Surging,
}

/// Classifies the breaker from the surf similarity parameter (bands as in the module docs).
///
/// Terms: PH-05-038 (T1)
pub fn classify_breaker(xi: f64) -> BreakerType {
    if xi < 0.4 {
        BreakerType::Spilling
    } else if xi <= 2.0 {
        BreakerType::Plunging
    } else {
        BreakerType::Surging
    }
}
