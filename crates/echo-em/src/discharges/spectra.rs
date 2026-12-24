//! Representative emission-line spectra for discharge colours.
//!
//! The line lists are representative laboratory spectra of air, neon, argon
//! and an argon arc; the exact intensities are not calibrated measurements.
//!
//! Terms: PH-07-051, PH-07-052, PH-07-050, PH-07-049

/// A spectral line: wavelength in nm and relative weight.
///
/// Terms: PH-07-051, PH-07-052
pub type Line = (f64, f64);

/// Air spark / corona lines: N2 second-positive and N2+ first-negative bands
/// (representative wavelengths, weights illustrative).
///
/// Terms: PH-07-051
pub const AIR_SPARK: &[Line] = &[
    (337.1, 0.30),
    (357.7, 0.45),
    (391.4, 1.00),
    (427.8, 0.70),
    (470.9, 0.25),
    (557.7, 0.08),
    (656.3, 0.12),
];

/// Blue-violet corona lines of air (representative).
///
/// Terms: PH-07-049
pub const CORONA_AIR: &[Line] = &[(391.4, 1.00), (427.8, 0.65), (470.9, 0.20), (557.7, 0.10)];

/// Neon glow lines (red-orange, representative).
///
/// Terms: PH-07-052
pub const NEON_GLOW: &[Line] = &[
    (585.25, 1.00),
    (588.19, 0.50),
    (594.48, 0.35),
    (607.43, 0.45),
    (614.31, 0.55),
    (616.36, 0.35),
    (621.73, 0.40),
    (626.65, 0.55),
    (633.44, 0.40),
    (638.30, 0.45),
    (640.22, 0.80),
    (650.65, 0.60),
    (659.90, 0.35),
    (692.95, 0.20),
    (703.24, 0.25),
    (717.39, 0.20),
    (724.52, 0.15),
];

/// Argon glow lines (blue-purple, representative).
///
/// Terms: PH-07-052
pub const ARGON_GLOW: &[Line] = &[
    (415.86, 0.60),
    (420.07, 0.70),
    (425.94, 0.40),
    (430.01, 0.50),
    (434.81, 0.30),
    (451.07, 0.50),
    (470.23, 0.40),
    (488.00, 0.60),
    (514.53, 0.50),
    (549.59, 0.30),
    (603.21, 0.30),
    (696.54, 0.80),
    (706.72, 0.50),
    (738.40, 0.40),
    (750.39, 0.50),
    (763.51, 0.70),
    (772.38, 0.40),
    (811.53, 0.50),
];

/// White-blue arc lines (representative Ar II/Ar I mixture).
///
/// Terms: PH-07-050
pub const ARC_GLOW: &[Line] = &[
    (415.9, 0.6),
    (430.0, 0.5),
    (480.6, 0.4),
    (488.0, 0.8),
    (514.5, 0.6),
    (549.6, 0.3),
    (603.2, 0.3),
    (696.5, 0.45),
];

/// Spectral density at `lambda_nm` from lines broadened into Gaussians of
/// width `sigma_nm`.
///
/// Terms: PH-07-051
pub fn line_spectrum(lines: &[Line], sigma_nm: f64, lambda_nm: f64) -> f64 {
    if sigma_nm <= 0.0 {
        return 0.0;
    }
    let norm = 1.0 / (sigma_nm * (std::f64::consts::TAU).sqrt());
    lines.iter().fold(0.0, |acc, &(center, weight)| {
        let z = (lambda_nm - center) / sigma_nm;
        acc + weight * norm * (-0.5 * z * z).exp()
    })
}

/// Visible blackbody spectral radiance shape (per nm, arbitrary scale) at
/// temperature `t_k`, used for a glowing thermionic filament.
///
/// Terms: PH-07-053
pub fn blackbody_visible(lambda_nm: f64, t_k: f64) -> f64 {
    use crate::plasma::constants::{PLANCK, SPEED_OF_LIGHT};
    let lambda_m = lambda_nm * 1.0e-9;
    let c2 = PLANCK * SPEED_OF_LIGHT / crate::plasma::constants::BOLTZMANN;
    let exponent = c2 / (lambda_m * t_k);
    if exponent > 700.0 {
        return 0.0;
    }
    1.0 / (lambda_m.powi(5) * exponent.exp_m1())
}
