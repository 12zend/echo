//! Flame emission: soot continuum (PH-12-009), CH* and C₂* bands (PH-12-010), and the colour
//! of a spectrum (CIE 1931 → linear sRGB).
//!
//! A band is a normalised Gaussian line shape `g(λ)` (per metre) times an integrated
//! volumetric intensity `S` (W m⁻³ sr⁻¹) given as an argument; its emission coefficient is
//! `j_λ = S g(λ)`. The soot continuum is local thermal emission, `j_λ = κ_λ I_b(λ, T)`
//! (Kirchhoff's law at the local temperature).
//!
//! The colour pipeline uses the official CIE 1931 2° colour-matching functions embedded in
//! `echo_core::spectral` (CIE 018:2019 table). The linear XYZ → sRGB matrix is the standard
//! D65 matrix of IEC 61966-2-1 (unverified text). The brightness is set by one scalar only,
//! applied by the caller.
//!
//! Terms: PH-12-009, PH-12-010

use echo_core::spectral::{Spectrum, spectrum_to_xyz};
use echo_core::units::{Length, SpectralRadiance, Temperature};

use super::DiffusionError;
use super::radiation::{PathSegment, SpectralEmission, planck_spectral_radiance};
use super::soot::rayleigh_absorption_coefficient;
use echo_core::units::Dimensionless;

/// Sum of the CIE 1931 `ȳ` over 360–830 nm at 1 nm, for an equal-energy spectrum of 1
/// (from the `echo_core::spectral::xyz` documentation). Dividing by it gives `Y = 1`
/// for an equal-energy spectrum.
///
/// Terms: PH-16-013
pub const EQUAL_ENERGY_Y: f64 = 106.8569;

/// An emission band: centre, Gaussian width (standard deviation) and integrated intensity.
///
/// Terms: PH-12-010
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Band {
    /// Centre wavelength of the band (for example 431 nm for CH*, 516 nm for C₂*).
    pub centre: Length,
    /// Gaussian standard deviation of the line shape.
    pub sigma: Length,
    /// Integrated volumetric intensity `S` over the band, W m⁻³ sr⁻¹ (given as an argument).
    pub strength: SpectralRadiance,
}

/// Band emission coefficient `j_λ = S g(λ)`, with `g` normalised per metre.
///
/// Terms: PH-12-010
pub fn band_emission(band: &Band, wavelength: Length) -> Result<SpectralEmission, DiffusionError> {
    let sigma = band.sigma.value();
    if !(sigma.is_finite() && sigma > 0.0) {
        return Err(DiffusionError::OutOfRange {
            quantity: "band sigma",
            value: sigma,
        });
    }
    let z = (wavelength.value() - band.centre.value()) / sigma;
    let g = (-0.5 * z * z).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt());
    Ok(SpectralEmission::new(band.strength.value() * g))
}

/// Thermal emission of soot, `j_λ = κ_λ I_b(λ, T)` (PH-12-009).
///
/// Terms: PH-12-009
pub fn soot_emission(
    volume_fraction: Dimensionless,
    temperature: Temperature,
    wavelength: Length,
) -> Result<SpectralEmission, DiffusionError> {
    let kappa = rayleigh_absorption_coefficient(volume_fraction, wavelength)?.value();
    let ib = planck_spectral_radiance(wavelength, temperature)?.value();
    Ok(SpectralEmission::new(kappa * ib))
}

/// Segment of a ray through soot at `volume_fraction` and `temperature` with a band
/// added, for one wavelength. Convenience for the flame model.
///
/// Terms: PH-12-009, PH-12-010
pub fn flame_segment(
    length: Length,
    volume_fraction: Dimensionless,
    temperature: Temperature,
    bands: &[Band],
    wavelength: Length,
) -> Result<PathSegment, DiffusionError> {
    let mut emission = soot_emission(volume_fraction, temperature, wavelength)?.value();
    for band in bands {
        emission += band_emission(band, wavelength)?.value();
    }
    let kappa = rayleigh_absorption_coefficient(volume_fraction, wavelength)?;
    Ok(PathSegment {
        length,
        absorption: kappa,
        emission: SpectralEmission::new(emission),
    })
}

/// CIE 1931 XYZ of a spectrum given as `(wavelength, value)` control points, divided by
/// [`EQUAL_ENERGY_Y`] so that an equal-energy spectrum of 1 has `Y = 1`.
///
/// Terms: PH-16-013
pub fn xyz_of_spectrum(points: &[(Length, f64)]) -> Result<[f64; 3], DiffusionError> {
    let spectrum = Spectrum::new(points).map_err(|_| DiffusionError::OutOfRange {
        quantity: "spectrum",
        value: f64::NAN,
    })?;
    let xyz = spectrum_to_xyz(&spectrum);
    Ok(xyz.map(|v| v / EQUAL_ENERGY_Y))
}

/// CIE 1931 chromaticity `(x, y)` of an XYZ triple.
///
/// Terms: PH-16-013
pub fn chromaticity(xyz: [f64; 3]) -> (f64, f64) {
    let sum = xyz[0] + xyz[1] + xyz[2];
    (xyz[0] / sum, xyz[1] / sum)
}

/// CIE 1960 `(u, v)` of an XYZ triple, used for distances to the Planckian locus.
///
/// Terms: PH-16-013
pub fn uv_1960(xyz: [f64; 3]) -> (f64, f64) {
    let [x, y, z] = xyz;
    let d = x + 15.0 * y + 3.0 * z;
    (4.0 * x / d, 6.0 * y / d)
}

/// Linear sRGB (D65 primaries, unclipped) of an XYZ triple, `Y` in the same units.
///
/// Terms: PH-16-013
pub fn xyz_to_linear_srgb(xyz: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = xyz;
    [
        3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z,
        -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z,
        0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z,
    ]
}

/// The sRGB transfer function, for a linear value clipped to `[0, 1]`.
///
/// Terms: PH-16-013
pub fn srgb_encode(linear: f64) -> f64 {
    let c = linear.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}
