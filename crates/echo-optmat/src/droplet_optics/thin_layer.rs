//! Single scattering from an optically thin layer of drops (a rain curtain), and
//! the sum with a sky background, per wavelength.
//!
//! For a layer with `N` drops per unit area of the beam, each with the
//! number-averaged differential cross section `dC/dOmega(theta)` (m² sr⁻¹, see
//! [`super::phase::mixture_phase`] with weights summing to 1), the optical depth is
//! `tau = N C_sca`. The single-scattered radiance of the layer seen in the scattering
//! direction `theta` is the scattered power per unit solid angle per unit area of the
//! beam (the layer's projected area seen by the observer equals the beam area):
//!
//! `L(theta) = E N dC/dOmega(theta)`,
//!
//! where `E` is the solar irradiance perpendicular to the beam. With the phase
//! function `p = dC/dOmega / C_sca` this is `L = E tau p(theta)`, and it integrates
//! over the sphere to `E tau` (energy conservation of single scattering). The
//! `1/(4 pi)` of the phase-function form of the radiative-transfer equation is absorbed
//! in the normalization `int p dOmega = 1`, so it does not appear here.
//!
//! Units (all `f64`, no unit type for spectral quantities in `echo-core` yet):
//! `E` in W m⁻² nm⁻¹, `N` in m⁻², `dC/dOmega` in m² sr⁻¹, `L` in W m⁻² nm⁻¹ sr⁻¹
//! (per unit projected area of the layer).
//!
//! The single-scattering assumption is valid for `tau << 1` (no multiple scattering;
//! the layer is not a participating medium solver).
//!
//! Terms: PH-08-053, PH-08-112

/// Single-scattered radiance `L = E N dC/dOmega` at one wavelength and angle.
///
/// Terms: PH-08-053
pub fn single_scatter_radiance(irradiance: f64, drops_per_area: f64, differential: f64) -> f64 {
    irradiance * drops_per_area * differential
}

/// Sky background radiance at one wavelength, from the caller (a measured or modelled
/// value; this function only checks it is finite and non-negative).
///
/// Terms: PH-08-112
pub fn sky_background(value: f64) -> Option<f64> {
    if value.is_finite() && value >= 0.0 {
        Some(value)
    } else {
        None
    }
}
