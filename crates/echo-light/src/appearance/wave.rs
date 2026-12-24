//! Wave-optical appearance helpers: a thin dielectric film in air (soap film) and a blazed
//! diffraction grating. The heavy lifting is done by `echo_optmat::thinfilm` and
//! `echo_optmat::wave_optics`; this module fixes the appearance-level conventions.
//!
//! Terms: PH-08-003

use echo_core::units::Length;
use echo_optmat::thinfilm::{self, Complex, Layer, Polarization, Stack};
use echo_optmat::wave_optics::WaveError;
use echo_optmat::wave_optics::grating;

use super::{AppearanceError, finite_positive};

/// Real refractive index of water in the visible (around 1.33 at 589 nm).
///
/// Source: refractive index of liquid water at 20 °C, n_D ≈ 1.333 (standard value, 未照合).
pub const WATER_FILM_INDEX: f64 = 1.333;

/// Stack of a free-standing soap/water film in air at normal incidence, with film index
/// `film_index` and thickness `thickness_m` (m). Substrate and incident media are air (n = 1).
///
/// Terms: PH-08-003
pub fn free_film_stack(thickness_m: f64, film_index: f64) -> Result<Stack, AppearanceError> {
    finite_positive("film thickness", thickness_m)?;
    finite_positive("film index", film_index)?;
    Ok(Stack {
        incident: Complex::real(1.0),
        layers: vec![Layer {
            index: Complex::real(film_index),
            thickness: Length::new(thickness_m),
        }],
        substrate: Complex::real(1.0),
    })
}

/// Unpolarized reflectance of a free-standing thin film in air at normal incidence for
/// wavelength `lambda_m` (m), thickness `thickness_m` (m) and real index `film_index`.
///
/// The reflectance comes from the characteristic-matrix model in `echo_optmat::thinfilm`;
/// the film is lossless, so R + T = 1 up to rounding.
///
/// Terms: PH-08-003
pub fn free_film_reflectance(
    thickness_m: f64,
    film_index: f64,
    lambda_m: f64,
) -> Result<f64, AppearanceError> {
    finite_positive("wavelength", lambda_m)?;
    let stack = free_film_stack(thickness_m, film_index)?;
    let wave = Length::new(lambda_m);
    let s = thinfilm::response(&stack, 0.0, wave, Polarization::S)
        .map_err(|e| AppearanceError::new(format!("thin film: {e:?}")))?;
    let p = thinfilm::response(&stack, 0.0, wave, Polarization::P)
        .map_err(|e| AppearanceError::new(format!("thin film: {e:?}")))?;
    Ok(0.5 * (s.reflectance + p.reflectance))
}

/// Scalar diffraction efficiency of order `order` of an ideal blazed (sawtooth) grating with
/// phase depth `phase_depth_cycles` (cycles), from `echo_optmat::wave_optics::grating`.
///
/// Terms: PH-08-003
pub fn blazed_order_efficiency(phase_depth_cycles: f64, order: i32) -> f64 {
    grating::sawtooth_efficiency(phase_depth_cycles, order)
}

/// Normalized Fraunhofer intensity of `slits` equal slits of width `width_m` and pitch
/// `pitch_m` (m) at wavelength `lambda_m` (m) and angle `theta` (rad) from the normal.
///
/// Terms: PH-08-003
pub fn multi_slit_intensity(
    slits: u32,
    pitch_m: f64,
    width_m: f64,
    lambda_m: f64,
    theta: f64,
) -> Result<f64, WaveError> {
    echo_optmat::wave_optics::aperture::multi_slit_intensity(
        slits,
        Length::new(pitch_m),
        Length::new(width_m),
        Length::new(lambda_m),
        theta,
    )
}

/// Angle of diffraction order `order` for a grating of pitch `pitch_m` at wavelength
/// `lambda_m`, in radians from the normal, or `None` when the order is evanescent.
///
/// Terms: PH-08-003
pub fn grating_order_angle(
    pitch_m: f64,
    lambda_m: f64,
    order: i32,
) -> Result<Option<f64>, WaveError> {
    grating::order_angle(Length::new(pitch_m), Length::new(lambda_m), order, 0.0)
}

/// Phase depth in cycles of a blazed transmission grating of relief height `height_m` (m) and
/// index contrast `index_minus_one = n - 1` at wavelength `lambda_m` (m).
///
/// Terms: PH-08-003
pub fn blazed_phase_depth(
    index_minus_one: f64,
    height_m: f64,
    lambda_m: f64,
) -> Result<f64, WaveError> {
    grating::phase_depth_cycles(
        index_minus_one,
        Length::new(height_m),
        Length::new(lambda_m),
    )
}
