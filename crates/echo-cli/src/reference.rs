//! Closed-form predictions for the first image (T-0037). They do not run the path tracer.
//!
//! - Ground radiance. A Lambertian ground of albedo ρ under the Sun of angular radius α at
//!   zenith angle θ_z, with no occluder and a black sky, has `L(λ) = ρ sin²α B(λ, T_eff) cos θ_z`.
//!   This follows from the T0 disk irradiance `E = π sin²α B cos θ_z` (see
//!   `echo_light::integrator::sun`, checked by `tests/sun_nee.rs`).
//! - Sensor irradiance. For uniform radiance, the thin-lens camera equation (T-0026) gives
//!   `E = π L T cos⁴θ / (4 N² (1 + m)²)` at field angle θ.
//! - Photoelectrons. `μ = expected_photoelectrons(E(λ), QE, A, t)` on the axis, then averaged
//!   over the pixel centres with the `cos⁴θ` factor.
//! - DN. `DN = black level + μ / gain` (no dark current, no saturation, noise averages to zero).
//!
//! The preview develop factor maps an 18 % grey card in place of the ground to 18 % (the sunny-16
//! convention). It is a non-physical display choice and is written to the metadata.
//!
//! Terms: PH-08-087, PH-08-059, PH-28-001, PH-28-007, PH-20-004, PH-28-004

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Length, SpectralRadiance};
use echo_observer::camera::camera_equation_spectral_irradiance;
use echo_observer::sensor::expected_photoelectrons;
use echo_optmat::emission::planck::spectral_radiance;

use crate::setup::RenderSetup;

/// Luminance of an 18 % grey card, the target of the preview develop step.
const MID_GREY: f64 = 0.18;

/// Spectral radiance of the unoccluded ground, W sr⁻¹ m⁻² m⁻¹.
///
/// Terms: PH-08-058, PH-08-087
pub fn ground_radiance(setup: &RenderSetup, lambda: Length) -> SpectralRadiance {
    let b = spectral_radiance(&setup.constants, lambda, setup.sun_model.t_eff).value();
    let sin2 = setup.sun_half_angle.sin().powi(2);
    // The unit direction's y component is cos θ_z (the ground normal is +y).
    let cos_zenith = setup.sun_direction.y;
    SpectralRadiance::new(setup.ground_albedo * sin2 * b * cos_zenith)
}

/// Sensor irradiance on the optical axis, sampled at 1 nm over the visible range.
///
/// Terms: PH-28-001, PH-08-087
pub fn axis_irradiance_table(setup: &RenderSetup) -> Vec<(Length, SpectralRadiance)> {
    let cam = &setup.camera;
    (360..=830)
        .map(|nm| {
            let lambda = Length::new(f64::from(nm) * 1e-9);
            let e = camera_equation_spectral_irradiance(
                ground_radiance(setup, lambda),
                1.0,
                cam.f_number(),
                cam.magnification(),
                0.0,
            );
            (lambda, e)
        })
        .collect()
}

/// Predicted expected photoelectrons of each pixel of the unoccluded ground, row-major.
///
/// Terms: PH-20-004, PH-28-007
pub fn predicted_expected_e(setup: &RenderSetup) -> Vec<f64> {
    let table = axis_irradiance_table(setup);
    let mu_axis = expected_photoelectrons(
        &table,
        &setup.qe,
        setup.sensor.pixel_area,
        setup.sensor.exposure,
    )
    .expect("axis irradiance table is valid");
    let v = setup.camera.sensor_distance().value();
    let (w, h) = (setup.width as f64, setup.height as f64);
    let (pitch_x, pitch_y) = (setup.pitch.0.value(), setup.pitch.1.value());
    let mut out = Vec::with_capacity(setup.width * setup.height);
    for py in 0..setup.height {
        for px in 0..setup.width {
            let sx = (px as f64 + 0.5 - 0.5 * w) * pitch_x;
            let sy = (py as f64 + 0.5 - 0.5 * h) * pitch_y;
            let cos2 = v * v / (v * v + sx * sx + sy * sy);
            out.push(mu_axis * cos2 * cos2);
        }
    }
    out
}

/// Predicted mean RAW digital number of the unoccluded ground, over the whole frame.
///
/// Terms: PH-28-004, PH-20-004
pub fn predicted_ground_mean_dn(setup: &RenderSetup) -> f64 {
    let mu = predicted_expected_e(setup);
    let mean_mu = mu.iter().sum::<f64>() / mu.len() as f64;
    f64::from(setup.sensor.black_level_dn) + mean_mu / setup.sensor.gain_e_per_dn
}

/// Shutter time in units of the sunny-16 time.
///
/// Terms: PH-28-004
pub fn exposure_gain(setup: &RenderSetup) -> f64 {
    setup.sensor.exposure.value() / setup.sunny16.value()
}

/// Develop factor that maps an 18 % grey card, lit like the unoccluded ground, to 18 %.
/// Reflectances then keep their value on the display.
///
/// Terms: PH-16-013, PH-28-013
pub fn preview_exposure(setup: &RenderSetup) -> f64 {
    let cmf = cie1931_2deg();
    let y_ref: f64 = axis_irradiance_table(setup)
        .iter()
        .map(|&(lambda, e)| cmf.eval(lambda)[1] * e.value())
        .sum::<f64>()
        * 1e-9;
    // `y_ref` is the ground's luminance. An 18 % card in its place would have `MID_GREY / albedo`
    // of it, and the card is what the convention maps to 18 %.
    MID_GREY / y_ref * (setup.ground_albedo / MID_GREY) * exposure_gain(setup)
}
