//! Render pipeline: spectral path tracing → thin lens → sensor → RAW, and the sRGB preview.
//!
//! Estimator. Each sample draws a sensor position (jittered in its pixel), a lens point, and
//! a hero-wavelength set. The path tracer returns the radiance `L_i` at the four sampled
//! wavelengths. The camera equation turns `L_i` into a sensor irradiance `E_i` (paraxial thin
//! lens, uniform-radiance form of T-0026, with the field angle of the sensor point).
//!
//! Hero wavelengths are marginally uniform on `[360, 830)` nm, so `BAND · g(λ_i)` is an
//! unbiased estimate of `∫ g dλ` with `BAND = 470 nm`. The expected photoelectrons are then
//!
//! `μ = A · t · mean_{samples, i} [ BAND · QE(λ_i) · E_i · λ_i / (h c) ]`
//!
//! and the preview XYZ uses `mean [ BAND · E_i · x̄(λ_i) ]`, with the same weighting. Both are
//! averaged per sample, so the wavelength-dependent weights are applied before averaging.
//!
//! Random numbers. The camera stream is keyed by pixel and sample (jitter, hero, lens). The
//! path tracer uses its own stream, and the sensor noise uses a third one. Results do not
//! depend on the thread count.
//!
//! Terms: PH-08-001, PH-08-038, PH-08-085, PH-08-087, PH-28-001, PH-28-007, PH-20-004, PH-28-004

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{LAMBDA_RANGE_NM, SampledWavelengths, cie1931_2deg};
use echo_core::units::Length;
use echo_light::geometry::Ray;
use echo_light::integrator::trace_path;
use echo_observer::camera::{camera_equation_spectral_irradiance, sample_unit_disk};
use echo_observer::output::white_balance::{self, SourceWhite, WhiteBalanceRecord};
use echo_observer::output::{Develop, LinearSrgbImage};
use echo_observer::sensor::read_frame;

use crate::setup::{LensOptics, RenderSetup};
use crate::{CliError, caustics, err, reference};

/// Random stream of the camera (jitter, hero wavelength, lens sample).
const STREAM_CAMERA: u32 = 2;
/// Random stream of the path tracer.
const STREAM_PATH: u32 = 3;
/// Random stream of the sensor noise.
const STREAM_SENSOR: u32 = 4;
/// Width of the sampled wavelength range in metres (`470 nm`).
pub(crate) const BAND_M: f64 = LAMBDA_RANGE_NM * 1e-9;

/// Result of one render.
pub struct Frame {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// RAW digital numbers, row-major from the top row.
    pub raw: Vec<u16>,
    /// Expected photoelectrons per pixel before noise (for checks).
    pub expected_e: Vec<f64>,
    /// Linear sRGB preview, before the develop step.
    pub preview: LinearSrgbImage,
    /// Develop step of the preview (non-physical).
    pub develop: Develop,
    /// Record of the preview white balance, when it was applied.
    pub white_balance: Option<WhiteBalanceRecord>,
}

/// Renders `setup` with `threads` worker threads.
///
/// The expected photoelectrons are the path tracer's plus, when the caustic estimator is on,
/// the light tracer's. The two classes of paths are disjoint (ADR-0004), so the sum is the
/// unbiased estimate of the whole.
///
/// Terms: PH-08-001, PH-28-004, PH-28-009
pub fn render(setup: &RenderSetup, threads: usize) -> Result<Frame, CliError> {
    let (mut expected_e, mut xyz) = estimate(setup, threads)?;
    if let Some(light) = &setup.caustic_light {
        let (mu_light, xyz_light) = caustics::light_image(setup, light, threads)?;
        for (a, b) in expected_e.iter_mut().zip(mu_light) {
            *a += b;
        }
        for (a, b) in xyz.iter_mut().zip(xyz_light) {
            for k in 0..3 {
                a[k] += b[k];
            }
        }
    }
    let mut record = None;
    if setup.white_balance {
        let source =
            white_balance::sun_white_xyz(&setup.sun_model, &setup.constants).map_err(err)?;
        let (adapted, rec) =
            white_balance::white_balance(&xyz, SourceWhite::Illuminant(source)).map_err(err)?;
        xyz = adapted;
        record = Some(rec);
    }
    let raw = read_frame(&setup.sensor, &expected_e, setup.seed, STREAM_SENSOR).map_err(err)?;
    let preview = LinearSrgbImage::from_xyz(setup.width, setup.height, &xyz).map_err(err)?;
    let develop = Develop {
        exposure: reference::preview_exposure(setup),
    };
    Ok(Frame {
        width: setup.width,
        height: setup.height,
        raw,
        expected_e,
        preview,
        develop,
        white_balance: record,
    })
}

/// Expected photoelectrons and preview XYZ per pixel, row-major.
fn estimate(setup: &RenderSetup, threads: usize) -> Result<(Vec<f64>, Vec<[f64; 3]>), CliError> {
    let total = setup.width * setup.height;
    let mut mu = vec![0.0; total];
    let mut xyz = vec![[0.0; 3]; total];
    let threads = threads.clamp(1, total);
    let chunk = total.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk_index, (mu_chunk, xyz_chunk)) in
            mu.chunks_mut(chunk).zip(xyz.chunks_mut(chunk)).enumerate()
        {
            scope.spawn(move || {
                let base = chunk_index * chunk;
                for (offset, (m, c)) in mu_chunk.iter_mut().zip(xyz_chunk.iter_mut()).enumerate() {
                    let index = base + offset;
                    let (m_value, c_value) = shade_pixel(
                        setup,
                        index as u32,
                        index % setup.width,
                        index / setup.width,
                    );
                    *m = m_value;
                    *c = c_value;
                }
            });
        }
    });
    Ok((mu, xyz))
}

/// Expected photoelectrons and preview XYZ of one pixel.
fn shade_pixel(setup: &RenderSetup, pixel: u32, px: usize, py: usize) -> (f64, [f64; 3]) {
    if let Some(lens) = &setup.lens {
        return shade_pixel_lens(setup, lens, pixel, px, py);
    }
    let camera_rng = Rng::new(setup.seed, STREAM_CAMERA);
    let path_rng = Rng::new(setup.seed, STREAM_PATH);
    let (w, h) = (setup.width as f64, setup.height as f64);
    let (pitch_x, pitch_y) = (setup.pitch.0.value(), setup.pitch.1.value());
    let cam = &setup.camera;
    let m = cam.magnification();
    let n = cam.f_number();
    let v = cam.sensor_distance().value();
    let (h_planck, c_light) = (setup.constants.h.value(), setup.constants.c.value());
    let exposure_area = setup.sensor.pixel_area.value() * setup.sensor.exposure.value();
    let cmf = cie1931_2deg();

    let mut mu_sum = 0.0;
    let mut xyz_sum = [0.0; 3];
    for s in 0..setup.spp {
        let jx = camera_rng.uniform_f64(pixel, s, 0);
        let jy = camera_rng.uniform_f64(pixel, s, 1);
        let u_hero = camera_rng.uniform_f64(pixel, s, 2);
        let lens = sample_unit_disk(
            camera_rng.uniform_f64(pixel, s, 3),
            camera_rng.uniform_f64(pixel, s, 4),
        );

        let sx = (px as f64 + jx - 0.5 * w) * pitch_x;
        let sy = (py as f64 + jy - 0.5 * h) * pitch_y;
        let ray = primary_ray(setup, sx, sy, lens);
        let waves = SampledWavelengths::<4>::sample_hero(u_hero);
        let radiance = trace_path(&setup.scene, ray, &waves, &path_rng, pixel, s, &setup.path);

        let field_angle = (sx * sx + sy * sy).sqrt().atan2(v);
        let lambdas = waves.wavelengths();
        for i in 0..4 {
            let e =
                camera_equation_spectral_irradiance(radiance[i], 1.0, n, m, field_angle).value();
            let lambda = lambdas[i];
            mu_sum += e * setup.qe.eval(lambda) * lambda.value() / (h_planck * c_light);
            let [x_bar, y_bar, z_bar] = cmf.eval(lambda);
            xyz_sum[0] += e * x_bar;
            xyz_sum[1] += e * y_bar;
            xyz_sum[2] += e * z_bar;
        }
    }

    let norm = BAND_M / (f64::from(setup.spp) * 4.0);
    (
        norm * mu_sum * exposure_area,
        [xyz_sum[0] * norm, xyz_sum[1] * norm, xyz_sum[2] * norm],
    )
}

/// Expected photoelectrons and preview XYZ of one pixel through a sequential lens (T-0050).
///
/// Each sample jitters its sensor point in the pixel and draws a point on the cap of the first
/// surface ([`echo_observer::lens_camera::LensCamera::sample_ray`]). The refraction depends on
/// the wavelength, so each sample carries one wavelength only, uniform over the sampled range,
/// with irradiance `E = weight · L`. The path tracer runs with a single wavelength (`N = 1`).
/// It must not run with four: after a dispersive vertex it multiplies the hero by 4 to stand for
/// the other three, and reading only the hero slot would then count it four times.
/// Vignetted samples count with zero radiance. The camera equation is not used: the lens weight already holds
/// the geometry and the cos⁴ fall-off.
///
/// Terms: PH-08-047, PH-28-007, PH-28-004
fn shade_pixel_lens(
    setup: &RenderSetup,
    lens: &LensOptics,
    pixel: u32,
    px: usize,
    py: usize,
) -> (f64, [f64; 3]) {
    let camera_rng = Rng::new(setup.seed, STREAM_CAMERA);
    let path_rng = Rng::new(setup.seed, STREAM_PATH);
    let (w, h) = (setup.width as f64, setup.height as f64);
    let (pitch_x, pitch_y) = (setup.pitch.0.value(), setup.pitch.1.value());
    let (h_planck, c_light) = (setup.constants.h.value(), setup.constants.c.value());
    let exposure_area = setup.sensor.pixel_area.value() * setup.sensor.exposure.value();
    let cmf = cie1931_2deg();

    let mut mu_sum = 0.0;
    let mut xyz_sum = [0.0; 3];
    for s in 0..setup.spp {
        let jx = camera_rng.uniform_f64(pixel, s, 0);
        let jy = camera_rng.uniform_f64(pixel, s, 1);
        let u_hero = camera_rng.uniform_f64(pixel, s, 2);
        let lens_uv = (
            camera_rng.uniform_f64(pixel, s, 3),
            camera_rng.uniform_f64(pixel, s, 4),
        );

        let sx = (px as f64 + jx - 0.5 * w) * pitch_x;
        let sy = (py as f64 + jy - 0.5 * h) * pitch_y;
        let waves = SampledWavelengths::<1>::sample_hero(u_hero);
        let lambda = waves.wavelengths()[0];
        let sample = lens
            .camera
            .sample_ray(Length::new(sx), Length::new(sy), lambda, lens_uv)
            .expect("sensor position is inside the sensor");
        let radiance = match sample.ray {
            Some(r) => {
                let ray = lens_world_ray(setup, lens, r);
                trace_path(&setup.scene, ray, &waves, &path_rng, pixel, s, &setup.path)[0].value()
            }
            None => 0.0,
        };
        let e = sample.weight.value() * radiance;
        mu_sum += e * setup.qe.eval(lambda) * lambda.value() / (h_planck * c_light);
        let [x_bar, y_bar, z_bar] = cmf.eval(lambda);
        xyz_sum[0] += e * x_bar;
        xyz_sum[1] += e * y_bar;
        xyz_sum[2] += e * z_bar;
    }

    let norm = BAND_M / f64::from(setup.spp);
    (
        norm * mu_sum * exposure_area,
        [xyz_sum[0] * norm, xyz_sum[1] * norm, xyz_sum[2] * norm],
    )
}

/// World-space ray of a lens-camera object-space ray (lens frame of [`LensOptics::axes`]).
fn lens_world_ray(setup: &RenderSetup, lens: &LensOptics, r: echo_observer::lens::Ray) -> Ray {
    let [ex, ey, ez] = lens.axes;
    let o = r.origin.map(|l| l.value());
    let d = r.direction;
    let origin: Vec3<f64> = setup.eye + ex * o[0] + ey * o[1] + ez * o[2];
    let dir: Vec3<f64> = (ex * d[0] + ey * d[1] + ez * d[2]).normalized();
    Ray::new(origin, dir)
}

/// World-space ray through the lens for sensor position `(sx, sy)` (m) and lens sample `lens`.
fn primary_ray(setup: &RenderSetup, sx: f64, sy: f64, lens: (f64, f64)) -> Ray {
    let r = setup
        .camera
        .generate_ray(Length::new(sx), Length::new(sy), lens)
        .expect("sensor position is inside the sensor");
    let [ex, ey, ez] = setup.axes;
    let origin: Vec3<f64> = setup.eye + ex * r.origin.x + ey * r.origin.y + ez * r.origin.z;
    let dir: Vec3<f64> = ex * r.direction.x + ey * r.direction.y + ez * r.direction.z;
    Ray::new(origin, dir)
}
