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
//! Every one of the four slots counts, also after a dispersive vertex. The path tracer then
//! carries only the hero and multiplies it by 4, so the slots are `[4 L_hero, 0, 0, 0]` for that
//! path. Summing the slots is unbiased; reading only slot 0 would count the hero four times.
//!
//! Options of T-0065. The spectral EXR (`output.spectral_exr`) bins the slot irradiances
//! `BAND · E_i / (4 spp · Δλ_bin)` (physical, no develop). The CFA (`sensor.cfa`) keeps the
//! per-channel `μ_c` at each photosite and demosaics a preview in sensor space. The polarizer
//! (`camera.polarizer_deg`) replaces `L_i` by the transmitted intensity of an ideal linear
//! polarizer, `½ (S0 + S1 cos 2θ + S2 sin 2θ)` from the polarized path tracer (ADR-0005).
//!
//! Random numbers. The camera stream is keyed by pixel and sample (jitter, hero, lens). The
//! path tracer uses its own stream, and the sensor noise uses a third one. Results do not
//! depend on the thread count.
//!
//! Terms: PH-08-001, PH-08-038, PH-08-085, PH-08-087, PH-28-001, PH-28-007, PH-20-004, PH-28-004,
//! PH-28-010, PH-08-033

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{LAMBDA_RANGE_NM, SampledWavelengths, cie1931_2deg};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::Ray;
use echo_light::integrator::extended::look;
use echo_light::integrator::polarized::trace_path_polarized;
use echo_light::integrator::{HeroStrata, trace_path, trace_path_mapped};
use echo_observer::camera::{camera_equation_spectral_irradiance, sample_unit_disk};
use echo_observer::output::demosaic::bilinear;
use echo_observer::output::denoise::Look;
use echo_observer::output::white_balance::{self, SourceWhite, WhiteBalanceRecord};
use echo_observer::output::{Develop, LinearSrgbImage};
use echo_observer::sensor::cfa::{BayerPattern, Channel};
use echo_observer::sensor::{expected_photoelectrons, read_frame};

use crate::setup::{CfaSetup, LensOptics, RenderSetup};
use crate::{CliError, caustics, err, reference};

/// Random stream of the camera (jitter, hero wavelength, lens sample).
const STREAM_CAMERA: u32 = 2;
/// Random stream of the path tracer.
const STREAM_PATH: u32 = 3;
/// Random stream of the sensor noise.
const STREAM_SENSOR: u32 = 4;
/// Width of the sampled wavelength range in metres (`470 nm`).
pub(crate) const BAND_M: f64 = LAMBDA_RANGE_NM * 1e-9;
/// Luminance of an 18 % grey card, the target of the CFA preview develop step.
const MID_GREY: f64 = 0.18;

/// Result of one render.
pub struct Frame {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// RAW digital numbers, row-major from the top row.
    pub raw: Vec<u16>,
    /// Expected photoelectrons per photosite before noise (for checks). With a CFA, each value
    /// is the channel the photosite records.
    pub expected_e: Vec<f64>,
    /// Linear sRGB preview, before the develop step.
    pub preview: LinearSrgbImage,
    /// Develop step of the preview (non-physical).
    pub develop: Develop,
    /// Record of the preview white balance, when it was applied.
    pub white_balance: Option<WhiteBalanceRecord>,
    /// Spectral irradiance per bin, bin-major as the EXR stores it (`bin * w * h + pixel`), in
    /// W m⁻² m⁻¹. `None` without the spectral output.
    pub spectral: Option<Vec<f64>>,
}

/// Sets the shutter time from a small picture of the scene. The value that a tenth of the picture
/// exceeds becomes 60 % of white, unless a small bright spot would then burn out.
///
/// Terms: PH-28-004
pub(crate) fn meter(setup: &mut RenderSetup) -> Result<(), CliError> {
    let full = (setup.width, setup.height, setup.spp, setup.pitch);
    let shrink = (full.0.max(full.1) as f64 / 96.0).max(1.0);
    let small = |n: usize| ((n as f64 / shrink).round() as usize).max(1);
    setup.width = small(full.0);
    setup.height = small(full.1);
    let along =
        |p: Length, old: usize, new: usize| Length::new(p.value() * old as f64 / new as f64);
    setup.pitch = (
        along(full.3.0, full.0, setup.width),
        along(full.3.1, full.1, setup.height),
    );
    setup.spp = 16;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let picture = estimate(setup, threads).map(|(mu, _, _)| mu);
    // White under the Sun at the same shutter time, in the same units.
    let table = reference::axis_irradiance_table(setup);
    let qe = setup
        .cfa
        .as_ref()
        .map_or(&setup.qe, |c| c.qe.get(Channel::G));
    let white = expected_photoelectrons(&table, qe, setup.sensor.pixel_area, setup.sensor.exposure);
    (setup.width, setup.height, setup.spp, setup.pitch) = full;
    let channel = usize::from(setup.cfa.is_some());
    let mut lit: Vec<f64> = picture?
        .iter()
        .map(|m| m[channel])
        .filter(|&m| m > 0.0)
        .collect();
    lit.sort_by(f64::total_cmp);
    let at = |permille: usize| lit.get(lit.len() * permille / 1000).copied().unwrap_or(0.0);
    let bright = at(900).max(0.25 * at(993));
    if bright > 0.0 && setup.ground_albedo > 0.0 {
        let white = white.map_err(err)? / setup.ground_albedo;
        setup.sensor.exposure =
            echo_core::units::Time::new(setup.sensor.exposure.value() * 0.6 * white / bright);
    }
    Ok(())
}

/// Renders `setup` with `threads` worker threads.
///
/// The expected photoelectrons are the path tracer's plus, when the caustic estimator is on,
/// the light tracer's. The two classes of paths are disjoint (ADR-0004), so the sum is the
/// unbiased estimate of the whole.
///
/// Terms: PH-08-001, PH-28-004, PH-28-009
pub fn render(setup: &RenderSetup, threads: usize) -> Result<Frame, CliError> {
    expose(setup, gather(setup, threads)?)
}

/// Light on the sensor from the path tracer and, when it is on, the light tracer.
///
/// Terms: PH-08-001, PH-28-004
pub(crate) fn gather(setup: &RenderSetup, threads: usize) -> Result<Estimate, CliError> {
    let (mut mu, mut xyz, mut spectral_pixels) = estimate(setup, threads)?;
    if let Some(light) = &setup.caustic_light {
        // The light tracer adds to every channel, bin and XYZ component of the path tracer
        // (T-0063). Without the CFA or the spectral output only channel 0 and stride 1 exist, and
        // the additions of the other entries are of zeros.
        let (mu_light, xyz_light, spectral_light) =
            caustics::light_estimate(setup, light, threads)?;
        for (a, b) in mu.iter_mut().zip(mu_light) {
            for k in 0..3 {
                a[k] += b[k];
            }
        }
        for (a, b) in xyz.iter_mut().zip(xyz_light) {
            for k in 0..3 {
                a[k] += b[k];
            }
        }
        for (a, b) in spectral_pixels.iter_mut().zip(spectral_light) {
            *a += b;
        }
    }
    Ok((mu, xyz, spectral_pixels))
}

/// The sensor reads the light it has gathered.
///
/// Terms: PH-28-004, PH-28-009
pub(crate) fn expose(
    setup: &RenderSetup,
    (mu, mut xyz, spectral_pixels): Estimate,
) -> Result<Frame, CliError> {
    let total = setup.width * setup.height;
    let spectral = setup
        .spectral
        .as_ref()
        .map(|bins| to_bin_major(&spectral_pixels, total, bins.bins.len()));
    let mut record = None;
    let (expected_e, preview, develop) = match &setup.cfa {
        None => {
            let expected: Vec<f64> = mu.iter().map(|m| m[0]).collect();
            if setup.white_balance {
                let source = white_balance::sun_white_xyz(&setup.sun_model, &setup.constants)
                    .map_err(err)?;
                let (adapted, rec) =
                    white_balance::white_balance(&xyz, SourceWhite::Illuminant(source))
                        .map_err(err)?;
                xyz = adapted;
                record = Some(rec);
            }
            let preview =
                LinearSrgbImage::from_xyz(setup.width, setup.height, &xyz).map_err(err)?;
            let develop = Develop {
                exposure: reference::preview_exposure(setup),
            };
            (expected, preview, develop)
        }
        Some(cfa) => {
            let expected = mosaic(cfa.pattern, setup.width, setup.height, &mu);
            let rgb = cfa_preview_pixels(cfa, setup.width, setup.height, &expected)?;
            let preview =
                LinearSrgbImage::from_linear_srgb(setup.width, setup.height, rgb).map_err(err)?;
            let develop = Develop {
                exposure: cfa_preview_exposure(setup, cfa),
            };
            (expected, preview, develop)
        }
    };
    let expected_e = overflow(
        setup.overflow,
        setup.width,
        setup.sensor.full_well_e,
        expected_e,
    );
    let raw = read_frame(&setup.sensor, &expected_e, setup.seed, STREAM_SENSOR).map_err(err)?;
    Ok(Frame {
        width: setup.width,
        height: setup.height,
        raw,
        expected_e,
        preview,
        develop,
        white_balance: record,
        spectral,
    })
}

/// The charge of a CCD that runs over and is drawn along the columns.
///
/// Terms: PH-28-005
pub(crate) fn overflow(
    (blooming, smear): (bool, f64),
    width: usize,
    full_well: f64,
    electrons: Vec<f64>,
) -> Vec<f64> {
    use echo_observer::sensor::overflow::{bloomed, smeared};
    let e = if smear > 0.0 {
        smeared(&electrons, width, smear)
    } else {
        electrons
    };
    if blooming {
        bloomed(&e, width, full_well)
    } else {
        e
    }
}

/// What each pixel looks at, as means over `samples` rays: a guide for [`denoise`].
///
/// Terms: PH-08-007, PH-28-004
pub fn looks(setup: &RenderSetup, samples: u32, threads: usize) -> Vec<Look> {
    let total = setup.width * setup.height;
    let mut out = vec![Look::default(); total];
    let rng = Rng::new(setup.seed, STREAM_CAMERA);
    let (w, h) = (setup.width as f64, setup.height as f64);
    let (px, py) = (setup.pitch.0.value(), setup.pitch.1.value());
    let rows = out
        .chunks_mut(setup.width)
        .enumerate()
        .filter(|(y, _)| wanted(setup, *y));
    share_out(threads, rows, |(row, part)| {
        for (column, o) in part.iter_mut().enumerate() {
            let i = row * setup.width + column;
            let (x, y) = (column as f64, row as f64);
            let share = 1.0 / samples as f32;
            for s in 0..samples {
                let u = |k| rng.uniform_f64(i as u32, s, k);
                let (sx, sy) = ((x + u(0) - 0.5 * w) * px, (y + u(1) - 0.5 * h) * py);
                let lens = sample_unit_disk(u(3), u(4));
                let l = look(&setup.scene, primary_ray(setup, sx, sy, lens));
                for (k, n) in [l.normal.x, l.normal.y, l.normal.z].into_iter().enumerate() {
                    o.albedo[k] += share * l.albedo[k] as f32;
                    o.normal[k] += share * n as f32;
                }
                o.depth += share * (l.distance.max(1e-6).ln() as f32);
            }
        }
    });
    out
}

/// Whether the row `y` is to be rendered.
fn wanted(setup: &RenderSetup, y: usize) -> bool {
    setup.rows.as_ref().is_none_or(|r| r[y])
}

/// Threads take the pieces of work one after the other, so none waits while another has much to do. A
/// piece must not depend on the thread that does it.
fn share_out<T: Send>(
    threads: usize,
    work: impl Iterator<Item = T> + Send,
    each: impl Fn(T) + Sync,
) {
    let queue = std::sync::Mutex::new(work);
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                loop {
                    let next = queue.lock().expect("no thread panics here").next();
                    let Some(piece) = next else { break };
                    each(piece);
                }
            });
        }
    });
}

/// Per-channel photoelectrons, preview XYZ and pixel-major spectral irradiance (stride
/// `max(bins, 1)`), as returned by [`estimate`].
pub(crate) type Estimate = (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<f64>);

/// Expected photoelectrons per channel and preview XYZ per pixel, row-major, and the spectral
/// irradiance per pixel and bin (pixel-major, stride `max(bins, 1)`).
fn estimate(setup: &RenderSetup, threads: usize) -> Result<Estimate, CliError> {
    let total = setup.width * setup.height;
    let nb = setup.spectral.as_ref().map_or(0, |s| s.bins.len());
    let stride = nb.max(1);
    let mut mu = vec![[0.0; 3]; total];
    let mut xyz = vec![[0.0; 3]; total];
    let mut spectral = vec![0.0; total * stride];
    let w = setup.width;
    let rows = mu
        .chunks_mut(w)
        .zip(xyz.chunks_mut(w))
        .zip(spectral.chunks_mut(w * stride))
        .enumerate()
        .filter(|(y, _)| wanted(setup, *y));
    share_out(threads, rows, |(y, ((mu_row, xyz_row), bin_row))| {
        let pixels = mu_row.iter_mut().zip(xyz_row.iter_mut());
        for (x, ((m, c), bins)) in pixels.zip(bin_row.chunks_mut(stride)).enumerate() {
            let out = shade_pixel(setup, (y * w + x) as u32, x, y);
            *m = out.mu;
            *c = out.xyz;
            bins[..nb].copy_from_slice(&out.bins);
        }
    });
    Ok((mu, xyz, spectral))
}

/// Unnormalised sums of one pixel over its samples. Shared with the light tracer, which adds its
/// paths to the same sums (T-0063).
pub(crate) struct Sums {
    /// `Σ e QE λ / (h c)` per channel. Without a CFA only index 0 is used (the flat QE).
    pub(crate) mu: [f64; 3],
    /// `Σ e x̄`, `Σ e ȳ`, `Σ e z̄`.
    pub(crate) xyz: [f64; 3],
    /// `Σ e` per spectral bin (empty without the spectral output).
    pub(crate) bins: Vec<f64>,
}

/// One pixel after normalisation.
pub(crate) struct PixelOut {
    pub(crate) mu: [f64; 3],
    pub(crate) xyz: [f64; 3],
    pub(crate) bins: Vec<f64>,
}

impl Sums {
    /// Adds the sums of `other` to these, entry by entry.
    pub(crate) fn add_assign(&mut self, other: &Sums) {
        for k in 0..3 {
            self.mu[k] += other.mu[k];
            self.xyz[k] += other.xyz[k];
        }
        for (a, b) in self.bins.iter_mut().zip(&other.bins) {
            *a += b;
        }
    }

    pub(crate) fn new(setup: &RenderSetup) -> Self {
        let nb = setup.spectral.as_ref().map_or(0, |s| s.bins.len());
        Self {
            mu: [0.0; 3],
            xyz: [0.0; 3],
            bins: vec![0.0; nb],
        }
    }
}

/// Adds the spectral irradiance `e` (W m⁻² m⁻¹) of one wavelength sample to the sums.
pub(crate) fn add_sample(sums: &mut Sums, setup: &RenderSetup, lambda: Length, e: f64) {
    let (h_planck, c_light) = (setup.constants.h.value(), setup.constants.c.value());
    match &setup.cfa {
        None => {
            sums.mu[0] += e * setup.qe.eval(lambda) * lambda.value() / (h_planck * c_light);
        }
        Some(cfa) => {
            for channel in [Channel::R, Channel::G, Channel::B] {
                sums.mu[channel.index()] +=
                    e * cfa.qe.get(channel).eval(lambda) * lambda.value() / (h_planck * c_light);
            }
        }
    }
    let [x_bar, y_bar, z_bar] = cie1931_2deg().eval(lambda);
    sums.xyz[0] += e * x_bar;
    sums.xyz[1] += e * y_bar;
    sums.xyz[2] += e * z_bar;
    if let Some(spectral) = &setup.spectral {
        sums.bins[spectral.index(lambda)] += e;
    }
}

/// Normalises the sums of a pixel. `norm` is the per-sample weight of the estimator and
/// `exposure_area` the pixel area times the exposure time.
pub(crate) fn finish(sums: Sums, setup: &RenderSetup, norm: f64, exposure_area: f64) -> PixelOut {
    let bins = match &setup.spectral {
        None => Vec::new(),
        Some(spectral) => sums
            .bins
            .iter()
            .zip(&spectral.bins)
            .map(|(&sum, bin)| norm * sum / bin.width.value())
            .collect(),
    };
    PixelOut {
        mu: sums.mu.map(|m| norm * m * exposure_area),
        xyz: [sums.xyz[0] * norm, sums.xyz[1] * norm, sums.xyz[2] * norm],
        bins,
    }
}

/// Expected photoelectrons per channel and preview XYZ of one pixel.
fn shade_pixel(setup: &RenderSetup, pixel: u32, px: usize, py: usize) -> PixelOut {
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
    let exposure_area = setup.sensor.pixel_area.value() * setup.sensor.exposure.value();

    let strata = HeroStrata::new(&camera_rng, pixel, setup.spp, setup.path.hero_stratified);
    let mut sums = Sums::new(setup);
    for s in 0..setup.spp {
        let jx = camera_rng.uniform_f64(pixel, s, 0);
        let jy = camera_rng.uniform_f64(pixel, s, 1);
        let u_hero = strata.uniform(&camera_rng, pixel, s);
        let lens = sample_unit_disk(
            camera_rng.uniform_f64(pixel, s, 3),
            camera_rng.uniform_f64(pixel, s, 4),
        );

        let sx = (px as f64 + jx - 0.5 * w) * pitch_x;
        let sy = (py as f64 + jy - 0.5 * h) * pitch_y;
        let ray = primary_ray(setup, sx, sy, lens);
        let waves = SampledWavelengths::<4>::sample_hero(u_hero);
        let radiance = thin_lens_radiance(setup, ray, &waves, &path_rng, pixel, s);

        let field_angle = (sx * sx + sy * sy).sqrt().atan2(v);
        let lambdas = waves.wavelengths();
        for i in 0..4 {
            let e =
                camera_equation_spectral_irradiance(radiance[i], 1.0, n, m, field_angle).value();
            add_sample(&mut sums, setup, lambdas[i], e);
        }
    }

    let norm = BAND_M / (f64::from(setup.spp) * 4.0);
    finish(sums, setup, norm, exposure_area)
}

/// Radiance of the four slots of one thin-lens sample. With a polarizer, each slot is the
/// transmitted intensity of the ideal polarizer (ADR-0005 §4; the polarized tracer returns the
/// Stokes vector of each slot in the frame whose reference is the sensor `x` axis).
fn thin_lens_radiance(
    setup: &RenderSetup,
    ray: Ray,
    waves: &SampledWavelengths<4>,
    rng: &Rng,
    pixel: u32,
    sample: u32,
) -> [SpectralRadiance; 4] {
    match setup.polarizer {
        None => trace_path_mapped(
            &setup.scene,
            ray,
            waves,
            rng,
            pixel,
            sample,
            &setup.path,
            setup.caustic_map.as_ref(),
        ),
        Some(angle) => {
            let stokes = trace_path_polarized(
                &setup.scene,
                ray,
                waves,
                rng,
                pixel,
                sample,
                &setup.path,
                setup.axes[0],
            );
            std::array::from_fn(|i| {
                SpectralRadiance::new(polarizer_transmission(stokes[i].s, angle))
            })
        }
    }
}

/// Intensity transmitted by an ideal linear polarizer (`S0`, `S1`, `S2` as in [`echo_light`]'s
/// Stokes convention). The transmission axis is at `angle` (rad) from the Stokes reference axis,
/// so `I = ½ (S0 + S1 cos 2θ + S2 sin 2θ)`.
///
/// Terms: PH-08-033
pub fn polarizer_transmission(s: [f64; 4], angle: f64) -> f64 {
    let (sin2, cos2) = (2.0 * angle).sin_cos();
    0.5 * (s[0] + s[1] * cos2 + s[2] * sin2)
}

/// Expected photoelectrons per channel and preview XYZ of one pixel through a sequential lens (T-0050).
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
) -> PixelOut {
    let camera_rng = Rng::new(setup.seed, STREAM_CAMERA);
    let path_rng = Rng::new(setup.seed, STREAM_PATH);
    let (w, h) = (setup.width as f64, setup.height as f64);
    let (pitch_x, pitch_y) = (setup.pitch.0.value(), setup.pitch.1.value());
    let exposure_area = setup.sensor.pixel_area.value() * setup.sensor.exposure.value();

    let strata = HeroStrata::new(&camera_rng, pixel, setup.spp, setup.path.hero_stratified);
    let mut sums = Sums::new(setup);
    for s in 0..setup.spp {
        let jx = camera_rng.uniform_f64(pixel, s, 0);
        let jy = camera_rng.uniform_f64(pixel, s, 1);
        let u_hero = strata.uniform(&camera_rng, pixel, s);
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
        add_sample(&mut sums, setup, lambda, e);
    }

    let norm = BAND_M / f64::from(setup.spp);
    finish(sums, setup, norm, exposure_area)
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

/// The channel values of each photosite of the Bayer mosaic, row-major.
fn mosaic(pattern: BayerPattern, width: usize, height: usize, mu: &[[f64; 3]]) -> Vec<f64> {
    (0..width * height)
        .map(|p| {
            let channel = pattern.channel_at(p % width, p / width);
            mu[p][channel.index()]
        })
        .collect()
}

/// Demosaiced CFA preview, in sensor space (non-physical, ADR-0003 §4). Each photosite value is
/// divided by its channel's QE first, so the three channels are in the same units. A flat,
/// equal QE for the three channels therefore gives a neutral preview of a neutral scene.
fn cfa_preview_pixels(
    cfa: &CfaSetup,
    width: usize,
    height: usize,
    mosaic: &[f64],
) -> Result<Vec<[f64; 3]>, CliError> {
    let normalised: Vec<f64> = mosaic
        .iter()
        .enumerate()
        .map(|(p, &v)| {
            let channel = cfa.pattern.channel_at(p % width, p / width);
            v / cfa.qe_values[channel.index()]
        })
        .collect();
    bilinear(cfa.pattern, width, height, &normalised).map_err(err)
}

/// Develop factor of the CFA preview. It maps an 18 % card lit like the unoccluded ground to 18 %, using
/// the mean over the channels of the QE-normalised expectation (non-physical, written to the
/// metadata).
fn cfa_preview_exposure(setup: &RenderSetup, cfa: &CfaSetup) -> f64 {
    let table = reference::axis_irradiance_table(setup);
    let mean: f64 = [Channel::R, Channel::G, Channel::B]
        .into_iter()
        .map(|channel| {
            let mu = expected_photoelectrons(
                &table,
                cfa.qe.get(channel),
                setup.sensor.pixel_area,
                setup.sensor.exposure,
            )
            .expect("axis irradiance table is valid");
            mu / cfa.qe_values[channel.index()]
        })
        .sum::<f64>()
        / 3.0;
    // As `reference::preview_exposure`: an 18 % card in place of the ground maps to 18 %.
    MID_GREY / mean * (setup.ground_albedo / MID_GREY) * reference::exposure_gain(setup)
}

/// Rearranges pixel-major spectral values into the bin-major layout of the EXR.
fn to_bin_major(pixel_major: &[f64], total: usize, bins: usize) -> Vec<f64> {
    let mut out = vec![0.0; total * bins];
    for p in 0..total {
        for k in 0..bins {
            out[k * total + p] = pixel_major[p * bins + k];
        }
    }
    out
}
