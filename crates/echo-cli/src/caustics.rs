//! Light tracer side of the caustic split (ADR-0004, decision 1): the thin-lens connection and
//! the accumulation of the light paths into the expected photoelectrons and the preview XYZ.
//!
//! Connection. An eye is drawn on the entrance pupil, uniformly by area (radius `a = D / 2`,
//! `D = f / N`). For the eye `o` and a point `P` (camera frame, lens at `z = 0`, scene at
//! `z > 0`), the eye ray through `P` meets the focus plane `z = s_f` at `F`. The thin lens images
//! `F` to the sensor point `S = -m F_xy`, with `m = v / s_f` (the inverse of the generated ray in
//! [`echo_observer::camera::ThinLensCamera::generate_ray`]). The solid-angle Jacobian follows from
//! `dω = cos θ dA / d²` on the focus plane, with `dA = dA_S / m²` and `cos θ = s_f / d`:
//!
//! `dx dy / dω = m² d³ / (p_x p_y s_f)`, where `d = |F − o|` and `p_x, p_y` are the pixel pitches.
//!
//! Accumulation. The light tracer gives radiance per eye ray (unit pixel area). The pixel value
//! of the path tracer is the mean over the pupil, which the uniform eye draw reproduces, so the
//! light paths are weighted with `1 / M` (`M` = total number of light paths) and the same camera
//! equation, quantum efficiency, CMF and hero-wavelength weights as the path tracer.
//!
//! Determinism. Paths are split into fixed chunks. Each chunk is summed in path order, and the
//! chunk sums are added in chunk order, so the result does not depend on the thread count.
//!
//! Terms: PH-08-051, PH-08-085, PH-28-001, PH-28-007, PH-20-004

use echo_core::math::Vec3;
use echo_core::spectral::cie1931_2deg;
use echo_core::units::SpectralRadiance;
use echo_light::integrator::HERO_WAVELENGTHS;
use echo_light::integrator::light::{
    CameraConnector, LightConfig, LightSample, Sensor, trace_light_sample,
};
use echo_observer::camera::{camera_equation_spectral_irradiance, sample_unit_disk};

use crate::CliError;
use crate::render::BAND_M;
use crate::setup::RenderSetup;

/// Light paths per chunk. The chunk sums are added in chunk order (see the module docs).
const CHUNK_PATHS: usize = 1 << 16;

/// Thin-lens connection of a diffuse vertex to the pupil (see the module docs).
///
/// Terms: PH-08-051, PH-28-001
pub struct ThinLensConnector {
    center: Vec3<f64>,
    axes: [Vec3<f64>; 3],
    aperture_radius: f64,
    magnification: f64,
    focus: f64,
    half_sensor: (f64, f64),
    pitch: (f64, f64),
    pixels: (f64, f64),
}

impl ThinLensConnector {
    /// Connector of the thin lens of `setup`.
    ///
    /// Terms: PH-08-051, PH-28-001
    pub fn new(setup: &RenderSetup) -> Self {
        let cam = &setup.camera;
        let (sw, sh) = cam.sensor_size();
        Self {
            center: setup.eye,
            axes: setup.axes,
            aperture_radius: 0.5 * cam.aperture_diameter().value(),
            magnification: cam.magnification(),
            focus: cam.focus_distance().value(),
            half_sensor: (0.5 * sw.value(), 0.5 * sh.value()),
            pitch: (setup.pitch.0.value(), setup.pitch.1.value()),
            pixels: (setup.width as f64, setup.height as f64),
        }
    }

    /// World point to camera frame (lens centre at the origin, optical axis `+z`).
    fn to_camera(&self, p: Vec3<f64>) -> Vec3<f64> {
        let r = p - self.center;
        Vec3::new(
            r.dot(self.axes[0]),
            r.dot(self.axes[1]),
            r.dot(self.axes[2]),
        )
    }
}

impl CameraConnector for ThinLensConnector {
    fn eye(&self, u: [f64; 2]) -> Vec3<f64> {
        let (dx, dy) = sample_unit_disk(u[0], u[1]);
        let a = self.aperture_radius;
        self.center + self.axes[0] * (a * dx) + self.axes[1] * (a * dy)
    }

    fn sensor(&self, eye: Vec3<f64>, point: Vec3<f64>) -> Option<Sensor> {
        let p = self.to_camera(point);
        let o = self.to_camera(eye);
        // Parameter of the eye ray at the focus plane z = s_f.
        let dz = p.z - o.z;
        if dz <= 0.0 {
            return None;
        }
        let t = (self.focus - o.z) / dz;
        let f = o + (p - o) * t;
        let sx = -self.magnification * f.x;
        let sy = -self.magnification * f.y;
        if sx.abs() > self.half_sensor.0 || sy.abs() > self.half_sensor.1 {
            return None;
        }
        let d = (f - o).norm_sq().sqrt();
        let (px, py) = self.pitch;
        let m = self.magnification;
        Some(Sensor {
            x: sx / px + 0.5 * self.pixels.0,
            y: sy / py + 0.5 * self.pixels.1,
            inv_jacobian: m * m * d * d * d / (px * py * self.focus),
        })
    }
}

/// Bounding sphere `(centre, radius)` of the finite objects of the scene (the spheres). The
/// ground plane is infinite and is not part of the bound: the light paths that reach a sphere
/// start on the disk that covers the sphere of the bound.
///
/// Terms: PH-08-051
pub fn bounding_sphere(spheres: &[([f64; 3], f64)]) -> Option<(Vec3<f64>, f64)> {
    if spheres.is_empty() {
        return None;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for (c, r) in spheres {
        for k in 0..3 {
            lo[k] = lo[k].min(c[k] - r);
            hi[k] = hi[k].max(c[k] + r);
        }
    }
    let center = Vec3::new(
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    );
    let radius = spheres
        .iter()
        .map(|(c, r)| {
            let d = Vec3::new(c[0], c[1], c[2]) - center;
            d.norm_sq().sqrt() + r
        })
        .fold(0.0_f64, f64::max);
    Some((center, radius))
}

/// Expected photoelectrons and preview XYZ per pixel, from the light tracer alone, row-major.
///
/// The number of light paths is `spp × width × height`, the same sample count as the path
/// tracer, so the caustic is compared at the same cost.
///
/// Terms: PH-08-051, PH-28-004
pub fn light_image(
    setup: &RenderSetup,
    config: &LightConfig,
    threads: usize,
) -> Result<(Vec<f64>, Vec<[f64; 3]>), CliError> {
    let total_px = setup.width * setup.height;
    let paths = u32::try_from(u64::from(setup.spp) * total_px as u64).map_err(|_| {
        CliError("spp × width × height must fit in u32 for the light tracer".into())
    })?;
    let connector = ThinLensConnector::new(setup);
    let chunks = (paths as usize).div_ceil(CHUNK_PATHS);
    let mut sums = vec![[0.0_f64; 4]; total_px];
    let batch = threads.max(1);
    let mut start = 0;
    while start < chunks {
        let end = (start + batch).min(chunks);
        let partials: Vec<Vec<[f64; 4]>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (start..end)
                .map(|c| {
                    let connector = &connector;
                    scope.spawn(move || chunk_sums(setup, config, connector, paths, c))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("light tracer worker panicked"))
                .collect()
        });
        for part in partials {
            for (acc, p) in sums.iter_mut().zip(part) {
                for k in 0..4 {
                    acc[k] += p[k];
                }
            }
        }
        start = end;
    }

    let norm = BAND_M / (HERO_WAVELENGTHS as f64 * f64::from(paths));
    let exposure_area = setup.sensor.pixel_area.value() * setup.sensor.exposure.value();
    let mu = sums.iter().map(|s| norm * s[0] * exposure_area).collect();
    let xyz = sums
        .iter()
        .map(|s| [norm * s[1], norm * s[2], norm * s[3]])
        .collect();
    Ok((mu, xyz))
}

/// Raw per-pixel sums of one chunk: `[Σ e QE λ / hc, Σ e x̄, Σ e ȳ, Σ e z̄]`, before the
/// normalisation of [`light_image`].
fn chunk_sums(
    setup: &RenderSetup,
    config: &LightConfig,
    connector: &ThinLensConnector,
    paths: u32,
    chunk: usize,
) -> Vec<[f64; 4]> {
    let mut out = vec![[0.0_f64; 4]; setup.width * setup.height];
    let first = chunk * CHUNK_PATHS;
    let last = (first + CHUNK_PATHS).min(paths as usize);
    for k in first..last {
        if let Some(s) = trace_light_sample(&setup.scene, connector, config, setup.seed, k as u32) {
            if let Some((index, sums)) = contribution(setup, &s) {
                for (o, v) in out[index].iter_mut().zip(sums) {
                    *o += v;
                }
            }
        }
    }
    out
}

/// Pixel index and raw sums of one light path, or `None` when it falls outside the sensor.
fn contribution(setup: &RenderSetup, s: &LightSample) -> Option<(usize, [f64; 4])> {
    let (w, h) = (setup.width as f64, setup.height as f64);
    let px = s.sensor.x.floor();
    let py = s.sensor.y.floor();
    if !(px >= 0.0 && py >= 0.0 && px < w && py < h) {
        return None;
    }
    let (pitch_x, pitch_y) = (setup.pitch.0.value(), setup.pitch.1.value());
    let sx = (s.sensor.x - 0.5 * w) * pitch_x;
    let sy = (s.sensor.y - 0.5 * h) * pitch_y;
    let v = setup.camera.sensor_distance().value();
    let field_angle = (sx * sx + sy * sy).sqrt().atan2(v);
    let cam = &setup.camera;
    let (n, m) = (cam.f_number(), cam.magnification());
    let (h_planck, c_light) = (setup.constants.h.value(), setup.constants.c.value());
    let cmf = cie1931_2deg();

    let mut sums = [0.0_f64; 4];
    for i in 0..HERO_WAVELENGTHS {
        let d = s.deposit[i];
        if d == 0.0 {
            continue;
        }
        let lambda = s.lambdas[i];
        let e =
            camera_equation_spectral_irradiance(SpectralRadiance::new(d), 1.0, n, m, field_angle)
                .value();
        sums[0] += e * setup.qe.eval(lambda) * lambda.value() / (h_planck * c_light);
        let [x_bar, y_bar, z_bar] = cmf.eval(lambda);
        sums[1] += e * x_bar;
        sums[2] += e * y_bar;
        sums[3] += e * z_bar;
    }
    let index = py as usize * setup.width + px as usize;
    Some((index, sums))
}
