//! Light tracer for the caustic split (ADR-0004, decision 1; PH-08-051).
//!
//! A light path starts on the solar disk: the direction `ω` is sampled on the disk of the Sun
//! (solid-angle density `p_ω`), and the emission point on a disk of radius `R` covering the
//! scene (area density `p_A = 1/(πR²)`). Its power is `Φ = L(λ, ω) cosθ / (p_ω p_A)` with
//! `cosθ = 1` because the emitting disk is perpendicular to the ray. Specular vertices multiply
//! the power by the transmittance or reflectance divided by the selection probability. For a
//! dielectric transmission the radiance factor `η²` is removed, since the power (not the
//! radiance) is carried. The first non-specular vertex `D`, reached after at least one specular
//! vertex, is connected to the camera. It adds `Φ f G / J` to the pixel, where
//!
//! - `f` is the BSDF of `D` for the light direction and the eye direction,
//! - `G = |cos θ_eye| / r²` (the light-side cosine is carried by the arrival density, see
//!   below), and the eye ray must be unoccluded,
//! - `J = dω / dx dy` is the solid-angle Jacobian of the pinhole.
//!
//! No Jacobian of the specular map from the emission point to `D` is applied: the arrival
//! density of the rays already represents the irradiance at `D` (ADR-0004).
//!
//! The paths traced here are exactly the class `E D S⁺ L`, which the path tracer discards when
//! [`crate::integrator::PathConfig::light_split`] is on.
//!
//! Dispersion: at a vertex whose index depends on the wavelength, only the hero wavelength is
//! carried, with weight `N`, as in the path tracer.
//!
//! Terms: PH-08-051, PH-08-085, PH-08-087

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::SampledWavelengths;
use echo_core::units::{Length, SpectralRadiance};
use echo_optmat::bsdf::Bsdf;

use super::extended::respond_to_light;
use super::lobe::{Draws, Kind, Vertex};
use super::path::{Frame, is_dispersive, medium_after};
use super::scene::{Primitive, Scene};
use super::sun::SunDisk;
use super::surface::SpectralSurface;
use crate::geometry::{Hit, Ray, offset_ray_origin};
use crate::volume::{MediumSpec, attenuation};

/// Stream reserved for the light tracer. Distinct from the path tracer (1) and from the CLI's
/// camera, path and sensor streams (2, 3, 4).
const STREAM_LIGHT: u32 = 5;
/// Stream of the eye (pupil) sample of each light path. Separate from [`STREAM_LIGHT`].
const STREAM_EYE: u32 = 6;
/// Number of hero wavelengths, as in the path tracer.
const N: usize = super::HERO_WAVELENGTHS;

/// Sensor position of an eye ray, with the inverse Jacobian of the pinhole.
///
/// `x`, `y` are continuous pixel coordinates with `(0, 0)` at the top-left corner.
/// `inv_jacobian` is `dx dy / dω` (pixel units per steradian).
///
/// Terms: PH-08-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sensor {
    /// Horizontal pixel coordinate.
    pub x: f64,
    /// Vertical pixel coordinate.
    pub y: f64,
    /// Reciprocal of the solid-angle Jacobian `dω / dx dy` of the pixel.
    pub inv_jacobian: f64,
}

/// Camera side of the connection of a diffuse vertex (implemented by the camera model).
///
/// The eye is a point on the entrance pupil. Each light path draws one eye, uniformly by area
/// over the pupil (density `1 / A`). The pixel value that results is the average over the
/// pupil of the radiance of the eye ray, the same quantity as the path tracer's pixel value.
/// No extra weight is needed: each deposit is the pinhole deposit of its own eye, and the
/// uniform draw supplies the mean over the pupil (ADR-0004).
///
/// Terms: PH-08-001
pub trait CameraConnector: Sync {
    /// Eye on the pupil for the lens sample `u` in `[0, 1)²`, in world metres. A pinhole
    /// ignores `u`.
    fn eye(&self, u: [f64; 2]) -> Vec3<f64>;
    /// Sensor position of the eye ray from `eye` through `point`, with `dx dy / dω` at that
    /// eye. `None` when the ray does not reach the sensor (behind the camera, or outside the
    /// sensor).
    fn sensor(&self, eye: Vec3<f64>, point: Vec3<f64>) -> Option<Sensor>;
}

/// Contribution of one light path that reaches the camera.
///
/// `deposit[i]` is the radiance (`W sr⁻¹ m⁻² m⁻¹`) that the eye ray through `sensor` carries at
/// wavelength `lambdas[i]`, multiplied by the eye-ray Jacobian `dx dy / dω`. A path that
/// carries only the hero wavelength has zeros in the other slots.
///
/// Terms: PH-08-051
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightSample {
    /// Pixel position of the eye ray, with `dx dy / dω`.
    pub sensor: Sensor,
    /// Radiance deposit per hero wavelength (unit pixel area).
    pub deposit: [f64; N],
    /// The sampled wavelengths of the path.
    pub lambdas: [Length; N],
}

/// Light-tracer parameters.
///
/// The emission disk covers the sphere of centre `center` and radius `radius`. Objects of the
/// scene may lie outside this sphere: a Sun ray from an emission point that is blocked by an
/// object on the Sun side of the disk is dropped (T-0071). Specular objects on that side are not
/// supported and panic: their light would be missing from both halves of the split. The
/// sphere must contain every specular object of the scene that the Sun can reach.
///
/// Terms: PH-08-051
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightConfig {
    /// Centre of the bounding sphere, in metres.
    pub center: Vec3<f64>,
    /// Radius of the bounding sphere, in metres.
    pub radius: f64,
    /// Hard cap on the number of specular bounces of one light path.
    pub max_depth: u32,
}

/// Image of `paths` light paths, row-major, `width x height`, averaged over the paths.
///
/// Each pixel estimates the pixel-integrated radiance `∫ L dx dy` (unit pixel area), the same
/// quantity as the path tracer's pixel value. The result is deterministic for a given `seed`.
///
/// Terms: PH-08-051
pub fn render_light<C: CameraConnector>(
    scene: &Scene,
    connector: &C,
    (width, height): (usize, usize),
    paths: u32,
    seed: u64,
    config: &LightConfig,
) -> Vec<[SpectralRadiance; N]> {
    assert!(paths > 0, "paths must be positive");
    let mut acc = vec![[0.0_f64; N]; width * height];
    for k in 0..paths {
        if let Some(s) = trace_light_sample(scene, connector, config, seed, k) {
            let px = s.sensor.x.floor();
            let py = s.sensor.y.floor();
            if px >= 0.0 && py >= 0.0 && (px as usize) < width && (py as usize) < height {
                let slot = &mut acc[py as usize * width + px as usize];
                for (a, d) in slot.iter_mut().zip(s.deposit) {
                    *a += d / f64::from(paths);
                }
            }
        }
    }
    acc.into_iter()
        .map(|p| p.map(SpectralRadiance::new))
        .collect()
}

/// Traces light path number `index` of the stream `seed` and returns its contribution to the
/// camera. Returns `None` when the path has no specular vertex before its first diffuse vertex,
/// when that diffuse vertex is the first vertex (it belongs to the path tracer), or when the
/// path does not reach the camera.
///
/// The path is a pure function of `(seed, index)`, so the caller may split the indices in any
/// way; it fixes the summation order to keep results independent of the thread count.
///
/// Terms: PH-08-051, PH-08-085
pub fn trace_light_sample<C: CameraConnector>(
    scene: &Scene,
    connector: &C,
    config: &LightConfig,
    seed: u64,
    index: u32,
) -> Option<LightSample> {
    // This tracer knows neither density fields nor curved rays; the path tracer keeps the class.
    if !scene.volumes().is_empty() || !scene.benders().is_empty() {
        return None;
    }
    let sun = scene.sun()?;
    let rng = Rng::new(seed, STREAM_LIGHT);
    let eye_rng = Rng::new(seed, STREAM_EYE);
    let eye = connector.eye([
        eye_rng.uniform_f64(index, 0, 0),
        eye_rng.uniform_f64(index, 0, 1),
    ]);
    let (sensor, deposit, lambdas) =
        trace_light_path(scene, sun, connector, config, &rng, index, eye)?;
    Some(LightSample {
        sensor,
        deposit,
        lambdas,
    })
}

/// First non-specular vertex of a light path that starts on the Sun, with the power it carries.
///
/// `depth` is the number of specular vertices before it. `medium_free` is false when any segment
/// lies in a scattering medium, on the path from the emission disk to this vertex. Absorbing-only
/// media keep it true (see [`MediumSpec::is_absorbing_only`]).
///
/// Terms: PH-08-051
pub(crate) struct Walk<'a> {
    /// Number of specular vertices between the emission disk and this vertex.
    pub(crate) depth: u32,
    /// The primitive hit at this vertex.
    pub(crate) primitive: &'a Primitive,
    /// Hit record of this vertex.
    pub(crate) hit: Hit,
    /// Direction from this vertex toward the emission disk (the light side).
    pub(crate) wi: Vec3<f64>,
    /// Power per wavelength arriving at this vertex (zero after a dispersive event for all but
    /// the hero).
    pub(crate) power: [f64; N],
    /// The sampled wavelengths.
    pub(crate) lambdas: [Length; N],
    /// Whether no segment of the path lies in a medium.
    pub(crate) medium_free: bool,
}

/// Walks light path number `index` of the stream `seed` from the Sun's disk to its first
/// non-specular vertex. Returns `None` when the path is dropped (it leaves the scene, its power
/// vanishes, or it exhausts `config.max_depth` specular vertices).
///
/// Terms: PH-08-051
pub(crate) fn walk_path<'a>(
    scene: &'a Scene,
    config: &LightConfig,
    seed: u64,
    index: u32,
) -> Option<Walk<'a>> {
    let sun = scene.sun()?;
    let rng = Rng::new(seed, STREAM_LIGHT);
    walk(scene, sun, config, &rng, index)
}

/// The walk of [`walk_path`] with the caller's random stream.
///
/// Terms: PH-08-051
fn walk<'a>(
    scene: &'a Scene,
    sun: &SunDisk,
    config: &LightConfig,
    rng: &Rng,
    index: u32,
) -> Option<Walk<'a>> {
    let u_hero = rng.uniform_f64(index, 0, 0);
    let waves = SampledWavelengths::<N>::sample_hero(u_hero);
    let lambdas = waves.wavelengths();

    // Direction on the Sun disk (`dir` points from the scene to the Sun).
    let sample = sun.sample_direction(rng.uniform_f64(index, 0, 1), rng.uniform_f64(index, 0, 2));
    // Emission point: uniform on the disk of radius R, perpendicular to `dir`, at distance 2R.
    let (t, b) = orthonormal_basis(sample.dir);
    let r = config.radius * rng.uniform_f64(index, 0, 3).sqrt();
    let phi = 2.0 * PI * rng.uniform_f64(index, 0, 4);
    let origin = config.center
        + sample.dir * (2.0 * config.radius)
        + t * (r * phi.cos())
        + b * (r * phi.sin());
    let area = PI * config.radius * config.radius;

    // The Sun's ray from the emission point toward the Sun must be free (T-0071). Objects beyond
    // the disk are not reached by the ray below, but they block the Sun for the path tracer's
    // escape of the same class, so the path is dropped here as well. Any hit blocks: a specular
    // object beyond the disk is not represented by this method and is an error.
    if let Some((_, blocker)) = scene.intersect(&Ray::new(origin, sample.dir)) {
        // Neither half of the split would carry the light that such an object passes on, and the
        // image would silently be too dark.
        assert!(
            !blocker.material.surface.is_specular(),
            "a specular object lies on the Sun side of the light tracer's emission disk; \
             enlarge the bounding sphere to contain it"
        );
        return None;
    }

    // Power per wavelength: L cosθ / (p_ω p_A), with cosθ = 1 and p_A = 1/area.
    let mut power = [0.0_f64; N];
    for (p, &lambda) in power.iter_mut().zip(&lambdas) {
        *p = sun.radiance(lambda, sample.dir).value() * area / sample.pdf;
    }

    // Ambient medium: the Sun is at infinity, so its light is attenuated by the whole
    // ambient medium (zero wherever σ_t > 0), as in the path tracer's shadow rays.
    let mut medium: Option<&MediumSpec> = scene.ambient_medium();
    let mut medium_free = medium.is_none_or(MediumSpec::is_absorbing_only);
    if let Some(spec) = medium {
        let sigma_t = spec.at(&lambdas).sigma_t();
        for (p, s) in power.iter_mut().zip(sigma_t) {
            *p *= attenuation(s.value(), f64::INFINITY);
        }
    }

    let mut ray = Ray::new(origin, -sample.dir);
    let mut hero_only = false;

    for depth in 0..config.max_depth {
        let (hit, primitive) = scene.intersect(&ray)?;
        // The segment from the previous vertex to this one lies in `medium`: Beer–Lambert
        // transmittance (no scattering: a scattered path is not of this class, ADR-0004).
        if let Some(spec) = medium {
            // Absorbing-only media keep the class: their factor is the same Beer–Lambert
            // attenuation as in the path tracer, applied per wavelength above.
            medium_free &= spec.is_absorbing_only();
            let sigma_t = spec.at(&lambdas).sigma_t();
            for (p, s) in power.iter_mut().zip(sigma_t) {
                *p *= attenuation(s.value(), hit.t);
            }
        }
        let surface = &primitive.material.surface;
        // Direction toward the previous vertex (the light side).
        let wi = -ray.dir;
        let front = wi.dot(hit.normal) > 0.0;
        let arrival_normal = if front { hit.normal } else { -hit.normal };
        let frame = Frame::new(arrival_normal);
        let wi_local = frame.to_local(wi);

        let dim = 5 + 3 * depth;
        let u = [
            rng.uniform_f64(index, 0, dim),
            rng.uniform_f64(index, 0, dim + 1),
            rng.uniform_f64(index, 0, dim + 2),
        ];
        // Decided from the surface, not from a trial sample: sampling a rough lobe can fail (a
        // direction below the horizon), and dropping the path then would lose its light.
        if !surface.is_specular() {
            // An image on `D` scales its reflectance, as in the path tracer (T-0300).
            if let Some(c) = primitive.reflectance_factor(hit.point, ray.dir, &lambdas) {
                for (p, c) in power.iter_mut().zip(c) {
                    *p *= c;
                }
            }
            return Some(Walk {
                depth,
                primitive,
                hit,
                wi,
                power,
                lambdas,
                medium_free,
            });
        }

        let hero = surface.bsdf_at(lambdas[0], front);
        let s = hero.sample(wi_local, u)?;

        // Specular vertex.
        if !hero_only && is_dispersive(surface, &lambdas) {
            // Only the hero is carried from here on. The factor N compensates for the pdf 1/N.
            hero_only = true;
            for p in power.iter_mut().skip(1) {
                *p = 0.0;
            }
            power[0] *= N as f64;
        }

        let transmitted = s.wi.z < 0.0;
        for (i, p) in power.iter_mut().enumerate() {
            if *p == 0.0 {
                continue;
            }
            let bsdf_i: Bsdf = surface.bsdf_at(lambdas[i], front);
            let w = match bsdf_i.sample(wi_local, u) {
                Some(si) if si.is_delta => {
                    let mut w = si.value;
                    if transmitted {
                        // Radiance weight to power weight (ADR-0004 §1): the sampled value carries
                        // (η_o/η_w)² with η_o on the light side (`eta_i`), so the power is
                        // multiplied by (η_w/η_o)² = (eta_t/eta_i)². Dividing here would make an
                        // odd number of crossings wrong (the even ones cancel either way).
                        if let Bsdf::SmoothDielectric { eta_i, eta_t } = bsdf_i {
                            let ratio = eta_t / eta_i;
                            w *= ratio * ratio;
                        }
                    }
                    w
                }
                _ => 0.0,
            };
            *p *= w;
        }
        if power.iter().all(|&p| p == 0.0) {
            return None;
        }

        let next = frame.to_world(s.wi);
        let leave_normal = if next.dot(hit.normal) >= 0.0 {
            hit.normal
        } else {
            -hit.normal
        };
        medium = medium_after(scene, primitive, front, transmitted, medium);
        ray = Ray::new(offset_ray_origin(hit.point, leave_normal), next);
    }
    None
}

/// One light path from the eye `eye`. Returns the sensor position, the deposit per wavelength
/// and the wavelengths.
///
/// Terms: PH-08-051
#[allow(clippy::too_many_arguments)]
fn trace_light_path<C: CameraConnector>(
    scene: &Scene,
    sun: &SunDisk,
    connector: &C,
    config: &LightConfig,
    rng: &Rng,
    index: u32,
    eye: Vec3<f64>,
) -> Option<(Sensor, [f64; N], [Length; N])> {
    let walk = walk(scene, sun, config, rng, index)?;
    // The first non-specular vertex is the first vertex of the path: it belongs to the path tracer.
    if walk.depth == 0 {
        return None;
    }
    // Every earlier vertex was specular, so `depth` counts the specular vertices.
    let draws = Draws {
        rng,
        pixel: index,
        sample: 0,
        depth: walk.depth,
    };
    connect(
        scene,
        connector,
        eye,
        walk.primitive,
        &walk.hit,
        &walk.lambdas,
        walk.wi,
        &walk.power,
        &draws,
    )
}

/// Connects the diffuse vertex `hit` on `primitive` to the eye `eye` and returns the sensor position, the
/// deposit per wavelength and the wavelengths.
///
/// The eye segment needs no medium factor. The eye lies in the ambient medium, and the Sun's power
/// is already zero at every wavelength where the ambient medium has σ_t > 0, so such a factor
/// would be 1 wherever the power is nonzero. A diffuse vertex inside a closed medium cannot see
/// the eye without crossing its boundary, which blocks the connection.
#[allow(clippy::too_many_arguments)]
fn connect<C: CameraConnector>(
    scene: &Scene,
    connector: &C,
    eye: Vec3<f64>,
    primitive: &Primitive,
    hit: &Hit,
    lambdas: &[Length; N],
    wi: Vec3<f64>,
    power: &[f64; N],
    draws: &Draws,
) -> Option<(Sensor, [f64; N], [Length; N])> {
    let (surface, point, normal) = (&primitive.material.surface, hit.point, hit.normal);
    let to_eye = eye - point;
    let dist = to_eye.norm_sq().sqrt();
    let wo = to_eye * (1.0 / dist);
    let cos_eye = wo.dot(normal);
    if cos_eye == 0.0 {
        return None;
    }
    let sensor = connector.sensor(eye, point)?;

    // Visibility of the eye ray.
    let leave = if cos_eye > 0.0 { normal } else { -normal };
    let shadow = Ray::new(offset_ray_origin(point, leave), wo);
    if let Some((h, _)) = scene.intersect(&shadow) {
        if h.t < dist {
            return None;
        }
    }

    // BSDF on the eye side: the frame normal lies on the eye side.
    let front_eye = cos_eye > 0.0;
    let arrival = if front_eye { normal } else { -normal };
    let frame = Frame::new(arrival);
    let wi_l = frame.to_local(wi);
    let wo_l = frame.to_local(wo);
    // Only the eye-side cosine. The light-side cosine `|wi · n|` is not a factor here: the rays
    // that arrive at `D` after the specular chain have the arrival density of the irradiance at
    // `D`, which already carries `cos θ_light` (no Jacobian of the specular map, ADR-0004).
    // Multiplying by it again would count the grazing factor twice.
    let geometry = cos_eye.abs() / (dist * dist);

    if let SpectralSurface::Extended(e) = surface {
        let f = respond_to_light(
            e,
            primitive,
            hit,
            (wi, wo),
            dist,
            lambdas,
            power,
            (draws.rng, draws.pixel),
        );
        let deposit = std::array::from_fn(|i| power[i] * f[i] * geometry * sensor.inv_jacobian);
        return Some((sensor, deposit, *lambdas));
    }

    // The same scattering model as the path tracer (multiple scattering on rough surfaces), so
    // that the two halves of the split describe the same surface.
    let vertex = Vertex::new(surface, lambdas, front_eye);
    let mut deposit = [0.0_f64; N];
    for i in 0..N {
        if power[i] == 0.0 {
            continue;
        }
        let f = vertex.eval(i, wi_l, wo_l, draws, Kind::SunNee);
        deposit[i] = power[i] * f * geometry * sensor.inv_jacobian;
    }
    Some((sensor, deposit, *lambdas))
}

/// Orthonormal basis `(t, b)` completing the unit vector `n` (Duff et al. 2017).
fn orthonormal_basis(n: Vec3<f64>) -> (Vec3<f64>, Vec3<f64>) {
    let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let t = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    let bt = Vec3::new(b, sign + n.y * n.y * a, -n.y);
    (t, bt)
}
