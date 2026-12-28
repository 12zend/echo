//! Path tracer for scenes with thin films, gratings, dyes, retarders, hot bodies, flames, smoke,
//! clouds and curved light paths.
//!
//! [`super::path::trace_path`] and [`super::polarized::trace_path_polarized`] hand a scene over to
//! this tracer when it holds one of these (see [`Scene::is_extended`]); every other scene is
//! computed exactly as before. The estimators of the ordinary surfaces, media, Sun and openings are
//! the same. What is added:
//!
//! - the surfaces of [`surface::Extended`], and light emitted with a spectrum or by a temperature;
//! - density fields with scattering, absorption and emission ([`volume::Volume`]);
//! - next-event estimation of glowing surfaces and gas ([`lights`]);
//! - regions with curved rays ([`bend::Bender`]);
//! - Mueller matrices for all of them when the light is followed with its polarization.
//!
//! Random numbers are drawn in sequence from a stream of their own, so a path never uses a number
//! twice.
//!
//! The caustic split of ADR-0004 holds here for scenes without volumes and curved regions. Its matte
//! vertex may be an extended surface with a lobe ([`Extended::is_lit_by_light_tracer`]). A path that
//! crosses an extended surface or is mirrored there is outside the class: the light tracer drops it and
//! this tracer keeps it. The caustic map, the manifold search and the camera branching are not used.
//!
//! Terms: PH-08-085, PH-08-052, PH-08-058, PH-08-033, PH-08-026, PH-08-027, PH-12-009

pub mod bend;
pub mod field;
pub mod grain;
pub mod haze;
mod lights;
mod look;
mod place;
pub mod surface;
#[cfg(test)]
mod tests;
pub mod volume;

use std::sync::Arc;

use echo_core::formula::Formula;
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::SampledWavelengths;
use echo_core::units::{Length, Temperature};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};

pub use bend::Bender;
pub use field::{ScalarField, ToLocal};
pub use haze::Haze;
pub use look::{Look, look};
pub use surface::Extended;
pub use volume::{Phase, Settled, SpectralPhase, SunSky, Volume, VolumeEmission};

pub(crate) use lights::Lights;

use self::bend::Piece;
use self::lights::LightPoint;
use self::surface::{At, Event, SheetKind, jones};
use self::volume::Flight;
use super::lobe::{Draws, Kind, Vertex};
use super::path::{
    Frame as ShadingFrame, PathConfig, SunSampling, bsdf_hit_weight, is_dispersive,
    is_index_matched_boundary, medium_after, nee_weight, power_heuristic,
};
use super::polarized::surface_shape;
use super::scene::{Material, Primitive, PrimitiveShape, Scene};
use super::surface::SpectralSurface;
use crate::geometry::{Hit, Ray, offset_ray_origin};
use crate::polarization::vertex::{exitant_frame, frame_change, incident_frame, scattering_normal};
use crate::polarization::{Frame, Mueller};
use crate::volume::{MediumSpec, attenuation};

/// Random streams of this tracer: the sequence of a path, and the walks inside rough surfaces.
const STREAM_SEQUENCE: u32 = 0x45_58_54;
const STREAM_WALKS: u32 = 0x45_58_57;
/// Choice of a material between its events at the end of a light path.
const STREAM_LIGHT_EVENT: u32 = 0x45_58_4c;
/// Straight pieces of one flight before the path is given up (rays that circle a black hole).
const MAX_PIECES: u32 = 20_000;
/// Boundaries that a shadow ray may cross.
const MAX_CROSSINGS: u32 = 64;

/// Numbers of one path, in sequence.
pub(crate) struct Draw<'a> {
    rng: &'a Rng,
    pixel: u32,
    sample: u32,
    dim: u32,
}

impl<'a> Draw<'a> {
    pub(crate) fn new(rng: &'a Rng, pixel: u32, sample: u32) -> Self {
        Self {
            rng,
            pixel,
            sample,
            dim: 0,
        }
    }

    /// Next uniform in `[0, 1)`.
    pub(crate) fn next(&mut self) -> f64 {
        let u = self.rng.uniform_f64(self.pixel, self.sample, self.dim);
        self.dim += 1;
        u
    }
}

/// Glow of a hot surface: `ε(λ, θ) B(λ, T)` with `ε = 1 − R` (Kirchhoff).
///
/// Terms: PH-08-059, PH-08-060
#[derive(Debug, Clone, PartialEq)]
pub struct Thermal {
    /// Temperature, K.
    pub temperature: ScalarField,
    /// Frame of the temperature field.
    pub to_local: ToLocal,
    /// Constants of Planck's law.
    pub constants: PlanckConstants,
}

/// Light of a surface as a formula: of the place (`x`, `y`, `z`) and the wavelength (nm), in
/// W m⁻² sr⁻¹ per metre of wavelength.
///
/// Terms: PH-08-061, PH-08-085
#[derive(Debug, Clone, PartialEq)]
pub struct Shine {
    /// Radiance; below 0 counts as 0.
    pub radiance: Arc<Formula>,
    /// Typical value, to weigh the lamps of a scene against each other.
    pub typical: f64,
    /// Frame of the place.
    pub to_local: ToLocal,
}

impl Material {
    /// Upper estimate of the emitted radiance at `lambda` (importance of the lamp).
    pub(crate) fn peak_emission(&self, lambda: Length) -> f64 {
        let mut e = self.emission.value();
        if let Some(s) = &self.emission_spectrum {
            e += s.eval(lambda);
        }
        if let Some(s) = &self.shine {
            e += s.typical;
        }
        if let Some(t) = &self.thermal {
            let max = t.temperature.max();
            if max > 300.0 {
                e += spectral_radiance(&t.constants, lambda, Temperature::new(max)).value();
            }
        }
        e
    }

    fn glows(&self) -> bool {
        self.emission.value() != 0.0
            || self.emission_spectrum.is_some()
            || self.thermal.is_some()
            || self.shine.is_some()
    }
}

/// Radiance that leaves `primitive` at `point` against the ray direction `dir`, unpolarized.
fn emitted<const N: usize>(
    primitive: &Primitive,
    point: Vec3<f64>,
    normal: Vec3<f64>,
    dir: Vec3<f64>,
    lambdas: &[Length; N],
) -> Option<[f64; N]> {
    let m = &primitive.material;
    if !m.glows() {
        return None;
    }
    let mut out = [m.emission.value(); N];
    if let Some(s) = &m.emission_spectrum {
        for (o, &l) in out.iter_mut().zip(lambdas) {
            *o += s.eval(l);
        }
    }
    if let Some(map) = &m.emission_map {
        let c = map.eval(&primitive.shape, point, dir, lambdas);
        out.iter_mut().zip(c).for_each(|(o, c)| *o *= c);
    }
    if let Some(s) = &m.shine {
        let p = s.to_local.point(point);
        for (o, &l) in out.iter_mut().zip(lambdas) {
            *o += s.radiance.at(&[p.x, p.y, p.z, l.value() * 1e9]).max(0.0);
        }
    }
    if let Some(t) = &m.thermal {
        let kelvin = t.temperature.at(t.to_local.point(point));
        if kelvin > 300.0 {
            let cos = dir.dot(normal).abs();
            for (o, &l) in out.iter_mut().zip(lambdas) {
                let r = reflectance(&m.surface, point, cos, l).clamp(0.0, 1.0);
                *o += (1.0 - r)
                    * spectral_radiance(&t.constants, l, Temperature::new(kelvin)).value();
            }
        }
    }
    Some(out)
}

/// Share of the light that a surface does not absorb, at the cosine `cos` of the viewing angle.
fn reflectance(s: &SpectralSurface, point: Vec3<f64>, cos: f64, lambda: Length) -> f64 {
    match s {
        SpectralSurface::Lambert { albedo } => albedo.eval(lambda),
        SpectralSurface::Conductor { n, k, .. } => {
            let ior = echo_optmat::fresnel::ComplexIor::new(n.eval(lambda), k.eval(lambda));
            let vacuum = echo_optmat::fresnel::ComplexIor::real(1.0);
            echo_optmat::fresnel::energy(vacuum, ior, cos.clamp(1e-6, 1.0).acos()).reflectance()
        }
        SpectralSurface::Dielectric { .. } => 1.0,
        SpectralSurface::Extended(e) => e.reflectance(point, cos, lambda),
    }
}

/// Response of a vertex to light from one direction, per channel: `f |cos θ|`, and its Mueller matrix
/// from the incident frame to the camera (unit response).
type Response<const N: usize> = ([f64; N], [Mueller; N]);

/// Vertex at which light sources are sampled.
struct Site<'a, const N: usize> {
    scene: &'a Scene,
    config: &'a PathConfig,
    lambdas: &'a [Length; N],
    beta: &'a [f64; N],
    point: Vec3<f64>,
    /// Geometric normal, `None` in a volume.
    normal: Option<Vec3<f64>>,
    wo: Vec3<f64>,
    /// Openings are sampled at surfaces only.
    portals: bool,
    /// Whether there are clear bodies that sunlight can come into.
    windows: bool,
}

/// Light that arrives unpolarized through matrices.
fn add<const POL: bool>(acc: &mut [f64; 4], m: &Mueller, scale: f64) {
    if POL {
        for (r, a) in acc.iter_mut().enumerate() {
            *a += scale * m.m[r][0];
        }
    } else {
        acc[0] += scale;
    }
}

/// Frames of a vertex: of the light that leaves along `wo` and of the light that arrives from `wi`.
/// A smooth surface with the normal `n` fixes the plane even when the light goes straight on.
fn frames(wo: Vec3<f64>, wi: Vec3<f64>, n: Option<Vec3<f64>>) -> (Frame, Frame) {
    match n {
        None => (exitant_frame(wo, wi), incident_frame(wo, wi)),
        Some(n) => {
            let s = scattering_normal(wo, n);
            (Frame::new(wo, wo.cross(s)), Frame::new(-wi, (-wi).cross(s)))
        }
    }
}

/// Matrices per channel, `None` for the identity.
type Matrices<const N: usize> = Option<Box<[Mueller; N]>>;

/// Transmission of a shadow ray.
struct Clear<const N: usize> {
    tr: [f64; N],
    /// Matrix in the incident frame of the vertex that the ray leaves.
    m: Matrices<N>,
}

/// What a straight ray keeps after a boundary that it crosses without a turn: transmittances and,
/// with polarization, matrices in `frame` (the light arrives against `dir`).
fn crossing<const N: usize, const POL: bool>(
    primitive: &Primitive,
    hit: &Hit,
    dir: Vec3<f64>,
    lambdas: &[Length; N],
    frame: &Frame,
) -> Option<([f64; N], Matrices<N>)> {
    if is_index_matched_boundary(primitive, lambdas) {
        return Some(([1.0; N], None));
    }
    let SpectralSurface::Extended(e) = &primitive.material.surface else {
        return None;
    };
    let cos = dir.dot(hit.normal).abs();
    let t = e.straight(hit.point, cos, hit.front_face, lambdas)?;
    let m = if POL {
        match &**e {
            Extended::Sheet(s) if !matches!(s.kind, SheetKind::Filter(_)) => {
                Some(Box::new(lambdas.map(|l| s.mueller(hit.point, l, frame))))
            }
            Extended::Film(f) => {
                let (out, inc) = frames(-dir, dir, Some(hit.normal));
                let (a, b) = (frame_change(&out, frame), frame_change(frame, &inc));
                let shapes = f.crossing(hit.point, cos, hit.front_face, lambdas);
                Some(Box::new(shapes.map(|s| a.matmul(&jones(s)).matmul(&b))))
            }
            _ => None,
        }
    } else {
        None
    };
    Some((t, m))
}

#[allow(clippy::too_many_arguments)]
fn shadow<'a, const N: usize, const POL: bool>(
    scene: &'a Scene,
    origin: Vec3<f64>,
    dir: Vec3<f64>,
    limit: f64,
    mut medium: Option<&'a MediumSpec>,
    lambdas: &[Length; N],
    frame: &Frame,
    draw: &mut Draw,
) -> Option<Clear<N>> {
    let mut out = Clear {
        tr: [1.0; N],
        m: None,
    };
    let mut ray = Ray::new(origin, dir);
    if bend::blocks(scene.benders(), &ray, limit) {
        return None;
    }
    let mut left = limit;
    for _ in 0..MAX_CROSSINGS {
        ray.t_max = left;
        if scene.is_blocked(&ray) {
            return None;
        }
        // Nothing but clear surfaces can be left.
        let hit = if scene.has_clear() {
            scene.intersect(&ray)
        } else {
            None
        };
        let d = hit.as_ref().map_or(left, |(h, _)| h.t);
        // What stops the ray for good comes before the costly walk through the volumes.
        let passed = match &hit {
            None => None,
            Some((h, p)) => Some((h, p, crossing::<N, POL>(p, h, dir, lambdas, frame)?)),
        };
        if let Some(spec) = medium {
            let s = spec.at(lambdas).sigma_t();
            for (t, s) in out.tr.iter_mut().zip(s) {
                *t *= attenuation(s.value(), d);
            }
        }
        if !scene.volumes().is_empty() {
            let t = volume::transmittance(scene.volumes(), ray.origin, dir, d, lambdas, draw);
            out.tr.iter_mut().zip(t).for_each(|(a, b)| *a *= b);
        }
        if out.tr.iter().all(|&t| t == 0.0) {
            return None;
        }
        let Some((h, p, (t, m))) = passed else {
            return Some(out);
        };
        out.tr.iter_mut().zip(t).for_each(|(a, b)| *a *= b);
        if let Some(m) = m {
            out.m = Some(match out.m.take() {
                None => m,
                Some(a) => Box::new(std::array::from_fn(|i| a[i].matmul(&m[i]))),
            });
        }
        let leave = if dir.dot(h.normal) >= 0.0 {
            h.normal
        } else {
            -h.normal
        };
        medium = medium_after(scene, p, h.front_face, true, medium);
        ray = Ray::new(offset_ray_origin(h.point, leave), dir);
        // From the new start: the offsets would otherwise add up and reach the lamp itself.
        left = limit - (ray.origin - origin).dot(dir);
        if left <= 0.0 {
            return Some(out);
        }
    }
    None
}

/// Whether sunlight comes through the surface by [`Site::through_water`]: the smooth face of a clear mesh
/// in air.
fn is_window(p: &Primitive) -> bool {
    matches!(p.shape, PrimitiveShape::Mesh(_))
        && matches!(
            p.material.surface,
            SpectralSurface::Dielectric {
                alpha: 0.0,
                exterior: None,
                ..
            }
        )
}

/// Trials to find a way of the light a second time.
const TRIALS: u32 = 24;

impl<const N: usize> Site<'_, N> {
    /// Way from here to the Sun in the direction `sun` that is bent once, on leaving a clear body: the
    /// direction inside, the distance to the face, the index and the cosines inside and outside. Starts
    /// from a random direction, and then takes the direction that the face it hits asks for until that
    /// one leads to the same face.
    fn way_out(&self, sun: Vec3<f64>, draw: &mut Draw) -> Option<(Vec3<f64>, Hit, [f64; 3])> {
        // Refraction turns the ray by less than 50°.
        let cos = 1.0 - draw.next() * (1.0 - 50f64.to_radians().cos());
        let (s, c) = (std::f64::consts::TAU * draw.next()).sin_cos();
        let q = (1.0 - cos * cos).sqrt();
        let around = ShadingFrame::new(sun);
        let mut dir = around.to_world(Vec3::new(q * c, q * s, cos)).normalized();
        for _ in 0..16 {
            let start = self.normal.map_or(self.point, |n| {
                offset_ray_origin(self.point, if dir.dot(n) >= 0.0 { n } else { -n })
            });
            let (hit, p) = self.scene.intersect(&Ray::new(start, dir))?;
            if hit.front_face || !is_window(p) {
                return None;
            }
            let SpectralSurface::Dielectric { glass, .. } = &p.material.surface else {
                return None;
            };
            let n = glass.refractive_index(self.lambdas[0]).ok()?;
            let out = sun.dot(hit.normal);
            if out <= 0.0 {
                return None;
            }
            let inside = (1.0 - (1.0 - out * out) / (n * n)).sqrt();
            let next = (sun + hit.normal * (n * inside - out)) * (1.0 / n);
            if (next - dir).norm() < 1e-7 {
                return Some((dir, hit, [n, inside, out]));
            }
            dir = next.normalized();
        }
        None
    }

    /// Sunlight that comes in through the face of a clear body, such as the surface of water. The straight
    /// way to the Sun is closed there. A random start finds one of the ways; the number of trials until it is
    /// found again makes up for its probability (Zeltner, Georgiev & Jakob 2020). For flat triangles the
    /// light inside is that outside times `T cos θ_o/cos θ_i`: bundles keep their width along the face.
    /// The spread of the colours is left out.
    ///
    /// Terms: PH-08-051, PH-08-008
    fn through_water<'m, const POL: bool>(
        &self,
        sun: &super::sun::SunDisk,
        respond: &dyn Fn(Vec3<f64>, Kind) -> (f64, Response<N>),
        medium: &dyn Fn(Vec3<f64>) -> Option<&'m MediumSpec>,
        out: &mut [[f64; 4]; N],
        draw: &mut Draw,
    ) {
        let light = sun.sample_direction(draw.next(), draw.next());
        let Some((dir, hit, [n, inside, outside])) = self.way_out(light.dir, draw) else {
            return;
        };
        let (_, (value, m)) = respond(dir, Kind::SunNee);
        if value.iter().all(|&v| v <= 0.0) {
            return;
        }
        let frame = Frame::new(-light.dir, scattering_normal(light.dir, light.dir));
        let Some(clear) = shadow::<N, false>(
            self.scene,
            offset_ray_origin(hit.point, hit.normal),
            light.dir,
            f64::INFINITY,
            self.scene.ambient_medium(),
            self.lambdas,
            &frame,
            draw,
        ) else {
            return;
        };
        let mut trials = 1;
        while trials < TRIALS {
            if let Some((again, ..)) = self.way_out(light.dir, draw)
                && (again - dir).norm() < 1e-6
            {
                break;
            }
            trials += 1;
        }
        // Fresnel for unpolarized light.
        let (s, p) = (
            (outside - n * inside) / (outside + n * inside),
            (n * outside - inside) / (n * outside + inside),
        );
        let share = 1.0 - 0.5 * (s * s + p * p);
        let gain = f64::from(trials) * share * outside / inside / light.pdf;
        let mut tr = clear.tr;
        if let Some(spec) = medium(dir) {
            let c = spec.at(self.lambdas).sigma_t();
            tr.iter_mut()
                .zip(c)
                .for_each(|(t, s)| *t *= attenuation(s.value(), hit.t));
        }
        if !self.scene.volumes().is_empty() {
            let t = volume::transmittance(
                self.scene.volumes(),
                self.point,
                dir,
                hit.t,
                self.lambdas,
                draw,
            );
            tr.iter_mut().zip(t).for_each(|(a, b)| *a *= b);
        }
        for i in 0..N {
            let le = sun.radiance(self.lambdas[i], light.dir).value();
            add::<POL>(
                &mut out[i],
                &m[i],
                self.beta[i] * value[i] * tr[i] * le * gain,
            );
        }
    }

    /// Samples the Sun, an opening, a lamp and the glowing gas once each. `respond(dir)` is the
    /// response with the density of the sampling of the vertex; `medium(dir)` the medium on the side
    /// of `dir`.
    fn direct<'m, const POL: bool>(
        &self,
        respond: &dyn Fn(Vec3<f64>, Kind) -> (f64, Response<N>),
        medium: &dyn Fn(Vec3<f64>) -> Option<&'m MediumSpec>,
        out: &mut [[f64; 4]; N],
        draw: &mut Draw,
    ) {
        let scene = self.scene;
        let start = |dir: Vec3<f64>| match self.normal {
            None => self.point,
            Some(n) if dir.dot(n) >= 0.0 => offset_ray_origin(self.point, n),
            Some(n) => offset_ray_origin(self.point, -n),
        };
        if self.windows
            && let Some(sun) = scene.sun()
        {
            self.through_water::<POL>(sun, respond, medium, out, draw);
        }

        // `le` is already divided by the density and multiplied by the weight.
        let mut deliver = |dir: Vec3<f64>,
                           origin: Vec3<f64>,
                           limit: f64,
                           (value, m): Response<N>,
                           le: [f64; N],
                           sky: Option<&Frame>,
                           draw: &mut Draw| {
            let frame = if POL {
                incident_frame(self.wo, dir)
            } else {
                Frame::new(-dir, scattering_normal(dir, dir))
            };
            let Some(clear) = shadow::<N, POL>(
                scene,
                origin,
                dir,
                limit,
                medium(dir),
                self.lambdas,
                &frame,
                draw,
            ) else {
                return;
            };
            for i in 0..N {
                let scale = self.beta[i] * value[i] * clear.tr[i];
                if scale == 0.0 {
                    continue;
                }
                let m = match &clear.m {
                    Some(c) => m[i].matmul(&c[i]),
                    None => m[i],
                };
                match (sky, scene.environment_map()) {
                    (Some(f), Some(map)) if POL => {
                        // Skylight arrives with its own polarization. `le` is the weight here.
                        let s = map.radiance_stokes(self.lambdas[i], dir).map(|s| s.value());
                        let s = m
                            .matmul(&frame_change(f, &frame))
                            .apply_components(&[s[0], s[1], s[2], 0.0]);
                        for (o, v) in out[i].iter_mut().zip(s) {
                            *o += scale * le[i] * v;
                        }
                    }
                    _ => add::<POL>(&mut out[i], &m, scale * le[i]),
                }
            }
        };

        if let Some(sun) = scene
            .sun()
            .filter(|_| self.config.sun_sampling != SunSampling::BsdfOnly)
        {
            let light = sun.sample_direction(draw.next(), draw.next());
            let (p, r) = respond(light.dir, Kind::SunNee);
            if r.0.iter().any(|&v| v > 0.0) {
                let w = nee_weight(self.config.sun_sampling, p, light.pdf) / light.pdf;
                let le = self.lambdas.map(|l| sun.radiance(l, light.dir).value() * w);
                deliver(
                    light.dir,
                    start(light.dir),
                    f64::INFINITY,
                    r,
                    le,
                    None,
                    draw,
                );
            }
        }

        if self.portals
            && let Some(q) = scene.sample_portal_point(draw.next(), draw.next(), draw.next())
        {
            let dir = (q - self.point).normalized();
            let p_light = scene.portal_solid_angle_pdf(self.point, dir);
            let (p, r) = respond(dir, Kind::PortalNee);
            if p_light > 0.0 && r.0.iter().any(|&v| v > 0.0) {
                let w = power_heuristic(p_light, p) / p_light;
                let sky = scene.environment_map().map(|m| m.stokes_frame(dir));
                let le = if POL && sky.is_some() {
                    [w; N]
                } else {
                    self.lambdas
                        .map(|l| scene.environment_radiance_at(l, dir).value() * w)
                };
                deliver(dir, start(dir), f64::INFINITY, r, le, sky.as_ref(), draw);
            }
        }

        let lights = scene.lights();
        if lights.is_empty() {
            return;
        }
        match lights.sample(scene, self.point, draw) {
            Some(LightPoint::Surface(i, q, n)) => {
                let to = q - self.point;
                let r = to.norm();
                if r <= 0.0 {
                    return;
                }
                let dir = to * (1.0 / r);
                let p_light = lights.surface_pdf(i, self.point, r, dir.dot(n).abs());
                if p_light <= 0.0 || !p_light.is_finite() {
                    return;
                }
                let (p, resp) = respond(dir, Kind::PortalNee);
                if resp.0.iter().all(|&v| v == 0.0) {
                    return;
                }
                let Some(le) = emitted(&scene.primitives()[i], q, n, dir, self.lambdas) else {
                    return;
                };
                let w = power_heuristic(p_light, p) / p_light;
                let origin = start(dir);
                let face = if dir.dot(n) >= 0.0 { -n } else { n };
                let end = offset_ray_origin(q, face) - origin;
                let limit = end.norm();
                deliver(
                    end * (1.0 / limit),
                    origin,
                    limit,
                    resp,
                    le.map(|e| e * w),
                    None,
                    draw,
                );
            }
            Some(LightPoint::Gas(i, chance)) => {
                let Some((q, density, j)) = scene.volumes()[i].sample_glow(self.lambdas, draw)
                else {
                    return;
                };
                let to = q - self.point;
                let r2 = to.dot(to);
                if r2 <= 0.0 {
                    return;
                }
                let dir = to * (1.0 / r2.sqrt());
                let (p, resp) = respond(dir, Kind::PortalNee);
                if resp.0.iter().all(|&v| v == 0.0) {
                    return;
                }
                let p_light = density * chance;
                let rate = scene.volumes()[i].rate_at(q);
                let w = power_heuristic(p_light, p * rate / r2) / (p_light * r2);
                let origin = start(dir);
                let end = q - origin;
                let limit = end.norm();
                deliver(
                    end * (1.0 / limit),
                    origin,
                    limit,
                    resp,
                    j.map(|e| e * w),
                    None,
                    draw,
                );
            }
            None => {}
        }
    }
}

/// Stokes components of one path per wavelength, in the frame of the camera ray with the S1 axis
/// `camera_reference`. Without `POL` only the first component is computed.
///
/// What is seen through glass or water has colours that part at its face, and a path carries only one of
/// them from there on. Such a path is walked once for each of its colours with the same random numbers.
/// The ways are then nearly the same, and the grain of the picture is grey instead of coloured. Any of the
/// colours is equally likely to be the first, so the mean over those that part before the first matte
/// vertex has the expectation of one walk.
///
/// Terms: PH-08-085, PH-08-033, PH-08-026, PH-08-038
#[allow(clippy::too_many_arguments)]
pub(crate) fn trace<const N: usize, const POL: bool>(
    scene: &Scene,
    ray: Ray,
    wavelengths: &SampledWavelengths<N>,
    rng: &Rng,
    pixel: u32,
    sample: u32,
    config: &PathConfig,
    camera_reference: Vec3<f64>,
) -> [[f64; 4]; N] {
    let lambdas: [Length; N] = wavelengths.wavelengths();
    let go = |turn: usize| {
        let mut turned = lambdas;
        turned.rotate_left(turn);
        let (mut out, parted) = walk::<N, POL>(
            scene,
            ray,
            turned,
            rng,
            pixel,
            sample,
            config,
            camera_reference,
        );
        out.rotate_right(turn);
        (out, parted)
    };
    let (mut sum, parted) = go(0);
    if !parted {
        return sum;
    }
    let mut n = 1.0;
    for turn in 1..N {
        let (out, parted) = go(turn);
        if parted {
            n += 1.0;
            for (a, b) in sum.iter_mut().flatten().zip(out.iter().flatten()) {
                *a += b;
            }
        }
    }
    sum.map(|s| s.map(|v| v / n))
}

/// One walk of [`trace`] with the first of `lambdas` as the leading wavelength. Also tells whether the
/// colours parted before the first matte vertex.
#[allow(clippy::too_many_arguments)]
fn walk<const N: usize, const POL: bool>(
    scene: &Scene,
    mut ray: Ray,
    mut lambdas: [Length; N],
    rng: &Rng,
    pixel: u32,
    sample: u32,
    config: &PathConfig,
    camera_reference: Vec3<f64>,
) -> ([[f64; 4]; N], bool) {
    let sequence = rng.with_stream(STREAM_SEQUENCE);
    let walks = rng.with_stream(STREAM_WALKS);
    let mut draw = Draw::new(&sequence, pixel, sample);
    let mut out = [[0.0; 4]; N];
    let mut beta = [1.0; N];
    let mut pending = [Mueller::identity(); N];
    let mut incident = Frame::new(-ray.dir, camera_reference);
    let mut hero_only = false;
    let mut parted = false;
    // Density of the last direction and its vertex, when the lights were sampled there.
    let mut partner: Option<(f64, Vec3<f64>)> = None;
    let mut medium: Option<&MediumSpec> = scene.ambient_medium();
    let lights = scene.lights();
    let split = config.light_split && scene.volumes().is_empty() && scene.benders().is_empty();
    // Class `E D S+ L` as in `path.rs`.
    let (mut chain, mut deltas) = (0_u8, 0_u32);
    let depolarizer = Mueller::ideal_depolarizer();
    let mut pieces = 0;
    // Sunlight into clear bodies is sampled at every diffuse vertex; paths that find the Sun by chance
    // after leaving the body once are the same light. With the light tracer on, that has it at the first
    // vertex.
    let windows = config.sun_sampling != SunSampling::BsdfOnly
        && scene.sun().is_some()
        && scene.primitives().iter().any(is_window);
    // 0: at a diffuse vertex, 1: left a clear body since, 2: anything else.
    let mut left_water = 2_u8;
    // After the first matte vertex the fine detail of a surface only averages out.
    let mut coarse = false;

    let mut depth = 0;
    let mut turned = true;
    loop {
        // A piece of a curved ray is no event.
        if !turned {
            depth += 1;
        }
        turned = false;
        if depth >= config.max_depth {
            break;
        }
        let wo = -ray.dir;
        // Flight to the next event.
        let piece = if scene.benders().is_empty() {
            Piece::Free
        } else {
            bend::piece(scene.benders(), &ray)
        };
        let (limit, turn) = match piece {
            Piece::Free => (f64::INFINITY, None),
            Piece::Turn(t, next, strong) => (t, Some(Some((next, strong)))),
            Piece::Lost(t) => (t, Some(None)),
        };
        ray.t_max = limit;
        let hit_pair = scene.intersect_indexed(&ray);
        let d = hit_pair.as_ref().map_or(limit, |(h, _)| h.t);

        let coeffs = medium.map(|m| m.at(&lambdas));
        let homogeneous = coeffs.as_ref().and_then(|c| {
            let pick = if hero_only {
                0
            } else {
                ((draw.next() * N as f64) as usize).min(N - 1)
            };
            c.sample_free_path(pick, draw.next())
                .filter(|t| t.value() < d)
        });
        // Survival weight of the homogeneous medium up to `t`.
        let fade = |t: f64| -> [f64; N] {
            match &coeffs {
                None => [1.0; N],
                Some(c) => {
                    let p = if hero_only {
                        c.component_survival(0, t)
                    } else {
                        c.mixture_survival(t)
                    };
                    c.sigma_t().map(|s| {
                        if p > 0.0 {
                            attenuation(s.value(), t) / p
                        } else {
                            0.0
                        }
                    })
                }
            }
        };

        // Volumes up to the collision in the homogeneous medium or the surface.
        let mut scatter = None;
        if !scene.volumes().is_empty() {
            let mut light = [0.0; N];
            let flight = Flight {
                origin: ray.origin,
                dir: ray.dir,
                limit: homogeneous.map_or(d, |t| t.value()),
                lambdas: &lambdas,
                fade: &fade,
                partner,
                lights: &lights,
            };
            scatter = volume::track(scene.volumes(), &flight, &mut beta, &mut light, &mut draw);
            for i in 0..N {
                add::<POL>(&mut out[i], &pending[i], light[i]);
            }
        }
        enum Matter<'a> {
            Gas(&'a Volume),
            Plain(&'a MediumSpec),
        }
        let event = if let Some(s) = scatter {
            let f = fade(s.distance);
            beta.iter_mut().zip(f).for_each(|(b, f)| *b *= f);
            Some((s.distance, Matter::Gas(s.volume)))
        } else if let (Some(t), Some(c), Some(spec)) = (homogeneous, &coeffs, medium) {
            let pdf = if hero_only {
                c.component_pdf(0, t)
            } else {
                c.mixture_pdf(t)
            };
            if pdf <= 0.0 {
                break;
            }
            let (ss, st) = (c.sigma_s(), c.sigma_t());
            for i in 0..N {
                beta[i] *= ss[i].value() * attenuation(st[i].value(), t.value()) / pdf;
            }
            Some((t.value(), Matter::Plain(spec)))
        } else {
            let f = fade(d);
            beta.iter_mut().zip(f).for_each(|(b, f)| *b *= f);
            None
        };
        if beta.iter().all(|&b| b == 0.0) {
            break;
        }
        // The air of a landscape on the way to what the ray meets.
        let met = event
            .as_ref()
            .map(|e| e.0)
            .or(hit_pair.as_ref().map(|(h, _)| h.t));
        if let Some(air) = scene.haze()
            && (met.is_some() || !coarse)
        {
            let (keep, gain) = air.along(scene, (ray.origin, ray.dir), met, &lambdas);
            for i in 0..N {
                add::<POL>(&mut out[i], &pending[i], beta[i] * gain[i]);
                beta[i] *= keep[i];
            }
        }

        if let Some((t, matter)) = event {
            chain = 2;
            let pos = ray.at(t);
            let dir = ray.dir;
            let phase = |i: usize, wi: Vec3<f64>| match &matter {
                Matter::Gas(v) => v.phase().between(lambdas[i], dir, wi),
                Matter::Plain(m) => m.phase().value(dir.dot(wi)),
            };
            // Density of the sampled directions.
            let density = |wi: Vec3<f64>| match &matter {
                Matter::Gas(v) => v.phase().value(lambdas[0], dir.dot(wi)),
                Matter::Plain(m) => m.phase().value(dir.dot(wi)),
            };
            let new_dir = match &matter {
                Matter::Gas(v) => v.phase().sample(lambdas[0], dir, &mut draw),
                Matter::Plain(m) => m.phase().sample_direction(dir, draw.next(), draw.next()),
            };
            let exit = exitant_frame(wo, new_dir);
            let p_k = to_vertex::<N, POL>(&pending, &exit, &incident);
            let shape = |i: usize, wi: Vec3<f64>| match &matter {
                Matter::Gas(v) => v.phase().mueller(lambdas[i], dir.dot(wi)),
                Matter::Plain(_) => depolarizer,
            };
            let respond = |wi: Vec3<f64>, _: Kind| {
                let value: [f64; N] = std::array::from_fn(|i| phase(i, wi));
                let m = if POL {
                    let change = frame_change(&exitant_frame(wo, wi), &exit);
                    std::array::from_fn(|i| p_k[i].matmul(&change).matmul(&shape(i, wi)))
                } else {
                    pending
                };
                (density(wi), (value, m))
            };
            let site = Site {
                scene,
                config,
                lambdas: &lambdas,
                beta: &beta,
                point: pos,
                normal: None,
                wo,
                portals: false,
                windows,
            };
            site.direct::<POL>(&respond, &|_| medium, &mut out, &mut draw);
            left_water = 0;
            coarse = true;
            let p0 = density(new_dir);
            if p0 <= 0.0 {
                break;
            }
            for (i, b) in beta.iter_mut().enumerate() {
                *b *= phase(i, new_dir) / p0;
            }
            if POL {
                pending = std::array::from_fn(|i| p_k[i].matmul(&shape(i, new_dir)));
                incident = incident_frame(wo, new_dir);
            }
            partner = Some((p0, pos));
            ray = Ray::new(pos, new_dir);
            if !survives(depth, config, &mut beta, &mut draw) {
                break;
            }
            continue;
        }

        let Some((hit, index)) = hit_pair else {
            match turn {
                Some(Some((next, strong))) => {
                    pieces += 1;
                    if pieces > MAX_PIECES {
                        break;
                    }
                    if strong {
                        partner = None;
                        chain = 2;
                        left_water = 2;
                    }
                    if POL {
                        // The polarization is carried along with the direction.
                        incident = Frame::new(-next.dir, incident.reference());
                    }
                    ray = next;
                    turned = true;
                    continue;
                }
                Some(None) => break,
                None => {}
            }
            let w_env = partner
                .filter(|_| config.portal_sampling && !scene.portals().is_empty())
                .map_or(1.0, |(p, x)| {
                    power_heuristic(p, scene.portal_solid_angle_pdf(x, ray.dir))
                });
            for i in 0..N {
                let b = beta[i] * w_env;
                if b == 0.0 {
                    continue;
                }
                match scene.environment_map() {
                    Some(map) if POL => {
                        let s = map.radiance_stokes(lambdas[i], ray.dir).map(|s| s.value());
                        let change = frame_change(&map.stokes_frame(ray.dir), &incident);
                        let s = pending[i]
                            .matmul(&change)
                            .apply_components(&[s[0], s[1], s[2], 0.0]);
                        out[i].iter_mut().zip(s).for_each(|(o, v)| *o += b * v);
                    }
                    _ => {
                        let e = scene.environment_radiance_at(lambdas[i], ray.dir).value();
                        add::<POL>(&mut out[i], &pending[i], b * e);
                    }
                }
            }
            if let Some(sun) = scene.sun().filter(|s| s.contains(ray.dir)) {
                let discarded = split && chain == 1 && deltas >= 1 || windows && left_water == 1;
                let p = sun.solid_angle_pdf(ray.dir);
                let w = bsdf_hit_weight(config.sun_sampling, partner.map(|x| x.0), p);
                if w > 0.0 && !discarded {
                    for i in 0..N {
                        let le = sun.radiance(lambdas[i], ray.dir).value();
                        add::<POL>(&mut out[i], &pending[i], beta[i] * le * w);
                    }
                }
            }
            break;
        };
        let primitive = &scene.primitives()[index];

        if let Some(e) = emitted(primitive, hit.point, hit.normal, ray.dir, &lambdas) {
            let w = partner.map_or(1.0, |(p, x)| {
                let r = (hit.point - x).norm();
                let cos = ray.dir.dot(hit.normal).abs();
                power_heuristic(p, lights.surface_pdf(index, x, r, cos))
            });
            for i in 0..N {
                add::<POL>(&mut out[i], &pending[i], beta[i] * e[i] * w);
            }
        }

        let front = hit.front_face;
        let normal = if front { hit.normal } else { -hit.normal };
        let frame = ShadingFrame::new(normal);
        let wo_local = frame.to_local(wo);
        if wo_local.z <= 0.0 {
            break;
        }
        let surface = &primitive.material.surface;

        if let SpectralSurface::Extended(e) = surface {
            let first = chain == 0 && e.is_lit_by_light_tracer();
            chain = 2;
            let (local, tilted) = tilt(e, primitive, &hit, normal, wo, coarse);
            let frame = ShadingFrame::new(tilted);
            let wo_local = frame.to_local(wo);
            // A direction that is above the tilted surface and below the real one goes into the body.
            let open = |dir: Vec3<f64>, local: Vec3<f64>| dir.dot(normal) * local.z > 0.0;
            let tint = primitive
                .material
                .reflectance_map
                .as_ref()
                .map_or([1.0; N], |m| {
                    m.eval(&primitive.shape, hit.point, ray.dir, &lambdas)
                });
            let at = At {
                lambdas: &lambdas,
                beta: &beta,
                tint: &tint,
                point: hit.point,
                wo: wo_local,
                frame: &frame,
                front,
                tag: hit.tag,
                local,
                coarse,
            };
            match e.resolve(&at, &mut draw) {
                Event::Absorbed => break,
                Event::Sheet => {
                    let Some((t, m)) =
                        crossing::<N, POL>(primitive, &hit, ray.dir, &lambdas, &incident)
                    else {
                        break;
                    };
                    beta.iter_mut().zip(t).for_each(|(b, t)| *b *= t);
                    if let Some(m) = m {
                        pending = std::array::from_fn(|i| pending[i].matmul(&m[i]));
                    }
                    medium = medium_after(scene, primitive, front, true, medium);
                    ray = leave(&hit, ray.dir);
                }
                Event::Delta(s) => {
                    let wi = frame.to_world(s.wi).normalized();
                    let straight = s.wi.z < 0.0 && !s.hero && e.is_straight();
                    if s.hero {
                        let first = !hero_only;
                        hero_only = true;
                        parted |= first && !coarse;
                        beta[0] *= s.weight[0] * if first { N as f64 } else { 1.0 };
                        beta[1..].fill(0.0);
                    } else {
                        beta.iter_mut().zip(s.weight).for_each(|(b, w)| *b *= w);
                    }
                    if POL {
                        let plane = (!matches!(&**e, Extended::Grating(_))).then_some(normal);
                        let (exit, inc) = frames(wo, wi, plane);
                        let p_k = to_vertex::<N, POL>(&pending, &exit, &incident);
                        pending = match s.jones {
                            None => p_k,
                            Some(j) => std::array::from_fn(|i| p_k[i].matmul(&jones(j[i]))),
                        };
                        incident = inc;
                    }
                    if !straight {
                        partner = None;
                        left_water = 2;
                    }
                    medium = medium_after(scene, primitive, front, s.wi.z < 0.0, medium);
                    ray = leave(&hit, wi);
                }
                Event::Lobe(lobe, weight, switched) => {
                    if first {
                        chain = 1;
                    }
                    beta.iter_mut().zip(weight).for_each(|(b, w)| *b *= w);
                    if let Some(l) = switched {
                        lambdas = l;
                    }
                    // Curtains shine, but no lamp table knows them. Behind curtains a part of the samples goes
                    // to the openings; the density is that of both ways together, so the mean stays.
                    let aim = if scene.is_veiled() && scene.portal_above(hit.point, normal) {
                        lobe.openness()
                    } else {
                        0.0
                    };
                    let density = |dir: Vec3<f64>, l: Vec3<f64>| {
                        let p = lobe.pdf(l, wo_local);
                        if aim > 0.0 {
                            (1.0 - aim) * p + aim * scene.portal_solid_angle_pdf(hit.point, dir)
                        } else {
                            p
                        }
                    };
                    let aimed = if aim > 0.0 && draw.next() < aim {
                        scene
                            .sample_portal_point(draw.next(), draw.next(), draw.next())
                            .map(|q| (q - hit.point).normalized())
                    } else {
                        None
                    };
                    let (wi, wi_local) = match aimed {
                        Some(d) => (d, frame.to_local(d)),
                        None => {
                            let Some(l) = lobe.sample(wo_local, &mut draw) else {
                                break;
                            };
                            (frame.to_world(l), l)
                        }
                    };
                    let exit = exitant_frame(wo, wi);
                    let p_k = to_vertex::<N, POL>(&pending, &exit, &incident);
                    let respond = |dir: Vec3<f64>, _: Kind| {
                        let l = frame.to_local(dir);
                        let value: [f64; N] = std::array::from_fn(|i| {
                            if beta[i] == 0.0 || !open(dir, l) {
                                0.0
                            } else {
                                lobe.eval(i, l, wo_local) * l.z.abs()
                            }
                        });
                        let m = if POL {
                            let change = frame_change(&exitant_frame(wo, dir), &exit);
                            std::array::from_fn(|i| {
                                p_k[i].matmul(&change).matmul(&lobe.shape(i, l, wo_local))
                            })
                        } else {
                            pending
                        };
                        (density(dir, l), (value, m))
                    };
                    let site = Site {
                        scene,
                        config,
                        lambdas: &lambdas,
                        beta: &beta,
                        point: hit.point,
                        normal: Some(hit.normal),
                        wo,
                        portals: config.portal_sampling && !scene.portals().is_empty(),
                        windows: windows && !(split && chain == 1),
                    };
                    site.direct::<POL>(&respond, &|_| medium, &mut out, &mut draw);
                    left_water = 0;
                    coarse = true;
                    let pdf = density(wi, wi_local);
                    if pdf <= 0.0 || !open(wi, wi_local) {
                        break;
                    }
                    let f: [f64; N] = std::array::from_fn(|i| {
                        lobe.eval(i, wi_local, wo_local) * wi_local.z.abs() / pdf
                    });
                    beta.iter_mut().zip(f).for_each(|(b, f)| *b *= f);
                    if POL {
                        pending = std::array::from_fn(|i| {
                            p_k[i].matmul(&lobe.shape(i, wi_local, wo_local))
                        });
                        incident = incident_frame(wo, wi);
                    }
                    partner = Some((pdf, hit.point));
                    ray = leave(&hit, wi);
                }
            }
            if !survives(depth, config, &mut beta, &mut draw) {
                break;
            }
            continue;
        }

        if let Some(c) = primitive.reflectance_factor(hit.point, ray.dir, &lambdas) {
            beta.iter_mut().zip(c).for_each(|(b, c)| *b *= c);
            if beta.iter().all(|&b| b == 0.0) {
                break;
            }
        }
        let u = [draw.next(), draw.next(), draw.next()];
        let dispersive = !hero_only && is_dispersive(surface, &lambdas);
        let draws = Draws {
            rng: &walks,
            pixel,
            sample,
            depth,
        };
        let vertex = Vertex::new(surface, &lambdas, front);
        let Some(s) = vertex.sample(wo_local, u, &draws) else {
            break;
        };
        chain = match (chain, s.is_delta) {
            (0, false) => 1,
            (1, true) => {
                deltas += 1;
                1
            }
            _ => 2,
        };
        let wi = frame.to_world(s.wi);
        let exit = exitant_frame(wo, wi);
        let p_k = to_vertex::<N, POL>(&pending, &exit, &incident);
        if !(s.is_delta && is_index_matched_boundary(primitive, &lambdas)) {
            partner = None;
            let leaves = s.is_delta && !front && s.wi.z < 0.0 && is_window(primitive);
            left_water = if left_water == 0 && leaves { 1 } else { 2 };
        }
        if !s.is_delta && !dispersive {
            let respond = |dir: Vec3<f64>, kind: Kind| {
                let l = frame.to_local(dir);
                let mut value = [0.0; N];
                let mut m = pending;
                let change = if POL {
                    frame_change(&exitant_frame(wo, dir), &exit)
                } else {
                    Mueller::identity()
                };
                for i in 0..N {
                    if beta[i] == 0.0 {
                        continue;
                    }
                    let (one, rest) = vertex.eval_split(i, l, wo_local, &draws, kind);
                    value[i] = (one + rest) * l.z.abs();
                    if POL && one + rest > 0.0 {
                        let a = surface_shape(surface, lambdas[i], hit.normal, wo, dir, false);
                        let share = one / (one + rest);
                        let mut shape = a;
                        for r in 0..4 {
                            for c in 0..4 {
                                shape.m[r][c] =
                                    share * a.m[r][c] + (1.0 - share) * depolarizer.m[r][c];
                            }
                        }
                        m[i] = p_k[i].matmul(&change).matmul(&shape);
                    }
                }
                (vertex.mis_pdf(wo_local, l), (value, m))
            };
            let site = Site {
                scene,
                config,
                lambdas: &lambdas,
                beta: &beta,
                point: hit.point,
                normal: Some(hit.normal),
                wo,
                portals: config.portal_sampling && !scene.portals().is_empty(),
                windows: windows && !(split && chain == 1 && deltas == 0),
            };
            let side = |dir: Vec3<f64>| {
                medium_after(scene, primitive, front, dir.dot(normal) < 0.0, medium)
            };
            site.direct::<POL>(&respond, &side, &mut out, &mut draw);
            left_water = 0;
            coarse = true;
            partner = Some((s.pdf, hit.point));
        }

        let mut factor = [0.0; N];
        factor[0] = s.value;
        if dispersive || hero_only {
            if dispersive {
                factor[0] *= N as f64;
                parted |= !coarse;
            }
            hero_only = true;
        } else {
            for (i, f) in factor.iter_mut().enumerate().skip(1) {
                *f = match s.channels {
                    Some(c) => c[i],
                    None => {
                        let b = surface.bsdf_at(lambdas[i], front);
                        if s.is_delta {
                            b.sample(wo_local, u).map_or(0.0, |x| x.value)
                        } else {
                            b.eval(s.wi, wo_local) * s.wi.z.abs() / s.pdf
                        }
                    }
                };
            }
        }
        beta.iter_mut().zip(factor).for_each(|(b, f)| *b *= f);
        if POL {
            pending = std::array::from_fn(|i| {
                if beta[i] == 0.0 {
                    return p_k[i];
                }
                let shape = if vertex.is_multiple() && s.events != 1 {
                    depolarizer
                } else {
                    surface_shape(surface, lambdas[i], hit.normal, wo, wi, s.is_delta)
                };
                p_k[i].matmul(&shape)
            });
            incident = incident_frame(wo, wi);
        }
        medium = medium_after(scene, primitive, front, s.wi.z < 0.0, medium);
        ray = leave(&hit, wi);
        if !survives(depth, config, &mut beta, &mut draw) {
            break;
        }
    }
    (out, parted)
}

/// Place of a hit in the frame of a [`surface::Real`] material, and the normal on the side of the viewer
/// with relief and smooth shading, which tilt the surface. `normal` is the one of the drawn surface.
fn tilt(
    e: &Extended,
    primitive: &Primitive,
    hit: &Hit,
    normal: Vec3<f64>,
    wo: Vec3<f64>,
    coarse: bool,
) -> (Option<surface::Placed>, Vec3<f64>) {
    let Extended::Real(m) = e else {
        return (None, normal);
    };
    let place = m.place(&primitive.shape, hit.point, hit.tag);
    let smooth = if hit.smooth.dot(hit.normal) > 0.0 {
        hit.smooth
    } else {
        hit.normal
    };
    // After the first matte surface only the mean slope would matter, which is none.
    let n = if coarse {
        smooth
    } else {
        m.normal(&place, smooth, hit.tag, hit.t)
    };
    let n = if normal.dot(hit.normal) > 0.0 { n } else { -n };
    let c = n.dot(wo);
    // Seen from behind, the slope would hide itself: it is laid back to a grazing view.
    let n = if c > 0.02 {
        n
    } else {
        (n + wo * (0.02 - c)).normalized()
    };
    (Some(place), n)
}

/// Response of an extended surface for the light tracer: light arrives from `wi` and leaves along `wo`
/// to the eye at the distance `far`. BSDF per channel times the ratio of the cosine of `wi` at the tilted
/// surface to the one at the drawn surface, which the arriving power already carries.
///
/// The surface is that of [`trace`] at the first vertex of a path, with a draw of its own where the
/// material chooses between events; events of a fixed direction are left to the path tracer.
///
/// Terms: PH-08-051, PH-08-085
#[allow(clippy::too_many_arguments)]
pub(super) fn respond_to_light<const N: usize>(
    e: &Extended,
    primitive: &Primitive,
    hit: &Hit,
    (wi, wo): (Vec3<f64>, Vec3<f64>),
    far: f64,
    lambdas: &[Length; N],
    power: &[f64; N],
    (rng, index): (&Rng, u32),
) -> [f64; N] {
    let none = [0.0; N];
    if !e.is_lit_by_light_tracer() {
        return none;
    }
    let front = wo.dot(hit.normal) > 0.0;
    let normal = if front { hit.normal } else { -hit.normal };
    let mut seen = *hit;
    (seen.t, seen.front_face) = (far, front);
    let (local, tilted) = tilt(e, primitive, &seen, normal, wo, false);
    let frame = ShadingFrame::new(tilted);
    let (wi_local, wo_local) = (frame.to_local(wi), frame.to_local(wo));
    let drawn = wi.dot(normal);
    if drawn * wi_local.z <= 0.0 {
        return none;
    }
    let tint = primitive
        .material
        .reflectance_map
        .as_ref()
        .map_or([1.0; N], |m| {
            m.eval(&primitive.shape, hit.point, -wo, lambdas)
        });
    let at = At {
        lambdas,
        beta: power,
        tint: &tint,
        point: hit.point,
        wo: wo_local,
        frame: &frame,
        front,
        tag: hit.tag,
        local,
        coarse: false,
    };
    let sequence = rng.with_stream(STREAM_LIGHT_EVENT);
    match e.resolve(&at, &mut Draw::new(&sequence, index, 0)) {
        Event::Lobe(lobe, weight, None) => std::array::from_fn(|i| {
            weight[i] * lobe.eval(i, wi_local, wo_local) * (wi_local.z / drawn).abs()
        }),
        _ => none,
    }
}

/// `pending` continued to the exitant frame of the next vertex.
fn to_vertex<const N: usize, const POL: bool>(
    pending: &[Mueller; N],
    exit: &Frame,
    incident: &Frame,
) -> [Mueller; N] {
    if POL {
        let change = frame_change(exit, incident);
        pending.map(|p| p.matmul(&change))
    } else {
        *pending
    }
}

/// Next ray from a surface, on the side it goes to.
fn leave(hit: &Hit, dir: Vec3<f64>) -> Ray {
    let side = if dir.dot(hit.normal) >= 0.0 {
        hit.normal
    } else {
        -hit.normal
    };
    Ray::new(offset_ray_origin(hit.point, side), dir)
}

/// Russian roulette as in `path.rs`.
fn survives<const N: usize>(
    depth: u32,
    config: &PathConfig,
    beta: &mut [f64; N],
    draw: &mut Draw,
) -> bool {
    let p = beta.iter().fold(0.0_f64, |m, &b| m.max(b)).min(1.0);
    if p <= 0.0 || p.is_nan() {
        return false;
    }
    if depth < config.rr_start_depth {
        return true;
    }
    if draw.next() >= p {
        return false;
    }
    beta.iter_mut().for_each(|b| *b /= p);
    true
}
