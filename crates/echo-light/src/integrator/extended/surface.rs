//! Surfaces whose colour comes from waves, layers or converted light. The path tracer of
//! [`super`] resolves them at a hit into one event: a ray that goes on in a fixed direction, or a
//! lobe with a density.
//!
//! - [`Film`]: thin films on metal or on a clear body (soap, oil, oxide, structural colours), from
//!   the transfer matrix of `echo_optmat::wave_optics::multilayer`.
//! - [`Coat`]: a clear layer over a matte ground (varnish, glaze, plastic, wet surfaces). A smooth
//!   coat over an ideal Lambertian ground has the closed form
//!   `f = T(θ_o) T(θ_i) ρ / (π n² (1 − ρ K))` for the light that entered it (Saunderson 1942,
//!   *J. Opt. Soc. Am.* 32, 727), where `K` is the internal diffuse reflectance.
//! - [`Grating`]: diffraction orders of a grooved mirror or foil (optical discs).
//! - [`Fluorescent`]: absorbs at one wavelength and gives off light at a longer one.
//! - [`Sheet`]: thin filters that light crosses straight on: polarizers, birefringent foils.
//! - [`Retro`] and [`Regolith`]: lobes that look back at the light.
//!
//! Terms: PH-08-052, PH-08-077, PH-08-058, PH-08-033, PH-08-036, PH-08-085

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::formula::Formula;
use echo_core::math::complex::Complex64;
use echo_core::math::{Mat3, Vec3};
use echo_core::spectral::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, Spectrum};
use echo_core::units::Length;
use echo_optmat::dispersion::Glass;
use echo_optmat::microfacet::Ggx;
use echo_optmat::regolith::{self, HapkeParams, RoloHapkeTable};
use echo_optmat::thinfilm::Polarization;
use echo_optmat::wave_optics::grating::lamellar_efficiency;
use echo_optmat::wave_optics::multilayer::{self, Stack};

use super::super::path::Frame;
use super::super::scene::PrimitiveShape;
use super::Draw;
use super::field::{ScalarField, ToLocal};
use super::grain::Grain;
use crate::polarization::vertex::normalized_jones;
use crate::polarization::{Frame as StokesFrame, Mueller};

/// Layer of a film: complex index `n + i k` over wavelength and its thickness (m).
///
/// Terms: PH-08-052
#[derive(Debug, Clone, PartialEq)]
pub struct FilmLayer {
    /// Real part of the index.
    pub n: Spectrum,
    /// Extinction coefficient.
    pub k: Spectrum,
    /// Thickness, m.
    pub thickness: ScalarField,
}

/// What a film lies on.
///
/// Terms: PH-08-052
#[derive(Debug, Clone, PartialEq)]
pub enum Backing {
    /// Opaque metal `n + i k`.
    Metal {
        /// Real part of the index.
        n: Spectrum,
        /// Extinction coefficient.
        k: Spectrum,
    },
    /// Clear bodies on the two sides (`None`: vacuum). The normal points to `outside`.
    Clear {
        /// Medium on the side of the normal.
        outside: Option<Glass>,
        /// Medium behind the film.
        inside: Option<Glass>,
    },
}

/// Thin films on a smooth or rough body.
///
/// Terms: PH-08-052, PH-08-053
#[derive(Debug, Clone, PartialEq)]
pub struct Film {
    /// Layers from the side of the normal.
    pub layers: Vec<FilmLayer>,
    /// Body.
    pub backing: Backing,
    /// GGX width; only for a metal backing.
    pub alpha: f64,
    /// Frame of the thickness fields.
    pub to_local: ToLocal,
}

/// Clear layer over a Lambertian ground.
///
/// Terms: PH-08-083, PH-08-085, PH-08-008
#[derive(Debug, Clone, PartialEq)]
pub struct Coat {
    /// Reflectance of the ground inside the layer.
    pub base: Spectrum,
    /// Index of the layer.
    pub index: Glass,
    /// Films on top of the layer, from the outside (empty: none).
    pub films: Vec<FilmLayer>,
    /// GGX width of the outer face.
    pub alpha: f64,
    /// Frame of the thickness fields.
    pub to_local: ToLocal,
    /// `1 − K` over wavelength, from [`Coat::new`].
    escape: Spectrum,
}

/// Direction in which the profile of a grating repeats.
///
/// Terms: PH-08-077
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Grooves {
    /// Straight grooves; the unit vector points across them (local frame).
    Straight(Vec3<f64>),
    /// Circles about an axis through a point (local frame).
    Circular {
        /// Point of the axis.
        center: Vec3<f64>,
        /// Unit direction of the axis.
        axis: Vec3<f64>,
    },
}

/// Mirror with a rectangular groove profile.
///
/// Terms: PH-08-077
#[derive(Debug, Clone, PartialEq)]
pub struct Grating {
    /// Period, m.
    pub pitch: f64,
    /// Optical depth of the grooves (depth times the index above them), m.
    pub depth: f64,
    /// Share of the period taken by the groove.
    pub duty: f64,
    /// Orientation.
    pub grooves: Grooves,
    /// Metal, real part of the index.
    pub n: Spectrum,
    /// Metal, extinction coefficient.
    pub k: Spectrum,
    /// Frame of the grooves.
    pub to_local: ToLocal,
}

/// Matte surface with a dye that turns absorbed light into light of longer wavelengths.
///
/// Terms: PH-08-058, PH-08-095
#[derive(Debug, Clone, PartialEq)]
pub struct Fluorescent {
    /// Elastic reflectance.
    pub base: Spectrum,
    /// Share of the arriving light that the dye absorbs. `base + absorption ≤ 1`.
    pub absorption: Spectrum,
    /// Emitted photons per metre of wavelength; the integral over the band is 1.
    pub emission: Spectrum,
    /// Emitted photons per absorbed photon.
    pub quantum_yield: f64,
    /// Cumulative weight of `absorption` over [`Fluorescent::BINS`] equal bins.
    cdf: Vec<f64>,
}

/// Effect of a sheet on light that goes straight through.
///
/// Terms: PH-08-033, PH-08-034, PH-08-035, PH-08-036
#[derive(Debug, Clone, PartialEq)]
pub enum SheetKind {
    /// Ideal linear polarizer; the vector is its axis (local frame).
    Polarizer(Vec3<f64>),
    /// Birefringent foil: path difference `(n_slow − n_fast) d` in metres, and the fast axis.
    Retarder(ScalarField, Vec3<f64>),
    /// Optically active layer: rotation angle in radians over wavelength.
    Rotator(Spectrum),
    /// Colour filter: transmittance over wavelength.
    Filter(Spectrum),
}

/// Thin sheet without reflection.
///
/// Terms: PH-08-033, PH-08-036
#[derive(Debug, Clone, PartialEq)]
pub struct Sheet {
    /// Effect.
    pub kind: SheetKind,
    /// Frame of the axes and fields.
    pub to_local: ToLocal,
}

/// Retroreflecting surface: a lobe of angular width `width` (rad) about the direction of the light.
///
/// Terms: PH-08-074
#[derive(Debug, Clone, PartialEq)]
pub struct Retro {
    /// Reflectance.
    pub albedo: Spectrum,
    /// Angular width, rad.
    pub width: f64,
}

/// Dust-covered ground with the opposition effect (Hapke's model with the parameters of the Moon).
///
/// Terms: PH-18-009, PH-08-085
#[derive(Debug, Clone)]
pub struct Regolith {
    /// Parameters over wavelength.
    pub table: Arc<RoloHapkeTable>,
}

impl PartialEq for Regolith {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.table, &other.table)
    }
}

/// Opaque material as it is found: its colour, its gloss and its height change from place to place. Matte
/// ground under a thin clear face (the binder of paint, the cell wall of a leaf, the water on a stone)
/// with a GGX width of its own. A share of the diffuse light can leave at the back (leaves, paper).
///
/// Terms: PH-08-007, PH-08-083, PH-08-084, PH-08-011
#[derive(Debug, Clone, PartialEq)]
pub struct Real {
    /// Reflectance as a formula of the place (`x`, `y`, `z`) and the wavelength (nm), instead of `tones`.
    pub paint: Option<Arc<Formula>>,
    /// Reflectances that the place chooses from.
    pub tones: Vec<Spectrum>,
    /// Which: 0 is the first, 1 the last, and mixtures in between.
    pub tone: Grain,
    /// Index of the clear face; 1 without a face.
    pub index: f64,
    /// GGX width of the face.
    pub alpha: Grain,
    /// Height above the drawn surface, m. It tilts the surface and does not move it.
    pub relief: Option<Grain>,
    /// Share of the diffuse light that leaves at the back.
    pub through: f64,
    /// Cloth.
    pub weave: Weave,
    /// Frame of the fields.
    pub to_local: ToLocal,
    /// `1 − K` of the face, seen from inside.
    escape: f64,
    /// What a flat boundary lets through of even light, over the same for `alpha` in steps of 1/8.
    passes: [f64; 9],
}

/// What makes a sheet of threads differ from a sheet of paper. All zero: no cloth.
///
/// Terms: PH-08-007, PH-08-011, PH-08-022
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Weave {
    /// Share of the sheet that is open between the threads, seen straight on.
    pub open: f64,
    /// Share of the light through the threads that keeps about its direction: clear fibres are lenses that
    /// spread it a little.
    pub ahead: f64,
    /// Width of that spread, rad.
    pub spread: f64,
    /// Optical depth of the loose fibres that stand off the threads.
    pub fuzz: f64,
}

impl Weave {
    /// Open share along a ray with the cosine `mu`. Threads are cylinders: seen at the angle θ across it, a
    /// thread of the width `d` covers `d √(1 + tan²θ)` of the sheet. The two directions of the cloth share
    /// the slope of the ray.
    ///
    /// Terms: PH-08-011
    fn gap(&self, mu: f64) -> f64 {
        if self.open <= 0.0 {
            return 0.0;
        }
        let covered = 1.0 - self.open.min(1.0).sqrt();
        let mu2 = (mu * mu).max(1e-6);
        let wide = (1.0 + 0.5 * (1.0 - mu2) / mu2).sqrt();
        (1.0 - covered * wide).max(0.0).powi(2)
    }

    /// Density (1/sr) of the light that went on within the spread, at the cosine `c` from straight on.
    fn onward(&self, c: f64) -> f64 {
        let k = 1.0 / (self.spread * self.spread).max(1e-6);
        k / (2.0 * PI * (1.0 - (-2.0 * k).exp())) * (k * (c - 1.0)).exp()
    }

    /// What the loose fibres leave of the light on the way in and out, and the light they send back
    /// themselves (1/sr) for a cloth of the reflectance `rho`. One fibre keeps `√rho`, far more than the cloth,
    /// where the light meets many: a thin layer that scatters once and
    /// evenly to all sides (Chandrasekhar 1960, *Radiative Transfer*, §47). Half of what a fibre scatters on the
    /// way in goes on to the cloth; on the way out half goes on and half comes back to the cloth, which returns
    /// `rho` of it. The mean of both counts for either way, so that light and eye can change places. At grazing views the layer is long and the cloth gets a bright rim.
    ///
    /// Terms: PH-08-007, PH-08-022
    fn fibres(&self, rho: f64, mu_i: f64, mu_o: f64, back: bool) -> (f64, f64) {
        if self.fuzz <= 0.0 {
            return (1.0, 0.0);
        }
        let a = rho.sqrt();
        let (i, o) = (mu_i.max(1e-4), mu_o.max(1e-4));
        let way = 1.0 / i + 1.0 / o;
        let left = (-self.fuzz * (1.0 - 0.5 * a - 0.25 * a * rho) * way).exp();
        let own = if back {
            a / (4.0 * PI * (i + o)) * -(-self.fuzz * way).exp_m1()
        } else {
            0.0
        };
        (left, own)
    }
}

/// Reflectance of a clear face of the index `n` for unpolarized light at the cosine `c` outside.
fn face(n: f64, c: f64) -> f64 {
    if n <= 1.0 {
        return 0.0;
    }
    let c = c.clamp(0.0, 1.0);
    let t = (1.0 - (1.0 - c * c) / (n * n)).sqrt();
    let (s, p) = ((c - n * t) / (c + n * t), (n * c - t) / (n * c + t));
    0.5 * (s * s + p * p)
}

/// Point in the frame of a material.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Placed {
    point: Vec3<f64>,
    /// Takes a slope to the world.
    turn: Mat3<f64>,
    /// Size of the object, 1 for one as it was made.
    size: f64,
}

fn painted(f: &Formula, q: Vec3<f64>, lambda: Length) -> f64 {
    f.at(&[q.x, q.y, q.z, lambda.value() * 1e9]).clamp(0.0, 1.0)
}

fn scaled(s: f64) -> Mat3<f64> {
    Mat3::from_rows([[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]])
}

/// Reflectance of a rough boundary as a mean over the facets that a ray with the cosine `mu` meets (visible
/// normals of GGX). At grazing rays the facets that face the ray count, so a rough surface does not turn
/// into a mirror there. The mean is that of a flat boundary at a steeper angle; the constant fits numerical
/// means to 0.04 for `alpha` from 0.1 to 1 and indices of 1.3 and 1.5.
fn rough_face(index: f64, mu: f64, alpha: f64) -> f64 {
    face(
        index,
        (mu * mu + 0.3 * alpha * (1.0 - mu * mu)).sqrt().min(1.0),
    )
}

impl Real {
    /// Material without relief, gloss and light through it; the fields are public.
    ///
    /// # Errors
    /// Fails without a reflectance and for an index below 1.
    ///
    /// Terms: PH-08-007, PH-08-083
    pub fn new(tones: Vec<Spectrum>, tone: Grain, index: f64) -> Result<Self, String> {
        if tones.is_empty() || !(1.0..=4.0).contains(&index) {
            return Err("a material needs a reflectance and an index of at least 1".into());
        }
        let m = 256;
        let pass = |alpha: f64| -> f64 {
            (0..m)
                .map(|j| {
                    let mu = (f64::from(j) + 0.5) / f64::from(m);
                    2.0 * mu * (1.0 - rough_face(index, mu, alpha)) / f64::from(m)
                })
                .sum()
        };
        let t = pass(0.0);
        Ok(Self {
            paint: None,
            tones,
            tone,
            index,
            alpha: Grain::even(0.5),
            relief: None,
            through: 0.0,
            weave: Weave::default(),
            to_local: ToLocal::identity(),
            escape: t / (index * index),
            passes: std::array::from_fn(|k| t / pass(k as f64 / 8.0)),
        })
    }

    /// Normal of the surface with its relief. `n` is the smooth normal, outwards; `far` the length of the
    /// ray, which sets the finest detail that matters; `place` the point in the frame of the fields with
    /// the map of slopes back to the world.
    pub(crate) fn normal(&self, place: &Placed, n: Vec3<f64>, tag: u32, far: f64) -> Vec3<f64> {
        let Some(h) = &self.relief else { return n };
        let e = (0.3 * h.finest()).max(1.5e-4 * far / place.size);
        let g = place.turn.mul_vec(h.slope(place.point, tag, e));
        (n - (g - n * g.dot(n))).normalized()
    }

    /// Place of a hit in the frame of the fields. A copy in a herd carries its material with it.
    pub(crate) fn place(&self, shape: &PrimitiveShape, point: Vec3<f64>, tag: u32) -> Placed {
        if let PrimitiveShape::Many(herd) = shape {
            let c = &herd.copies()[tag as usize];
            return Placed {
                point: c.rotation.transpose().mul_vec(point - c.position) * (1.0 / c.scale),
                turn: c.rotation,
                size: c.scale,
            };
        }
        let m = &self.to_local.linear;
        let size = 1.0 / m.determinant().abs().cbrt();
        Placed {
            point: self.to_local.point(point),
            turn: m.transpose() * scaled(size),
            size,
        }
    }

    /// Reflectance at a place for some wavelengths.
    pub(crate) fn colour(&self, place: &Placed, tag: u32, lambdas: &[Length; 3]) -> [f64; 3] {
        lambdas.map(|l| self.diffuse(place.point, tag, l))
    }

    /// Reflectance of the ground at a point of the fields.
    fn diffuse(&self, q: Vec3<f64>, tag: u32, lambda: Length) -> f64 {
        match &self.paint {
            Some(f) => painted(f, q, lambda),
            None => self.reflectance(self.tone.at(q, tag), lambda),
        }
    }

    fn reflectance(&self, x: f64, lambda: Length) -> f64 {
        let x = x.clamp(0.0, 1.0) * (self.tones.len() - 1) as f64;
        let i = (x as usize).min(self.tones.len().saturating_sub(2));
        let a = self.tones[i].eval(lambda);
        match self.tones.get(i + 1) {
            Some(b) => a + (b.eval(lambda) - a) * (x - i as f64),
            None => a,
        }
    }

    fn resolve<const N: usize>(&self, hit: &At<N>, draw: &mut Draw) -> Event<N> {
        // Between the threads.
        if self.weave.open > 0.0 && draw.next() < self.weave.gap(hit.wo.z) {
            return Event::Delta(Delta {
                wi: hit.wo * -1.0,
                weight: [1.0; N],
                hero: false,
                jones: None,
            });
        }
        let q = hit.local.map_or(hit.point, |p| p.point);
        let n2 = self.index * self.index;
        let least = if hit.coarse { 2 } else { u8::MAX };
        let tone = match &self.paint {
            Some(_) => 0.0,
            None => self.tone.up_to(q, hit.tag, least),
        };
        let alpha = self.alpha.up_to(q, hit.tag, least).clamp(0.02, 1.0);
        // A rough boundary lets a little more of the light from all sides in; as much must not come out.
        let k = ((8.0 * alpha) as usize).min(7);
        let even =
            self.passes[k] + (self.passes[k + 1] - self.passes[k]) * (8.0 * alpha - k as f64);
        let ground: [f64; N] = std::array::from_fn(|i| {
            let rho = match &self.paint {
                Some(f) => painted(f, q, hit.lambdas[i]),
                None => self.reflectance(tone, hit.lambdas[i]),
            };
            let rho = (rho * hit.tint[i]).clamp(0.0, 0.999);
            if self.index > 1.0 {
                even * rho / (n2 * (1.0 - rho * (1.0 - self.escape)))
            } else {
                rho
            }
        });
        let gloss = if self.index > 1.0 {
            let f = rough_face(self.index, hit.wo.z, alpha);
            let d = ground.iter().sum::<f64>() / N as f64 * n2 * (1.0 - f);
            (f / (f + d).max(1e-9)).clamp(0.15, 0.85)
        } else {
            0.0
        };
        let lobe = Lobe::Real {
            ground,
            index: self.index,
            alpha,
            through: self.through,
            weave: self.weave,
            gloss,
        };
        Event::Lobe(lobe, [1.0; N], None)
    }
}

/// Surfaces of the extended path tracer.
///
/// Terms: PH-08-085
#[derive(Debug, Clone, PartialEq)]
pub enum Extended {
    /// Thin films.
    Film(Film),
    /// Clear layer over a matte ground.
    Coat(Coat),
    /// Diffraction grating.
    Grating(Grating),
    /// Fluorescent matte surface.
    Fluorescent(Fluorescent),
    /// Straight-through sheet.
    Sheet(Sheet),
    /// Retroreflector.
    Retro(Retro),
    /// Lunar-type soil.
    Regolith(Regolith),
    /// Material that changes from place to place.
    Real(Real),
}

/// Event with a fixed direction.
pub(crate) struct Delta<const N: usize> {
    /// Direction the path goes on to (local shading frame).
    pub(crate) wi: Vec3<f64>,
    /// Throughput per channel.
    pub(crate) weight: [f64; N],
    /// The direction depends on the wavelength: only channel 0 goes on.
    pub(crate) hero: bool,
    /// Amplitudes `(p, s)` per channel in the plane of incidence, `None`: no change of polarization.
    pub(crate) jones: Option<[(Complex64, Complex64); N]>,
}

/// Lobe with a density, one set of parameters per channel.
pub(crate) enum Lobe<const N: usize> {
    /// Lambertian.
    Lambert([f64; N]),
    /// Diffuse light from under a coat.
    Under {
        coat: Vec<Stack>,
        lambdas: [Length; N],
        ground: [f64; N],
    },
    /// GGX reflection with the reflectance of a stack.
    Gloss {
        stacks: Vec<Stack>,
        lambdas: [Length; N],
        alpha: f64,
    },
    /// Return lobe.
    Retro { albedo: [f64; N], width: f64 },
    /// Hapke surface.
    Regolith([HapkeParams; N]),
    /// Matte ground under a rough clear face, both at once.
    Real {
        ground: [f64; N],
        index: f64,
        alpha: f64,
        through: f64,
        weave: Weave,
        /// Chance of the face.
        gloss: f64,
    },
}

/// What happens at the hit.
pub(crate) enum Event<const N: usize> {
    /// Fixed direction. `straight` marks a sheet or film crossed without a change of direction.
    Delta(Delta<N>),
    /// Straight through a sheet.
    Sheet,
    /// A lobe, a weight per channel, and the wavelengths of the light side when they change.
    Lobe(Lobe<N>, [f64; N], Option<[Length; N]>),
    /// Absorbed.
    Absorbed,
}

/// Thickness and index of the layers at a point, as a stack for light from `incident`.
fn stack(
    layers: &[FilmLayer],
    to_local: &ToLocal,
    point: Vec3<f64>,
    lambda: Length,
    incident: f64,
    substrate: Complex64,
    reversed: bool,
) -> Stack {
    let q = to_local.point(point);
    let mut films: Vec<multilayer::Film> = layers
        .iter()
        .map(|l| multilayer::Film {
            index: Complex64::new(l.n.eval(lambda), -l.k.eval(lambda)),
            thickness: Length::new(l.thickness.at(q).max(0.0)),
        })
        .collect();
    if reversed {
        films.reverse();
    }
    Stack {
        incident: Complex64::real(incident),
        films,
        substrate,
    }
}

struct Amplitudes {
    r: (Complex64, Complex64),
    t: (Complex64, Complex64),
    reflectance: f64,
    transmittance: f64,
}

/// Amplitudes `(p, s)` and unpolarized energies at the cosine `cos` of the angle of incidence.
fn respond(stack: &Stack, cos: f64, lambda: Length) -> Amplitudes {
    // Exactly grazing light has no admittance; it is reflected.
    let theta = cos.clamp(1e-6, 1.0).acos();
    let f = |pol| multilayer::respond(stack, theta, lambda, pol).ok();
    match (f(Polarization::P), f(Polarization::S)) {
        (Some(p), Some(s)) => {
            // The matrix method transmits the tangential field; the amplitude across the ray is
            // larger by the ratio of the cosines.
            let ratio = stack.incident.re / stack.substrate.re;
            let cos_t = (1.0 - ratio * ratio * (1.0 - cos * cos)).max(1e-12).sqrt();
            let across = Complex64::real(cos.max(1e-6) / cos_t);
            Amplitudes {
                // The tangential fields of the matrix method give `r_p` with the sign of the
                // Fresnel amplitudes of `echo_optmat::fresnel` reversed (test below).
                r: (-p.reflected, s.reflected),
                t: (p.transmitted * across, s.transmitted),
                reflectance: 0.5 * (p.reflectance + s.reflectance),
                transmittance: 0.5 * (p.transmittance + s.transmittance),
            }
        }
        _ => Amplitudes {
            r: (Complex64::ONE, -Complex64::ONE),
            t: (Complex64::ZERO, Complex64::ZERO),
            reflectance: 1.0,
            transmittance: 0.0,
        },
    }
}

fn index(glass: Option<&Glass>, lambda: Length) -> f64 {
    glass.map_or(1.0, |g| {
        g.refractive_index(lambda)
            .expect("the range is checked when the scene is built")
    })
}

fn mirrored(wo: Vec3<f64>) -> Vec3<f64> {
    Vec3::new(-wo.x, -wo.y, wo.z)
}

impl Film {
    /// Stack seen by light on the side of `front` and the index on the far side.
    fn stack(&self, point: Vec3<f64>, lambda: Length, front: bool) -> (Stack, f64, f64) {
        match &self.backing {
            Backing::Metal { n, k } => {
                let m = Complex64::new(n.eval(lambda), -k.eval(lambda));
                let s = stack(&self.layers, &self.to_local, point, lambda, 1.0, m, false);
                (s, 1.0, 0.0)
            }
            Backing::Clear { outside, inside } => {
                let (o, i) = (
                    index(outside.as_ref(), lambda),
                    index(inside.as_ref(), lambda),
                );
                let (near, far) = if front { (o, i) } else { (i, o) };
                let s = stack(
                    &self.layers,
                    &self.to_local,
                    point,
                    lambda,
                    near,
                    Complex64::real(far),
                    !front,
                );
                (s, near, far)
            }
        }
    }

    fn resolve<const N: usize>(&self, hit: &At<N>, draw: &mut Draw) -> Event<N> {
        let metal = matches!(self.backing, Backing::Metal { .. });
        if metal && !hit.front {
            return Event::Absorbed;
        }
        if metal && self.alpha > 0.0 {
            let stacks = hit
                .lambdas
                .iter()
                .map(|&l| self.stack(hit.point, l, true).0)
                .collect();
            let lobe = Lobe::Gloss {
                stacks,
                lambdas: *hit.lambdas,
                alpha: self.alpha,
            };
            return Event::Lobe(lobe, [1.0; N], None);
        }
        let all: Vec<(Amplitudes, f64, f64)> = hit
            .lambdas
            .iter()
            .map(|&l| {
                let (s, near, far) = self.stack(hit.point, l, hit.front);
                (respond(&s, hit.wo.z, l), near, far)
            })
            .collect();
        let live = |f: &dyn Fn(&Amplitudes) -> f64| -> f64 {
            (0..N).map(|i| hit.beta[i] * f(&all[i].0)).sum()
        };
        let (r, t) = (
            live(&|a| a.reflectance),
            if metal {
                0.0
            } else {
                live(&|a| a.transmittance)
            },
        );
        if r + t <= 0.0 {
            return Event::Absorbed;
        }
        let pr = r / (r + t);
        if draw.next() < pr {
            return Event::Delta(Delta {
                wi: mirrored(hit.wo),
                weight: std::array::from_fn(|i| all[i].0.reflectance / pr),
                hero: false,
                jones: Some(std::array::from_fn(|i| all[i].0.r)),
            });
        }
        // Snell; radiance scales with the square of the index ratio.
        let ratio = |i: usize| all[i].1 / all[i].2;
        let e = ratio(0);
        let k2 = 1.0 - e * e * (1.0 - hit.wo.z * hit.wo.z);
        if k2 <= 0.0 {
            return Event::Absorbed;
        }
        Event::Delta(Delta {
            wi: Vec3::new(-e * hit.wo.x, -e * hit.wo.y, -k2.sqrt()),
            weight: std::array::from_fn(|i| {
                all[i].0.transmittance * ratio(i) * ratio(i) / (1.0 - pr)
            }),
            hero: (1..N).any(|i| ratio(i) != e),
            jones: Some(std::array::from_fn(|i| all[i].0.t)),
        })
    }

    /// Amplitudes `(p, s)` of light that crosses.
    pub(crate) fn crossing<const N: usize>(
        &self,
        point: Vec3<f64>,
        cos: f64,
        front: bool,
        lambdas: &[Length; N],
    ) -> [(Complex64, Complex64); N] {
        lambdas.map(|l| respond(&self.stack(point, l, front).0, cos, l).t)
    }

    /// Whether light crosses the film without a change of direction (a free film in one medium).
    fn is_free(&self) -> bool {
        matches!(&self.backing, Backing::Clear { outside, inside } if outside == inside)
    }
}

impl Coat {
    /// Coat of index `index` over a ground of reflectance `base`. Fails when the index has no value
    /// somewhere in the sampled band.
    ///
    /// Terms: PH-08-083, PH-08-085
    pub fn new(
        base: Spectrum,
        index: Glass,
        films: Vec<FilmLayer>,
        alpha: f64,
    ) -> Result<Self, String> {
        let mut points = Vec::new();
        for i in 0..=8 {
            let nm = LAMBDA_MIN_NM + (LAMBDA_MAX_NM - LAMBDA_MIN_NM) * f64::from(i) / 8.0;
            let l = Length::new(nm * 1e-9);
            let n = index.refractive_index(l).map_err(|e| e.to_string())?;
            // Mean transmittance from outside, `2 ∫ T(μ) μ dμ`; reciprocity turns it into the inside
            // value `1 − K = (1 − K_out) / n²`.
            let bare = Stack {
                incident: Complex64::ONE,
                films: Vec::new(),
                substrate: Complex64::real(n),
            };
            const M: usize = 256;
            let t: f64 = (0..M)
                .map(|j| {
                    let mu = (j as f64 + 0.5) / M as f64;
                    2.0 * mu * respond(&bare, mu, l).transmittance / M as f64
                })
                .sum();
            points.push((l, t / (n * n)));
        }
        Ok(Self {
            base,
            index,
            films,
            alpha,
            to_local: ToLocal::identity(),
            escape: Spectrum::new(&points).map_err(|e| e.to_string())?,
        })
    }

    fn resolve<const N: usize>(&self, hit: &At<N>, draw: &mut Draw) -> Event<N> {
        if !hit.front {
            return Event::Absorbed;
        }
        let stacks: Vec<Stack> = hit
            .lambdas
            .iter()
            .map(|&l| {
                let n = Complex64::real(index(Some(&self.index), l));
                stack(&self.films, &self.to_local, hit.point, l, 1.0, n, false)
            })
            .collect();
        let top: Vec<Amplitudes> = stacks
            .iter()
            .zip(hit.lambdas)
            .map(|(s, &l)| respond(s, hit.wo.z, l))
            .collect();
        let ground: [f64; N] = std::array::from_fn(|i| {
            let l = hit.lambdas[i];
            let (rho, n) = (
                (self.base.eval(l) * hit.tint[i]).clamp(0.0, 1.0),
                stacks[i].substrate.re,
            );
            rho / (n * n * (1.0 - rho * (1.0 - self.escape.eval(l))))
        });
        // The share of the two parts follows their light.
        let r: f64 = (0..N).map(|i| hit.beta[i] * top[i].reflectance).sum();
        let d: f64 = (0..N)
            .map(|i| hit.beta[i] * top[i].transmittance * ground[i] * stacks[i].substrate.re)
            .sum();
        if r + d <= 0.0 {
            return Event::Absorbed;
        }
        let pr = (r / (r + d)).clamp(0.1, 0.9);
        if draw.next() < pr {
            if self.alpha > 0.0 {
                let lobe = Lobe::Gloss {
                    stacks,
                    lambdas: *hit.lambdas,
                    alpha: self.alpha,
                };
                return Event::Lobe(lobe, [1.0 / pr; N], None);
            }
            return Event::Delta(Delta {
                wi: mirrored(hit.wo),
                weight: std::array::from_fn(|i| top[i].reflectance / pr),
                hero: false,
                jones: Some(std::array::from_fn(|i| top[i].r)),
            });
        }
        let lobe = Lobe::Under {
            coat: stacks,
            lambdas: *hit.lambdas,
            ground,
        };
        Event::Lobe(lobe, [1.0 / (1.0 - pr); N], None)
    }
}

impl Grating {
    /// Orders that leave the surface for light seen along `wo`, with their efficiencies.
    fn orders(&self, wo: Vec3<f64>, across: Vec3<f64>, lambda: Length) -> Vec<(Vec3<f64>, f64)> {
        let l = lambda.value();
        let reach = (2.0 * self.pitch / l).ceil() as i32;
        let mut out = Vec::new();
        for m in -reach..=reach {
            let g = across * (f64::from(m) * l / self.pitch);
            let (x, y) = (g.x - wo.x, g.y - wo.y);
            let z2 = 1.0 - x * x - y * y;
            if z2 <= 0.0 {
                continue;
            }
            // Phase step of the light that goes down and up in the groove.
            let cycles = self.depth * (wo.z + z2.sqrt()) / l;
            let eta = lamellar_efficiency(cycles, self.duty, m);
            if eta > 0.0 {
                out.push((Vec3::new(x, y, z2.sqrt()), eta));
            }
        }
        out
    }

    fn across<const N: usize>(&self, hit: &At<N>) -> Vec3<f64> {
        let q = self.to_local.point(hit.point);
        let local = match self.grooves {
            Grooves::Straight(v) => v,
            Grooves::Circular { center, axis } => {
                let d = q - center;
                d - axis * d.dot(axis)
            }
        };
        // Pull the direction back to the world (the map is a similarity in practice).
        let e = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ]
        .map(|e| self.to_local.vector(e).dot(local));
        let v = hit.frame.to_local(Vec3::new(e[0], e[1], e[2]));
        let v = Vec3::new(v.x, v.y, 0.0);
        if v.norm() > 0.0 {
            v.normalized()
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        }
    }

    fn resolve<const N: usize>(&self, hit: &At<N>, draw: &mut Draw) -> Event<N> {
        if !hit.front {
            return Event::Absorbed;
        }
        let l = hit.lambdas[0];
        let orders = self.orders(hit.wo, self.across(hit), l);
        let total: f64 = orders.iter().map(|o| o.1).sum();
        let mut u = draw.next() * total;
        let Some(&(wi, _)) = orders
            .iter()
            .find(|o| {
                u -= o.1;
                u < 0.0
            })
            .or(orders.last())
        else {
            return Event::Absorbed;
        };
        let metal = |l: Length| {
            let s = Stack {
                incident: Complex64::ONE,
                films: Vec::new(),
                substrate: Complex64::new(self.n.eval(l), -self.k.eval(l)),
            };
            respond(&s, hit.wo.z, l)
        };
        let specular = (wi + hit.wo).x.abs() + (wi + hit.wo).y.abs() < 1e-12;
        if specular {
            // Order zero is a mirror for every wavelength.
            let p0 = orders
                .iter()
                .find(|o| (o.0 - wi).norm() < 1e-12)
                .map_or(1.0, |o| o.1)
                / total;
            let all: Vec<Amplitudes> = hit.lambdas.iter().map(|&l| metal(l)).collect();
            return Event::Delta(Delta {
                wi,
                weight: std::array::from_fn(|i| {
                    let l = hit.lambdas[i];
                    let c = 2.0 * self.depth * hit.wo.z / l.value();
                    all[i].reflectance * lamellar_efficiency(c, self.duty, 0) / p0
                }),
                hero: false,
                jones: Some(std::array::from_fn(|i| all[i].r)),
            });
        }
        let r = metal(l);
        let mut weight = [0.0; N];
        weight[0] = r.reflectance * total;
        Event::Delta(Delta {
            wi,
            weight,
            hero: true,
            jones: Some([r.r; N]),
        })
    }
}

impl Fluorescent {
    /// Bins of the absorption table.
    pub const BINS: usize = 94;

    /// Dye on a matte ground. The emission is normalised here.
    ///
    /// Terms: PH-08-058
    pub fn new(
        base: Spectrum,
        absorption: Spectrum,
        emission: Spectrum,
        quantum_yield: f64,
    ) -> Result<Self, String> {
        let w = (LAMBDA_MAX_NM - LAMBDA_MIN_NM) / Self::BINS as f64;
        let mid = |i: usize| Length::new((LAMBDA_MIN_NM + (i as f64 + 0.5) * w) * 1e-9);
        let total: f64 = (0..Self::BINS)
            .map(|i| emission.eval(mid(i)) * w * 1e-9)
            .sum();
        let mut cdf: Vec<f64> = Vec::with_capacity(Self::BINS);
        let mut sum = 0.0;
        for i in 0..Self::BINS {
            sum += absorption.eval(mid(i)).max(0.0);
            cdf.push(sum);
        }
        if !(total > 0.0 && sum > 0.0 && (0.0..=1.0).contains(&quantum_yield)) {
            return Err("a dye needs absorption and emission in the visible band".into());
        }
        cdf.iter_mut().for_each(|c| *c /= sum);
        let points: Vec<(Length, f64)> = emission
            .points()
            .map(|(l, v)| (l, v.max(0.0) / total))
            .collect();
        Ok(Self {
            base,
            absorption,
            emission: Spectrum::new(&points).map_err(|e| e.to_string())?,
            quantum_yield,
            cdf,
        })
    }

    /// Wavelength drawn from the absorption table and its density per metre.
    fn excite(&self, u: f64) -> (Length, f64) {
        let w = (LAMBDA_MAX_NM - LAMBDA_MIN_NM) / Self::BINS as f64;
        let i = self.cdf.partition_point(|&c| c <= u).min(Self::BINS - 1);
        let lo = if i > 0 { self.cdf[i - 1] } else { 0.0 };
        let p = self.cdf[i] - lo;
        let f = ((u - lo) / p).clamp(0.0, 1.0 - 1e-12);
        let nm = LAMBDA_MIN_NM + (i as f64 + f) * w;
        (Length::new(nm * 1e-9), p / (w * 1e-9))
    }

    fn resolve<const N: usize>(&self, hit: &At<N>, draw: &mut Draw) -> Event<N> {
        let albedo: [f64; N] =
            std::array::from_fn(|i| self.base.eval(hit.lambdas[i]) * hit.tint[i]);
        let glow: [f64; N] = std::array::from_fn(|i| self.emission.eval(hit.lambdas[i]));
        let a: f64 = (0..N).map(|i| hit.beta[i] * albedo[i]).sum();
        // The emission per metre times the width of the band compares with a reflectance.
        let b: f64 =
            (0..N).map(|i| hit.beta[i] * glow[i] * 100e-9).sum::<f64>() * self.quantum_yield;
        if a + b <= 0.0 {
            return Event::Absorbed;
        }
        let q = if b > 0.0 {
            (b / (a + b)).clamp(0.2, 0.8)
        } else {
            0.0
        };
        if draw.next() >= q {
            return Event::Lobe(Lobe::Lambert(albedo), [1.0 / (1.0 - q); N], None);
        }
        // Radiant exitance at λ from the irradiance at λ': Q a(λ') (λ'/λ) e(λ) dλ'.
        let mut lambdas = *hit.lambdas;
        let mut factor = [0.0; N];
        for i in 0..N {
            let (l, pdf) = self.excite(draw.next());
            let share = self.quantum_yield * self.absorption.eval(l) * glow[i];
            factor[i] = share * l.value() / hit.lambdas[i].value() / (pdf * q);
            lambdas[i] = l;
        }
        Event::Lobe(Lobe::Lambert([1.0; N]), factor, Some(lambdas))
    }
}

impl Sheet {
    /// Transmittance of unpolarized light.
    pub(crate) fn transmittance(&self, lambda: Length) -> f64 {
        match &self.kind {
            SheetKind::Polarizer(_) => 0.5,
            SheetKind::Filter(t) => t.eval(lambda),
            SheetKind::Retarder(..) | SheetKind::Rotator(_) => 1.0,
        }
    }

    /// Mueller matrix in `frame`, divided by [`Self::transmittance`].
    pub(crate) fn mueller(&self, point: Vec3<f64>, lambda: Length, frame: &StokesFrame) -> Mueller {
        let angle = |axis: Vec3<f64>| {
            let axis = solve_direction(&self.to_local, axis);
            axis.dot(frame.second_axis())
                .atan2(axis.dot(frame.reference()))
        };
        match &self.kind {
            SheetKind::Polarizer(axis) => {
                let mut m = Mueller::ideal_linear_polarizer(angle(*axis));
                m.m.iter_mut().flatten().for_each(|x| *x *= 2.0);
                m
            }
            SheetKind::Retarder(path, axis) => {
                let d = path.at(self.to_local.point(point));
                Mueller::linear_retarder(2.0 * PI * d / lambda.value(), angle(*axis))
            }
            SheetKind::Rotator(r) => Mueller::optical_rotator(r.eval(lambda)),
            SheetKind::Filter(_) => Mueller::identity(),
        }
    }
}

/// World direction whose image is `v`.
fn solve_direction(map: &ToLocal, v: Vec3<f64>) -> Vec3<f64> {
    super::volume::solve(map, v + map.translation).map_or(v, Vec3::normalized)
}

/// Hit as the surfaces see it.
pub(crate) struct At<'a, const N: usize> {
    pub(crate) lambdas: &'a [Length; N],
    pub(crate) beta: &'a [f64; N],
    /// Factor of an image on the reflectance of the ground.
    pub(crate) tint: &'a [f64; N],
    pub(crate) point: Vec3<f64>,
    /// Direction to the viewer in the shading frame, `z > 0`.
    pub(crate) wo: Vec3<f64>,
    pub(crate) frame: &'a Frame,
    /// Seen from the side of the normal.
    pub(crate) front: bool,
    /// Copy that was hit.
    pub(crate) tag: u32,
    /// Place in the frame of a [`Real`] material.
    pub(crate) local: Option<Placed>,
    /// Seen by a matte surface: fine detail does not matter.
    pub(crate) coarse: bool,
}

impl Extended {
    /// Event at a hit.
    pub(crate) fn resolve<const N: usize>(&self, hit: &At<N>, draw: &mut Draw) -> Event<N> {
        match self {
            Self::Film(s) => s.resolve(hit, draw),
            Self::Coat(s) => s.resolve(hit, draw),
            Self::Grating(s) => s.resolve(hit, draw),
            Self::Fluorescent(s) => s.resolve(hit, draw),
            Self::Sheet(_) => Event::Sheet,
            Self::Real(s) => s.resolve(hit, draw),
            Self::Retro(s) => {
                let albedo = std::array::from_fn(|i| s.albedo.eval(hit.lambdas[i]) * hit.tint[i]);
                let lobe = Lobe::Retro {
                    albedo,
                    width: s.width,
                };
                Event::Lobe(lobe, [1.0; N], None)
            }
            Self::Regolith(s) => {
                let at = |l: Length| {
                    let (lo, hi) = s.table.range_nm();
                    let nm = (l.value() * 1e9).clamp(lo, hi);
                    s.table.params_at(Length::new(nm * 1e-9))
                };
                let mut p = [HapkeParams {
                    w: 0.0,
                    h: 1.0,
                    s0: 0.0,
                    b: 0.0,
                    c: 0.0,
                    theta_bar: 0.0,
                }; N];
                for (p, &l) in p.iter_mut().zip(hit.lambdas) {
                    match at(l) {
                        Ok(v) => *p = v,
                        Err(_) => return Event::Absorbed,
                    }
                }
                Event::Lobe(Lobe::Regolith(p), [1.0; N], None)
            }
        }
    }

    /// Transmission of unpolarized light that crosses without a change of direction, `None` when the
    /// surface stops or bends it.
    pub(crate) fn straight<const N: usize>(
        &self,
        point: Vec3<f64>,
        cos: f64,
        front: bool,
        lambdas: &[Length; N],
    ) -> Option<[f64; N]> {
        match self {
            Self::Sheet(s) => Some(lambdas.map(|l| s.transmittance(l))),
            Self::Film(f) if f.is_free() => Some(lambdas.map(|l| {
                let (s, ..) = f.stack(point, l, front);
                respond(&s, cos, l).transmittance
            })),
            Self::Real(r) if r.weave.open > 0.0 => Some([r.weave.gap(cos); N]),
            _ => None,
        }
    }

    /// Whether crossed or stacked sheets of this kind change the brightness.
    pub(crate) fn is_polarizing(&self) -> bool {
        matches!(self, Self::Sheet(s) if !matches!(s.kind, SheetKind::Filter(_)))
    }

    /// Whether the surface is a curtain: it spreads the light of the opening that it covers.
    pub(crate) fn is_veil(&self) -> bool {
        matches!(self, Self::Real(r) if r.weave.open > 0.0 && r.through > 0.0)
    }

    /// Whether light goes straight on through the surface.
    pub(crate) fn is_straight(&self) -> bool {
        match self {
            Self::Sheet(_) => true,
            Self::Film(f) => f.is_free(),
            Self::Real(r) => r.weave.open > 0.0,
            _ => false,
        }
    }

    /// Whether the light tracer can end on this surface: its lobes do not change the wavelength. Films,
    /// gratings and sheets have no matte part.
    pub(crate) fn is_lit_by_light_tracer(&self) -> bool {
        matches!(
            self,
            Self::Real(_) | Self::Coat(_) | Self::Retro(_) | Self::Regolith(_)
        )
    }

    /// Unpolarized reflectance towards the viewer (for the emissivity).
    pub(crate) fn reflectance(&self, point: Vec3<f64>, cos: f64, lambda: Length) -> f64 {
        match self {
            Self::Film(f) => {
                let (s, ..) = f.stack(point, lambda, true);
                let a = respond(&s, cos, lambda);
                match f.backing {
                    Backing::Metal { .. } => a.reflectance,
                    Backing::Clear { .. } => a.reflectance + a.transmittance,
                }
            }
            Self::Coat(c) => c.base.eval(lambda),
            Self::Grating(g) => {
                let s = Stack {
                    incident: Complex64::ONE,
                    films: Vec::new(),
                    substrate: Complex64::new(g.n.eval(lambda), -g.k.eval(lambda)),
                };
                respond(&s, cos, lambda).reflectance
            }
            Self::Fluorescent(f) => f.base.eval(lambda),
            Self::Retro(r) => r.albedo.eval(lambda),
            Self::Sheet(_) => 1.0,
            Self::Regolith(_) => 0.1,
            Self::Real(r) => r.diffuse(r.to_local.point(point), 0, lambda),
        }
    }
}

impl<const N: usize> Lobe<N> {
    /// BSDF of channel `i` for light from `wi` seen along `wo`, both above the surface.
    pub(crate) fn eval(&self, i: usize, wi: Vec3<f64>, wo: Vec3<f64>) -> f64 {
        if let Self::Real {
            ground,
            index,
            alpha,
            through,
            weave,
            ..
        } = self
        {
            if wo.z <= 0.0 || wi.z == 0.0 {
                return 0.0;
            }
            let share = if wi.z > 0.0 {
                1.0 - through
            } else {
                *through * (1.0 - weave.ahead)
            };
            let pass = |mu: f64| 1.0 - rough_face(*index, mu, *alpha);
            let under = pass(wi.z.abs()) * pass(wo.z) * ground[i] / PI;
            let mut f = share * under;
            if weave.ahead > 0.0 && wi.z < 0.0 {
                // Symmetric in both directions, and it keeps the light to the second order of the spread.
                let slant = (wo.z.max(0.02) * (-wi.z).max(0.02)).sqrt();
                f += through * weave.ahead * ground[i] * weave.onward(-wi.dot(wo)) / slant;
            }
            if weave.fuzz > 0.0 {
                let (left, own) = weave.fibres(ground[i], wi.z.abs(), wo.z, wi.z > 0.0);
                f = f * left + own;
            }
            if wi.z > 0.0 && *index > 1.0 {
                let h = (wi + wo).normalized();
                let g = Ggx::new(*alpha);
                f += face(*index, wo.dot(h)) * g.d(h) * g.g2(wo, wi) / (4.0 * wi.z * wo.z);
            }
            return f;
        }
        if wi.z <= 0.0 || wo.z <= 0.0 {
            return 0.0;
        }
        match self {
            Self::Real { .. } => 0.0,
            Self::Lambert(a) => a[i] / PI,
            Self::Under {
                coat,
                lambdas,
                ground,
            } => {
                let t = |c: f64| respond(&coat[i], c, lambdas[i]).transmittance;
                t(wi.z) * t(wo.z) * ground[i] / PI
            }
            Self::Gloss {
                stacks,
                lambdas,
                alpha,
            } => {
                let h = (wi + wo).normalized();
                let g = Ggx::new(*alpha);
                let r = respond(&stacks[i], wo.dot(h), lambdas[i]).reflectance;
                r * g.d(h) * g.g2(wo, wi) / (4.0 * wi.z * wo.z)
            }
            Self::Retro { albedo, width } => {
                let angle = wi.dot(wo).clamp(-1.0, 1.0).acos();
                albedo[i] * lobe(angle, *width) / wi.z
            }
            Self::Regolith(p) => {
                let g = wi.dot(wo).clamp(-1.0, 1.0).acos();
                regolith::brdf(&p[i], wi.z.min(1.0).acos(), wo.z.min(1.0).acos(), g)
            }
        }
    }

    /// Density of [`Self::sample`].
    pub(crate) fn pdf(&self, wi: Vec3<f64>, wo: Vec3<f64>) -> f64 {
        if let Self::Real {
            alpha,
            through,
            weave,
            gloss,
            ..
        } = self
        {
            if wo.z <= 0.0 {
                return 0.0;
            }
            let share = if wi.z > 0.0 {
                1.0 - through
            } else {
                *through * (1.0 - weave.ahead)
            };
            let mut p = (1.0 - gloss) * share * wi.z.abs() / PI;
            if weave.ahead > 0.0 {
                p += (1.0 - gloss) * through * weave.ahead * weave.onward(-wi.dot(wo));
            }
            if wi.z > 0.0 && *gloss > 0.0 {
                p += gloss * Ggx::new(*alpha).reflection_pdf(wo, wi);
            }
            return p;
        }
        if wi.z <= 0.0 || wo.z <= 0.0 {
            return 0.0;
        }
        match self {
            Self::Real { .. } => 0.0,
            Self::Lambert(_) | Self::Under { .. } | Self::Regolith(_) => wi.z / PI,
            Self::Gloss { alpha, .. } => Ggx::new(*alpha).reflection_pdf(wo, wi),
            Self::Retro { width, .. } => lobe(wi.dot(wo).clamp(-1.0, 1.0).acos(), *width),
        }
    }

    /// Share of the samples of a matte surface that are worth sending to the openings.
    pub(crate) fn openness(&self) -> f64 {
        match self {
            Self::Real { weave, gloss, .. } if weave.open <= 0.0 => 0.5 * (1.0 - gloss),
            Self::Lambert(_) | Self::Under { .. } => 0.5,
            _ => 0.0,
        }
    }

    /// Direction towards the light.
    pub(crate) fn sample(&self, wo: Vec3<f64>, draw: &mut Draw) -> Option<Vec3<f64>> {
        let (a, b) = (draw.next(), draw.next());
        if let Self::Real {
            alpha,
            through,
            weave,
            gloss,
            ..
        } = self
        {
            if draw.next() < *gloss {
                let wi = Ggx::new(*alpha).sample_reflection_uv(wo, a, b)?.wi;
                return (wi.z > 0.0).then_some(wi);
            }
            let (s, c) = (2.0 * PI * b).sin_cos();
            let q = a.sqrt();
            let side = if *through > 0.0 && draw.next() < *through {
                if weave.ahead > 0.0 && draw.next() < weave.ahead {
                    let k = 1.0 / (weave.spread * weave.spread).max(1e-6);
                    let mu = 1.0 + (a + (1.0 - a) * (-2.0 * k).exp()).ln() / k;
                    return Some(crate::volume::heterogeneous::scatter_direction(
                        wo * -1.0,
                        mu.clamp(-1.0, 1.0),
                        b,
                    ));
                }
                -1.0
            } else {
                1.0
            };
            return Some(Vec3::new(q * c, q * s, side * (1.0 - a).sqrt()));
        }
        let wi = match self {
            Self::Real { .. } => return None,
            Self::Lambert(_) | Self::Under { .. } | Self::Regolith(_) => {
                let (s, c) = (2.0 * PI * b).sin_cos();
                let r = a.sqrt();
                Vec3::new(r * c, r * s, (1.0 - a).sqrt())
            }
            Self::Gloss { alpha, .. } => Ggx::new(*alpha).sample_reflection_uv(wo, a, b)?.wi,
            Self::Retro { width, .. } => {
                // von Mises–Fisher about `wo`.
                let k = 1.0 / (width * width);
                let mu = 1.0 + (a + (1.0 - a) * (-2.0 * k).exp()).ln() / k;
                crate::volume::heterogeneous::scatter_direction(wo, mu.clamp(-1.0, 1.0), b)
            }
        };
        (wi.z > 0.0).then_some(wi)
    }

    /// Polarization of the reflected light in the plane of `wo` and `wi`, unit response.
    pub(crate) fn shape(&self, i: usize, wi: Vec3<f64>, wo: Vec3<f64>) -> Mueller {
        match self {
            Self::Gloss {
                stacks, lambdas, ..
            } => {
                let h = (wi + wo).normalized();
                jones(respond(&stacks[i], wo.dot(h), lambdas[i]).r)
            }
            _ => Mueller::ideal_depolarizer(),
        }
    }
}

/// Mueller shape of amplitudes `(p, s)`.
///
/// The matrix method uses the time factor `exp(+iωt)` for `N = n − ik`; the Stokes convention of
/// `crate::polarization` is `exp(−iωt)`, hence the conjugates.
pub(crate) fn jones((p, s): (Complex64, Complex64)) -> Mueller {
    normalized_jones((p.re, -p.im), (s.re, -s.im))
}

/// Normalised return lobe, sr⁻¹.
fn lobe(angle: f64, width: f64) -> f64 {
    crate::appearance::retro::retro_lobe(angle, width).unwrap_or(0.0)
}

/// Amplitudes `(p, s)` of reflection and transmission at a bare body in vacuum.
#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) fn respond_of(
    n: f64,
    k: f64,
    cos: f64,
    lambda: Length,
) -> ((Complex64, Complex64), (Complex64, Complex64)) {
    let s = Stack {
        incident: Complex64::ONE,
        films: Vec::new(),
        substrate: Complex64::new(n, -k),
    };
    let a = respond(&s, cos, lambda);
    (a.r, a.t)
}
