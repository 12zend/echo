//! Unidirectional path tracer (reference, CPU, `f64`).
//!
//! Radiance is carried per sampled wavelength as [`SpectralRadiance`]. The throughput is
//! dimensionless and per wavelength.
//!
//! Scattering is sampled with the hero wavelength (index 0) through [`Bsdf::sample`]. The
//! other wavelengths are then evaluated in the same direction and weighted with the hero's
//! sampling density, so the per-wavelength throughput is `f_i(wi, wo) |cos θ_i| / pdf_hero`.
//! Without spectral MIS this is unbiased as long as the sampled direction does not depend on
//! the wavelength.
//!
//! Dispersion (Wilkie et al. 2014, §4): when a dielectric interface gives the wavelengths
//! different indices, the sampled direction depends on the wavelength. The path then
//! continues for the hero wavelength only: secondary throughputs are set to zero and the hero
//! throughput is multiplied by the number of wavelengths `N` (the hero pdf becomes `1/N`).
//! Each path is then an unbiased estimate of the hero's radiance. Samples are chosen so that
//! every wavelength is the hero with probability `1/N` (see [`crate::integrator::HERO_WAVELENGTHS`]).
//! Secondaries that were already carried before the event keep their contributions.
//!
//! Russian roulette is unbiased: a path survives with probability `p = min(max_i beta_i, 1)`
//! and its throughput is divided by `p`.
//!
//! Random numbers come only from [`echo_core::rng::Rng`] (AGENTS.md §1.6). Dimension layout
//! per camera sample: `0, 1` pixel jitter, `2` hero wavelength, then four per bounce
//! (three for the BSDF sample, one for roulette), starting at `3`.
//!
//! Terms: PH-08-007, PH-08-085, PH-08-038, PH-08-086

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledSpectrum, SampledWavelengths};
use echo_core::units::{Length, SpectralRadiance};
use echo_optmat::bsdf::Bsdf;

use super::scene::Scene;
use super::surface::SpectralSurface;
use crate::geometry::{Ray, offset_ray_origin};

/// Path-tracing parameters that affect the result.
///
/// Terms: PH-08-085
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathConfig {
    /// Hard bounce cap. Truncation is a bias: paths still alive are dropped.
    pub max_depth: u32,
    /// First bounce index at which Russian roulette may terminate a path.
    pub rr_start_depth: u32,
}

impl Default for PathConfig {
    fn default() -> Self {
        Self {
            max_depth: 256,
            rr_start_depth: 3,
        }
    }
}

/// Dimension index of the first bounce's random numbers.
const FIRST_BOUNCE_DIM: u32 = 3;
/// Random numbers consumed per bounce: three for the BSDF, one for roulette.
const DIMS_PER_BOUNCE: u32 = 4;

/// Radiance estimate of one path for each of the sampled wavelengths.
///
/// `pixel` and `sample` identify the work item; dimensions follow the module layout.
///
/// Terms: PH-08-085, PH-08-038
pub fn trace_path<const N: usize>(
    scene: &Scene,
    mut ray: Ray,
    wavelengths: &SampledWavelengths<N>,
    rng: &Rng,
    pixel: u32,
    sample: u32,
    config: &PathConfig,
) -> [SpectralRadiance; N] {
    let mut radiance = [SpectralRadiance::new(0.0); N];
    let mut beta = SampledSpectrum::splat(1.0);
    // Set after a dispersive event: only the hero wavelength is carried from then on.
    let mut hero_only = false;
    let lambdas: [Length; N] = wavelengths.wavelengths();

    for depth in 0..config.max_depth {
        let Some((hit, primitive)) = scene.intersect(&ray) else {
            let env = scene.environment();
            for (l, b) in radiance.iter_mut().zip(beta.values()) {
                *l += env * *b;
            }
            break;
        };

        // Self-emission (uniform over wavelength) weighted by the throughput so far.
        let emission = primitive.material.emission;
        for (l, b) in radiance.iter_mut().zip(beta.values()) {
            *l += emission * *b;
        }

        // Local frame with the normal on the side the ray arrives from.
        let front_face = hit.front_face;
        let arrival_normal = if front_face { hit.normal } else { -hit.normal };
        let frame = Frame::new(arrival_normal);
        let wo_local = frame.to_local(-ray.dir);

        let dim = FIRST_BOUNCE_DIM + DIMS_PER_BOUNCE * depth;
        let u = [
            rng.uniform_f64(pixel, sample, dim),
            rng.uniform_f64(pixel, sample, dim + 1),
            rng.uniform_f64(pixel, sample, dim + 2),
        ];

        let surface = &primitive.material.surface;
        let dispersive = !hero_only && is_dispersive(surface, &lambdas);
        let hero = surface.bsdf_at(lambdas[0], front_face);
        let Some(s) = hero.sample(wo_local, u) else {
            break;
        };

        let mut factor = [0.0; N];
        if dispersive || hero_only {
            // Only the hero is carried. The factor N compensates for the hero being one of N
            // equally likely wavelengths (pdf 1/N).
            hero_only = true;
            factor[0] = if dispersive {
                s.value * N as f64
            } else {
                s.value
            };
        } else {
            factor[0] = s.value;
            for (i, f) in factor.iter_mut().enumerate().skip(1) {
                let bsdf_i: Bsdf = surface.bsdf_at(lambdas[i], front_face);
                *f = if s.is_delta {
                    // A delta lobe has the same direction for every wavelength here (no
                    // dispersion), so the channel's own weight is the right one.
                    bsdf_i.sample(wo_local, u).map_or(0.0, |x| x.value)
                } else {
                    bsdf_i.eval(s.wi, wo_local) * s.wi.z.abs() / s.pdf
                };
            }
        }
        beta = beta * SampledSpectrum::new(factor);

        if depth >= config.rr_start_depth {
            let survive = beta
                .values()
                .iter()
                .fold(0.0_f64, |m, &b| m.max(b))
                .min(1.0);
            if survive <= 0.0 || rng.uniform_f64(pixel, sample, dim + 3) >= survive {
                break;
            }
            beta = beta / survive;
        }

        // The next ray leaves on the side of the sampled direction.
        let wi_world = frame.to_world(s.wi);
        let leave_normal = if wi_world.dot(hit.normal) >= 0.0 {
            hit.normal
        } else {
            -hit.normal
        };
        ray = Ray::new(offset_ray_origin(hit.point, leave_normal), wi_world);
    }

    radiance
}

/// A wavelength-dependent direction appears only at a dielectric whose index differs
/// between the sampled wavelengths.
fn is_dispersive<const N: usize>(surface: &SpectralSurface, lambdas: &[Length; N]) -> bool {
    let mut first: Option<f64> = None;
    for &lambda in lambdas {
        let Some(n) = surface.dielectric_index(lambda) else {
            return false;
        };
        match first {
            None => first = Some(n),
            Some(n0) if n != n0 => return true,
            Some(_) => {}
        }
    }
    false
}

/// Orthonormal frame with `z` along the normal (Duff et al. 2017, branchless basis).
struct Frame {
    t: Vec3<f64>,
    b: Vec3<f64>,
    n: Vec3<f64>,
}

impl Frame {
    fn new(n: Vec3<f64>) -> Self {
        let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (sign + n.z);
        let b = n.x * n.y * a;
        let t = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
        let bt = Vec3::new(b, sign + n.y * n.y * a, -n.y);
        Self { t, b: bt, n }
    }

    fn to_local(&self, v: Vec3<f64>) -> Vec3<f64> {
        Vec3::new(v.dot(self.t), v.dot(self.b), v.dot(self.n))
    }

    fn to_world(&self, v: Vec3<f64>) -> Vec3<f64> {
        self.t * v.x + self.b * v.y + self.n * v.z
    }
}
