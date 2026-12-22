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
//! Solar disk (next-event estimation, PH-08-087): at a non-dispersive, non-specular vertex
//! a direction is sampled uniformly on the disk ([`SunDisk::sample_direction`]), the shadow
//! ray is tested, and the contribution is `beta_i f_i |cos| L_sun,i / p_sun`. The BSDF
//! sample that escapes into the disk is weighted with the power heuristic (Veach 1997), so
//! the two strategies are combined without bias. [`SunSampling`] switches either strategy
//! off for the statistical checks of T-0038.
//!
//! Russian roulette is unbiased: a path survives with probability `p = min(max_i beta_i, 1)`
//! and its throughput is divided by `p`.
//!
//! Random numbers come only from [`echo_core::rng::Rng`] (AGENTS.md §1.6). Dimension layout
//! per camera sample: `0, 1` pixel jitter, `2` hero wavelength, then four per bounce
//! (three for the BSDF sample, one for roulette), starting at `3`. The two numbers for the
//! solar disk sample of bounce `d` are at `SUN_FIRST_DIM + 2d` and `+ 1`, a range disjoint
//! from the bounce dimensions, so scenes without a sun draw exactly the same numbers as before.
//!
//! Terms: PH-08-007, PH-08-085, PH-08-038, PH-08-086, PH-08-087

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledSpectrum, SampledWavelengths};
use echo_core::units::{Length, SpectralRadiance};
use echo_optmat::bsdf::Bsdf;

use super::scene::Scene;
use super::surface::SpectralSurface;
use crate::geometry::{Ray, offset_ray_origin};

/// Which strategies account for the solar disk.
///
/// `Mis` is the default. The single-strategy variants exist for the consistency tests: all
/// three give the same expectation.
///
/// Terms: PH-08-087
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SunSampling {
    /// Next-event estimation and BSDF sampling, combined with the power heuristic.
    #[default]
    Mis,
    /// Next-event estimation only. BSDF hits into the disk are ignored, except after a
    /// specular vertex, where next-event estimation is impossible.
    NeeOnly,
    /// BSDF sampling only. No next-event estimation.
    BsdfOnly,
}

/// Path-tracing parameters that affect the result.
///
/// Terms: PH-08-085
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathConfig {
    /// Hard bounce cap. Truncation is a bias: paths still alive are dropped.
    pub max_depth: u32,
    /// First bounce index at which Russian roulette may terminate a path.
    pub rr_start_depth: u32,
    /// Strategy for the solar disk. Has no effect on scenes without a [`SunDisk`].
    pub sun_sampling: SunSampling,
    /// Caustic split (ADR-0004): when set, the path tracer discards the contributions of the
    /// paths of the exact class `E D S+ L` (first vertex non-specular, then only specular
    /// vertices, then the Sun by BSDF sampling). The light tracer ([`crate::integrator::light`])
    /// supplies them. Off by default, so the default path tracer is unchanged.
    pub light_split: bool,
}

impl Default for PathConfig {
    fn default() -> Self {
        Self {
            max_depth: 256,
            rr_start_depth: 3,
            sun_sampling: SunSampling::Mis,
            light_split: false,
        }
    }
}

/// Dimension index of the first bounce's random numbers.
const FIRST_BOUNCE_DIM: u32 = 3;
/// Random numbers consumed per bounce: three for the BSDF, one for roulette.
const DIMS_PER_BOUNCE: u32 = 4;
/// First dimension of the solar disk samples, disjoint from the bounce dimensions.
const SUN_FIRST_DIM: u32 = 1 << 24;

/// Radiance estimate of one path for each of the sampled wavelengths.
///
/// `pixel` and `sample` identify the work item; dimensions follow the module layout.
///
/// Terms: PH-08-085, PH-08-038, PH-08-087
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
    // Hero BSDF pdf of the previous bounce, when that vertex ran next-event estimation of the
    // solar disk. `None` after a specular vertex, or when the strategy did not run there.
    let mut sun_mis_prev: Option<f64> = None;
    let lambdas: [Length; N] = wavelengths.wavelengths();
    // Class tracking for the caustic split. `chain` is 0 before the first vertex, 1 while the
    // path is `E D S*` (first vertex non-specular, then specular only), 2 once the path left
    // that class. `deltas` counts the specular vertices after the first one.
    let mut chain: u8 = 0;
    let mut deltas: u32 = 0;

    for depth in 0..config.max_depth {
        let Some((hit, primitive)) = scene.intersect(&ray) else {
            let env = scene.environment();
            for (l, b) in radiance.iter_mut().zip(beta.values()) {
                *l += env * *b;
            }
            // A ray that escapes inside the solar cone sees the disk.
            if let Some(sun) = scene.sun() {
                let discarded = config.light_split && chain == 1 && deltas >= 1;
                if sun.contains(ray.dir) && !discarded {
                    let p_light = sun.solid_angle_pdf(ray.dir);
                    let w = bsdf_hit_weight(config.sun_sampling, sun_mis_prev, p_light);
                    if w > 0.0 {
                        for i in 0..N {
                            let le = sun.radiance(lambdas[i], ray.dir);
                            radiance[i] += le * (beta.values()[i] * w);
                        }
                    }
                }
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
        chain = match (chain, s.is_delta) {
            (0, false) => 1,
            (0, true) => 2,
            (1, true) => {
                deltas += 1;
                1
            }
            _ => 2,
        };

        // Next-event estimation of the solar disk, from the throughput before this vertex.
        // It needs a non-specular vertex whose index does not depend on wavelength.
        let sun_nee = scene
            .sun()
            .filter(|_| config.sun_sampling != SunSampling::BsdfOnly && !dispersive && !s.is_delta);
        sun_mis_prev = None;
        if let Some(sun) = sun_nee {
            let sun_dim = SUN_FIRST_DIM + 2 * depth;
            let light = sun.sample_direction(
                rng.uniform_f64(pixel, sample, sun_dim),
                rng.uniform_f64(pixel, sample, sun_dim + 1),
            );
            let wi = frame.to_local(light.dir);
            let p_bsdf = hero.pdf(wi, wo_local);
            let w = nee_weight(config.sun_sampling, p_bsdf, light.pdf);

            let mut contribution = [SpectralRadiance::new(0.0); N];
            let mut any = false;
            for i in 0..N {
                let b = beta.values()[i];
                if b == 0.0 {
                    continue;
                }
                let f = if i == 0 {
                    hero.eval(wi, wo_local)
                } else {
                    surface.bsdf_at(lambdas[i], front_face).eval(wi, wo_local)
                };
                if f == 0.0 {
                    continue;
                }
                let le = sun.radiance(lambdas[i], light.dir);
                contribution[i] = le * (b * f * wi.z.abs() * w / light.pdf);
                any = true;
            }
            if any {
                let leave_normal = if light.dir.dot(hit.normal) >= 0.0 {
                    hit.normal
                } else {
                    -hit.normal
                };
                let shadow = Ray::new(offset_ray_origin(hit.point, leave_normal), light.dir);
                if scene.intersect(&shadow).is_none() {
                    for (l, c) in radiance.iter_mut().zip(contribution) {
                        *l += c;
                    }
                }
            }
            sun_mis_prev = Some(s.pdf);
        }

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

/// Weight of a next-event sample of the solar disk, with light density `p_light` and BSDF
/// density `p_bsdf` for the same direction.
fn nee_weight(strategy: SunSampling, p_bsdf: f64, p_light: f64) -> f64 {
    match strategy {
        SunSampling::Mis => power_heuristic(p_light, p_bsdf),
        SunSampling::NeeOnly => 1.0,
        SunSampling::BsdfOnly => 0.0,
    }
}

/// Weight of a BSDF-sampled ray that escaped into the solar disk.
///
/// `prev_bsdf_pdf` is `Some` only when the previous vertex ran next-event estimation, so the
/// direction was also available to that strategy.
fn bsdf_hit_weight(strategy: SunSampling, prev_bsdf_pdf: Option<f64>, p_light: f64) -> f64 {
    match (strategy, prev_bsdf_pdf) {
        (SunSampling::NeeOnly, Some(_)) => 0.0,
        (SunSampling::Mis, Some(p_bsdf)) => power_heuristic(p_bsdf, p_light),
        _ => 1.0,
    }
}

/// Balance-exponent-2 (power) heuristic of two strategies with densities `p` and `q`.
fn power_heuristic(p: f64, q: f64) -> f64 {
    let (p2, q2) = (p * p, q * q);
    if p2 + q2 > 0.0 { p2 / (p2 + q2) } else { 0.0 }
}

/// A wavelength-dependent direction appears only at a dielectric whose index differs
/// between the sampled wavelengths.
pub(crate) fn is_dispersive<const N: usize>(
    surface: &SpectralSurface,
    lambdas: &[Length; N],
) -> bool {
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
pub(crate) struct Frame {
    t: Vec3<f64>,
    b: Vec3<f64>,
    n: Vec3<f64>,
}

impl Frame {
    pub(crate) fn new(n: Vec3<f64>) -> Self {
        let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (sign + n.z);
        let b = n.x * n.y * a;
        let t = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
        let bt = Vec3::new(b, sign + n.y * n.y * a, -n.y);
        Self { t, b: bt, n }
    }

    pub(crate) fn to_local(&self, v: Vec3<f64>) -> Vec3<f64> {
        Vec3::new(v.dot(self.t), v.dot(self.b), v.dot(self.n))
    }

    pub(crate) fn to_world(&self, v: Vec3<f64>) -> Vec3<f64> {
        self.t * v.x + self.b * v.y + self.n * v.z
    }
}
