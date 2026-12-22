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
//! Participating media (T-0051, PH-08-021, PH-08-022, PH-08-093). Every ray carries the medium
//! it travels in. Before each surface vertex the path samples a free flight in that medium:
//! - Free flights use one-sample spectral MIS (Wilkie et al. 2014). A component `k` is drawn
//!   uniformly from the `N` wavelengths, the distance from that component's exponential, and
//!   every wavelength is weighted with the mixture density `p̄(t)` (see
//!   [`HomogeneousMedium::mixture_pdf`]). A hero-only path uses its hero density alone.
//! - A collision inside the segment is always a scattering event. Its weight per wavelength is
//!   `σ_s e^{−σ_t t} / p̄(t)` (the albedo is in the weight, so there is no absorption branch).
//!   Then the path continues at the scattering point with a Henyey–Greenstein direction, and
//!   the Sun is sampled from there with the phase function value and the power heuristic.
//! - No collision before the surface gives the survival weight `e^{−σ_t d} / P̄(t > d)` and the
//!   path reaches the surface. Multiple scattering is never truncated; only roulette is applied.
//! - A material's [`Material::interior`](super::Material) gives the medium a ray enters when it
//!   crosses the surface from outside. Leaving from inside gives [`Material::exterior`](super::Material)
//!   (T-0064), or the ambient medium when there is none.
//! - The Sun's shadow ray crosses only index-matched smooth dielectric boundaries that carry an
//!   interior or exterior medium (`n = 1`, no refraction); other surfaces block it, as before. Its
//!   transmittance along the media is part of the estimate ([`shadow_transmittance`]).
//!
//! Caustic split (ADR-0004): a path that reaches the Sun with no scattering event and only
//! specular vertices after the first non-specular vertex is of the class `E D S⁺ L`. A
//! no-collision survival keeps this class, so the split discards it as before. A scattering
//! event leaves the class (`chain = 2`) and is kept.
//!
//! Dimension layout: a camera sample uses `0, 1` pixel jitter, `2` hero wavelength, then four
//! per bounce (three for the BSDF sample, one for roulette), starting at `3`. The two numbers for
//! the solar disk sample of bounce `d` are at `SUN_FIRST_DIM + 2d` and `+ 1`. A medium event at
//! depth `d` uses `FIRST_MEDIUM_DIM + 8d` onward (component, distance, two phase numbers,
//! roulette). The three ranges are disjoint, so scenes without media draw exactly the same
//! numbers as before.
//!
//! Multiple scattering (T-0068, PH-08-084). A rough surface with `Scattering::Multiple` (the
//! default) samples the random walk of Heitz et al. 2016 (see [`super::lobe`]). Its throughput is
//! the walk's unbiased `value`, and the MIS weights of the Sun and of the openings use
//! `pdf_approx` of the same `(wo, wi)` on both sides, so the two weights add to one. The walk and
//! its stochastic evaluation draw from stripes of dimensions of their own. A conductor gives all
//! wavelengths one walk, with per-wavelength Fresnel weights. A non-dispersive dielectric gives
//! the same value to every wavelength.
//!
//! Russian roulette is unbiased: a path survives with probability `p = min(max_i beta_i, 1)`
//! and its throughput is divided by `p`.
//!
//! Random numbers come only from [`echo_core::rng::Rng`] (AGENTS.md §1.6).
//!
//! Terms: PH-08-007, PH-08-085, PH-08-038, PH-08-086, PH-08-087, PH-08-021, PH-08-022, PH-08-093

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledSpectrum, SampledWavelengths};
use echo_core::units::{Length, SpectralRadiance};
use echo_optmat::bsdf::Bsdf;

use super::lobe::{Draws, Kind, Vertex};
use super::scene::{Primitive, Scene};
use super::surface::SpectralSurface;
use crate::geometry::{Ray, offset_ray_origin};
use crate::volume::{MediumSpec, attenuation};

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
    /// Next-event estimation of the environment through the openings of the scene (T-0064).
    /// Off gives the same expectation with BSDF sampling alone. No effect without openings.
    ///
    /// Terms: PH-08-001
    pub portal_sampling: bool,
}

impl Default for PathConfig {
    fn default() -> Self {
        Self {
            max_depth: 256,
            rr_start_depth: 3,
            sun_sampling: SunSampling::Mis,
            light_split: false,
            portal_sampling: true,
        }
    }
}

/// Dimension index of the first bounce's random numbers.
const FIRST_BOUNCE_DIM: u32 = 3;
/// Random numbers consumed per bounce: three for the BSDF, one for roulette.
const DIMS_PER_BOUNCE: u32 = 4;
/// First dimension of the solar disk samples, disjoint from the bounce dimensions.
const SUN_FIRST_DIM: u32 = 1 << 24;
/// First dimension of the medium events, disjoint from the bounce and solar ranges.
const FIRST_MEDIUM_DIM: u32 = 1 << 25;
/// Random numbers per medium event: component, distance, two phase numbers, roulette.
const DIMS_PER_MEDIUM_EVENT: u32 = 8;
/// First dimension of the opening samples, disjoint from the other ranges. Three numbers per
/// bounce: the opening, and the two coordinates on it.
const PORTAL_FIRST_DIM: u32 = 1 << 26;

/// Radiance estimate of one path for each of the sampled wavelengths.
///
/// `pixel` and `sample` identify the work item; dimensions follow the module layout.
///
/// Terms: PH-08-085, PH-08-038, PH-08-087, PH-08-021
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
    // BSDF pdf of the previous surface vertex's sampled direction and that vertex, when the
    // opening strategy ran there (for the MIS weight of an escape through an opening).
    let mut portal_prev: Option<(f64, Vec3<f64>)> = None;
    let lambdas: [Length; N] = wavelengths.wavelengths();
    // Class tracking for the caustic split. `chain` is 0 before the first vertex, 1 while the
    // path is `E D S*` (first vertex non-specular, then specular only), 2 once the path left
    // that class (a specular chain or a scattering event in a medium). `deltas` counts the
    // specular vertices after the first one.
    let mut chain: u8 = 0;
    let mut deltas: u32 = 0;
    // Medium the ray currently travels in.
    let mut medium: Option<&MediumSpec> = scene.ambient_medium();

    for depth in 0..config.max_depth {
        let hit_pair = scene.intersect(&ray);

        if let Some(spec) = medium {
            let coeffs = spec.at(&lambdas);
            let d = hit_pair.as_ref().map_or(f64::INFINITY, |(h, _)| h.t);
            let dm = FIRST_MEDIUM_DIM + DIMS_PER_MEDIUM_EVENT * depth;
            // Component of the spectral MIS: uniform over the wavelengths, or the hero alone.
            let mixture = !hero_only;
            let pick = if mixture {
                let u = rng.uniform_f64(pixel, sample, dm);
                ((u * N as f64) as usize).min(N - 1)
            } else {
                0
            };
            let u_t = rng.uniform_f64(pixel, sample, dm + 1);
            let collision = coeffs.sample_free_path(pick, u_t).filter(|t| t.value() < d);

            if let Some(t) = collision {
                // Scattering event at distance `t`, weighted by σ_s e^{−σ_t t} / p̄(t).
                let pdf = if mixture {
                    coeffs.mixture_pdf(t)
                } else {
                    coeffs.component_pdf(0, t)
                };
                if pdf <= 0.0 {
                    break;
                }
                let sigma_s = coeffs.sigma_s().map(|s| s.value());
                let sigma_t = coeffs.sigma_t().map(|s| s.value());
                let weight: [f64; N] =
                    std::array::from_fn(|i| sigma_s[i] * attenuation(sigma_t[i], t.value()) / pdf);
                beta = beta * SampledSpectrum::new(weight);
                if beta.values().iter().all(|&b| b == 0.0) {
                    break;
                }

                let pos = ray.at(t.value());
                let phase = spec.phase();
                chain = 2;
                // The opening strategy did not run at this point, so an escape from here has no
                // MIS partner.
                portal_prev = None;

                // Next-event estimation of the Sun from the scattering point.
                let mut nee_ran = false;
                if let Some(sun) = scene
                    .sun()
                    .filter(|_| config.sun_sampling != SunSampling::BsdfOnly)
                {
                    nee_ran = true;
                    let sun_dim = SUN_FIRST_DIM + 2 * depth;
                    let light = sun.sample_direction(
                        rng.uniform_f64(pixel, sample, sun_dim),
                        rng.uniform_f64(pixel, sample, sun_dim + 1),
                    );
                    let p_phase = phase.value(ray.dir.dot(light.dir));
                    let w = nee_weight(config.sun_sampling, p_phase, light.pdf);
                    let (tr, _) = shadow_transmittance(scene, pos, light.dir, Some(spec), &lambdas);
                    let mut contribution = [SpectralRadiance::new(0.0); N];
                    for i in 0..N {
                        let b = beta.values()[i];
                        if b == 0.0 || tr[i] == 0.0 {
                            continue;
                        }
                        let le = sun.radiance(lambdas[i], light.dir);
                        contribution[i] = le * (b * p_phase * w * tr[i] / light.pdf);
                    }
                    for (l, c) in radiance.iter_mut().zip(contribution) {
                        *l += c;
                    }
                }

                // Phase-function direction (the sampled value and pdf are equal).
                let new_dir = phase.sample_direction(
                    ray.dir,
                    rng.uniform_f64(pixel, sample, dm + 2),
                    rng.uniform_f64(pixel, sample, dm + 3),
                );
                sun_mis_prev = if nee_ran {
                    Some(phase.value(ray.dir.dot(new_dir)))
                } else {
                    None
                };
                ray = Ray::new(pos, new_dir);

                if depth >= config.rr_start_depth {
                    let survive = beta
                        .values()
                        .iter()
                        .fold(0.0_f64, |m, &b| m.max(b))
                        .min(1.0);
                    if survive <= 0.0 || rng.uniform_f64(pixel, sample, dm + 4) >= survive {
                        break;
                    }
                    beta = beta / survive;
                }
                continue;
            }

            // No collision before the surface (or to infinity): survival weight.
            let p_survive = if mixture {
                coeffs.mixture_survival(d)
            } else {
                coeffs.component_survival(0, d)
            };
            if p_survive <= 0.0 {
                break;
            }
            let sigma_t = coeffs.sigma_t().map(|s| s.value());
            let weight: [f64; N] = std::array::from_fn(|i| attenuation(sigma_t[i], d) / p_survive);
            beta = beta * SampledSpectrum::new(weight);
            if beta.values().iter().all(|&b| b == 0.0) {
                break;
            }
        }

        let Some((hit, primitive)) = hit_pair else {
            // An escape through an opening is MIS-weighted against the opening sample of the
            // vertex it leaves from (with no opening sample there, the weight is 1).
            let w_env = portal_prev.map_or(1.0, |(p_bsdf, x)| {
                power_heuristic(p_bsdf, scene.portal_solid_angle_pdf(x, ray.dir))
            });
            for ((l, b), &lambda) in radiance.iter_mut().zip(beta.values()).zip(&lambdas) {
                *l += scene.environment_radiance_at(lambda, ray.dir) * (*b * w_env);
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
        let draws = Draws {
            rng,
            pixel,
            sample,
            depth,
        };
        // Rough surfaces with multiple scattering sample their random walk (T-0068); other
        // surfaces use the single-scattering lobe.
        let vertex = Vertex::new(surface, &lambdas, front_face);
        let sampled = vertex.sample(wo_local, u, &draws);
        let Some(s) = sampled else {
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
        // An index-matched boundary (`n = 1`, no refraction) is a specular vertex that the
        // shadow ray of the previous vertex also crossed, so the BSDF escape past it keeps the
        // previous vertex's MIS partner. Any other vertex ends that partner.
        if !(s.is_delta && is_index_matched_boundary(primitive, &lambdas)) {
            sun_mis_prev = None;
        }
        if let Some(sun) = sun_nee {
            let sun_dim = SUN_FIRST_DIM + 2 * depth;
            let light = sun.sample_direction(
                rng.uniform_f64(pixel, sample, sun_dim),
                rng.uniform_f64(pixel, sample, sun_dim + 1),
            );
            let wi = frame.to_local(light.dir);
            let p_bsdf = vertex.mis_pdf(wo_local, wi);
            let w = nee_weight(config.sun_sampling, p_bsdf, light.pdf);

            let mut contribution = [SpectralRadiance::new(0.0); N];
            let mut any = false;
            for i in 0..N {
                let b = beta.values()[i];
                if b == 0.0 {
                    continue;
                }
                let f = vertex.eval(i, wi, wo_local, &draws, Kind::SunNee);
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
                // The shadow ray lies on the side of the surface it leaves to, which fixes the
                // medium it starts in.
                let nee_medium = medium_after(scene, primitive, front_face, wi.z < 0.0, medium);
                let origin = offset_ray_origin(hit.point, leave_normal);
                let (tr, through) =
                    shadow_transmittance(scene, origin, light.dir, nee_medium, &lambdas);
                // E D S⁺ L: the caustic split takes this path from the light tracer.
                let split_class = config.light_split && chain == 1 && deltas == 0 && through;
                if !split_class {
                    for ((l, c), t) in radiance.iter_mut().zip(contribution).zip(tr) {
                        *l += c * t;
                    }
                }
            }
            sun_mis_prev = Some(s.pdf);
        }

        // Next-event estimation of the environment through the openings (T-0064). It runs at
        // every non-specular, non-dispersive vertex, and the escape of the BSDF sample through an
        // opening is then weighted against it (see the escape branch above).
        let portal_nee =
            config.portal_sampling && !scene.portals().is_empty() && !dispersive && !s.is_delta;
        // As for the Sun, an index-matched boundary lets the opening sample of the previous vertex
        // straight through, so the escape past it keeps that vertex's MIS partner.
        if portal_nee {
            portal_prev = Some((s.pdf, hit.point));
        } else if !(s.is_delta && is_index_matched_boundary(primitive, &lambdas)) {
            portal_prev = None;
        }
        if portal_nee {
            let portal_dim = PORTAL_FIRST_DIM + 3 * depth;
            let point = scene.sample_portal_point(
                rng.uniform_f64(pixel, sample, portal_dim),
                rng.uniform_f64(pixel, sample, portal_dim + 1),
                rng.uniform_f64(pixel, sample, portal_dim + 2),
            );
            if let Some(point) = point {
                let to = point - hit.point;
                let r = to.norm();
                let d = to * (1.0 / r);
                let wi = frame.to_local(d);
                let p_portal = scene.portal_solid_angle_pdf(hit.point, d);
                if p_portal > 0.0 {
                    let p_bsdf = vertex.mis_pdf(wo_local, wi);
                    let w = power_heuristic(p_portal, p_bsdf);
                    let mut contribution = [SpectralRadiance::new(0.0); N];
                    let mut any = false;
                    for i in 0..N {
                        let b = beta.values()[i];
                        if b == 0.0 {
                            continue;
                        }
                        let f = vertex.eval(i, wi, wo_local, &draws, Kind::PortalNee);
                        if f == 0.0 {
                            continue;
                        }
                        let env = scene.environment_radiance_at(lambdas[i], d);
                        contribution[i] = env * (b * f * wi.z.abs() * w / p_portal);
                        any = true;
                    }
                    if any {
                        let leave_normal = if d.dot(hit.normal) >= 0.0 {
                            hit.normal
                        } else {
                            -hit.normal
                        };
                        let nee_medium =
                            medium_after(scene, primitive, front_face, wi.z < 0.0, medium);
                        let origin = offset_ray_origin(hit.point, leave_normal);
                        let (tr, _) = shadow_transmittance(scene, origin, d, nee_medium, &lambdas);
                        for ((l, c), t) in radiance.iter_mut().zip(contribution).zip(tr) {
                            *l += c * t;
                        }
                    }
                }
            }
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
                if let Some(channels) = s.channels {
                    // The same walk gave every channel its weight.
                    *f = channels[i];
                    continue;
                }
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
        medium = medium_after(scene, primitive, front_face, s.wi.z < 0.0, medium);
        ray = Ray::new(offset_ray_origin(hit.point, leave_normal), wi_world);
    }

    radiance
}

/// Medium on the far side of a surface vertex.
///
/// A ray that does not cross the surface (`transmitted == false`) keeps `current`. A ray that
/// crosses from outside (`front_face`) enters the material's interior, or the ambient medium if
/// the material has none. A ray that crosses from inside leaves into the material's exterior,
/// or the ambient medium if the material has none.
///
/// Terms: PH-08-093
pub(crate) fn medium_after<'a>(
    scene: &'a Scene,
    primitive: &'a Primitive,
    front_face: bool,
    transmitted: bool,
    current: Option<&'a MediumSpec>,
) -> Option<&'a MediumSpec> {
    if !transmitted {
        return current;
    }
    if front_face {
        primitive
            .material
            .interior
            .as_ref()
            .or(scene.ambient_medium())
    } else {
        primitive
            .material
            .exterior
            .as_ref()
            .or(scene.ambient_medium())
    }
}

/// Whether a primitive is a boundary the Sun's shadow ray passes straight through: a smooth
/// dielectric whose two media have the same index at every sampled wavelength (relative index
/// 1, no refraction) and that carries an interior medium. Other surfaces block shadow rays, as
/// in the path tracer without media.
///
/// Terms: PH-08-093, PH-08-008
pub(crate) fn is_index_matched_boundary<const N: usize>(
    primitive: &Primitive,
    lambdas: &[Length; N],
) -> bool {
    let surface = &primitive.material.surface;
    (primitive.material.interior.is_some() || primitive.material.exterior.is_some())
        && matches!(surface, SpectralSurface::Dielectric { alpha, .. } if *alpha == 0.0)
        && lambdas.iter().all(|&l| {
            surface
                .relative_index(l)
                .is_some_and(|r| (r - 1.0).abs() < 1e-12)
        })
}

/// Transmittance of a shadow ray from `origin` along `dir` to the Sun (at infinity), per
/// sampled wavelength, and whether the ray passed an index-matched boundary (a specular vertex
/// of the caustic split class). Zero where the ray is blocked. Without media and without
/// index-matched boundaries this is `1` or `0` per wavelength, exactly the visibility test of
/// the path tracer.
///
/// Terms: PH-08-093, PH-08-087
pub(crate) fn shadow_transmittance<const N: usize>(
    scene: &Scene,
    origin: Vec3<f64>,
    dir: Vec3<f64>,
    medium: Option<&MediumSpec>,
    lambdas: &[Length; N],
) -> ([f64; N], bool) {
    // Bounds the number of boundaries a shadow ray may cross (a finite scene has few).
    const MAX_CROSSINGS: u32 = 64;
    let mut tr = [1.0; N];
    let mut through = false;
    let mut ray = Ray::new(origin, dir);
    let mut medium = medium;
    for _ in 0..MAX_CROSSINGS {
        match scene.intersect(&ray) {
            None => {
                if let Some(spec) = medium {
                    let sigma_t = spec.at(lambdas).sigma_t().map(|s| s.value());
                    for i in 0..N {
                        tr[i] *= attenuation(sigma_t[i], f64::INFINITY);
                    }
                }
                return (tr, through);
            }
            Some((hit, primitive)) => {
                if !is_index_matched_boundary(primitive, lambdas) {
                    return ([0.0; N], through);
                }
                through = true;
                if let Some(spec) = medium {
                    let sigma_t = spec.at(lambdas).sigma_t().map(|s| s.value());
                    for i in 0..N {
                        tr[i] *= attenuation(sigma_t[i], hit.t);
                    }
                }
                let leave = if dir.dot(hit.normal) >= 0.0 {
                    hit.normal
                } else {
                    -hit.normal
                };
                medium = medium_after(scene, primitive, hit.front_face, true, medium);
                ray = Ray::new(offset_ray_origin(hit.point, leave), dir);
            }
        }
    }
    ([0.0; N], through)
}

/// Weight of a next-event sample of the solar disk, with light density `p_light` and BSDF
/// density `p_bsdf` for the same direction.
pub(crate) fn nee_weight(strategy: SunSampling, p_bsdf: f64, p_light: f64) -> f64 {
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
pub(crate) fn bsdf_hit_weight(
    strategy: SunSampling,
    prev_bsdf_pdf: Option<f64>,
    p_light: f64,
) -> f64 {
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

/// A wavelength-dependent direction appears only at a dielectric whose relative index
/// `n_interior / n_exterior` differs between the sampled wavelengths. Refraction and the Fresnel
/// terms depend on the ratio alone, so an interface between two media that disperse alike does
/// not bend the wavelengths differently.
///
/// Terms: PH-08-008, PH-08-038
pub(crate) fn is_dispersive<const N: usize>(
    surface: &SpectralSurface,
    lambdas: &[Length; N],
) -> bool {
    let mut first: Option<f64> = None;
    for &lambda in lambdas {
        let Some(r) = surface.relative_index(lambda) else {
            return false;
        };
        match first {
            None => first = Some(r),
            Some(r0) if r != r0 => return true,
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
