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
//! Manifold search (T-0095, PH-08-051). With [`PathConfig::manifold`] set, the class
//! `E S⁺ D S^{1..K} L` (at least one specular vertex before the first diffuse vertex `D`, then
//! `1..=K` analytic smooth dielectric vertices up to the Sun, no media) is estimated at `D` by the
//! specular manifold search of [`super::manifold`], and the BSDF escape into the disk is discarded
//! for exactly that class. Both sides use the same class function ([`manifold_covers`] and the
//! enumeration [`manifold_chains`]), so the two estimators split the paths without overlap. A
//! path whose chain is longer than `K`, or has a triangle, rough or conductor vertex, stays in the
//! path tracer. Media, dispersion at the sampled wavelengths and clipped or excluded primitives
//! are not supported by the search and keep their paths in the path tracer.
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

use super::caustic_map::{CausticMap, caustic_target};
use super::lobe::{Draws, Kind, Vertex, VertexSample};
use super::manifold::{Interaction, Manifold, SmoothShape, SpecularElement};
use super::scene::{Primitive, PrimitiveShape, Scene};
use super::surface::SpectralSurface;
use crate::geometry::{Ray, Shape, offset_ray_origin};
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
    /// Specular manifold search for the Sun through smooth dielectric chains (T-0095). `None`
    /// (the default) leaves the path tracer exactly as before.
    ///
    /// Terms: PH-08-051
    pub manifold: Option<ManifoldConfig>,
    /// Stratification of the hero wavelength over the samples of a pixel (T-0107, PH-08-038).
    /// Each pixel's `spp` samples take the `spp` equal strata of `[0, 1)` in a random order, one
    /// each. The mean is unchanged (see [`crate::integrator::HeroStrata`]). Off reproduces the
    /// independent draws exactly. Not valid for a render that stops early.
    ///
    /// Terms: PH-08-038
    pub hero_stratified: bool,
    /// Camera-side specular branching (T-0107, PH-08-051 neighbourhood): the first
    /// `camera_branch` smooth dielectric vertices of a path are followed for both the reflection
    /// and the transmission, each weighted by its Fresnel term. `0` (the default) samples one
    /// lobe as before. The number of paths grows by at most `2^camera_branch`.
    ///
    /// Terms: PH-08-038
    pub camera_branch: u32,
}

/// Settings of the specular manifold search in the path tracer (T-0095, PH-08-051).
///
/// Terms: PH-08-051
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ManifoldConfig {
    /// Longest chain (number of smooth vertices between the diffuse vertex and the Sun) that the
    /// search enumerates. `1..=4`.
    pub max_len: u32,
    /// Recapture draws of each unbiased estimate. Reaching the cap biases the estimate; the cap
    /// hits are counted by [`super::manifold::estimate_counts`].
    pub max_draws: u32,
    /// Longest chain whose BSDF escapes are discarded. It must equal `max_len` for an unbiased
    /// split. Other values exist only for the sabotage tests, which must then fail.
    pub drop_len: u32,
}

impl Default for ManifoldConfig {
    fn default() -> Self {
        Self {
            max_len: 2,
            max_draws: 64,
            drop_len: 2,
        }
    }
}

impl Default for PathConfig {
    fn default() -> Self {
        Self {
            max_depth: 256,
            rr_start_depth: 3,
            sun_sampling: SunSampling::Mis,
            light_split: false,
            portal_sampling: true,
            manifold: None,
            hero_stratified: true,
            camera_branch: 0,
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
/// First dimension of the manifold guesses, disjoint from the other ranges (T-0095). Each
/// (depth, chain, draw) takes `2 · max_len` dimensions, so a guess never shares a number.
const MANIFOLD_FIRST_DIM: u64 = 1 << 27;

/// Radiance estimate of one path for each of the sampled wavelengths.
///
/// `pixel` and `sample` identify the work item; dimensions follow the module layout.
///
/// Terms: PH-08-085, PH-08-038, PH-08-087, PH-08-021
pub fn trace_path<const N: usize>(
    scene: &Scene,
    ray: Ray,
    wavelengths: &SampledWavelengths<N>,
    rng: &Rng,
    pixel: u32,
    sample: u32,
    config: &PathConfig,
) -> [SpectralRadiance; N] {
    trace_path_mapped(scene, ray, wavelengths, rng, pixel, sample, config, None)
}

/// [`trace_path`] with the caustic irradiance map of T-0101 (`None` is the path tracer alone).
///
/// With a map, the class `E S⁺ D S⁺ L` at a target diffuse vertex `D` (see [`CausticState`]) is read
/// from the map at `D`, and its escapes into the disk are discarded. The map and the manifold search
/// classify the same paths, so they cannot both be on.
///
/// Terms: PH-08-051, PH-08-085
#[allow(clippy::too_many_arguments)]
pub fn trace_path_mapped<const N: usize>(
    scene: &Scene,
    ray: Ray,
    wavelengths: &SampledWavelengths<N>,
    rng: &Rng,
    pixel: u32,
    sample: u32,
    config: &PathConfig,
    map: Option<&CausticMap>,
) -> [SpectralRadiance; N] {
    if scene.is_extended() {
        // Any axis across the ray: the radiance does not depend on it.
        let axis = crate::polarization::vertex::scattering_normal(ray.dir, ray.dir);
        let s = if scene.needs_polarization() {
            super::extended::trace::<N, true>(
                scene,
                ray,
                wavelengths,
                rng,
                pixel,
                sample,
                config,
                axis,
            )
        } else {
            super::extended::trace::<N, false>(
                scene,
                ray,
                wavelengths,
                rng,
                pixel,
                sample,
                config,
                axis,
            )
        };
        return s.map(|s| SpectralRadiance::new(s[0]));
    }
    assert!(
        map.is_none() || config.manifold.is_none(),
        "the caustic map and the manifold search classify the same paths; enable one of them"
    );
    let mut prefix = Vec::new();
    branch_sum(
        scene,
        ray,
        wavelengths,
        rng,
        pixel,
        sample,
        config,
        map,
        &mut prefix,
    )
}

/// Choice of a smooth dielectric vertex under camera-side branching (T-0107).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Choice {
    Reflect,
    Transmit,
}

/// Outcome of one replay of the walk: the radiance of a finished path, or the radiance
/// accumulated before the branching vertex that needs a choice that the prefix does not give.
enum Walk<const N: usize> {
    Done([SpectralRadiance; N]),
    Need([SpectralRadiance; N]),
}

/// Expectation of the path tracer under the camera-side branching (T-0107).
///
/// The walk is replayed from the camera with the choices of `prefix` fixed. When it reaches a
/// branching vertex without a choice, it returns the radiance `P` of everything before that
/// vertex (emission of the vertex included). The two children `prefix + Reflect` and
/// `prefix + Transmit` each restate `P` and then add their own contributions `r_R` and `r_T`.
/// The contribution of the subtree is therefore `P + r_R + r_T = f_R + f_T - P`. The prefix
/// is counted once, and each branch carries its Fresnel weight, so the sum is the
/// expectation of the single-lobe estimator at every vertex.
#[allow(clippy::too_many_arguments)]
fn branch_sum<const N: usize>(
    scene: &Scene,
    ray: Ray,
    wavelengths: &SampledWavelengths<N>,
    rng: &Rng,
    pixel: u32,
    sample: u32,
    config: &PathConfig,
    map: Option<&CausticMap>,
    prefix: &mut Vec<Choice>,
) -> [SpectralRadiance; N] {
    match walk(
        scene,
        ray,
        wavelengths,
        rng,
        pixel,
        sample,
        config,
        map,
        prefix,
    ) {
        Walk::Done(l) => l,
        Walk::Need(before) => {
            let mut total = [0.0_f64; N];
            let mut children = [[0.0_f64; N]; 2];
            for (child, choice) in [Choice::Reflect, Choice::Transmit].into_iter().enumerate() {
                prefix.push(choice);
                let l = branch_sum(
                    scene,
                    ray,
                    wavelengths,
                    rng,
                    pixel,
                    sample,
                    config,
                    map,
                    prefix,
                );
                prefix.pop();
                children[child] = l.map(|v| v.value());
            }
            for (i, t) in total.iter_mut().enumerate() {
                *t = children[0][i] + children[1][i] - before[i].value();
            }
            total.map(SpectralRadiance::new)
        }
    }
}

/// Branching vertex of a lobe chosen by `choice` (T-0107). Returns the direction and the
/// branch weight `f |cos θ| / pdf · pdf = value · pdf` of the lobe. `None` when the lobe does not
/// exist (total internal reflection, or a grazing ray).
fn branch_lobe(bsdf: &Bsdf, wo: Vec3<f64>, choice: Choice) -> Option<BranchLobe> {
    // `u[2] = 0` selects the reflection whenever it has a density; `u[2]` just below one
    // selects the transmission unless the reflectance is one. The sign test rejects the other.
    let u2 = match choice {
        Choice::Reflect => 0.0,
        Choice::Transmit => 1.0 - f64::EPSILON / 2.0,
    };
    let s = bsdf.sample(wo, [0.0, 0.0, u2])?;
    let reflected = s.wi.z * wo.z > 0.0;
    if reflected != (choice == Choice::Reflect) || s.pdf <= 0.0 {
        return None;
    }
    Some(BranchLobe {
        wi: s.wi,
        weight: s.value * s.pdf,
        pdf: s.pdf,
    })
}

/// Lobe of a branching vertex, see [`branch_lobe`].
struct BranchLobe {
    wi: Vec3<f64>,
    weight: f64,
    pdf: f64,
}

/// Whether the vertex is a smooth dielectric interface (not a rough or multiple-scattering one).
fn is_smooth_dielectric<const N: usize>(
    surface: &SpectralSurface,
    lambdas: &[Length; N],
    front_face: bool,
) -> bool {
    surface.multiscatter_at(lambdas[0], front_face).is_none()
        && matches!(
            surface.bsdf_at(lambdas[0], front_face),
            Bsdf::SmoothDielectric { .. }
        )
}

/// One replay of the path from the camera. `prefix` fixes the choices of the first branching
/// vertices. See [`branch_sum`].
#[allow(clippy::too_many_arguments)]
fn walk<const N: usize>(
    scene: &Scene,
    mut ray: Ray,
    wavelengths: &SampledWavelengths<N>,
    rng: &Rng,
    pixel: u32,
    sample: u32,
    config: &PathConfig,
    map: Option<&CausticMap>,
    prefix: &[Choice],
) -> Walk<N> {
    let mut radiance = [SpectralRadiance::new(0.0); N];
    // Number of branching vertices met so far on this path.
    let mut branches_seen: u32 = 0;
    // State of the caustic class along this path (used only with a map).
    let mut caustic = CausticState::Eye { n: 0 };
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
    // Class of the path for the manifold search (T-0095), and the chains enumerated for it.
    let mut sun_path = SunPath::Specular { count: 0 };
    let mut chain_cache: Option<Vec<Chain>> = None;

    for depth in 0..config.max_depth {
        let hit_pair = scene.intersect(&ray);

        if let Some(spec) = medium {
            // A path that travels in a medium is outside the manifold classes.
            sun_path = SunPath::Other;
            // A scattering medium is outside the caustic-map class (both sides exclude it alike).
            // An absorbing-only medium keeps it: its collisions carry zero weight and the survival
            // branch is the Beer–Lambert factor, which the light walker applies as well.
            if !spec.is_absorbing_only() {
                caustic = CausticState::Dead;
            }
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
                // The manifold search estimates this class at its diffuse vertex (T-0095).
                let manifold_drop = config
                    .manifold
                    .is_some_and(|m| manifold_covers(sun_path, m.drop_len));
                let caustic_drop = map.is_some_and(|m| {
                    matches!(
                        caustic,
                        CausticState::Target { after } if after >= 1 && after <= m.drop_max()
                    )
                });
                let discarded = (config.light_split && chain == 1 && deltas >= 1)
                    || manifold_drop
                    || caustic_drop;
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
        match &primitive.material.emission_map {
            None => {
                for (l, b) in radiance.iter_mut().zip(beta.values()) {
                    *l += emission * *b;
                }
            }
            Some(map) => {
                let c = map.eval(&primitive.shape, hit.point, ray.dir, &lambdas);
                for ((l, b), c) in radiance.iter_mut().zip(beta.values()).zip(c) {
                    *l += emission * (*b * c);
                }
            }
        }
        // An image scales the Lambertian lobe: a factor of everything that follows (T-0300).
        if let Some(c) = primitive.reflectance_factor(hit.point, ray.dir, &lambdas) {
            beta = beta * SampledSpectrum::new(c);
            if beta.values().iter().all(|&b| b == 0.0) {
                break;
            }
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
        // Camera-side branching (T-0107): the first `camera_branch` smooth dielectric vertices.
        // Without a choice in the prefix, the walk stops here and the caller supplies it.
        let branch = if config.camera_branch > branches_seen
            && is_smooth_dielectric(surface, &lambdas, front_face)
        {
            let index = branches_seen as usize;
            branches_seen += 1;
            match prefix.get(index) {
                Some(&choice) => Some(choice),
                None => return Walk::Need(radiance),
            }
        } else {
            None
        };
        let sampled = match branch {
            None => vertex.sample(wo_local, u, &draws),
            Some(choice) => {
                let bsdf = surface.bsdf_at(lambdas[0], front_face);
                branch_lobe(&bsdf, wo_local, choice).map(|b| VertexSample {
                    wi: b.wi,
                    value: b.weight,
                    channels: None,
                    is_delta: true,
                    pdf: b.pdf,
                    events: 1,
                })
            }
        };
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

        // Caustic map (T-0101). At a Lambertian target `D` reached through at least one specular
        // vertex, the sun side of `D` is the map's class: its irradiance is read here, from the
        // throughput before `D`, and the escapes of that class are discarded at the escape branch.
        if let Some(map) = map {
            caustic = if s.is_delta {
                match caustic {
                    CausticState::Eye { n } => CausticState::Eye { n: n + 1 },
                    CausticState::Target { after } => CausticState::Target { after: after + 1 },
                    CausticState::Dead => CausticState::Dead,
                }
            } else {
                match caustic {
                    CausticState::Eye { n } if n >= 1 && caustic_target(primitive) => {
                        if let (Some(irradiance), SpectralSurface::Lambert { albedo }) =
                            (map.lookup(scene, primitive, &hit, -ray.dir), surface)
                        {
                            for i in 0..N {
                                let b = beta.values()[i];
                                if b == 0.0 {
                                    continue;
                                }
                                // Lambertian reflection of the irradiance: f = albedo / π.
                                let f = albedo.eval(lambdas[i]) / std::f64::consts::PI;
                                let e = irradiance[map.bin_of(lambdas[i])];
                                radiance[i] += SpectralRadiance::new(b * f * e);
                            }
                        }
                        CausticState::Target { after: 0 }
                    }
                    _ => CausticState::Dead,
                }
            };
        }

        // Class update for the manifold search. The state before this vertex decides whether the
        // manifold estimate runs at a diffuse vertex (below).
        let sun_path_before = sun_path;
        if config.manifold.is_some() {
            let eligible = s.is_delta && manifold_element(primitive, &lambdas).is_some();
            sun_path = next_sun_path(sun_path, s.is_delta, dispersive, eligible);
        }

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
            // Manifold search from this diffuse vertex (T-0095): the class `E S⁺ D S^{1..K} L`
            // that the BSDF escapes are discarded for. Its estimate uses the same Sun sample.
            if let Some(mcfg) = config.manifold
                && matches!(sun_path_before, SunPath::Specular { count } if count >= 1)
                && medium.is_none()
            {
                assert!(
                    (1..=4).contains(&mcfg.max_len),
                    "manifold max_len must be in 1..=4"
                );
                let chains = chain_cache
                    .get_or_insert_with(|| manifold_chains(scene, &lambdas, mcfg.max_len));
                let omega = light.dir;
                let target = hit.point;
                let domain = manifold_domain(scene, target);
                let stride = 2 * u64::from(mcfg.max_len);
                let slots_per_depth = chains.len() as u64 * u64::from(mcfg.max_draws + 1) * stride;
                for (c, chain) in chains.iter().enumerate() {
                    let manifold = Manifold::new(&chain.elements, target, omega, domain);
                    let m = chain.elements.len();
                    // Dimensions of draw `k`, element `j`, coordinate `t` of this chain.
                    let slot = u64::from(depth) * slots_per_depth
                        + c as u64 * u64::from(mcfg.max_draws + 1) * stride;
                    let dim = |offset: u64| -> u32 {
                        let d = MANIFOLD_FIRST_DIM + offset;
                        assert!(d <= u64::from(u32::MAX), "manifold dimension overflow");
                        d as u32
                    };
                    let guess = |k: u32| {
                        let base = slot + u64::from(k) * stride;
                        manifold.random_guess_with(|j| {
                            let at = base + 2 * j as u64;
                            (
                                rng.uniform_f64(pixel, sample, dim(at)),
                                rng.uniform_f64(pixel, sample, dim(at + 1)),
                            )
                        })
                    };
                    let weight = |sol: &super::manifold::Solution| -> [f64; N] {
                        let mut out = [0.0; N];
                        if !chain_visible(scene, chain, &sol.vertices, target, hit.normal, omega) {
                            return out;
                        }
                        let wi = frame.to_local((sol.vertices[m - 1] - target).normalized());
                        let scale = sol.jacobian
                            * manifold.chain_fresnel(sol, &chain.interfaces, &chain.reflect)
                            * wi.z.abs();
                        if scale == 0.0 {
                            return out;
                        }
                        for (i, o) in out.iter_mut().enumerate() {
                            *o = vertex.eval(i, wi, wo_local, &draws, Kind::SunNee) * scale;
                        }
                        out
                    };
                    let sums = manifold.estimate_sum_with(weight, guess, mcfg.max_draws);
                    for i in 0..N {
                        let b = beta.values()[i];
                        if b == 0.0 || sums[i] == 0.0 {
                            continue;
                        }
                        let le = sun.radiance(lambdas[i], omega);
                        radiance[i] += le * (b * sums[i] / light.pdf);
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
                *f = if let Some(choice) = branch {
                    // The same choice for every channel; the weight includes this channel's
                    // own density (equal to the hero's for a non-dispersive interface).
                    branch_lobe(&bsdf_i, wo_local, choice).map_or(0.0, |b| b.weight)
                } else if s.is_delta {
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

    Walk::Done(radiance)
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
pub(crate) fn power_heuristic(p: f64, q: f64) -> f64 {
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

/// State of the caustic-map class along a camera path (T-0101, PH-08-051).
///
/// The class is `E S⁺ D S⁺ L`, with `D` a target of the map. `Eye` counts the specular vertices
/// before the first non-specular one, `Target` counts those after `D` (the chain to the Sun). Any
/// other vertex, a medium segment, or a non-target diffuse vertex leads to `Dead`. The map is read
/// at `D` for every path in `Target` at once, and the escapes of the chain are discarded for the
/// same `after` bounds the light walker accepts (`1..=max_specular`).
///
/// Terms: PH-08-051
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CausticState {
    /// Only specular vertices so far (`n` of them).
    Eye { n: u32 },
    /// At the target diffuse vertex, with `after` specular vertices since.
    Target { after: u32 },
    /// Outside the class.
    Dead,
}

/// Class of a path so far, for the manifold search (T-0095, ADR-0004 correction).
///
/// The classes that matter are `E S⁺` (only specular vertices so far), then one diffuse vertex
/// `D`, then the specular vertices up to the Sun. Anything else is [`SunPath::Other`].
///
/// Terms: PH-08-051
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SunPath {
    /// Only specular vertices so far (`count` of them).
    Specular { count: u32 },
    /// `before` specular vertices, then the first diffuse vertex, then `after` specular vertices.
    /// `clean` is false once a dispersive diffuse vertex or a vertex outside the search's element
    /// class occurred on the way.
    AfterDiffuse {
        before: u32,
        after: u32,
        clean: bool,
    },
    /// Any other path. The manifold search does not estimate it.
    Other,
}

/// Class update at a surface vertex. `is_delta` is the vertex's type, `dispersive` says whether
/// the diffuse vertex depends on the wavelength, and `eligible` says whether a specular vertex is
/// one the manifold search can use as a chain element.
///
/// Terms: PH-08-051
fn next_sun_path(state: SunPath, is_delta: bool, dispersive: bool, eligible: bool) -> SunPath {
    match (state, is_delta) {
        (SunPath::Specular { count }, true) => SunPath::Specular { count: count + 1 },
        (SunPath::Specular { count }, false) if count >= 1 => SunPath::AfterDiffuse {
            before: count,
            after: 0,
            clean: !dispersive,
        },
        (
            SunPath::AfterDiffuse {
                before,
                after,
                clean,
            },
            true,
        ) => SunPath::AfterDiffuse {
            before,
            after: after + 1,
            clean: clean && eligible,
        },
        _ => SunPath::Other,
    }
}

/// The classification that both estimators use (T-0095): whether a path that reaches the Sun in
/// `state` is the class `E S⁺ D S^{1..drop_len} L`, whose escape into the disk is discarded here
/// and estimated by the manifold search at `D`. The search enumerates chains of `1..=max_len`
/// elements, so `drop_len = max_len` gives a partition of the paths.
///
/// Terms: PH-08-051
fn manifold_covers(state: SunPath, drop_len: u32) -> bool {
    matches!(
        state,
        SunPath::AfterDiffuse { before, after, clean: true }
            if before >= 1 && after >= 1 && after <= drop_len
    )
}

/// A primitive the manifold search may use as a chain element (T-0095): an analytic smooth
/// dielectric (`alpha = 0`) with no clip, no excluded solid and no medium, whose index ratio does
/// not depend on the sampled wavelengths. Returns the smooth shape and the `(outside, inside)`
/// indices of the interface.
///
/// Terms: PH-08-051, PH-08-008
pub(crate) fn manifold_element<const N: usize>(
    primitive: &Primitive,
    lambdas: &[Length; N],
) -> Option<(SmoothShape, (f64, f64))> {
    if primitive.clip.is_some()
        || !primitive.excluded.is_empty()
        || primitive.material.interior.is_some()
        || primitive.material.exterior.is_some()
    {
        return None;
    }
    let surface = &primitive.material.surface;
    if !matches!(surface, SpectralSurface::Dielectric { alpha, .. } if *alpha == 0.0)
        || is_dispersive(surface, lambdas)
    {
        return None;
    }
    let shape = match &primitive.shape {
        PrimitiveShape::Analytic(Shape::Sphere(s)) => SmoothShape::Sphere {
            center: s.center,
            radius: s.radius,
        },
        PrimitiveShape::Analytic(Shape::Plane(p)) => SmoothShape::Plane {
            point: p.point,
            normal: p.normal,
        },
        PrimitiveShape::Analytic(Shape::Cylinder(c)) => SmoothShape::Cylinder {
            point: c.base,
            axis: c.axis,
            radius: c.radius,
        },
        _ => return None,
    };
    let l = lambdas[0];
    let outside = surface.exterior_index(l)?;
    let inside = surface.dielectric_index(l)?;
    Some((shape, (outside, inside)))
}

/// A chain of smooth elements from the Sun to a diffuse vertex, with its reflection or refraction
/// choice at each element (sun side first). The solver runs on `elements`.
///
/// Terms: PH-08-051
pub(crate) struct Chain {
    /// Index of each element's primitive in [`Scene::primitives`].
    prims: Vec<usize>,
    shapes: Vec<SmoothShape>,
    interfaces: Vec<(f64, f64)>,
    reflect: Vec<bool>,
    elements: Vec<SpecularElement>,
}

/// Every chain of `1..=max_len` eligible elements, each with both choices at each element. The
/// order is fixed, so the random streams of the chains are reproducible.
///
/// Terms: PH-08-051
pub(crate) fn manifold_chains<const N: usize>(
    scene: &Scene,
    lambdas: &[Length; N],
    max_len: u32,
) -> Vec<Chain> {
    let eligible: Vec<(usize, SmoothShape, (f64, f64))> = scene
        .primitives()
        .iter()
        .enumerate()
        .filter_map(|(i, p)| manifold_element(p, lambdas).map(|(s, f)| (i, s, f)))
        .collect();
    let base = eligible.len();
    let mut chains = Vec::new();
    for len in 1..=max_len as usize {
        for code in 0..base.pow(len as u32) {
            let mut rem = code;
            let picks: Vec<usize> = (0..len)
                .map(|_| {
                    let p = rem % base;
                    rem /= base;
                    p
                })
                .collect();
            for mask in 0..(1usize << len) {
                let reflect: Vec<bool> = (0..len).map(|k| (mask >> k) & 1 == 1).collect();
                let mut chain = Chain {
                    prims: Vec::with_capacity(len),
                    shapes: Vec::with_capacity(len),
                    interfaces: Vec::with_capacity(len),
                    reflect: reflect.clone(),
                    elements: Vec::with_capacity(len),
                };
                for (k, &pick) in picks.iter().enumerate() {
                    let (prim, shape, (outside, inside)) = eligible[pick];
                    let interaction = if reflect[k] {
                        Interaction::Reflect
                    } else {
                        Interaction::Refract { outside, inside }
                    };
                    chain.prims.push(prim);
                    chain.shapes.push(shape);
                    chain.interfaces.push((outside, inside));
                    chain.elements.push(SpecularElement { shape, interaction });
                }
                chains.push(chain);
            }
        }
    }
    chains
}

/// Radius of a sphere around the origin that contains the scene's analytic primitives, grown to
/// cover the target. It sets the region of the random guesses on planes and cylinders.
///
/// Terms: PH-08-051
pub(crate) fn manifold_domain(scene: &Scene, target: Vec3<f64>) -> f64 {
    let mut reach = target.norm();
    for p in scene.primitives() {
        if let PrimitiveShape::Analytic(shape) = &p.shape {
            let r = match shape {
                Shape::Sphere(s) => s.center.norm() + s.radius,
                Shape::Plane(pl) => pl.point.norm(),
                Shape::Cylinder(c) => c.base.norm() + c.height,
                _ => 0.0,
            };
            reach = reach.max(r);
        }
    }
    4.0 * (1.0 + reach)
}

/// Origin of a ray leaving `p` in direction `dir`, offset to the side of the normal `n` it leaves.
fn leaving_origin(p: Vec3<f64>, n: Vec3<f64>, dir: Vec3<f64>) -> Vec3<f64> {
    offset_ray_origin(p, if dir.dot(n) >= 0.0 { n } else { -n })
}

/// Whether a solution of the chain is a real path from `target` to the Sun (T-0095): each vertex
/// `x_k` is the first hit of its element when seen from its neighbour toward the target (so the
/// vertex lies on the finite surface and no other surface is in between), and nothing blocks the
/// segment from `x_0` to the Sun. `target_normal` is the geometric normal of the diffuse vertex.
///
/// Terms: PH-08-051
pub(crate) fn chain_visible(
    scene: &Scene,
    chain: &Chain,
    x: &[Vec3<f64>],
    target: Vec3<f64>,
    target_normal: Vec3<f64>,
    omega: Vec3<f64>,
) -> bool {
    let m = x.len();
    let n0 = chain.shapes[0].normal(x[0]);
    if scene
        .intersect(&Ray::new(leaving_origin(x[0], n0, omega), omega))
        .is_some()
    {
        return false;
    }
    for k in (0..m).rev() {
        let (from, from_normal) = if k + 1 < m {
            (x[k + 1], chain.shapes[k + 1].normal(x[k + 1]))
        } else {
            (target, target_normal)
        };
        let seg = x[k] - from;
        let len = seg.norm();
        if !(len.is_finite() && len > 0.0) {
            return false;
        }
        let dir = seg * (1.0 / len);
        let ray = Ray::new(leaving_origin(from, from_normal, dir), dir);
        match scene.intersect(&ray) {
            Some((hit, prim))
                if std::ptr::eq(prim, &scene.primitives()[chain.prims[k]])
                    && (hit.point - x[k]).norm() <= 1e-7 * (1.0 + len) => {}
            _ => return false,
        }
    }
    true
}
