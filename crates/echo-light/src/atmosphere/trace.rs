//! Polarized multiple-scattering radiance of a spherical atmosphere: `trace_sky`.
//!
//! Method: backward (observer → sun) Monte Carlo path tracing with next-event estimation (NEE)
//! to the sun at every real collision and at every ground hit.
//!
//! - Free flight: delta tracking with the shell majorant of [`SphericalAtmosphere::majorant`].
//!   A tentative collision is accepted with probability `σ_t / σ_max`. Null collisions do not
//!   change the path. The real-collision density is `σ_t e^{−τ}`, so the analog sampling is exact.
//! - Absorption is a weight: at a real collision the path weight is multiplied by the albedo
//!   `ω = σ_s / σ_t`. The NEE term carries the same `ω`.
//! - Two scatterers (T-0083): at a real collision the molecules are chosen with probability
//!   `σ_R / σ_s` and the aerosol otherwise. The chosen scatterer's matrix is used for the sun term,
//!   for the direction sampling and for the weight. This is unbiased for the mixture
//!   `Σ_k (σ_k/σ_s) P_k`. Without an aerosol layer no extra random number is drawn.
//! - Scattering direction: `cos Θ` is sampled from `P11` (the isotropic density
//!   `P11(μ)/2`), azimuth uniform. The weight is the matrix ratio `P(Θ) / P11(Θ)`, which is the
//!   full Mueller matrix divided by the sampling density (`ADR-0005 §4`).
//! - Stokes algebra: the path weight `T` is a 4×4 matrix that maps the Stokes vector of the
//!   current beam (in its frame) to the observer frame. A scattering vertex multiplies
//!   `T ← T · R · P / P11 · ω`. `R` is the frame rotation from the outgoing scattering plane to
//!   the current frame, see [`super::frame`]. The sun is unpolarized, so its Stokes vector is
//!   `(F0, 0, 0, 0)` in any frame.
//! - Ground: Lambertian with albedo `A`. Its outgoing light is unpolarized, so `T ← T · E00`.
//!   Russian roulette with survival probability `A` keeps the estimator unbiased and weight 1.
//! - Planet shadow: NEE toward the sun is zero if the ray to the sun crosses the planet.
//! - Transmittance to the sun is estimated by ratio tracking with the same majorants.
//!
//! Random numbers come from [`echo_core::rng::Rng`]: path `i` uses `pixel = i` and draws
//! consecutive dimensions. The sum over paths is taken in index order, so the result is
//! bit-identical for any thread count.
//!
//! Limits (see `data/validation/rayleigh_tables/README.md`):
//! - Single wavelength. The spectral MIS of T-0051 is not used here.
//! - Ozone absorption uses a constant cross section (no temperature dependence).
//! - No refraction by the atmosphere (the card's item 5).
//!
//! Terms: PH-08-021, PH-08-093, PH-08-106, PH-08-013

use echo_core::rng::Rng;
use echo_core::units::{Length, Radiance};
use echo_optmat::molecular::phase::{Matrix4, sample_cos_theta};
use rayon::prelude::*;

use super::aerosol::AerosolPhase;
use super::frame::{
    Vec3f, any_perpendicular, cross, depolarizer, dot, frame_rotation, identity,
    in_plane_reference, mat_mul, mat_scale, mat_vec, unit, vertex_phase,
};
use super::shell::{DEFAULT_QUADRATURE_POINTS, SphericalAtmosphere, Walk};

/// Number of paths summed in one parallel block. The blocks are added in index order, so the
/// result does not depend on the number of threads, and only one block is held in memory.
pub const CHUNK_PATHS: usize = 4096;

/// Hard cap on the number of scattering and ground vertices of one path.
///
/// With a conservative atmosphere and no ground, paths always leave through the top after a
/// finite number of collisions. The cap is only a guard against non-termination.
pub const MAX_VERTICES: usize = 10_000;

/// Unpolarized collimated sunlight.
///
/// `flux` is the irradiance normal to the beam (`F0`). The table convention `πF` with `F = 1`
/// gives `F0 = π`. The output of [`trace_sky`] has the same unit as `flux`.
///
/// Terms: PH-08-106
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunBeam {
    /// Propagation direction of the light (unit vector, pointing away from the sun).
    pub propagation: Vec3f,
    /// Irradiance normal to the beam (`F0`). Radiance and irradiance have the same dimension.
    pub flux: Radiance,
}

/// Observer position and the propagation direction of the light it receives.
///
/// The position may be inside the atmosphere, on its top, or outside it. An outside observer
/// sees only the part of its ray that enters the top sphere.
///
/// Terms: PH-08-106
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observer {
    /// Position from the planet centre. The local vertical is its radial direction.
    pub position: [Length; 3],
    /// Propagation direction of the light that reaches the observer (unit vector).
    pub propagation: Vec3f,
}

/// Result of a `trace_sky` run.
///
/// Terms: PH-08-106
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyEstimate {
    /// Stokes vector `[I, Q, U, V]` in the observer's meridian frame.
    pub stokes: [f64; 4],
    /// Standard error of the mean of each component.
    pub std_error: [f64; 4],
    /// Number of paths.
    pub paths: u64,
}

/// Settings of a run.
///
/// Terms: PH-08-106
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkySettings {
    /// Lambertian ground albedo `A ∈ [0, 1]` used by [`trace_sky`]. [`trace_sky_with_ground`]
    /// ignores it.
    pub ground_albedo: f64,
    /// King factor of the molecules (`1` = isotropic, the Rayleigh `ρ = 0` case).
    pub king: f64,
    /// `false` treats the scattering as scalar: every vertex depolarizes (`P11` only).
    pub polarized: bool,
    /// Number of paths.
    pub paths: u64,
    /// Seed of the counter-based generator.
    pub seed: u64,
    /// Upper limit on the vertices of one path (atmospheric scatterings and ground reflections,
    /// each with its sun term). `None` is unlimited, up to [`MAX_VERTICES`]. `Some(1)` keeps only
    /// single scattering, which the integrator tests use.
    pub max_scatterings: Option<u32>,
}

/// Reflection at the ground, as used by [`trace_sky_with_ground`].
///
/// The ground is unpolarized in this interface: the outgoing light is depolarized, as for a
/// Lambertian surface. A polarizing surface needs a Mueller interface, which is not added here.
/// The wavelength is not an argument: a ground object is made for one wavelength by its caller.
///
/// Directions are unit vectors leaving the surface. `to_source` points to the light source (the
/// sun, or the next vertex of the path) and `to_observer` points toward the observer side.
///
/// Terms: PH-08-024
pub trait GroundReflectance: Sync {
    /// Scalar BRDF `f_r` in sr⁻¹ at the surface point `point` (m, from the planet centre), for the
    /// directions `to_source` and `to_observer`. Used for the direct connection to the sun.
    fn brdf(&self, point: Vec3f, to_source: Vec3f, to_observer: Vec3f) -> f64;

    /// Probability of continuing a path after a ground vertex, in `(0, 1]`. The throughput is
    /// divided by it, so it must be positive for paths that can continue.
    fn continuation_probability(&self, point: Vec3f, to_observer: Vec3f) -> f64;

    /// Samples the direction toward the source from `u1`, `u2` in `[0, 1)`. Returns that direction
    /// and the throughput `f_r cos θ / pdf` (before the division by the continuation probability).
    fn sample(&self, point: Vec3f, to_observer: Vec3f, u1: f64, u2: f64) -> (Vec3f, f64);
}

/// Lambertian ground with albedo `A`: `f_r = A/π`, cosine-weighted sampling, throughput `A`.
///
/// Terms: PH-08-024
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lambertian {
    /// Albedo `A ∈ [0, 1]`.
    pub albedo: f64,
}

impl GroundReflectance for Lambertian {
    fn brdf(&self, _point: Vec3f, _to_source: Vec3f, _to_observer: Vec3f) -> f64 {
        self.albedo / std::f64::consts::PI
    }

    fn continuation_probability(&self, _point: Vec3f, _to_observer: Vec3f) -> f64 {
        self.albedo
    }

    fn sample(&self, point: Vec3f, _to_observer: Vec3f, u1: f64, u2: f64) -> (Vec3f, f64) {
        (cosine_hemisphere(unit(point), u1, u2), self.albedo)
    }
}

struct Sampler {
    rng: Rng,
    pixel: u32,
    dim: u32,
}

impl Sampler {
    fn next_uniform(&mut self) -> f64 {
        let v = self.rng.uniform_f64(self.pixel, 0, self.dim);
        self.dim += 1;
        v
    }
}

/// Estimates the Stokes vector that the observer receives from the atmosphere and the ground.
///
/// Terms: PH-08-021, PH-08-093, PH-08-106
pub fn trace_sky(
    atmosphere: &SphericalAtmosphere,
    sun: &SunBeam,
    observer: &Observer,
    settings: &SkySettings,
) -> SkyEstimate {
    assert!(
        (0.0..=1.0).contains(&settings.ground_albedo),
        "ground albedo must be in [0, 1]"
    );
    let ground = Lambertian {
        albedo: settings.ground_albedo,
    };
    trace_sky_with_ground(atmosphere, sun, observer, settings, &ground)
}

/// Same as [`trace_sky`], with the ground given by `ground` instead of a Lambertian surface of
/// `settings.ground_albedo`. `settings.ground_albedo` is ignored here.
///
/// For a Lambertian `ground` the result is bit-identical to [`trace_sky`].
///
/// Terms: PH-08-024, PH-08-106
/// Precomputed per-call invariants shared across all paths in [`trace_sky_with_ground`].
struct PathSetup {
    p_sun: Vec3f,
    to_sun: Vec3f,
    f0: f64,
    king: f64,
    polarized: bool,
    p_obs: Vec3f,
    observer_ref: Vec3f,
    d0: Vec3f,
    entry: Option<(Vec3f, Option<usize>)>,
    cap: usize,
}

pub fn trace_sky_with_ground<G: GroundReflectance>(
    atmosphere: &SphericalAtmosphere,
    sun: &SunBeam,
    observer: &Observer,
    settings: &SkySettings,
    ground: &G,
) -> SkyEstimate {
    assert!(settings.king >= 1.0, "King factor must be >= 1");
    assert!(settings.paths > 0, "at least one path is needed");
    let p_sun = unit(sun.propagation);
    let p_obs = unit(observer.propagation);
    let obs_pos = [
        observer.position[0].value(),
        observer.position[1].value(),
        observer.position[2].value(),
    ];
    let up_obs = unit(obs_pos);
    let d0 = [-p_obs[0], -p_obs[1], -p_obs[2]];
    let setup = PathSetup {
        p_sun,
        to_sun: [-p_sun[0], -p_sun[1], -p_sun[2]],
        f0: sun.flux.value(),
        king: settings.king,
        polarized: settings.polarized,
        p_obs,
        observer_ref: in_plane_reference(up_obs, p_obs),
        d0,
        entry: atmosphere.entry_point(obs_pos, d0),
        cap: settings
            .max_scatterings
            .map_or(MAX_VERTICES, |m| (m as usize).min(MAX_VERTICES)),
    };
    let rng = Rng::new(settings.seed, 0);
    let mut acc = Accumulator::default();
    if setup.entry.is_none() {
        for _ in 0..settings.paths {
            acc.push(&[0.0; 4]);
        }
        return acc.finish();
    }
    if rayon::current_thread_index().is_some() {
        // Already running inside a Rayon worker (e.g. sky_table / planet_view):
        // avoid nested par_iter overhead and per-chunk Vec allocation.
        for i in 0..settings.paths {
            let v = trace_path(atmosphere, &setup, ground, &rng, i as u32);
            acc.push(&v);
        }
        return acc.finish();
    }
    let mut start = 0u64;
    while start < settings.paths {
        let end = (start + CHUNK_PATHS as u64).min(settings.paths);
        // Paths of one block run in parallel. Their values are then added in index order, so the
        // sum does not depend on the number of threads.
        let block: Vec<[f64; 4]> = (start..end)
            .into_par_iter()
            .map(|i| trace_path(atmosphere, &setup, ground, &rng, i as u32))
            .collect();
        for v in &block {
            acc.push(v);
        }
        start = end;
    }
    acc.finish()
}

/// Running mean and sum of squared deviations (Welford), added in a fixed order.
#[derive(Default)]
struct Accumulator {
    n: u64,
    mean: [f64; 4],
    m2: [f64; 4],
}

impl Accumulator {
    fn push(&mut self, v: &[f64; 4]) {
        self.n += 1;
        let n = self.n as f64;
        for ((mean, m2), &x) in self.mean.iter_mut().zip(self.m2.iter_mut()).zip(v) {
            let d = x - *mean;
            *mean += d / n;
            *m2 += d * (x - *mean);
        }
    }

    fn finish(self) -> SkyEstimate {
        let mut std_error = [0.0; 4];
        if self.n > 1 {
            let n = self.n as f64;
            for (se, m2) in std_error.iter_mut().zip(self.m2) {
                *se = (m2 / (n - 1.0) / n).max(0.0).sqrt();
            }
        }
        SkyEstimate {
            stokes: self.mean,
            std_error,
            paths: self.n,
        }
    }
}

fn trace_path<G: GroundReflectance>(
    atm: &SphericalAtmosphere,
    setup: &PathSetup,
    ground: &G,
    rng: &Rng,
    index: u32,
) -> [f64; 4] {
    let mut sampler = Sampler {
        rng: *rng,
        pixel: index,
        dim: 0,
    };
    let p_sun = setup.p_sun;
    let to_sun = setup.to_sun;
    let f0 = setup.f0;
    let king = setup.king;
    let polarized = setup.polarized;
    let Some((entry, entry_node)) = setup.entry else {
        return [0.0; 4];
    };

    let mut tmat = identity();
    let mut cur = setup.observer_ref;
    let mut p_out = setup.p_obs;
    let mut x = entry;
    // Node state of the entry point: it may lie exactly on the top or the ground.
    let mut on_node = entry_node;
    let mut d = setup.d0;
    let mut total = [0.0; 4];
    let cap = setup.cap;
    let mut vertices = 0usize;

    while vertices < cap {
        let start_dir = d;
        let start_node = on_node;
        let mut uniform = || sampler.next_uniform();
        let mut on_collision = |u: &mut dyn FnMut() -> f64, pos: [f64; 3], ratio: f64| -> bool {
            if u() >= ratio {
                return false;
            }
            let h = norm(pos) - atm.radius();
            let (sigma_s, sigma_t) = atm.scattering_and_extinction(h);
            let omega = if sigma_t > 0.0 {
                sigma_s / sigma_t
            } else {
                1.0
            };
            // The scatterer of this vertex: molecules or aerosol, by the scattering ratio.
            let scatterer = choose_scatterer(atm, h, u);
            // NEE toward the sun, with the matrix of the chosen scatterer.
            let t_sun = sun_transmittance_mc(atm, pos, to_sun, None, u);
            if t_sun > 0.0 {
                let mu = dot(p_sun, p_out);
                let phase = scatterer_matrix(scatterer, mu, king);
                // Column 0 of P is P · (F0, 0, 0, 0) in the sun frame.
                let col0 = [phase[0][0], phase[1][0], phase[2][0], phase[3][0]];
                let in_cur = if polarized {
                    let sp_out = in_plane_reference(p_sun, p_out);
                    mat_vec(&frame_rotation(p_out, sp_out, cur), col0)
                } else {
                    [col0[0], 0.0, 0.0, 0.0]
                };
                let factor = f0 * t_sun * omega / (4.0 * std::f64::consts::PI);
                let obs = mat_vec(&tmat, in_cur);
                for c in 0..4 {
                    total[c] += factor * obs[c];
                }
            }
            // Scattering: sample the sun-side direction p_in from P11 of the chosen scatterer.
            let mu = match scatterer {
                Scatterer::Air => sample_cos_theta(u(), king),
                Scatterer::Aerosol(table) => table.sample_cos_theta(u()),
            };
            let psi = 2.0 * std::f64::consts::PI * u();
            let a = any_perpendicular(p_out);
            let b = cross(p_out, a);
            let s = (1.0 - mu * mu).max(0.0).sqrt();
            let p_in = [
                mu * p_out[0] + s * (psi.cos() * a[0] + psi.sin() * b[0]),
                mu * p_out[1] + s * (psi.cos() * a[1] + psi.sin() * b[1]),
                mu * p_out[2] + s * (psi.cos() * a[2] + psi.sin() * b[2]),
            ];
            let p_in = unit(p_in);
            let phase = scatterer_matrix(scatterer, mu, king);
            let p11 = phase[0][0];
            let sp_out = in_plane_reference(p_in, p_out);
            let r = frame_rotation(p_out, sp_out, cur);
            let weight = omega / p11;
            if polarized {
                tmat = mat_mul(&mat_mul(&tmat, &r), &mat_scale(&phase, weight));
            } else {
                // Scalar mode: keep the intensity only, with the same albedo weight.
                tmat = mat_scale(&mat_mul(&tmat, &depolarizer()), omega);
            }
            cur = in_plane_reference(p_out, p_in);
            p_out = p_in;
            d = [-p_in[0], -p_in[1], -p_in[2]];
            true
        };
        let event = atm.walk(x, start_dir, start_node, &mut uniform, &mut on_collision);
        match event {
            Walk::Escape => break,
            Walk::Collision(pos) => {
                x = pos;
                on_node = None;
                vertices += 1;
            }
            Walk::Ground(pos) => {
                vertices += 1;
                let n_hat = unit(pos);
                let mu_s = -dot(p_sun, n_hat);
                if mu_s > 0.0 {
                    let t_sun = sun_transmittance_mc(atm, pos, to_sun, Some(0), &mut uniform);
                    // Direct connection: the BRDF for the source (sun) and observer directions.
                    let brdf = ground.brdf(pos, to_sun, p_out);
                    let value = brdf * f0 * mu_s * t_sun;
                    let obs = mat_vec(&tmat, [value, 0.0, 0.0, 0.0]);
                    for c in 0..4 {
                        total[c] += obs[c];
                    }
                }
                // Russian roulette with the continuation probability `q`. The sampled throughput
                // `f cos / pdf` is divided by `q`, so the weight is 1 for a Lambertian surface.
                let q = ground.continuation_probability(pos, p_out);
                if uniform() >= q {
                    break;
                }
                let (next, throughput) = ground.sample(pos, p_out, uniform(), uniform());
                tmat = mat_scale(&mat_mul(&tmat, &depolarizer()), throughput / q);
                p_out = [-next[0], -next[1], -next[2]];
                cur = in_plane_reference(n_hat, p_out);
                d = next;
                x = pos;
                on_node = Some(0);
            }
        }
    }
    total
}

/// The scatterer chosen at a real collision. The choice is made with the probability `σ_k / σ_s`,
/// and the phase matrix, the direction sampling and the weight all use the chosen scatterer. This
/// is unbiased for the mixture `Σ_k (σ_k/σ_s) P_k`.
///
/// Terms: PH-08-013, PH-09-023
#[derive(Clone, Copy)]
enum Scatterer<'a> {
    /// Molecules (Rayleigh, King factor of the settings).
    Air,
    /// Aerosol, with its tabulated phase matrix.
    Aerosol(&'a AerosolPhase),
}

/// Chooses the scatterer at altitude `h`. Without an aerosol layer it draws no random number, so
/// the molecular results keep their random sequence.
///
/// Terms: PH-08-013, PH-09-023
fn choose_scatterer<'a>(
    atm: &'a SphericalAtmosphere,
    h: f64,
    u: &mut dyn FnMut() -> f64,
) -> Scatterer<'a> {
    let Some(table) = atm.aerosol_phase() else {
        return Scatterer::Air;
    };
    let sigma_air = atm.rayleigh_scattering(h);
    let sigma_s = sigma_air + atm.aerosol_scattering(h);
    if u() * sigma_s < sigma_air {
        Scatterer::Air
    } else {
        Scatterer::Aerosol(table)
    }
}

/// Mueller matrix of the chosen scatterer at `μ = cos Θ`, normalized to `∫ P11 dΩ/4π = 1`.
///
/// Terms: PH-08-013, PH-09-023
fn scatterer_matrix(scatterer: Scatterer<'_>, mu: f64, king: f64) -> Matrix4 {
    match scatterer {
        Scatterer::Air => vertex_phase(mu, king),
        Scatterer::Aerosol(table) => table.matrix(mu),
    }
}

/// Transmittance from `position` to the sun, `exp(−τ)` along `to_sun`.
///
/// The optical depth is the deterministic quadrature of
/// [`SphericalAtmosphere::optical_depth`], from the entry point on the top sphere to its exit.
/// The result is 0 when the planet blocks the sun, and 1 when the ray misses the atmosphere.
///
/// Terms: PH-08-093, PH-08-024
pub fn sun_transmittance(
    atmosphere: &SphericalAtmosphere,
    position: [Length; 3],
    to_sun: Vec3f,
) -> f64 {
    let o = [
        position[0].value(),
        position[1].value(),
        position[2].value(),
    ];
    let d = unit(to_sun);
    if planet_blocks(atmosphere.radius(), o, d) {
        return 0.0;
    }
    let Some((start, _)) = atmosphere.entry_point(o, d) else {
        return 1.0;
    };
    let r_top = atmosphere.radius() + atmosphere.top_altitude();
    let b = dot(start, d);
    let c = dot(start, start) - r_top * r_top;
    // The larger root of s² + 2bs + c = 0 is where the ray leaves the top sphere.
    let length = (-b + (b * b - c).max(0.0).sqrt()).max(0.0);
    if length <= 0.0 {
        return 1.0;
    }
    let start_typed = [
        Length::new(start[0]),
        Length::new(start[1]),
        Length::new(start[2]),
    ];
    let tau = atmosphere.optical_depth(
        start_typed,
        d,
        Length::new(length),
        DEFAULT_QUADRATURE_POINTS,
    );
    (-tau).exp()
}

/// Transmittance from `origin` to the sun (direction `to_sun`), 0 if the planet blocks it.
///
/// Ratio tracking with the shell majorants gives an unbiased estimate.
///
/// Terms: PH-08-093
fn sun_transmittance_mc(
    atm: &SphericalAtmosphere,
    origin: [f64; 3],
    to_sun: [f64; 3],
    origin_node: Option<usize>,
    uniform: &mut dyn FnMut() -> f64,
) -> f64 {
    if planet_blocks(atm.radius(), origin, to_sun) {
        return 0.0;
    }
    let mut t = 1.0;
    let walk = atm.walk(
        origin,
        to_sun,
        origin_node,
        uniform,
        &mut |_u, _pos, ratio| {
            t *= 1.0 - ratio;
            false
        },
    );
    match walk {
        Walk::Escape => t,
        Walk::Collision(_) => t,
        Walk::Ground(_) => 0.0,
    }
}

/// Whether the ray from `origin` in `dir` runs into the sphere of `radius`.
///
/// The sphere is hit when the far root is ahead (`s₂ > 0`) and the near root is not behind the
/// origin (`s₁ ≥ 0`, or `s₁ = 0` from the surface itself). A ray that starts on the ground and
/// points into the planet is therefore blocked, while one that leaves the ground upward is not.
fn planet_blocks(radius: f64, origin: [f64; 3], dir: [f64; 3]) -> bool {
    let b = dot(origin, dir);
    let c = dot(origin, origin) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return false;
    }
    let root = disc.sqrt();
    let near = -b - root;
    let far = -b + root;
    // Roots within 1e-3 m of zero are the surface the origin stands on.
    far > 1e-3 && near > -1e-3
}

/// Cosine-weighted direction in the hemisphere about `n` (pdf `cos θ / π`).
fn cosine_hemisphere(n: Vec3f, u1: f64, u2: f64) -> Vec3f {
    let r = u1.sqrt();
    let phi = 2.0 * std::f64::consts::PI * u2;
    let local = [r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt()];
    let t = any_perpendicular(n);
    let b = cross(n, t);
    unit([
        local[0] * t[0] + local[1] * b[0] + local[2] * n[0],
        local[0] * t[1] + local[1] * b[1] + local[2] * n[1],
        local[0] * t[2] + local[1] * b[2] + local[2] * n[2],
    ])
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}
