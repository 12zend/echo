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
use echo_optmat::molecular::phase::sample_cos_theta;
use rayon::prelude::*;

use super::frame::{
    Vec3f, any_perpendicular, cross, depolarizer, dot, frame_rotation, identity,
    in_plane_reference, mat_mul, mat_scale, mat_vec, unit, vertex_phase,
};
use super::shell::{SphericalAtmosphere, Walk};

/// Hard cap on the number of scattering and ground vertices of one path.
///
/// With a conservative atmosphere and no ground, paths always leave through the top after a
/// finite number of collisions. The cap is only a guard against non-termination.
pub const MAX_VERTICES: usize = 10_000;

/// Unpolarized collimated sunlight.
///
/// `flux` is the irradiance normal to the beam (`F0`). The table convention `πF` with `F = 1`
/// gives `F0 = π`.
///
/// Terms: PH-08-106
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunBeam {
    /// Propagation direction of the light (unit vector, pointing away from the sun).
    pub propagation: Vec3f,
    /// Irradiance normal to the beam (W m⁻² in any consistent unit).
    pub flux: f64,
}

/// Observer position and the propagation direction of the light it receives.
///
/// Terms: PH-08-106
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observer {
    /// Position (m). The local vertical is the radial direction of this position.
    pub position: Vec3f,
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
    /// Lambertian ground albedo `A ∈ [0, 1]`.
    pub ground_albedo: f64,
    /// King factor of the molecules (`1` = isotropic, the Rayleigh `ρ = 0` case).
    pub king: f64,
    /// `false` treats the scattering as scalar: every vertex depolarizes (`P11` only).
    pub polarized: bool,
    /// Number of paths.
    pub paths: u64,
    /// Seed of the counter-based generator.
    pub seed: u64,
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
    assert!(settings.king >= 1.0, "King factor must be >= 1");
    assert!(settings.paths > 0, "at least one path is needed");
    let rng = Rng::new(settings.seed, 0);
    let contributions: Vec<[f64; 4]> = (0..settings.paths)
        .into_par_iter()
        .map(|i| trace_path(atmosphere, sun, observer, settings, &rng, i as u32))
        .collect();
    summarize(&contributions)
}

fn summarize(values: &[[f64; 4]]) -> SkyEstimate {
    let n = values.len() as f64;
    let mut sum = [0.0; 4];
    let mut sum_sq = [0.0; 4];
    for v in values {
        for c in 0..4 {
            sum[c] += v[c];
            sum_sq[c] += v[c] * v[c];
        }
    }
    let mut mean = [0.0; 4];
    let mut std_error = [0.0; 4];
    for c in 0..4 {
        mean[c] = sum[c] / n;
        let var = if n > 1.0 {
            ((sum_sq[c] / n - mean[c] * mean[c]) * n / (n - 1.0)).max(0.0)
        } else {
            0.0
        };
        std_error[c] = (var / n).sqrt();
    }
    SkyEstimate {
        stokes: mean,
        std_error,
        paths: values.len() as u64,
    }
}

fn trace_path(
    atm: &SphericalAtmosphere,
    sun: &SunBeam,
    observer: &Observer,
    settings: &SkySettings,
    rng: &Rng,
    index: u32,
) -> [f64; 4] {
    let mut sampler = Sampler {
        rng: *rng,
        pixel: index,
        dim: 0,
    };
    let p_sun = unit(sun.propagation);
    let to_sun = [-p_sun[0], -p_sun[1], -p_sun[2]];
    let f0 = sun.flux;
    let albedo = settings.ground_albedo;
    let king = settings.king;
    let polarized = settings.polarized;

    let p_obs = unit(observer.propagation);
    let up_obs = unit(observer.position);
    // Observer frame: Q reference is the meridian (local vertical ⊥ propagation).
    let observer_ref = in_plane_reference(up_obs, p_obs);

    let mut tmat = identity();
    let mut cur = observer_ref;
    let mut p_out = p_obs;
    let mut x = observer.position;
    // Node state of the current position: the observer may sit on the top or the ground.
    let mut on_node = atm.node_at(norm(observer.position) - atm.radius());
    let mut d = [-p_obs[0], -p_obs[1], -p_obs[2]];
    let mut total = [0.0; 4];

    for _ in 0..MAX_VERTICES {
        let start_dir = d;
        let start_node = on_node;
        let mut uniform = || sampler.next_uniform();
        let mut on_collision = |u: &mut dyn FnMut() -> f64, pos: [f64; 3], ratio: f64| -> bool {
            if u() >= ratio {
                return false;
            }
            let h = norm(pos) - atm.radius();
            let sigma_t = atm.extinction(h);
            let omega = if sigma_t > 0.0 {
                atm.scattering(h) / sigma_t
            } else {
                1.0
            };
            // NEE toward the sun.
            let t_sun = sun_transmittance(atm, pos, to_sun, None, u);
            if t_sun > 0.0 {
                let mu = dot(p_sun, p_out);
                let phase = vertex_phase(mu, king);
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
            // Scattering: sample the sun-side direction p_in from P11.
            let mu = sample_cos_theta(u(), king);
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
            let phase = vertex_phase(mu, king);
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
            }
            Walk::Ground(pos) => {
                let n_hat = unit(pos);
                let mu_s = -dot(p_sun, n_hat);
                if mu_s > 0.0 {
                    let t_sun = sun_transmittance(atm, pos, to_sun, Some(0), &mut uniform);
                    let value = albedo / std::f64::consts::PI * f0 * mu_s * t_sun;
                    let obs = mat_vec(&tmat, [value, 0.0, 0.0, 0.0]);
                    for c in 0..4 {
                        total[c] += obs[c];
                    }
                }
                // Russian roulette: continue with probability A, weight unchanged.
                if uniform() >= albedo {
                    break;
                }
                let next = cosine_hemisphere(n_hat, uniform(), uniform());
                tmat = mat_mul(&tmat, &depolarizer());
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

/// Transmittance from `origin` to the sun (direction `to_sun`), 0 if the planet blocks it.
///
/// Ratio tracking with the shell majorants gives an unbiased estimate.
///
/// Terms: PH-08-093
fn sun_transmittance(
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

/// Whether the ray from `origin` in `dir` enters the sphere of `radius` ahead of the origin.
fn planet_blocks(radius: f64, origin: [f64; 3], dir: [f64; 3]) -> bool {
    let b = dot(origin, dir);
    let c = dot(origin, origin) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return false;
    }
    // Smaller root of s² + 2bs + c = 0. Roots within 1e-3 m are the surface we stand on.
    let s = -b - disc.sqrt();
    s > 1e-3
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
