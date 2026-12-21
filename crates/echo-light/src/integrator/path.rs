//! Unidirectional path tracer (reference, CPU, `f64`).
//!
//! Radiance is carried per sampled wavelength as [`SpectralRadiance`]. The throughput is
//! dimensionless and per wavelength. Lambertian reflection uses cosine-weighted sampling, so
//! `f cos / pdf = albedo` exactly. Russian roulette is unbiased: a path survives with
//! probability `p = max_i beta_i` and its throughput is divided by `p`.
//!
//! Random numbers come only from [`echo_core::rng::Rng`] (AGENTS.md §1.6). Dimension layout
//! per camera sample: `0, 1` pixel jitter, `2` hero wavelength, then three per bounce
//! (two for the cosine direction, one for roulette), starting at `3`.
//!
//! Terms: PH-08-007, PH-08-085, PH-08-038

use echo_core::rng::Rng;
use echo_core::spectral::{SampledSpectrum, SampledWavelengths};
use echo_core::units::SpectralRadiance;

use super::scene::Scene;
use crate::geometry::{Ray, cosine_hemisphere, offset_ray_origin};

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

/// Radiance estimate of one path for each of the sampled wavelengths.
///
/// `pixel` and `sample` identify the work item; dimensions follow the module layout.
///
/// Terms: PH-08-085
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

        // Lambertian: f = albedo / pi, pdf = cos / pi, so f cos / pdf = albedo.
        beta = beta * primitive.material.reflectance.sample(wavelengths);

        let dim = FIRST_BOUNCE_DIM + 3 * depth;
        if depth >= config.rr_start_depth {
            let survive = beta
                .values()
                .iter()
                .fold(0.0_f64, |m, &b| m.max(b))
                .min(1.0);
            if survive <= 0.0 || rng.uniform_f64(pixel, sample, dim + 2) >= survive {
                break;
            }
            beta = beta / survive;
        }

        // Reflection stays on the side the ray arrived from.
        let arrival_normal = if hit.front_face {
            hit.normal
        } else {
            -hit.normal
        };
        let u1 = rng.uniform_f64(pixel, sample, dim);
        let u2 = rng.uniform_f64(pixel, sample, dim + 1);
        let bounce = cosine_hemisphere(arrival_normal, u1, u2);
        ray = Ray::new(offset_ray_origin(hit.point, arrival_normal), bounce.dir);
    }

    radiance
}
