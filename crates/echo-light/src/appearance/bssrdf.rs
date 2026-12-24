//! Subsurface scattering in a semi-infinite absorbing, isotropically scattering medium:
//! the diffusion dipole of Jensen et al. (2001) and a direct Monte Carlo random walk for
//! comparison.
//!
//! Conventions
//! - `mu_a` and `mu_s_prime` are the absorption and reduced scattering coefficients in m^-1.
//!   `mu_s_prime = mu_s (1 - g)` is the transport scattering coefficient.
//! - The diffusion equation `D ∇²φ − μ_a φ = −Q` with `D = 1 / (3 (μ_a + μ_s'))` and the
//!   point source at depth `z_r = 1 / (μ_a + μ_s')` gives the fluence dipole. The extrapolated
//!   boundary is at `z = -z_b` with `z_b = 2 A D` (A = (1 + F_DR) / (1 − F_DR), F_DR the
//!   diffuse internal Fresnel reflectance). Mirroring the source gives the image source at
//!   depth `z_v = z_r + 2 z_b`.
//! - Diffuse radiance leaving a matched Lambertian boundary is `J / π`, with `J = -D ∂φ/∂z`
//!   at `z = 0`. For a unit incident flux this is
//!   `Rd(r) = (1 − R_0) / (4π) [ z_r (k d_r + 1) e^{−k d_r} / d_r³
//!                              + z_v (k d_v + 1) e^{−k d_v} / d_v³ ]`
//!   where `k = sqrt(3 μ_a (μ_a + μ_s'))`, `d_r² = r² + z_r²`, `d_v² = r² + z_v²`, and
//!   `R_0 = ((n − 1)/(n + 1))²` is the normal-incidence entry reflectance. The radial integral
//!   of `2π r Rd(r)` is `(1 − R_0) (e^{−k z_r} + e^{−k z_v}) / 2`.
//! - The Monte Carlo walk uses isotropic scattering with coefficient `mu_s_prime` (transport
//!   equivalence), absorption at each collision with probability `mu_a / (mu_a + mu_s_prime)`,
//!   exact Fresnel reflection at the index-mismatched boundary and normal incidence entry with
//!   transmittance `1 − R_0`.
//!
//! Sources: Jensen, Marschner, Levoy & Hanrahan, "A Practical Model for Subsurface Light
//! Transport", SIGGRAPH 2001 (dipole model; 未照合 for the exact printed form); Jacques 2013,
//! Phys. Med. Biol. 58 R37 (tissue optical properties; 未照合).
//!
//! Terms: PH-08-081

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_optmat::fresnel::{ComplexIor, energy};

use super::{AppearanceError, finite_nonnegative, finite_positive};

/// Optical parameters of a semi-infinite scattering medium.
///
/// Terms: PH-08-081
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiffusionMedium {
    /// Absorption coefficient `μ_a` (m^-1).
    pub mu_a: f64,
    /// Reduced scattering coefficient `μ_s' = μ_s (1 − g)` (m^-1).
    pub mu_s_prime: f64,
    /// Refractive index of the medium relative to the air outside (`>= 1`).
    pub index: f64,
}

impl DiffusionMedium {
    /// Builds a medium, rejecting non-finite or negative coefficients and an index below 1.
    ///
    /// Terms: PH-08-081
    pub fn new(mu_a: f64, mu_s_prime: f64, index: f64) -> Result<Self, AppearanceError> {
        finite_nonnegative("absorption coefficient", mu_a)?;
        finite_positive("reduced scattering coefficient", mu_s_prime)?;
        if !(index.is_finite() && index >= 1.0) {
            return Err(AppearanceError::new(format!(
                "refractive index must be finite and >= 1, got {index}"
            )));
        }
        Ok(Self {
            mu_a,
            mu_s_prime,
            index,
        })
    }

    /// Transport extinction coefficient `μ_a + μ_s'` (m^-1).
    ///
    /// Terms: PH-08-081
    pub fn transport_coefficient(&self) -> f64 {
        self.mu_a + self.mu_s_prime
    }

    /// Diffusion coefficient `D = 1 / (3 (μ_a + μ_s'))` (m).
    ///
    /// Terms: PH-08-081
    pub fn diffusion_coefficient(&self) -> f64 {
        1.0 / (3.0 * self.transport_coefficient())
    }

    /// Normal-incidence Fresnel entry reflectance `R_0 = ((n − 1)/(n + 1))²`.
    ///
    /// Terms: PH-08-081
    pub fn entry_reflectance(&self) -> f64 {
        let r = (self.index - 1.0) / (self.index + 1.0);
        r * r
    }

    /// Diffuse internal Fresnel reflectance averaged over the incident hemisphere,
    /// `F_DR = 2 ∫_0^{π/2} R(θ) sinθ cosθ dθ`, by 256-point midpoint quadrature.
    ///
    /// Terms: PH-08-081
    pub fn diffuse_fresnel_reflectance(&self) -> f64 {
        if self.index <= 1.0 {
            return 0.0;
        }
        let n_steps = 256usize;
        let dtheta = std::f64::consts::FRAC_PI_2 / n_steps as f64;
        let inside = ComplexIor::real(self.index);
        let outside = ComplexIor::real(1.0);
        let mut sum = 0.0;
        for k in 0..n_steps {
            let theta = (k as f64 + 0.5) * dtheta;
            let r = energy(inside, outside, theta).reflectance();
            sum += r * theta.sin() * theta.cos() * dtheta;
        }
        2.0 * sum
    }

    /// Extrapolation factor `A = (1 + F_DR) / (1 − F_DR)`.
    ///
    /// Terms: PH-08-081
    pub fn extrapolation_factor(&self) -> f64 {
        let f = self.diffuse_fresnel_reflectance();
        (1.0 + f) / (1.0 - f)
    }

    /// Extrapolated boundary distance `z_b = 2 A D` (m).
    ///
    /// Terms: PH-08-081
    pub fn extrapolated_distance(&self) -> f64 {
        2.0 * self.extrapolation_factor() * self.diffusion_coefficient()
    }

    /// Source depth `z_r = 1 / (μ_a + μ_s')` (m).
    ///
    /// Terms: PH-08-081
    pub fn source_depth(&self) -> f64 {
        1.0 / self.transport_coefficient()
    }

    /// Decay constant `k = sqrt(3 μ_a (μ_a + μ_s'))` (m^-1).
    ///
    /// Terms: PH-08-081
    pub fn decay_constant(&self) -> f64 {
        (3.0 * self.mu_a * self.transport_coefficient()).sqrt()
    }

    /// Dipole diffuse reflectance per unit incident flux and unit area (m^-2) at surface
    /// distance `r` (m) from the point of incidence.
    ///
    /// Terms: PH-08-081
    pub fn dipole_profile(&self, r: f64) -> f64 {
        let zr = self.source_depth();
        let zv = zr + 2.0 * self.extrapolated_distance();
        let k = self.decay_constant();
        let term = |z: f64, d: f64| {
            let kd = k * d;
            z * (kd + 1.0) * (-kd).exp() / (d * d * d)
        };
        let dr = (r * r + zr * zr).sqrt();
        let dv = (r * r + zv * zv).sqrt();
        let rr = self.entry_reflectance();
        (1.0 - rr) * (term(zr, dr) + term(zv, dv)) / (4.0 * std::f64::consts::PI)
    }

    /// Closed-form integral of `2π r Rd(r)` over the surface:
    /// `(1 − R_0) (e^{−k z_r} + e^{−k z_v}) / 2`. It is the total diffuse reflectance
    /// predicted by the dipole.
    ///
    /// Terms: PH-08-081
    pub fn analytic_total_reflectance(&self) -> f64 {
        let zr = self.source_depth();
        let zv = zr + 2.0 * self.extrapolated_distance();
        let k = self.decay_constant();
        (1.0 - self.entry_reflectance()) * ((-k * zr).exp() + (-k * zv).exp()) / 2.0
    }
}

/// Options of the Monte Carlo random walk.
///
/// Terms: PH-08-081
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonteCarloOptions {
    /// Number of incident photons (all taken to enter the medium; entry Fresnel loss is
    /// applied as the weight `1 − R_0`).
    pub photons: usize,
    /// Seed of the counter-based `echo_core::rng::Rng`.
    pub seed: u64,
    /// Maximum scattering/reflection steps per photon before it is treated as lost.
    pub max_steps: usize,
}

/// Radial reflectance histogram from a Monte Carlo walk.
///
/// Terms: PH-08-081
#[derive(Debug, Clone, PartialEq)]
pub struct MonteCarloResult {
    /// Annulus edges in metres, strictly increasing.
    pub edges: Vec<f64>,
    /// Fraction of incident flux leaving diffusely in each annulus `[edges[k], edges[k+1])`.
    pub bin_fractions: Vec<f64>,
    /// Total diffuse reflectance (all bins plus exits outside the last edge).
    pub total_reflectance: f64,
    /// Photons that did not finish within `max_steps` (treated as absorbed/lost).
    pub unfinished: usize,
}

fn fresnel_internal(index: f64, cos_i: f64) -> f64 {
    if index <= 1.0 {
        return 0.0;
    }
    let theta_i = cos_i.clamp(0.0, 1.0).acos();
    energy(ComplexIor::real(index), ComplexIor::real(1.0), theta_i).reflectance()
}

fn orthonormal_basis(w: Vec3<f64>) -> (Vec3<f64>, Vec3<f64>) {
    let sign = if w.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + w.z);
    let b = w.x * w.y * a;
    (
        Vec3::new(1.0 + sign * w.x * w.x * a, sign * b, -sign * w.x),
        Vec3::new(b, sign + w.y * w.y * a, -w.y),
    )
}

/// Runs a direct Monte Carlo random walk of normally incident light in a semi-infinite
/// medium and returns the diffuse exit distribution in radial annuli.
///
/// `edges` are the annulus boundaries in metres (increasing, `edges[0] >= 0`). The direction
/// samples are isotropic after each scattering (transport approximation). All random numbers
/// come from `echo_core::rng::Rng` keyed by the photon and step indices, so the result does
/// not depend on threads or execution order.
///
/// Terms: PH-08-081
pub fn transport_monte_carlo(
    medium: &DiffusionMedium,
    edges: &[f64],
    options: &MonteCarloOptions,
) -> Result<MonteCarloResult, AppearanceError> {
    if edges.len() < 2 || edges.iter().any(|e| !e.is_finite()) {
        return Err(AppearanceError::new(
            "need at least two finite annulus edges",
        ));
    }
    if edges.windows(2).any(|w| w[1] <= w[0]) || edges[0] < 0.0 {
        return Err(AppearanceError::new(
            "annulus edges must be increasing and non-negative",
        ));
    }
    if options.photons == 0 || options.max_steps == 0 {
        return Err(AppearanceError::new(
            "photons and max_steps must be positive",
        ));
    }
    let sigma_t = medium.transport_coefficient();
    let albedo = medium.mu_a / sigma_t;
    let transmittance = 1.0 - medium.entry_reflectance();
    let rng = Rng::new(options.seed, 0x081);
    let mut counts = vec![0usize; edges.len() - 1];
    let mut escaped = 0usize;
    let mut unfinished = 0usize;

    for photon in 0..options.photons {
        let photon_id = photon as u32;
        let mut pos = Vec3::new(0.0, 0.0, 0.0);
        let mut dir = Vec3::new(0.0, 0.0, 1.0);
        let mut escaped_this = false;
        let mut absorbed = false;
        for step in 0..options.max_steps {
            let step_id = step as u32;
            let u = rng.uniform_f64(photon_id, step_id, 0);
            // `1 - u` is in (0, 1], so `ln` is finite.
            let distance = -(1.0 - u).ln() / sigma_t;
            if dir.z < 0.0 {
                let to_boundary = -pos.z / dir.z;
                if to_boundary < distance {
                    pos = Vec3::new(
                        pos.x + dir.x * to_boundary,
                        pos.y + dir.y * to_boundary,
                        0.0,
                    );
                    let r = fresnel_internal(medium.index, -dir.z);
                    if rng.uniform_f64(photon_id, step_id, 4) < r {
                        dir = Vec3::new(dir.x, dir.y, -dir.z);
                        continue;
                    }
                    let rho = (pos.x * pos.x + pos.y * pos.y).sqrt();
                    escaped += 1;
                    let bin = edges.partition_point(|&e| e <= rho).saturating_sub(1);
                    if bin < counts.len() && rho < *edges.last().unwrap_or(&f64::INFINITY) {
                        counts[bin] += 1;
                    }
                    escaped_this = true;
                    break;
                }
            }
            pos = Vec3::new(
                pos.x + dir.x * distance,
                pos.y + dir.y * distance,
                pos.z + dir.z * distance,
            );
            if rng.uniform_f64(photon_id, step_id, 1) < albedo {
                absorbed = true;
                break;
            }
            // Isotropic scattering around `dir`.
            let cos_t = 1.0 - 2.0 * rng.uniform_f64(photon_id, step_id, 2);
            let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
            let phi = std::f64::consts::TAU * rng.uniform_f64(photon_id, step_id, 3);
            let (e1, e2) = orthonormal_basis(dir);
            let (sp, cp) = phi.sin_cos();
            let tangent = e1 * (sin_t * cp) + e2 * (sin_t * sp);
            dir = (dir * cos_t + tangent).normalized();
        }
        if !escaped_this && !absorbed {
            unfinished += 1;
        }
    }
    let inv = transmittance / options.photons as f64;
    Ok(MonteCarloResult {
        edges: edges.to_vec(),
        bin_fractions: counts.iter().map(|&c| c as f64 * inv).collect(),
        total_reflectance: escaped as f64 * inv,
        unfinished,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dipole_total_matches_closed_form_integral() {
        let m = DiffusionMedium::new(50.0, 1500.0, 1.0).unwrap();
        // Numerical integral of 2π r Rd(r) with substitution r = z_r sinh(t).
        let zr = m.source_depth();
        let k = m.decay_constant();
        let t_max = 20.0;
        let n = 20000;
        let dt = t_max / n as f64;
        let mut sum = 0.0;
        for i in 0..n {
            let t = (i as f64 + 0.5) * dt;
            let r = zr * t.sinh();
            let dr_dt = zr * t.cosh();
            sum += 2.0 * std::f64::consts::PI * r * m.dipole_profile(r) * dr_dt * dt;
        }
        let analytic = m.analytic_total_reflectance();
        assert!((sum - analytic).abs() < 1e-6, "{sum} vs {analytic}");
        let _ = k;
    }
}
