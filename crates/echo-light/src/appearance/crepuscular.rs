//! Crepuscular rays: single scattering of collimated sunlight in a uniform planar slab of
//! participating medium, with an optional geometric shadow function (clouds or terrain) along
//! the sun direction.
//!
//! The model is the T1 single-scattering form of Chandrasekhar's radiative transfer equation
//! (Chandrasekhar, *Radiative Transfer*, 1960; 未照合 for the printed edition):
//! `L(x, ω) = ∫ σ_s p(s·ω) E_sun T_view(s) T_sun(s) ds`, where `T_view` and `T_sun` are
//! Beer–Lambert transmittances along the observer and sun paths inside the slab. The phase
//! function is normalized over the sphere and may be the Mie phase function of a sphere with
//! a given radius and real refractive index.
//!
//! Terms: PH-08-111

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::units::Length;
use echo_optmat::fresnel::ComplexIor;
use echo_optmat::mie::{amplitudes, coefficients, relative_index, size_parameter};

use super::{AppearanceError, finite_nonnegative, finite_positive};

/// Tabulated Mie phase function `p(μ)` in sr^-1 over `μ = cos θ` from `-1` to `1`.
///
/// `p(μ)` is normalized so that `2π ∫_{-1}^{1} p(μ) dμ = 1`. It is built from the exact Mie
/// amplitudes `S1, S2` of `echo_optmat::mie`: `p(μ) = M11(μ) / (2π ∫ M11 dμ)` with
/// `M11 = (|S1|² + |S2|²) / 2` (Bohren & Huffman, *Absorption and Scattering of Light by
/// Small Particles*, 1983; 未照合 for the printed form).
///
/// Terms: PH-08-111
#[derive(Debug, Clone, PartialEq)]
pub struct MiePhase {
    mus: Vec<f64>,
    values: Vec<f64>,
}

impl MiePhase {
    /// Builds the phase table for a sphere of radius `radius_m` (m), real refractive index
    /// `index` in air, at wavelength `lambda_m` (m), on `intervals + 1` uniform `μ` nodes.
    ///
    /// Terms: PH-08-111
    pub fn new(
        radius_m: f64,
        lambda_m: f64,
        index: f64,
        intervals: usize,
    ) -> Result<Self, AppearanceError> {
        finite_positive("aerosol radius", radius_m)?;
        finite_positive("wavelength", lambda_m)?;
        if !(index.is_finite() && index > 0.0) {
            return Err(AppearanceError::new(
                "aerosol index must be finite and positive",
            ));
        }
        if intervals < 2 {
            return Err(AppearanceError::new(
                "Mie phase table needs at least two intervals",
            ));
        }
        let x = size_parameter(Length::new(radius_m), Length::new(lambda_m), 1.0);
        let m = relative_index(ComplexIor::real(index), 1.0)
            .map_err(|e| AppearanceError::new(format!("Mie index: {e:?}")))?;
        let coef =
            coefficients(x, m).map_err(|e| AppearanceError::new(format!("Mie series: {e:?}")))?;
        let n = intervals + 1;
        let mus: Vec<f64> = (0..n)
            .map(|k| -1.0 + 2.0 * k as f64 / intervals as f64)
            .collect();
        let raw: Vec<f64> = mus
            .iter()
            .map(|&mu| {
                let (s1, s2) = amplitudes(&coef, mu);
                0.5 * (s1.norm_sqr() + s2.norm_sqr())
            })
            .collect();
        // Simpson integration of the raw phase over [-1, 1].
        let mut integral = 0.0;
        let h = 2.0 / intervals as f64;
        for (k, value) in raw.iter().enumerate() {
            let weight = if k == 0 || k == intervals {
                1.0
            } else if k % 2 == 1 {
                4.0
            } else {
                2.0
            };
            integral += weight * value;
        }
        integral *= h / 3.0;
        if !(integral.is_finite() && integral > 0.0) {
            return Err(AppearanceError::new("Mie phase normalization failed"));
        }
        let norm = 2.0 * PI * integral;
        let values = raw.into_iter().map(|v| v / norm).collect();
        Ok(Self { mus, values })
    }

    /// Evaluates `p(μ)` (sr^-1) by linear interpolation between the tabulated nodes;
    /// `μ` outside `[-1, 1]` is clamped.
    ///
    /// Terms: PH-08-111
    pub fn value(&self, mu: f64) -> f64 {
        let n = self.mus.len();
        if mu <= self.mus[0] {
            return self.values[0];
        }
        if mu >= self.mus[n - 1] {
            return self.values[n - 1];
        }
        let intervals = n - 1;
        let t = (mu + 1.0) * 0.5 * intervals as f64;
        let i = (t.floor() as usize).min(intervals - 1);
        let f = t - i as f64;
        self.values[i] * (1.0 - f) + self.values[i + 1] * f
    }

    /// Integral of `p` over the unit sphere, `2π ∫_{-1}^{1} p(μ) dμ`, computed by midpoint
    /// quadrature on `samples` bins. It should be 1 for any normalized phase function.
    ///
    /// Terms: PH-08-111
    pub fn integral_over_sphere(&self, samples: usize) -> f64 {
        if samples == 0 {
            return 0.0;
        }
        let mut sum = 0.0;
        let dmu = 2.0 / samples as f64;
        for k in 0..samples {
            let mu = -1.0 + (k as f64 + 0.5) * dmu;
            sum += self.value(mu);
        }
        2.0 * PI * sum * dmu
    }
}

/// Uniform planar slab of participating medium between altitudes `z0_m` and `z1_m` (m),
/// with absorption coefficient `sigma_a` (m^-1) and scattering coefficient `sigma_s` (m^-1).
///
/// Terms: PH-08-111
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlabMedium {
    /// Lower boundary (m).
    pub z0: f64,
    /// Upper boundary (m), greater than `z0`.
    pub z1: f64,
    /// Scattering coefficient `σ_s` (m^-1).
    pub sigma_s: f64,
    /// Absorption coefficient `σ_a` (m^-1).
    pub sigma_a: f64,
}

impl SlabMedium {
    /// Validates the slab.
    ///
    /// Terms: PH-08-111
    pub fn new(z0: f64, z1: f64, sigma_s: f64, sigma_a: f64) -> Result<Self, AppearanceError> {
        if !(z0.is_finite() && z1.is_finite() && z1 > z0) {
            return Err(AppearanceError::new("slab needs finite z0 < z1"));
        }
        finite_nonnegative("scattering coefficient", sigma_s)?;
        finite_nonnegative("absorption coefficient", sigma_a)?;
        Ok(Self {
            z0,
            z1,
            sigma_s,
            sigma_a,
        })
    }

    /// Extinction coefficient `σ_t = σ_a + σ_s` (m^-1).
    ///
    /// Terms: PH-08-111
    pub fn extinction(&self) -> f64 {
        self.sigma_a + self.sigma_s
    }
}

/// Single-scattering radiance per unit normal solar irradiance along a camera ray.
///
/// `origin` is the observer position (m), `dir` the unit view direction into the scene (from
/// the observer), `sun_dir` the unit direction from a scattering point towards the Sun.
/// `phase` is the phase function in sr^-1 evaluated at `sun_dir · dir` (scattering angle between
/// incoming propagation `−sun_dir` and outgoing `−dir`). `shadow(point, sun_dir)` returns the
/// cloud/terrain shadow transmittance in `[0, 1]` along the Sun direction (1 = unblocked).
/// `steps` is the number of midpoint samples along the part of the ray inside the slab. The
/// result is in the same units as `E_sun` divided by sr (radiance per unit solar irradiance),
/// and is multiplied by the solar spectral irradiance by the caller.
///
/// Terms: PH-08-111
pub fn single_scatter_radiance(
    origin: Vec3<f64>,
    dir: Vec3<f64>,
    medium: &SlabMedium,
    sun_dir: Vec3<f64>,
    steps: usize,
    phase: impl Fn(f64) -> f64,
    shadow: impl Fn(Vec3<f64>, Vec3<f64>) -> f64,
) -> Result<f64, AppearanceError> {
    if steps == 0 {
        return Err(AppearanceError::new("steps must be positive"));
    }
    if dir.norm() <= 0.0
        || sun_dir.norm() <= 0.0
        || !origin.x.is_finite()
        || !origin.y.is_finite()
        || !origin.z.is_finite()
    {
        return Err(AppearanceError::new("dir and sun_dir must be non-zero"));
    }
    let d = dir.normalized();
    let s = sun_dir.normalized();
    if d.z.abs() < 1e-15 {
        // Horizontal ray inside or outside the slab has no intersection interval of positive
        // length in a slab bounded by z planes.
        return Ok(0.0);
    }
    let t_a = (medium.z0 - origin.z) / d.z;
    let t_b = (medium.z1 - origin.z) / d.z;
    let t_low = t_a.min(t_b);
    let t_high = t_a.max(t_b);
    let t_enter = t_low.max(0.0);
    let t_exit = t_high;
    if t_exit <= t_enter {
        return Ok(0.0);
    }
    let sigma_t = medium.extinction();
    if s.z.abs() < 1e-15 {
        return Err(AppearanceError::new(
            "sun_dir must have a non-zero z component for a planar slab",
        ));
    }
    let dt = (t_exit - t_enter) / steps as f64;
    let mut sum = 0.0;
    for k in 0..steps {
        let t = t_enter + (k as f64 + 0.5) * dt;
        let x = origin + d * t;
        let view_path = t - t_enter;
        let sun_path = if s.z > 0.0 {
            (medium.z1 - x.z) / s.z
        } else {
            (x.z - medium.z0) / (-s.z)
        };
        let attenuation = (-sigma_t * (view_path + sun_path.max(0.0))).exp();
        let sh = shadow(x, s);
        let p = phase(s.dot(d).clamp(-1.0, 1.0));
        sum += p * attenuation * sh;
    }
    Ok(medium.sigma_s * sum * dt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mie_phase_is_normalized() {
        let phase = MiePhase::new(0.2e-6, 550e-9, 1.5, 128).unwrap();
        let integral = phase.integral_over_sphere(4096);
        assert!((integral - 1.0).abs() < 1e-3, "integral = {integral}");
    }

    #[test]
    fn vertical_slab_matches_analytic() {
        let medium = SlabMedium::new(10.0, 20.0, 0.1, 0.02).unwrap();
        let h = medium.z1 - medium.z0;
        let s = Vec3::new(0.0, 0.0, 1.0);
        let value = single_scatter_radiance(
            Vec3::new(0.0, 0.0, 0.0),
            s,
            &medium,
            s,
            2048,
            |_| 1.0 / (4.0 * PI),
            |_, _| 1.0,
        )
        .unwrap();
        let expected = medium.sigma_s * (1.0 / (4.0 * PI)) * h * (-medium.extinction() * h).exp();
        assert!(
            (value - expected).abs() / expected < 1e-6,
            "{value} vs {expected}"
        );
    }
}
