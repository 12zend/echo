//! Henyey–Greenstein phase function and its sampling.
//!
//! For a scattering angle θ between the old and new propagation directions,
//! `p(cos θ) = (1 − g²) / (4π (1 + g² − 2g cos θ)^{3/2})` per steradian, with
//! asymmetry `g ∈ (−1, 1)`. `g > 0` is forward scattering: the mean of `cos θ`
//! over the distribution is exactly `g`.
//!
//! Sampling inverts the CDF in `μ = cos θ`:
//! `μ = (1 + g² − S²) / (2g)` with `S = (1 − g²) / (1 − g + 2g u)`.
//!
//! Terms: PH-08-022

use echo_core::math::Vec3;

use super::MediumError;

/// Henyey–Greenstein phase function with asymmetry parameter `g`.
///
/// Terms: PH-08-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HenyeyGreenstein {
    g: f64,
}

impl HenyeyGreenstein {
    /// Creates the phase function. `g` must lie in the open interval `(−1, 1)`.
    ///
    /// Terms: PH-08-022
    pub fn new(g: f64) -> Result<Self, MediumError> {
        if g.is_finite() && g > -1.0 && g < 1.0 {
            Ok(Self { g })
        } else {
            Err(MediumError::InvalidAsymmetry(g))
        }
    }

    /// Asymmetry parameter.
    pub fn g(&self) -> f64 {
        self.g
    }

    /// Phase function value per steradian at `cos θ`.
    ///
    /// Terms: PH-08-022
    pub fn value(&self, cos_theta: f64) -> f64 {
        let g = self.g;
        let denom = 1.0 + g * g - 2.0 * g * cos_theta;
        (1.0 - g * g) / (4.0 * std::f64::consts::PI * denom * denom.sqrt())
    }

    /// Samples `cos θ` from a uniform `u` in `[0, 1)`.
    ///
    /// Terms: PH-08-022
    pub fn sample_cos_theta(&self, u: f64) -> f64 {
        let g = self.g;
        if g.abs() < 1e-3 {
            // Isotropic limit; the closed form below loses precision as g → 0.
            return 1.0 - 2.0 * u;
        }
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
        ((1.0 + g * g - s * s) / (2.0 * g)).clamp(-1.0, 1.0)
    }

    /// Samples a new propagation direction around the unit vector `incident`,
    /// using the uniform pair `(u1, u2)` in `[0, 1)²`. Returns the unit vector.
    ///
    /// Terms: PH-08-022
    pub fn sample_direction(&self, incident: Vec3<f64>, u1: f64, u2: f64) -> Vec3<f64> {
        let cos_theta = self.sample_cos_theta(u1);
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let phi = 2.0 * std::f64::consts::PI * u2;
        let (e1, e2) = orthonormal_basis(incident);
        let (sp, cp) = phi.sin_cos();
        let t = e1 * (sin_theta * cp) + e2 * (sin_theta * sp);
        incident * cos_theta + t
    }
}

/// Two unit vectors orthogonal to the unit vector `w` (Duff et al. 2017,
/// branchless construction).
fn orthonormal_basis(w: Vec3<f64>) -> (Vec3<f64>, Vec3<f64>) {
    let sign = if w.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + w.z);
    let b = w.x * w.y * a;
    let e1 = Vec3::new(1.0 + sign * w.x * w.x * a, sign * b, -sign * w.x);
    let e2 = Vec3::new(b, sign + w.y * w.y * a, -w.y);
    (e1, e2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basis_is_orthonormal() {
        let w = Vec3::new(0.3, -0.5, -0.8124038404635961).normalized();
        let (e1, e2) = orthonormal_basis(w);
        let tol = 1e-12;
        assert!((e1.norm() - 1.0).abs() < tol);
        assert!((e2.norm() - 1.0).abs() < tol);
        assert!(e1.dot(e2).abs() < tol);
        assert!(e1.dot(w).abs() < tol);
        assert!(e2.dot(w).abs() < tol);
    }
}
