//! Solar disk as a directional light source for next-event estimation (NEE).
//!
//! The disk is the spherical cap of half-angle `alpha` around `direction` (unit vector from
//! the scene towards the Sun). Its spectral radiance is
//! [`SunModel::disk_spectral_radiance`], evaluated at the wavelength of each hero sample and
//! at the limb cosine `mu` of the photospheric point seen along the direction. For a direction
//! at angle `theta` from the disk centre, `mu = sqrt(1 - sin²θ / sin²α)` (the limb is at `θ = α`).
//!
//! Sampling is uniform on the disk in the tangent plane at unit distance from the scene. A point
//! at tangent radius `r` gives a direction at `cos θ = (1 + r²)^(-1/2)`, and the solid-angle
//! density is `pdf(ω) = 1 / (π tan²α cos³θ)`, which integrates to one over the cap.
//!
//! The solar disk is a distant source: the angular radius is `asin(R / d)` (see
//! [`angular_radius`]), and the Sun's nominal radius and temperature come from
//! `params/astro/sun.toml`.
//!
//! Terms: PH-08-087, PH-08-059, PH-08-058

use std::f64::consts::{FRAC_PI_2, PI};

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;

/// Angular radius `asin(R / d)` of a sphere of radius `radius` seen from distance `distance`.
///
/// With the nominal solar radius and 1 au this is about 4.65e-3 rad (0.266°).
///
/// Terms: PH-08-059
pub fn angular_radius(radius: Length, distance: Length) -> f64 {
    let ratio = radius.value() / distance.value();
    assert!(
        (0.0..1.0).contains(&ratio),
        "radius / distance must be in [0, 1)"
    );
    ratio.asin()
}

/// A direction sampled from the solar disk and its solid-angle density.
///
/// Terms: PH-08-087
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunSample {
    /// Unit direction from the scene towards the sampled point of the disk.
    pub dir: Vec3<f64>,
    /// Solid-angle density of `dir` (sr⁻¹).
    pub pdf: f64,
}

/// The solar disk as a directional light: direction, angular radius and spectral model.
///
/// Terms: PH-08-087, PH-08-059
#[derive(Debug, Clone, PartialEq)]
pub struct SunDisk {
    model: SunModel,
    constants: PlanckConstants,
    direction: Vec3<f64>,
    half_angle: f64,
    cos_half: f64,
    sin_half_sq: f64,
    /// `1 / (π tan²α)`, the reciprocal of the cap area in the tangent plane.
    inv_cap_area: f64,
    tangent: Vec3<f64>,
    bitangent: Vec3<f64>,
    /// Uniform spectral transmittance over the disk (`None`: 1 everywhere, the default).
    transmittance: Option<Spectrum>,
}

impl SunDisk {
    /// Solar disk in direction `direction` (normalized here) with angular radius `half_angle`
    /// (radians, `0 < half_angle < π/2`).
    ///
    /// Terms: PH-08-087
    pub fn new(
        model: SunModel,
        constants: PlanckConstants,
        direction: Vec3<f64>,
        half_angle: f64,
    ) -> Self {
        assert!(
            half_angle > 0.0 && half_angle < FRAC_PI_2,
            "sun angular radius must be in (0, pi/2)"
        );
        let direction = direction.normalized();
        let (tangent, bitangent) = orthonormal_basis(direction);
        let tan_half = half_angle.tan();
        Self {
            model,
            constants,
            direction,
            half_angle,
            cos_half: half_angle.cos(),
            sin_half_sq: half_angle.sin() * half_angle.sin(),
            inv_cap_area: 1.0 / (PI * tan_half * tan_half),
            tangent,
            bitangent,
            transmittance: None,
        }
    }

    /// Transmittance of the air in front of the disk, if there is any.
    ///
    /// Terms: PH-08-027
    pub fn transmittance(&self) -> Option<&Spectrum> {
        self.transmittance.as_ref()
    }

    /// Multiplies the disk's spectral radiance by a uniform spectral transmittance `t(λ)` in
    /// `[0, 1]`. Every estimator sees the disk through [`Self::radiance`], so next-event
    /// estimation, BSDF sampling and the light tracer all scale by the same factor.
    ///
    /// # Panics
    /// Panics if a control point of `transmittance` lies outside `[0, 1]`.
    ///
    /// Terms: PH-08-087
    pub fn with_transmittance(mut self, transmittance: Spectrum) -> Self {
        assert!(
            transmittance
                .points()
                .all(|(_, t)| (0.0..=1.0).contains(&t)),
            "sun transmittance must lie in [0, 1]"
        );
        self.transmittance = Some(transmittance);
        self
    }

    /// Unit direction from the scene towards the disk centre.
    ///
    /// Terms: PH-08-087
    pub fn direction(&self) -> Vec3<f64> {
        self.direction
    }

    /// Angular radius in radians.
    ///
    /// Terms: PH-08-087
    pub fn half_angle(&self) -> f64 {
        self.half_angle
    }

    /// Whether `dir` lies inside the solar cone.
    ///
    /// Terms: PH-08-087
    pub fn contains(&self, dir: Vec3<f64>) -> bool {
        dir.dot(self.direction) >= self.cos_half
    }

    /// Spectral radiance (W sr⁻¹ m⁻² m⁻¹) of the disk seen along `dir` at wavelength `lambda`.
    ///
    /// Zero outside the cone.
    ///
    /// Terms: PH-08-058, PH-08-059
    pub fn radiance(&self, lambda: Length, dir: Vec3<f64>) -> SpectralRadiance {
        if !self.contains(dir) {
            return SpectralRadiance::new(0.0);
        }
        let sin2 = dir.cross(self.direction).norm_sq();
        let mu = (1.0 - sin2 / self.sin_half_sq).max(0.0).sqrt();
        let radiance = self
            .model
            .disk_spectral_radiance(&self.constants, lambda, mu);
        match &self.transmittance {
            None => radiance,
            Some(t) => radiance * t.eval(lambda),
        }
    }

    /// Solid-angle density of sampling `dir` with [`Self::sample_direction`].
    ///
    /// Zero outside the cone.
    ///
    /// Terms: PH-08-087
    pub fn solid_angle_pdf(&self, dir: Vec3<f64>) -> f64 {
        if !self.contains(dir) {
            return 0.0;
        }
        let cos_theta = dir.dot(self.direction);
        self.inv_cap_area / (cos_theta * cos_theta * cos_theta)
    }

    /// Uniform sample on the disk in the tangent plane, mapped to a direction.
    ///
    /// `u1` and `u2` are uniform in `[0, 1)`.
    ///
    /// Terms: PH-08-087
    pub fn sample_direction(&self, u1: f64, u2: f64) -> SunSample {
        let r = self.half_angle.tan() * u1.sqrt();
        let phi = 2.0 * PI * u2;
        let point =
            self.direction + self.tangent * (r * phi.cos()) + self.bitangent * (r * phi.sin());
        let dir = point.normalized();
        let cos_theta = dir.dot(self.direction);
        SunSample {
            dir,
            pdf: self.inv_cap_area / (cos_theta * cos_theta * cos_theta),
        }
    }
}

/// Orthonormal basis `(t, b)` completing the unit vector `n` (Duff et al. 2017).
fn orthonormal_basis(n: Vec3<f64>) -> (Vec3<f64>, Vec3<f64>) {
    let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let t = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    let bt = Vec3::new(b, sign + n.y * n.y * a, -n.y);
    (t, bt)
}
