//! Isotropic GGX (Trowbridge–Reitz) microfacet BSDF with height-correlated Smith masking.
//!
//! 担当分野: §8 光学（材料側）、微小面 BSDF（`docs/02_light_transport_and_observer.md` §3.1）。
//!
//! Conventions:
//! - All directions are in the local shading frame with the macro normal `n = +z`.
//!   Directions are unit vectors, `wo` (outgoing, towards the viewer) and `wi`
//!   (incoming, towards the light) both lie in the upper hemisphere `z > 0` for a
//!   reflecting BSDF; any other configuration evaluates to zero.
//! - The roughness `alpha` is the GGX width parameter `alpha = roughness^2` in the
//!   convention of Walter et al. 2007 (dimensionless, `alpha > 0`).
//! - Normal distribution: D(m) = alpha^2 / (pi (cos^2 θ_m (alpha^2 - 1) + 1)^2)
//!   (Walter et al. 2007, Eq. 33; Trowbridge & Reitz 1975).
//! - Masking: Smith's Lambda(w) = (sqrt(1 + alpha^2 tan^2 θ_w) - 1) / 2 (Heitz 2014,
//!   "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs"),
//!   G1 = 1 / (1 + Lambda), and the height-correlated G2 = 1 / (1 + Lambda_o + Lambda_i).
//! - Visible-normal sampling follows Heitz 2018, "Sampling the GGX Distribution of
//!   Visible Normals" (Algorithm 2, the stretch-project-unstretch method).
//! - The reflection BRDF is f = D G2 F / (4 |wi·n| |wo·n|), with the Fresnel term
//!   `F(cosθ)` supplied by the caller. The argument is `|wo·h|` where h is the half
//!   vector. The Fresnel module (T-0015) plugs in here later.
//!
//! Terms: PH-08-084, PH-08-006

use core::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;

/// Importance sample of the reflection lobe.
///
/// Terms: PH-08-006
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// Sampled incoming direction (unit, upper hemisphere).
    pub wi: Vec3<f64>,
    /// Solid-angle density of `wi` with respect to the sampling strategy
    /// (visible-normal sampling, `D_wo(m) / (4 |wo·m|)`).
    pub pdf: f64,
}

/// Isotropic GGX distribution with a fixed roughness.
///
/// Terms: PH-08-084, PH-08-006
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ggx {
    alpha: f64,
}

impl Ggx {
    /// Creates the distribution. `alpha` is the dimensionless GGX width (`> 0`).
    ///
    /// # Panics
    /// Panics if `alpha` is not finite and strictly positive.
    ///
    /// Terms: PH-08-084
    #[inline]
    pub fn new(alpha: f64) -> Self {
        assert!(
            alpha.is_finite() && alpha > 0.0,
            "GGX alpha must be finite and > 0, got {alpha}"
        );
        Self { alpha }
    }

    /// The width parameter `alpha`.
    ///
    /// Terms: PH-08-084
    #[inline]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Normal distribution D(m) for a unit microfacet normal `m`.
    /// Returns zero below the horizon.
    ///
    /// Terms: PH-08-084
    #[inline]
    pub fn d(&self, m: Vec3<f64>) -> f64 {
        let c = m.z;
        if c <= 0.0 {
            return 0.0;
        }
        let a2 = self.alpha * self.alpha;
        let denom = c * c * (a2 - 1.0) + 1.0;
        a2 / (PI * denom * denom)
    }

    /// Smith auxiliary function Lambda(w) for a unit direction `w`.
    /// Returns `+inf` at the horizon, where the masking becomes total.
    ///
    /// Terms: PH-08-084
    #[inline]
    pub fn lambda(&self, w: Vec3<f64>) -> f64 {
        let c2 = w.z * w.z;
        if c2 <= 0.0 {
            return f64::INFINITY;
        }
        let tan2 = (1.0 - c2) / c2;
        0.5 * ((1.0 + self.alpha * self.alpha * tan2).sqrt() - 1.0)
    }

    /// Smith single-direction masking G1(w) = 1 / (1 + Lambda(w)).
    ///
    /// Terms: PH-08-084
    #[inline]
    pub fn g1(&self, w: Vec3<f64>) -> f64 {
        1.0 / (1.0 + self.lambda(w))
    }

    /// Height-correlated Smith masking-shadowing G2(wo, wi) = 1 / (1 + Lambda_o + Lambda_i).
    ///
    /// Terms: PH-08-084
    #[inline]
    pub fn g2(&self, wo: Vec3<f64>, wi: Vec3<f64>) -> f64 {
        1.0 / (1.0 + self.lambda(wo) + self.lambda(wi))
    }

    /// Density of visible normals D_wo(m) = G1(wo) max(0, wo·m) D(m) / |wo·n|
    /// (Heitz 2014, Eq. 2). Integrates to one over the upper hemisphere of `m`.
    ///
    /// Terms: PH-08-084
    #[inline]
    pub fn visible_normal_pdf(&self, wo: Vec3<f64>, m: Vec3<f64>) -> f64 {
        if wo.z <= 0.0 {
            return 0.0;
        }
        let cos_om = wo.dot(m).max(0.0);
        self.g1(wo) * cos_om * self.d(m) / wo.z
    }

    /// Samples a visible microfacet normal for `wo` from two uniforms in `[0, 1)`
    /// (Heitz 2018, Algorithm 2). Returns `None` if `wo.z <= 0`.
    ///
    /// Terms: PH-08-084
    pub fn sample_visible_normal(&self, wo: Vec3<f64>, u1: f64, u2: f64) -> Option<Vec3<f64>> {
        if wo.z <= 0.0 {
            return None;
        }
        // Stretch wo into the GGX configuration space.
        let vh = Vec3::new(self.alpha * wo.x, self.alpha * wo.y, wo.z).normalized();
        // Orthonormal basis around vh.
        let lensq = vh.x * vh.x + vh.y * vh.y;
        let t1 = if lensq > 0.0 {
            Vec3::new(-vh.y, vh.x, 0.0) * (1.0 / lensq.sqrt())
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let t2 = vh.cross(t1);
        // Uniform point on the projected disk, warped to the visible hemisphere.
        let r = u1.sqrt();
        let phi = 2.0 * PI * u2;
        let px = r * phi.cos();
        let mut py = r * phi.sin();
        let s = 0.5 * (1.0 + vh.z);
        py = (1.0 - s) * (1.0 - px * px).max(0.0).sqrt() + s * py;
        let pz = (1.0 - px * px - py * py).max(0.0).sqrt();
        let nh = t1 * px + t2 * py + vh * pz;
        // Unstretch back to the original configuration.
        Some(Vec3::new(self.alpha * nh.x, self.alpha * nh.y, nh.z.max(0.0)).normalized())
    }

    /// Samples an outgoing-to-incoming reflection direction for `wo` from two uniforms.
    /// Returns `None` if `wo.z <= 0` or the reflected direction falls below the horizon.
    ///
    /// Terms: PH-08-006, PH-08-084
    pub fn sample_reflection_uv(&self, wo: Vec3<f64>, u1: f64, u2: f64) -> Option<Sample> {
        let m = self.sample_visible_normal(wo, u1, u2)?;
        let cos_om = wo.dot(m);
        if cos_om <= 0.0 {
            return None;
        }
        let wi = m * (2.0 * cos_om) - wo;
        if wi.z <= 0.0 {
            return None;
        }
        Some(Sample {
            wi,
            pdf: self.visible_normal_pdf(wo, m) / (4.0 * cos_om),
        })
    }

    /// Samples a reflection direction with the counter-based generator. Uses the
    /// dimensions `dimension` and `dimension + 1` at `(pixel, sample_index)`.
    ///
    /// Terms: PH-08-006, PH-08-084
    pub fn sample_reflection(
        &self,
        wo: Vec3<f64>,
        rng: &Rng,
        pixel: u32,
        sample_index: u32,
        dimension: u32,
    ) -> Option<Sample> {
        let u1 = rng.uniform_f64(pixel, sample_index, dimension);
        let u2 = rng.uniform_f64(pixel, sample_index, dimension + 1);
        self.sample_reflection_uv(wo, u1, u2)
    }

    /// Density of `wi` under [`Ggx::sample_reflection_uv`] for a given `wo`:
    /// D_wo(m) / (4 |wo·m|) with `m` the half vector. Returns zero outside the
    /// reflecting configuration.
    ///
    /// Terms: PH-08-006
    #[inline]
    pub fn reflection_pdf(&self, wo: Vec3<f64>, wi: Vec3<f64>) -> f64 {
        if wo.z <= 0.0 || wi.z <= 0.0 {
            return 0.0;
        }
        let h = half_vector(wo, wi);
        let cos_oh = wo.dot(h).abs();
        if cos_oh <= 0.0 {
            return 0.0;
        }
        self.visible_normal_pdf(wo, h) / (4.0 * cos_oh)
    }

    /// Reflection BRDF f(wi, wo) = D G2 F / (4 |wi·n| |wo·n|).
    ///
    /// `fresnel` maps `cos θ` (the cosine between the half vector and `wo`,
    /// taken as an absolute value) to the reflectance `F`. Pass `|_| 1.0` for a
    /// white furnace test. Returns zero unless both directions are in the upper hemisphere.
    ///
    /// Terms: PH-08-006, PH-08-084
    #[inline]
    pub fn brdf<F: Fn(f64) -> f64>(&self, wi: Vec3<f64>, wo: Vec3<f64>, fresnel: F) -> f64 {
        if wi.z <= 0.0 || wo.z <= 0.0 {
            return 0.0;
        }
        let h = half_vector(wo, wi);
        let cos_oh = wo.dot(h).abs();
        self.d(h) * self.g2(wo, wi) * fresnel(cos_oh) / (4.0 * wi.z * wo.z)
    }
}

/// Unit half vector between two directions. Assumes `wi + wo` is non-zero.
fn half_vector(wo: Vec3<f64>, wi: Vec3<f64>) -> Vec3<f64> {
    (wo + wi).normalized()
}
