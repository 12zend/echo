//! Single-wavelength BSDFs for the surface side of the optical bridge.
//!
//! 担当分野: §8 光学（材料側）、表面 BSDF（`docs/02_light_transport_and_observer.md` §3.1）。
//!
//! Conventions:
//! - Local shading frame with the macro normal `n = +z`. Both `wo` (towards the
//!   viewer) and `wi` (towards the light) point away from the surface, so a
//!   reflection has `wi.z > 0` together with `wo.z > 0`, and a transmission has
//!   opposite signs. All directions are unit vectors.
//! - `Bsdf::eval(wi, wo)` returns the BSDF value `f` (sr⁻¹). Delta lobes are not
//!   represented by `eval` and return zero.
//! - `Bsdf::sample` returns a [`BsdfSample`]. Its `value` is the dimensionless
//!   throughput weight `f(wi, wo) |cos θ_i| / pdf`, which is well defined also for
//!   delta lobes. Its `pdf` is the solid-angle density of `wi` including the
//!   probability of choosing the lobe; for delta lobes (`is_delta == true`) it is
//!   the discrete probability of that lobe and `Bsdf::pdf` returns zero.
//! - Dielectric transmission uses the radiance convention of Walter et al. 2007
//!   (Eq. 21) with the `eta_o^2` factor, where `eta_o` is the index on the side of
//!   `wo`. For a lossless interface the flux-normalized transmitted fraction is
//!   therefore `(eta_w / eta_o)^2` times the radiance weight, with `eta_w` the index
//!   on the side of `wi`. Veach 1997 §5.2 gives the reciprocity relation
//!   `f(wi,wo) / eta_o^2 = f(wo,wi) / eta_w^2` that this module satisfies.
//! - Dielectric and conductor Fresnel terms are unpolarized (average of s and p),
//!   computed by [`crate::fresnel::energy`].
//! - Sources: Walter et al. 2007 (rough refraction), Heitz 2018 (visible-normal
//!   sampling, through [`crate::microfacet::Ggx`]), Lambert's cosine law.
//! - `ThinFilmCoated` is a smooth delta interface whose reflectance and
//!   transmittance come from the multilayer stack of [`crate::thinfilm`], averaged
//!   over s and p (unpolarized approximation). Its `value`/`pdf` follow the
//!   `SmoothDielectric` convention. Its `Stack` uses `N = n - i k` as documented
//!   in `thinfilm`, so `Complex` values here are not the `n + i k` of `ComplexIor`.
//!
//! Terms: PH-08-005, PH-08-008, PH-08-011, PH-08-052, PH-08-083

pub mod multiscatter;

use core::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::units::Length;

use crate::fresnel::{ComplexIor, energy};
use crate::microfacet::Ggx;
use crate::thinfilm::{self, Complex, Layer, Polarization, Stack};

/// Importance sample of a BSDF.
///
/// Terms: PH-08-005
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BsdfSample {
    /// Sampled incoming direction (unit, pointing away from the surface).
    pub wi: Vec3<f64>,
    /// Throughput weight `f(wi, wo) |cos θ_i| / pdf` (dimensionless).
    pub value: f64,
    /// Solid-angle density of `wi` including the lobe selection probability, or the
    /// discrete probability of the lobe when `is_delta` is set.
    pub pdf: f64,
    /// Whether the sampled lobe is a Dirac delta.
    pub is_delta: bool,
}

/// Single-wavelength BSDF. Indices are dimensionless, roughness `alpha` is the GGX
/// width (`alpha = roughness^2`, Walter et al. 2007).
///
/// `Copy` is not derived because `ThinFilmCoated` owns its layer list.
///
/// Terms: PH-08-005, PH-08-008, PH-08-011, PH-08-052, PH-08-083
#[derive(Clone, Debug, PartialEq)]
pub enum Bsdf {
    /// Ideal diffuse reflector with albedo in `[0, 1]`.
    Lambert {
        /// Hemispherical albedo.
        albedo: f64,
    },
    /// Perfectly smooth conductor with complex index `n + ik`.
    SmoothConductor {
        /// Complex index of the conductor (the outside medium is vacuum/air, index 1).
        ior: ComplexIor,
    },
    /// Perfectly smooth dielectric interface. `eta_i` is the index above the surface
    /// (`z > 0`), `eta_t` the index below it.
    SmoothDielectric {
        /// Index on the `z > 0` side.
        eta_i: f64,
        /// Index on the `z < 0` side.
        eta_t: f64,
    },
    /// Rough (GGX) conductor reflector.
    RoughConductor {
        /// Complex index of the conductor (outside medium index 1).
        ior: ComplexIor,
        /// GGX width `alpha > 0`.
        alpha: f64,
    },
    /// Rough (GGX) dielectric interface with reflection and refraction
    /// (Walter et al. 2007).
    RoughDielectric {
        /// Index on the `z > 0` side.
        eta_i: f64,
        /// Index on the `z < 0` side.
        eta_t: f64,
        /// GGX width `alpha > 0`.
        alpha: f64,
    },
    /// Smooth interface coated by a planar thin-film stack (Macleod transfer matrix).
    /// It is a delta lobe like `SmoothDielectric`, with reflectance `R` and
    /// transmittance `T` from the stack.
    ///
    /// - `ambient` is the real index on the `z > 0` side. The stack is incident from
    ///   there, and `substrate` is on the `z < 0` side.
    /// - Seen from below (`wo.z < 0`) the stack is traversed in reverse.
    /// - An absorbing substrate (`k > 0`) transmits nothing. A viewer below an
    ///   absorbing substrate gets no sample.
    /// - `wavelength` is the vacuum wavelength at which the film phases are evaluated.
    ///
    /// Terms: PH-08-052
    ThinFilmCoated {
        /// Real index of the ambient medium (`z > 0` side).
        ambient: f64,
        /// Layers ordered from the ambient side.
        layers: Vec<Layer>,
        /// Substrate index in the `thinfilm` convention `N = n - i k`.
        substrate: Complex,
        /// Vacuum wavelength of the evaluation.
        wavelength: Length,
    },
}

impl Bsdf {
    /// BSDF value `f(wi, wo)` in sr⁻¹. Delta lobes evaluate to zero.
    ///
    /// Terms: PH-08-005, PH-08-008, PH-08-011, PH-08-083
    #[inline]
    pub fn eval(&self, wi: Vec3<f64>, wo: Vec3<f64>) -> f64 {
        match *self {
            Bsdf::Lambert { albedo } => {
                if wi.z > 0.0 && wo.z > 0.0 {
                    albedo / PI
                } else {
                    0.0
                }
            }
            Bsdf::SmoothConductor { .. }
            | Bsdf::SmoothDielectric { .. }
            | Bsdf::ThinFilmCoated { .. } => 0.0,
            Bsdf::RoughConductor { ior, alpha } => {
                Ggx::new(alpha).brdf(wi, wo, |c| fresnel(ComplexIor::real(1.0), ior, c))
            }
            Bsdf::RoughDielectric {
                eta_i,
                eta_t,
                alpha,
            } => match orient(eta_i, eta_t, wo, wi) {
                Some((wi_u, wo_u, eta_o, eta_w)) => {
                    rough_dielectric_eval(alpha, eta_o, eta_w, wi_u, wo_u)
                }
                None => 0.0,
            },
        }
    }

    /// Samples an incoming direction for `wo` from three uniforms in `[0, 1)`.
    /// Returns `None` when the sample is absorbed or the configuration has no lobe.
    ///
    /// Terms: PH-08-005, PH-08-011
    #[inline]
    pub fn sample(&self, wo: Vec3<f64>, u: [f64; 3]) -> Option<BsdfSample> {
        match *self {
            Bsdf::Lambert { albedo } => {
                if wo.z <= 0.0 {
                    return None;
                }
                // Cosine-weighted hemisphere: pdf = cos θ / π.
                let r = u[0].sqrt();
                let phi = 2.0 * PI * u[1];
                let (sin_phi, cos_phi) = phi.sin_cos();
                let wi = Vec3::new(r * cos_phi, r * sin_phi, (1.0 - u[0]).sqrt());
                if wi.z <= 0.0 {
                    return None;
                }
                Some(BsdfSample {
                    wi,
                    value: albedo,
                    pdf: wi.z / PI,
                    is_delta: false,
                })
            }
            Bsdf::SmoothConductor { ior } => {
                if wo.z <= 0.0 {
                    return None;
                }
                let wi = Vec3::new(-wo.x, -wo.y, wo.z);
                Some(BsdfSample {
                    wi,
                    value: fresnel(ComplexIor::real(1.0), ior, wo.z),
                    pdf: 1.0,
                    is_delta: true,
                })
            }
            Bsdf::SmoothDielectric { eta_i, eta_t } => {
                let (eta_o, eta_w, flip) = side(eta_i, eta_t, wo)?;
                let wo_u = if flip { mirror(wo) } else { wo };
                let theta = wo_u.z.abs().min(1.0).acos();
                let e = energy(ComplexIor::real(eta_o), ComplexIor::real(eta_w), theta);
                let r = e.reflectance();
                let (wi_u, value, pdf) = if u[2] < r {
                    // Specular reflection: weight f cos / pdf = 1 with pdf = R.
                    (Vec3::new(-wo_u.x, -wo_u.y, wo_u.z), 1.0, r)
                } else {
                    // Specular refraction (Snell): weight (eta_o / eta_w)^2 with pdf = T.
                    let eta_r = eta_o / eta_w;
                    let k2 = 1.0 - eta_r * eta_r * (1.0 - wo_u.z * wo_u.z);
                    if k2 <= 0.0 {
                        return None;
                    }
                    let wi = Vec3::new(-eta_r * wo_u.x, -eta_r * wo_u.y, -k2.sqrt());
                    let tr = e.transmittance();
                    (wi, eta_r * eta_r, tr)
                };
                if pdf.is_nan() || pdf <= 0.0 {
                    return None;
                }
                let wi = if flip { mirror(wi_u) } else { wi_u };
                Some(BsdfSample {
                    wi,
                    value,
                    pdf,
                    is_delta: true,
                })
            }
            Bsdf::RoughConductor { alpha, .. } => {
                if wo.z <= 0.0 {
                    return None;
                }
                let s = Ggx::new(alpha).sample_reflection_uv(wo, u[0], u[1])?;
                if s.pdf.is_nan() || s.pdf <= 0.0 {
                    return None;
                }
                let f = self.eval(s.wi, wo);
                Some(BsdfSample {
                    wi: s.wi,
                    value: f * s.wi.z / s.pdf,
                    pdf: s.pdf,
                    is_delta: false,
                })
            }
            Bsdf::RoughDielectric {
                eta_i,
                eta_t,
                alpha,
            } => rough_dielectric_sample(alpha, eta_i, eta_t, wo, u),
            Bsdf::ThinFilmCoated {
                ambient,
                ref layers,
                substrate,
                wavelength,
            } => thin_film_sample(ambient, layers, wavelength, substrate, wo, u),
        }
    }

    /// Solid-angle density of `wi` under [`Bsdf::sample`] for a given `wo`. Zero for
    /// delta lobes (their probability is reported by the sample itself).
    ///
    /// Terms: PH-08-005, PH-08-011
    #[inline]
    pub fn pdf(&self, wi: Vec3<f64>, wo: Vec3<f64>) -> f64 {
        match *self {
            Bsdf::Lambert { .. } => {
                if wi.z > 0.0 && wo.z > 0.0 {
                    wi.z / PI
                } else {
                    0.0
                }
            }
            Bsdf::SmoothConductor { .. }
            | Bsdf::SmoothDielectric { .. }
            | Bsdf::ThinFilmCoated { .. } => 0.0,
            Bsdf::RoughConductor { alpha, .. } => Ggx::new(alpha).reflection_pdf(wo, wi),
            Bsdf::RoughDielectric {
                eta_i,
                eta_t,
                alpha,
            } => match orient(eta_i, eta_t, wo, wi) {
                Some((wi_u, wo_u, eta_o, eta_w)) => {
                    rough_dielectric_pdf(alpha, eta_o, eta_w, wi_u, wo_u)
                }
                None => 0.0,
            },
        }
    }
}

/// Whether a substrate index in the `N = n - i k` convention absorbs (`k > 0`).
fn is_absorbing(index: Complex) -> bool {
    index.im < 0.0
}

/// Unpolarized `(R, T)` of the thin-film stack for light arriving from the side of
/// `wo`, at incidence cosine `cos_o`. `above` selects the stack traversed from the
/// ambient side; otherwise it is traversed in reverse from the substrate.
fn thin_film_energy(
    ambient: f64,
    layers: &[Layer],
    substrate: Complex,
    wavelength: Length,
    above: bool,
    cos_o: f64,
) -> Option<(f64, f64)> {
    let stack = if above {
        Stack {
            incident: Complex::real(ambient),
            layers: layers.to_vec(),
            substrate,
        }
    } else {
        Stack {
            incident: substrate,
            layers: layers.iter().rev().copied().collect(),
            substrate: Complex::real(ambient),
        }
    };
    let angle = cos_o.min(1.0).acos();
    let s = thinfilm::response(&stack, angle, wavelength, Polarization::S).ok()?;
    let p = thinfilm::response(&stack, angle, wavelength, Polarization::P).ok()?;
    let r = 0.5 * (s.reflectance + p.reflectance);
    let t = 0.5 * (s.transmittance + p.transmittance);
    if r.is_finite() && t.is_finite() {
        Some((r, t))
    } else {
        None
    }
}

/// Samples the thin-film coated interface: specular reflection with probability `R`,
/// Snell refraction with probability `T`, absorption otherwise.
fn thin_film_sample(
    ambient: f64,
    layers: &[Layer],
    wavelength: Length,
    substrate: Complex,
    wo: Vec3<f64>,
    u: [f64; 3],
) -> Option<BsdfSample> {
    let above = wo.z > 0.0;
    if wo.z == 0.0 || (!above && is_absorbing(substrate)) {
        return None;
    }
    let (r, mut t) = thin_film_energy(ambient, layers, substrate, wavelength, above, wo.z.abs())?;
    if is_absorbing(substrate) {
        t = 0.0;
    }
    let wo_u = if above { wo } else { mirror(wo) };
    let (wi_u, value, pdf) = if u[2] < r {
        // Specular reflection: weight 1 with lobe probability R, as SmoothDielectric.
        (Vec3::new(-wo_u.x, -wo_u.y, wo_u.z), 1.0, r)
    } else if u[2] < r + t {
        // Specular refraction (Snell): weight (eta_o / eta_w)^2 with lobe probability T.
        let (eta_o, eta_w) = if above {
            (ambient, substrate.re)
        } else {
            (substrate.re, ambient)
        };
        let eta_r = eta_o / eta_w;
        let k2 = 1.0 - eta_r * eta_r * (1.0 - wo_u.z * wo_u.z);
        if k2 <= 0.0 {
            return None;
        }
        (
            Vec3::new(-eta_r * wo_u.x, -eta_r * wo_u.y, -k2.sqrt()),
            eta_r * eta_r,
            t,
        )
    } else {
        return None;
    };
    let wi = if above { wi_u } else { mirror(wi_u) };
    Some(BsdfSample {
        wi,
        value,
        pdf,
        is_delta: true,
    })
}

/// Mirror through the surface plane (`z -> -z`). Used to bring a configuration with
/// `wo` below the surface into the upper frame.
fn mirror(v: Vec3<f64>) -> Vec3<f64> {
    Vec3::new(v.x, v.y, -v.z)
}

/// Unpolarized Fresnel reflectance for light incident from `n_from` on `n_to`.
/// `cos_i` is the cosine of the incidence angle in `n_from` (absolute value taken).
fn fresnel(n_from: ComplexIor, n_to: ComplexIor, cos_i: f64) -> f64 {
    let theta = cos_i.abs().min(1.0).acos();
    energy(n_from, n_to, theta).reflectance()
}

/// Unpolarized transmittance computed from the flux formula rather than `1 - R`, so
/// that it stays accurate near total internal reflection (no cancellation).
fn transmittance(n_from: ComplexIor, n_to: ComplexIor, cos_i: f64) -> f64 {
    let theta = cos_i.abs().min(1.0).acos();
    energy(n_from, n_to, theta).transmittance()
}

/// Index on the `wo` side and on the other side, and whether the frame was mirrored.
fn side(eta_i: f64, eta_t: f64, wo: Vec3<f64>) -> Option<(f64, f64, bool)> {
    if wo.z > 0.0 {
        Some((eta_i, eta_t, false))
    } else if wo.z < 0.0 {
        Some((eta_t, eta_i, true))
    } else {
        None
    }
}

/// Brings `(wi, wo)` into the upper frame of `wo`. Returns `(wi', wo', eta_o, eta_w)`.
fn orient(
    eta_i: f64,
    eta_t: f64,
    wo: Vec3<f64>,
    wi: Vec3<f64>,
) -> Option<(Vec3<f64>, Vec3<f64>, f64, f64)> {
    let (eta_o, eta_w, flip) = side(eta_i, eta_t, wo)?;
    if flip {
        Some((mirror(wi), mirror(wo), eta_o, eta_w))
    } else {
        Some((wi, wo, eta_o, eta_w))
    }
}

/// Generalized half vector of a transmission pair, oriented with `h.z > 0`.
struct TransmissionHalf {
    h: Vec3<f64>,
    wo_h: f64,
    wi_h: f64,
    /// `|eta_w wi + eta_o wo|`, equal in magnitude to `eta_w (wi·h) + eta_o (wo·h)`.
    /// Taken as the norm directly, which avoids the cancellation between the two
    /// dot products (they have opposite signs for a transmission).
    denom: f64,
}

/// Half vector of the transmission `wi` (below) / `wo` (above). Returns `None` when
/// the microfacet is not visible from both sides (`wo·h > 0` and `wi·h < 0` are
/// required).
fn transmission_half(
    wo: Vec3<f64>,
    wi: Vec3<f64>,
    eta_o: f64,
    eta_w: f64,
) -> Option<TransmissionHalf> {
    let v = wi * eta_w + wo * eta_o;
    let len = v.dot(v).sqrt();
    if !(len > 0.0 && len.is_finite()) {
        return None;
    }
    let mut h = v * (1.0 / len);
    if h.z < 0.0 {
        h = -h;
    }
    let wo_h = wo.dot(h);
    let wi_h = wi.dot(h);
    if !(wo_h > 0.0 && wi_h < 0.0) {
        return None;
    }
    Some(TransmissionHalf {
        h,
        wo_h,
        wi_h,
        denom: len,
    })
}

/// Rough dielectric BSDF in the upper frame of `wo` (Walter et al. 2007, Eqs. 14, 21).
fn rough_dielectric_eval(alpha: f64, eta_o: f64, eta_w: f64, wi: Vec3<f64>, wo: Vec3<f64>) -> f64 {
    let g = Ggx::new(alpha);
    if wi.z > 0.0 {
        let h = (wo + wi).normalized();
        let f = fresnel(ComplexIor::real(eta_o), ComplexIor::real(eta_w), wo.dot(h));
        g.d(h) * g.g2(wo, wi) * f / (4.0 * wi.z * wo.z)
    } else if wi.z < 0.0 {
        match transmission_half(wo, wi, eta_o, eta_w) {
            None => 0.0,
            Some(t) => {
                let tr = transmittance(ComplexIor::real(eta_o), ComplexIor::real(eta_w), t.wo_h);
                let jac = t.wi_h.abs() * t.wo_h / (wi.z.abs() * wo.z);
                jac * eta_o * eta_o * tr * g.g2(wo, wi) * g.d(t.h) / (t.denom * t.denom)
            }
        }
    } else {
        0.0
    }
}

/// Density of `wi` under the rough dielectric sampling scheme in the upper frame.
fn rough_dielectric_pdf(alpha: f64, eta_o: f64, eta_w: f64, wi: Vec3<f64>, wo: Vec3<f64>) -> f64 {
    let g = Ggx::new(alpha);
    if wi.z > 0.0 {
        let h = (wo + wi).normalized();
        let f = fresnel(ComplexIor::real(eta_o), ComplexIor::real(eta_w), wo.dot(h));
        f * g.reflection_pdf(wo, wi)
    } else if wi.z < 0.0 {
        match transmission_half(wo, wi, eta_o, eta_w) {
            None => 0.0,
            Some(t) => {
                let tr = transmittance(ComplexIor::real(eta_o), ComplexIor::real(eta_w), t.wo_h);
                tr * g.visible_normal_pdf(wo, t.h) * eta_w * eta_w * t.wi_h.abs()
                    / (t.denom * t.denom)
            }
        }
    } else {
        0.0
    }
}

/// Samples the rough dielectric: a visible microfacet normal, then reflection or
/// refraction chosen with probability `R` or `1 - R`.
fn rough_dielectric_sample(
    alpha: f64,
    eta_i: f64,
    eta_t: f64,
    wo: Vec3<f64>,
    u: [f64; 3],
) -> Option<BsdfSample> {
    let (eta_o, eta_w, flip) = side(eta_i, eta_t, wo)?;
    let wo_u = if flip { mirror(wo) } else { wo };
    let g = Ggx::new(alpha);
    let m = g.sample_visible_normal(wo_u, u[0], u[1])?;
    let cos_om = wo_u.dot(m);
    if cos_om <= 0.0 {
        return None;
    }
    let theta = cos_om.abs().min(1.0).acos();
    let e = energy(ComplexIor::real(eta_o), ComplexIor::real(eta_w), theta);
    let r = e.reflectance();
    let dvn = g.visible_normal_pdf(wo_u, m);
    let (wi_u, pdf, f) = if u[2] < r {
        let wi = m * (2.0 * cos_om) - wo_u;
        if wi.z <= 0.0 {
            return None;
        }
        let f_eval = g.d(m) * g.g2(wo_u, wi) * r / (4.0 * wi.z * wo_u.z);
        (wi, r * dvn / (4.0 * cos_om), f_eval)
    } else {
        let eta_r = eta_o / eta_w;
        let k2 = 1.0 - eta_r * eta_r * (1.0 - cos_om * cos_om);
        if k2 <= 0.0 {
            return None;
        }
        let wi = wo_u * (-eta_r) + m * (eta_r * cos_om - k2.sqrt());
        if wi.z >= 0.0 {
            return None;
        }
        let wi_m = wi.dot(m);
        let denom = eta_w * wi_m + eta_o * cos_om;
        let jac = eta_w * eta_w * wi_m.abs() / (denom * denom);
        let tr = e.transmittance();
        let f_eval = (wi_m.abs() * cos_om / (wi.z.abs() * wo_u.z))
            * eta_o
            * eta_o
            * tr
            * g.g2(wo_u, wi)
            * g.d(m)
            / (denom * denom);
        (wi, tr * dvn * jac, f_eval)
    };
    if !(pdf > 0.0 && pdf.is_finite()) {
        return None;
    }
    let wi = if flip { mirror(wi_u) } else { wi_u };
    Some(BsdfSample {
        wi,
        value: f * wi_u.z.abs() / pdf,
        pdf,
        is_delta: false,
    })
}
