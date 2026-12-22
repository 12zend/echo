//! Multiple-scattering GGX BSDFs (conductor and dielectric) by the random walk of
//! Heitz, Hanika, d'Eon, Dachsbacher 2016, "Multiple-Scattering Microfacet BSDFs
//! with the Smith Model", ACM TOG 35(4), article 58.
//!
//! 担当分野: §8 光学（材料側）、表面 BSDF（`docs/02_light_transport_and_observer.md` §3.1）。
//!
//! Paper references below: Eq. (n) and Alg. n refer to the printed numbering of
//! that paper. Section numbers are those of the paper.
//!
//! # Conventions (same as [`crate::bsdf`])
//! - `wo` is the viewer side and `wi` the light side; both point away from the
//!   macro surface `z = 0`. `eta_i` is the index on the `z > 0` side, `eta_t` on
//!   the `z < 0` side. Angles are measured from the macro normal `+z`.
//! - `eval(wi, wo)` estimates the radiance-convention BSDF `f` (sr⁻¹) of
//!   [`crate::bsdf::Bsdf::RoughDielectric`], i.e. with the `eta_o²` factor of
//!   Walter et al. 2007 on the `wo` side. Its expectation is the multiple-scattering
//!   BSDF; with at most one scattering event it is the single-scattering GGX BSDF.
//! - `sample(wo)` returns a `value` that is an unbiased estimate of `f |cos θ_i| / pdf`
//!   (the throughput weight). `pdf_approx` is **not** the exact density of the walk
//!   (the walk has no closed-form density). It is a positive mixture used only as an
//!   approximate MIS denominator.
//!
//! # Walk and flux weights
//! Following Sec. 7, the walk tracks the height `H = C1(h)` of each intersection
//! with the uniform height distribution `P1` on `[-1/2, 1/2]` (the paper states the
//! result is independent of `P1`; Sec. 3.1). With `C1(h) = H`, Alg. 1 becomes
//!
//! - leave the microsurface if `U >= 1 - Gdist(w, +inf)`, where
//!   `Gdist(w, +inf) = H^Λ(w)` for `Λ(w) > 0` and `0` otherwise;
//! - otherwise `H ← H (1 - U)^(-1/Λ(w))` (Eq. 30).
//!
//! `Λ` is signed (Sec. 5.1, Eqs. 21–22, Appendix B): `Λ(w) = λ(w)` for `w.z > 0`
//! and `Λ(-w) = -1 - Λ(w)` (Eq. 22 with Eq. 21). `λ` is the Smith Lambda of GGX
//! ([`crate::microfacet::Ggx::lambda`]). The density of exits is
//! `Gdist(w, H) = H^Λ(w)` for `w.z > 0` and `(1 - H)^Λ(-w)` for `w.z < 0`
//! (Sec. 5.2, transmission case of Eq. 8).
//!
//! The phase density `p(i, o)` (Sec. 6.2, Alg. 3 and Alg. 4) is the density of the
//! sampled outgoing direction `o` given the incident direction `i = -w_r`
//! (`w_r` is the travel direction before the intersection, Eq. 41):
//!
//! - reflection: `p_r(i, o) = F(i·h) D_i(h) / (4 |i·h|)`, `h = normalize(i + o)`;
//! - transmission: `p_t(i, o) = (1 - F) η_o² |o·h| D_i(h) / (η_i (i·h) + η_o (o·h))²`,
//!   `h` the generalized half vector (Walter et al. 2007);
//! - the visible-normal density `D_i(h) = G1(i) ⟨i, h⟩ D(h) / cos θ_i` (Eq. 32).
//!
//! Transmission is the reflection-branch and transmission-branch density of Alg. 3
//! (the two branches are chosen with probability `F` and `1 - F`). For conductors
//! (Alg. 4) the density is `p_c = F D_i(h) / (4|i·h|)` and the sample weight is `F`.
//!
//! The throughput is multiplied by the weight `w_{r+1}` of each phase sample
//! (Alg. 7, `e_{r+1} = w_{r+1} e_r`). For dielectrics `w = 1`, for conductors `w = F`.
//! The estimator of Eq. (43) gives `f_flux(i, o) cos θ_o = E[Σ_r e_r p(-w_r, o) Gdist(o, H_r)]`.
//!
//! # Vertical flip (Note on Dielectrics, Fig. 11)
//! After a transmission event the configuration is flipped (`z -> -z`, `H -> 1 - H`,
//! `eta_i <-> eta_t`), so that the walk always works in the frame of the medium the
//! ray is in. Downward incidence `i = -w_r` at a phase function is handled by the
//! same flip of the local frame, which is a symmetry of the Smith model because the
//! distributions are symmetric (`D(m) = D(-m)` in the microflake form, Sec. 5.1).
//!
//! # Radiance convention
//! The walk's throughput is the flux weight. Converting to the radiance
//! convention of [`crate::bsdf`] multiplies a transmitted exit by
//! `(eta_viewer / eta_exit)²`. Across a walk the per-event factors telescope to this
//! single factor.
//!
//! # Energy at the walk cap
//! The walk has no fixed number of bounces. A cap of [`MAX_BOUNCES`] intersections
//! is applied as a safety net. A sample that hits the cap returns `None` and its
//! energy is counted as lost. Callers can compare the number of `None` returns with
//! the total to report the truncated energy.
//!
//! # Deviations from the printed paper (for the lead to review)
//! - Eq. (34) is the sum of a reflection and a transmission term for every `o`.
//!   The eval and density here keep the reflection term only for exits with
//!   `o_walk.z > 0` and the transmission term only for `o_walk.z < 0` (walk frame).
//!   Without this, the one-bounce reduction (Eq. 46) does not match Walter et al. 2007
//!   (about 1.4× at the tested point), because downward reflections would count as
//!   exits through the bottom of the microsurface. The walk sampler itself does not
//!   restrict the branches, so this split is an eval-side choice.
//! - The one-bounce transmission uses `B(1 + Λ_i, 1 + Λ_o)` (Eq. 8). The existing
//!   `Bsdf::RoughDielectric` uses `1 / (1 + Λ_o + Λ_i)` there. The two differ by
//!   about 1e-4 relative at the tested point (see the tests).
//! - Smooth Fresnel for conductors is a constant reflectance or a complex index.
//!   The complex index path uses [`crate::fresnel::energy`] like `Bsdf::RoughConductor`.
//!
//! Terms: PH-08-084

use core::f64::consts::PI;

use echo_core::math::Vec3;

use crate::fresnel::{ComplexIor, energy};
use crate::microfacet::Ggx;

/// Safety cap on the number of intersections of one random walk.
pub const MAX_BOUNCES: u32 = 4096;

/// Fresnel model of a conductor micro-BRDF.
///
/// Terms: PH-08-084
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConductorFresnel {
    /// Constant unpolarized reflectance `R` in `[0, 1]`, independent of angle.
    Constant(f64),
    /// Complex index `n + ik` with the outside medium of index 1.
    Complex(ComplexIor),
}

/// Material of the multiple-scattering microsurface.
///
/// Terms: PH-08-084
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Multiscatter {
    /// Reflecting conductor. `alpha > 0` is the GGX width.
    Conductor {
        /// Fresnel model.
        fresnel: ConductorFresnel,
        /// GGX width.
        alpha: f64,
    },
    /// Dielectric interface. `eta_i` is on the `z > 0` side, `eta_t` on `z < 0`.
    Dielectric {
        /// Index on the `z > 0` side.
        eta_i: f64,
        /// Index on the `z < 0` side.
        eta_t: f64,
        /// GGX width.
        alpha: f64,
    },
}

/// One importance sample of the multiple-scattering BSDF.
///
/// Terms: PH-08-084
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiscatterSample {
    /// Outgoing light direction `wi` (unit, `z > 0` for reflection, `z < 0` for
    /// transmission).
    pub wi: Vec3<f64>,
    /// Unbiased throughput `f |cos θ_i| / pdf` (dimensionless), radiance convention.
    pub value: f64,
    /// Approximate density for MIS only. It is positive for every returned `wi`.
    pub pdf_approx: f64,
}

impl Multiscatter {
    /// Conductor with the given Fresnel model and GGX width.
    ///
    /// # Panics
    /// Panics if `alpha` is not finite and positive.
    ///
    /// Terms: PH-08-084
    pub fn conductor(fresnel: ConductorFresnel, alpha: f64) -> Self {
        assert_alpha(alpha);
        Self::Conductor { fresnel, alpha }
    }

    /// Dielectric interface with the given indices and GGX width.
    ///
    /// # Panics
    /// Panics if an index is not finite and positive, or `alpha` is not finite and positive.
    ///
    /// Terms: PH-08-084
    pub fn dielectric(eta_i: f64, eta_t: f64, alpha: f64) -> Self {
        assert_alpha(alpha);
        assert!(
            eta_i.is_finite() && eta_i > 0.0 && eta_t.is_finite() && eta_t > 0.0,
            "indices must be finite and > 0"
        );
        Self::Dielectric {
            eta_i,
            eta_t,
            alpha,
        }
    }

    /// Phase density `p(-w, o)` of one intersection (Sec. 6.2, Eqs. 34–35) for the
    /// incident direction `incident` (pointing back along the ray, `-w`) and the
    /// outgoing direction `outgoing`. Integrates to one over `outgoing` for a
    /// non-absorbing material (Eq. 40). Exposed for verification.
    ///
    /// Terms: PH-08-084
    pub fn phase_density(&self, incident: Vec3<f64>, outgoing: Vec3<f64>) -> f64 {
        let (top, bot) = match *self {
            Multiscatter::Conductor { .. } => (1.0, 1.0),
            Multiscatter::Dielectric { eta_i, eta_t, .. } => (eta_i, eta_t),
        };
        phase_density_any(self, top, bot, incident, outgoing)
    }

    /// Stochastic estimate of the multiple-scattering BSDF `f(wi, wo)` in sr⁻¹, with
    /// at most `max_bounces` intersections. `uniform` yields independent uniforms in
    /// `[0, 1)`.
    ///
    /// Terms: PH-08-084
    pub fn eval_bounces(
        &self,
        wi: Vec3<f64>,
        wo: Vec3<f64>,
        max_bounces: u32,
        uniform: &mut impl FnMut() -> f64,
    ) -> f64 {
        let Some(frame) = Frame::new(self, wo) else {
            return 0.0;
        };
        let wi_u = frame.map(wi);
        if wi_u.z == 0.0 || wi_u.z.is_nan() {
            return 0.0;
        }
        let ggx = Ggx::new(frame.alpha);
        let mut h = 1.0_f64;
        let mut w = -frame.wo;
        let mut top = frame.top;
        let mut bot = frame.bot;
        let mut parity = false;
        let mut weight = 1.0_f64;
        let mut sum = 0.0_f64;
        for _ in 0..max_bounces {
            let Some(lam) = signed_lambda(&ggx, w) else {
                break;
            };
            let leave = leave_probability(lam, h);
            let u = uniform();
            if u >= 1.0 - leave {
                break;
            }
            h = height_step(h, lam, u);
            // Eq. (41): term at this intersection, with the exit direction fixed.
            let o_walk = if parity { mirror(wi_u) } else { wi_u };
            let p = phase_density_any(self, top, bot, -w, o_walk);
            sum += weight * p * gdist(&ggx, o_walk, h);
            // Alg. 7: sample the next direction at this intersection.
            let Some((w_next, wt, transmitted)) = phase_sample_any(self, top, bot, -w, uniform)
            else {
                break;
            };
            weight *= wt;
            w = w_next;
            if transmitted {
                // Vertical flip (Fig. 11).
                w = mirror(w);
                h = 1.0 - h;
                std::mem::swap(&mut top, &mut bot);
                parity = !parity;
            }
        }
        // Eq. (43): f_flux(wi, wo) cos θ_o = E[sum]. Here cos θ_o is |wi.z| of the
        // exit direction, then conversion to radiance.
        sum / wi_u.z.abs() * radiance_factor(frame.top, frame.bot, wi_u)
    }

    /// Stochastic estimate of `f(wi, wo)` with the default [`MAX_BOUNCES`] cap.
    ///
    /// Terms: PH-08-084
    pub fn eval(&self, wi: Vec3<f64>, wo: Vec3<f64>, uniform: &mut impl FnMut() -> f64) -> f64 {
        self.eval_bounces(wi, wo, MAX_BOUNCES, uniform)
    }

    /// Samples the outgoing direction with the random walk of Alg. 7, stopping after
    /// `max_bounces` intersections. Returns `None` if the walk is truncated or if a
    /// phase sample fails.
    ///
    /// Terms: PH-08-084
    pub fn sample_bounces(
        &self,
        wo: Vec3<f64>,
        max_bounces: u32,
        uniform: &mut impl FnMut() -> f64,
    ) -> Option<MultiscatterSample> {
        let frame = Frame::new(self, wo)?;
        let ggx = Ggx::new(frame.alpha);
        let mut h = 1.0_f64;
        let mut w = -frame.wo;
        let mut top = frame.top;
        let mut bot = frame.bot;
        let mut parity = false;
        let mut weight = 1.0_f64;
        for _ in 0..max_bounces {
            let lam = signed_lambda(&ggx, w)?;
            let leave = leave_probability(lam, h);
            let u = uniform();
            if u >= 1.0 - leave {
                let out = if parity { mirror(w) } else { w };
                let wi = frame.unmap(out);
                let value = weight * radiance_factor(frame.top, frame.bot, out);
                let pdf_approx = mixture_pdf(&ggx, frame.wo, out);
                return Some(MultiscatterSample {
                    wi,
                    value,
                    pdf_approx,
                });
            }
            h = height_step(h, lam, u);
            let (w_next, wt, transmitted) = phase_sample_any(self, top, bot, -w, uniform)?;
            weight *= wt;
            w = w_next;
            if transmitted {
                w = mirror(w);
                h = 1.0 - h;
                std::mem::swap(&mut top, &mut bot);
                parity = !parity;
            }
        }
        None
    }

    /// Sample with the default [`MAX_BOUNCES`] cap.
    ///
    /// Terms: PH-08-084
    pub fn sample(
        &self,
        wo: Vec3<f64>,
        uniform: &mut impl FnMut() -> f64,
    ) -> Option<MultiscatterSample> {
        self.sample_bounces(wo, MAX_BOUNCES, uniform)
    }
}

/// Frame of a query: `wo` brought to `z > 0` by a mirror and index swap if needed.
#[derive(Clone, Copy)]
struct Frame {
    /// Index on the `wo` side.
    top: f64,
    /// Index on the other side.
    bot: f64,
    /// GGX width.
    alpha: f64,
    /// `wo` in the upper frame.
    wo: Vec3<f64>,
    /// Whether the frame was mirrored.
    flipped: bool,
}

impl Frame {
    fn new(m: &Multiscatter, wo: Vec3<f64>) -> Option<Self> {
        if wo.z == 0.0 || !wo.z.is_finite() {
            return None;
        }
        let flipped = wo.z < 0.0;
        let (eta_top, eta_bot, alpha) = match *m {
            Multiscatter::Conductor { alpha, .. } => (1.0, 1.0, alpha),
            Multiscatter::Dielectric {
                eta_i,
                eta_t,
                alpha,
            } => {
                if flipped {
                    (eta_t, eta_i, alpha)
                } else {
                    (eta_i, eta_t, alpha)
                }
            }
        };
        Some(Self {
            top: eta_top,
            bot: eta_bot,
            alpha,
            wo: if flipped { mirror(wo) } else { wo },
            flipped,
        })
    }

    fn map(&self, v: Vec3<f64>) -> Vec3<f64> {
        if self.flipped { mirror(v) } else { v }
    }

    fn unmap(&self, v: Vec3<f64>) -> Vec3<f64> {
        self.map(v)
    }
}

fn assert_alpha(alpha: f64) {
    assert!(
        alpha.is_finite() && alpha > 0.0,
        "GGX alpha must be finite and > 0, got {alpha}"
    );
}

/// Mirror through the macro plane `z -> -z`.
fn mirror(v: Vec3<f64>) -> Vec3<f64> {
    Vec3::new(v.x, v.y, -v.z)
}

/// Signed Smith Lambda. `Λ(w) = λ(w)` for `w.z > 0` and `Λ(-w) = -1 - Λ(w)` (Eq. 22 with Eq. 21).
/// Returns `None` at the horizon (`w.z == 0`).
fn signed_lambda(ggx: &Ggx, w: Vec3<f64>) -> Option<f64> {
    if w.z > 0.0 {
        Some(ggx.lambda(w))
    } else if w.z < 0.0 {
        Some(-1.0 - ggx.lambda(-w))
    } else {
        None
    }
}

/// Probability of leaving the microsurface for a ray travelling with `Λ = lam` from
/// height `H` (Alg. 1 with Eq. 26). Zero for downward rays (`lam < 0`).
fn leave_probability(lam: f64, h: f64) -> f64 {
    if lam > 0.0 && lam.is_finite() {
        h.powf(lam)
    } else if lam == 0.0 {
        1.0
    } else {
        0.0
    }
}

/// Height update of Alg. 1 and Eq. (30) in the `H = C1(h)` coordinate.
fn height_step(h: f64, lam: f64, u: f64) -> f64 {
    if lam == 0.0 || !lam.is_finite() {
        return h;
    }
    h * (1.0 - u).powf(-1.0 / lam)
}

/// `Gdist1(w, H)` for a direction in the upper or lower frame (Eq. 1; Sec. 5.2 for `w.z < 0`).
fn gdist(ggx: &Ggx, w: Vec3<f64>, h: f64) -> f64 {
    if w.z > 0.0 {
        h.powf(ggx.lambda(w))
    } else if w.z < 0.0 {
        (1.0 - h).powf(ggx.lambda(-w))
    } else {
        0.0
    }
}

/// Flux-to-radiance factor of the walk exit: `(eta_viewer / eta_exit)²` for a
/// transmitted exit (`out.z < 0`), `1` for reflection.
fn radiance_factor(top: f64, bot: f64, out: Vec3<f64>) -> f64 {
    if out.z < 0.0 {
        let r = top / bot;
        r * r
    } else {
        1.0
    }
}

/// Fresnel reflectance for light from index `n_from` to `n_to` at cosine `cos_i`.
fn fresnel_dielectric(n_from: f64, n_to: f64, cos_i: f64) -> f64 {
    let theta = cos_i.abs().min(1.0).acos();
    energy(ComplexIor::real(n_from), ComplexIor::real(n_to), theta).reflectance()
}

fn fresnel_conductor(f: ConductorFresnel, cos_i: f64) -> f64 {
    match f {
        ConductorFresnel::Constant(r) => r,
        ConductorFresnel::Complex(ior) => {
            let theta = cos_i.abs().min(1.0).acos();
            energy(ComplexIor::real(1.0), ior, theta).reflectance()
        }
    }
}

/// Fresnel term of the micro-BSDF for the local incidence side (`n_in` above, `n_out` below).
fn fresnel_local(m: &Multiscatter, n_in: f64, n_out: f64, cos_i: f64) -> f64 {
    match *m {
        Multiscatter::Conductor { fresnel, .. } => fresnel_conductor(fresnel, cos_i),
        Multiscatter::Dielectric { .. } => fresnel_dielectric(n_in, n_out, cos_i),
    }
}

/// Phase density `p(i, o)` in the upper frame of the local configuration (Eqs. 34–35).
/// Requires `i.z > 0`. `o` may be on either side.
fn phase_density_local(
    m: &Multiscatter,
    ggx: &Ggx,
    i: Vec3<f64>,
    o: Vec3<f64>,
    n_in: f64,
    n_out: f64,
    reverse: bool,
) -> f64 {
    if i.z <= 0.0 {
        return 0.0;
    }
    // Eq. (34) is the sum of the reflection and transmission branches. The branch
    // is kept only when its exit can leave the walk in the walk frame (the walk
    // leaves upward, Sec. 5.2 and Table 3):
    // - reflection needs `o_walk.z > 0`,
    // - transmission needs `o_walk.z < 0` (after the vertical flip it leaves upward).
    // `reverse` is set when the local frame is mirrored, so that the condition is
    // applied to the walk-frame sign. Otherwise downward reflections would be counted
    // as exits through the bottom and the single-scattering reduction (Eq. 46) would
    // not match Walter et al. 2007. See the limitation note in the module documentation.
    let keep_reflection = (o.z > 0.0) != reverse;
    let keep_transmission = (o.z < 0.0) != reverse;
    let mut p = 0.0;
    // Reflection: h = normalize(i + o), Eq. (34) first term, Eq. (35).
    let v = i + o;
    let len = v.dot(v).sqrt();
    if keep_reflection && len > 0.0 && len.is_finite() {
        let h = v * (1.0 / len);
        let ih = i.dot(h);
        if ih > 0.0 && h.z > 0.0 {
            let f = fresnel_local(m, n_in, n_out, ih);
            p += f * ggx.visible_normal_pdf(i, h) / (4.0 * ih);
        }
    }
    // Transmission: generalized half vector with Walter's Jacobian, Eq. (34) second term.
    if let Multiscatter::Dielectric { .. } = m {
        if keep_transmission && let Some(h) = transmission_half(i, o, n_in, n_out) {
            let ih = i.dot(h);
            let oh = o.dot(h);
            let vt = i * n_in + o * n_out;
            let denom = vt.dot(vt).sqrt();
            let f = fresnel_local(m, n_in, n_out, ih);
            p += (1.0 - f) * ggx.visible_normal_pdf(i, h) * n_out * n_out * oh.abs()
                / (denom * denom);
        }
    }
    p
}

/// Generalized half vector of the pair `(i, o)` through the interface, with `h.z > 0`.
/// Returns `None` if `i·h <= 0` or `o·h >= 0`.
fn transmission_half(i: Vec3<f64>, o: Vec3<f64>, n_in: f64, n_out: f64) -> Option<Vec3<f64>> {
    let v = i * n_in + o * n_out;
    let len = v.dot(v).sqrt();
    if len.is_nan() || len <= 0.0 || !len.is_finite() {
        return None;
    }
    let mut h = v * (1.0 / len);
    if h.z < 0.0 {
        h = -h;
    }
    if i.dot(h) > 0.0 && o.dot(h) < 0.0 {
        Some(h)
    } else {
        None
    }
}

/// Phase density with the local frame chosen by the sign of `i.z`.
fn phase_density_any(m: &Multiscatter, top: f64, bot: f64, i: Vec3<f64>, o: Vec3<f64>) -> f64 {
    let ggx = Ggx::new(material_alpha(m));
    if i.z > 0.0 {
        phase_density_local(m, &ggx, i, o, top, bot, false)
    } else {
        phase_density_local(m, &ggx, mirror(i), mirror(o), bot, top, true)
    }
}

fn material_alpha(m: &Multiscatter) -> f64 {
    match *m {
        Multiscatter::Conductor { alpha, .. } | Multiscatter::Dielectric { alpha, .. } => alpha,
    }
}

/// Phase sample of Alg. 3 and Alg. 4 in the local frame of `i` (upper if `i.z > 0`),
/// mapped back to the walk frame. Returns `(o, weight, transmitted)`.
fn phase_sample_any(
    m: &Multiscatter,
    top: f64,
    bot: f64,
    i: Vec3<f64>,
    uniform: &mut impl FnMut() -> f64,
) -> Option<(Vec3<f64>, f64, bool)> {
    let ggx = Ggx::new(material_alpha(m));
    let u1 = uniform();
    let u2 = uniform();
    let u3 = uniform();
    let (il, n_in, n_out, flip) = if i.z > 0.0 {
        (i, top, bot, false)
    } else {
        (mirror(i), bot, top, true)
    };
    let (ol, weight, transmitted) = sample_local(m, &ggx, il, n_in, n_out, u1, u2, u3)?;
    let o = if flip { mirror(ol) } else { ol };
    Some((o, weight, transmitted))
}

/// Alg. 3 (dielectric, weight 1) or Alg. 4 (conductor, weight `F`), local frame, `i.z > 0`.
#[allow(clippy::too_many_arguments)]
fn sample_local(
    m: &Multiscatter,
    ggx: &Ggx,
    i: Vec3<f64>,
    n_in: f64,
    n_out: f64,
    u1: f64,
    u2: f64,
    u3: f64,
) -> Option<(Vec3<f64>, f64, bool)> {
    let mvn = ggx.sample_visible_normal(i, u1, u2)?;
    let cos_im = i.dot(mvn);
    if cos_im.is_nan() || cos_im <= 0.0 {
        return None;
    }
    match *m {
        Multiscatter::Conductor { fresnel, .. } => {
            // Alg. 4: reflect, weight F(i, m).
            // A reflected direction below the macro plane stays a valid walk step
            // (the ray continues downward inside the microflake volume, Sec. 5).
            let o = mvn * (2.0 * cos_im) - i;
            Some((o, fresnel_conductor(fresnel, cos_im), false))
        }
        Multiscatter::Dielectric { .. } => {
            // Alg. 3: branch with probability F, weight 1.
            let f = fresnel_dielectric(n_in, n_out, cos_im);
            if u3 < f {
                let o = mvn * (2.0 * cos_im) - i;
                Some((o, 1.0, false))
            } else {
                let eta_r = n_in / n_out;
                let k2 = 1.0 - eta_r * eta_r * (1.0 - cos_im * cos_im);
                if k2 <= 0.0 {
                    return None;
                }
                let o = i * (-eta_r) + mvn * (eta_r * cos_im - k2.sqrt());
                Some((o, 1.0, true))
            }
        }
    }
}

/// Approximate MIS density of Sec. 9: a mixture of the cosine density on the sphere
/// and the single-scattering reflection density. Positive for every `wi` with `wi.z != 0`.
fn mixture_pdf(ggx: &Ggx, wo: Vec3<f64>, wi: Vec3<f64>) -> f64 {
    let cos_part = wi.z.abs() / (2.0 * PI);
    let v = wi + wo;
    let len = v.dot(v).sqrt();
    let refl = if wi.z > 0.0 && len > 0.0 {
        let h = v * (1.0 / len);
        let ohd = wo.dot(h).abs();
        if ohd > 0.0 {
            ggx.visible_normal_pdf(wo, h) / (4.0 * ohd)
        } else {
            0.0
        }
    } else {
        0.0
    };
    0.5 * cos_part + 0.5 * refl
}
