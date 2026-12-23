//! Airy theory of the rainbow of order `p` (`p = 1` primary, `p = 2` secondary),
//! with the amplitude fixed by the geometric-optics intensity on the bright side.
//!
//! # Derivation
//!
//! Let `B = a b`, `b = sin i` (impact parameter in units of `a`), and let the
//! scattering angle of the ray family be `Theta(b)` (see [`super::geometric`]). The
//! stationary-phase condition of the partial-wave phase `Phi(B)` gives
//! `dPhi/dB = -k (theta - Theta(B))`, `k = 2 pi / lambda`, so with
//! `u = B - B_c` and `Theta(B) = Theta_c + (1/2) Theta_BB u^2 + O(u^3)`,
//! `Phi = -k (theta - Theta_c) u + (k Theta_BB / 6) u^3`. The integral over `u`
//! of `exp(i Phi)` is an Airy integral after the substitution
//! `v = (k |Theta_BB| / 2)^(1/3) u`:
//!
//! `dC/dOmega = K Ai^2(t)`, `t = -sgn(Theta_bb) (2/|Theta_bb|)^(1/3) x^(2/3) (theta - Theta_c)`,
//!
//! with `x = k a` and `Theta_bb = d^2 Theta / db^2` at the caustic (`Theta_BB = Theta_bb / a^2`).
//! The bright side is `t < 0`. For the primary `Theta = D` and `sgn = +1`. For the
//! secondary `Theta = 2 pi - D` and `sgn = -1`.
//!
//! `K` is not a free constant. On the bright side, far from the caustic, `Ai^2`
//! averages to `1 / (2 pi sqrt|t|)`. The geometric sum over the two branches of
//! `Theta(b) = Theta_c + (1/2) Theta_bb u^2` is
//! `dC/dOmega = sqrt(2) a^2 b F / (sin theta sqrt(|Theta_bb| |Delta|))`, with
//! `Delta = theta - Theta_c` and `F` the per-polarization energy factor
//! `F = T_in R_in^p T_out` (power transmittance in, `p` internal reflections, out).
//! Equating the two averages gives
//!
//! `K = 2 pi a^2 x^(1/3) b F 2^(2/3) |Theta_bb|^(-2/3) / sin theta_c`.
//!
//! `Theta_bb` in the `b` variable is `D_bb = d/db [ (1/cos i) d/di ( ... ) ]`, from
//! `dD/db = 2/cos i - 2 (p+1) / (n cos r)`, which gives
//! `D_bb = (1/cos i) [ 2 sin i / cos^2 i - 2 (p+1) sin r cos i / (n^2 cos^3 r) ]`
//! at the caustic (`cos i = sqrt((n^2-1)/((p+1)^2-1))`). Tests check it by finite
//! differences of [`super::geometric::scattering_angle`].
//!
//! Terms: PH-08-053

use echo_core::units::{Area, Length};

use super::geometric::{GeometricError, rainbow};
use crate::fresnel::{ComplexIor, energy};

use super::airy::ai;

/// Geometric and Airy constants of one rainbow (dimensionless except as noted).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Caustic {
    /// Number of internal reflections `p`.
    pub order: u32,
    /// Index of refraction of the drop (real, `n`).
    pub n: f64,
    /// Scattering angle at the caustic `Theta_c` (radians).
    pub theta_c: f64,
    /// Impact parameter `b_c = sin i_c` at the caustic.
    pub b_c: f64,
    /// `d^2 Theta / db^2` at the caustic (signed).
    pub theta_bb: f64,
    /// Per-polarization energy factor `F_s` (perpendicular to the scattering plane).
    pub f_s: f64,
    /// Per-polarization energy factor `F_p` (parallel to the scattering plane).
    pub f_p: f64,
}

/// Errors from the Airy rainbow model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AiryError {
    /// The geometric rainbow does not exist for this `n` and `p`.
    Geometric(GeometricError),
}

impl From<GeometricError> for AiryError {
    fn from(e: GeometricError) -> Self {
        AiryError::Geometric(e)
    }
}

/// `D_bb`, the second derivative of the primary-type deviation `D(b)` with respect
/// to `b = sin i`, at incidence `i` (formula in the module docs).
fn deviation_bb(n: f64, p: u32, i: f64) -> f64 {
    let r = (i.sin() / n).asin();
    let pp = p as f64 + 1.0;
    (1.0 / i.cos())
        * (2.0 * i.sin() / i.cos().powi(2)
            - 2.0 * pp * r.sin() * i.cos() / (n * n * r.cos().powi(3)))
}

/// Caustic data of the rainbow of order `p` in a drop of index `n`, with the
/// unpolarized-sum factors `F_s` and `F_p` evaluated from the Fresnel coefficients.
///
/// Terms: PH-08-053
pub fn caustic(n: f64, p: u32) -> Result<Caustic, AiryError> {
    let rb = rainbow(n, p)?;
    let i = rb.incidence;
    let r = (i.sin() / n).asin();
    let sgn = if p % 2 == 1 { 1.0 } else { -1.0 };
    let theta_bb = sgn * deviation_bb(n, p, i);
    let air = ComplexIor::real(1.0);
    let water = ComplexIor::real(n);
    // Entrance: air -> water at i. Internal reflections at r (water -> air side).
    let e_in = energy(air, water, i);
    let e_out = energy(water, air, r);
    let f_s = e_in.transmittance_s * e_out.reflectance_s.powi(p as i32) * e_out.transmittance_s;
    let f_p = e_in.transmittance_p * e_out.reflectance_p.powi(p as i32) * e_out.transmittance_p;
    Ok(Caustic {
        order: p,
        n,
        theta_c: rb.scattering_angle,
        b_c: i.sin(),
        theta_bb,
        f_s,
        f_p,
    })
}

impl Caustic {
    /// Airy argument `t(theta)`; the bright side is `t < 0`.
    ///
    /// `x = 2 pi a / lambda` is the size parameter.
    ///
    /// Terms: PH-08-053
    pub fn airy_argument(&self, x: f64, theta: f64) -> f64 {
        let sgn = self.theta_bb.signum();
        -sgn * (2.0 / self.theta_bb.abs()).powf(1.0 / 3.0)
            * x.powf(2.0 / 3.0)
            * (theta - self.theta_c)
    }

    /// Airy-theory `dC/dOmega` for both polarizations `(s, p)` at scattering angle
    /// `theta` (radians), for a drop of radius `radius` and vacuum wavelength `lambda`.
    ///
    /// Terms: PH-08-053
    pub fn differential(
        &self,
        radius: Length<f64>,
        wavelength: Length<f64>,
        theta: f64,
    ) -> (Area<f64>, Area<f64>) {
        let a = radius.value();
        let x = 2.0 * std::f64::consts::PI * a / wavelength.value();
        let t = self.airy_argument(x, theta);
        let ai2 = ai(t).powi(2);
        let sin_theta = self.theta_c.sin();
        let common =
            2.0 * std::f64::consts::PI * a * a * x.cbrt() * self.b_c * 2f64.powf(2.0 / 3.0)
                / (self.theta_bb.abs().powf(2.0 / 3.0) * sin_theta);
        (
            Area::new(common * self.f_s * ai2),
            Area::new(common * self.f_p * ai2),
        )
    }

    /// Degree of linear polarization `(F_s - F_p) / (F_s + F_p)` at the caustic.
    /// This is the same at every angle in the Airy model. Sign convention as in
    /// [`super::phase::AngularSample::polarization`]: `s` is perpendicular to the
    /// scattering plane (the `S1` amplitude of the Mie module), so `P > 0` means the
    /// perpendicular component is stronger. For the primary at `n = 1.333`, `P > 0`.
    ///
    /// Terms: PH-08-053
    pub fn polarization(&self) -> f64 {
        (self.f_s - self.f_p) / (self.f_s + self.f_p)
    }
}

/// Airy-theory unpolarized `dC/dOmega` summed over a size mixture, at fixed angles.
/// Each sample is `(radius, weight)`, exactly as in [`super::phase::mixture_phase`].
///
/// Terms: PH-08-053
pub fn mixture_differential(
    caustic: &Caustic,
    samples: &[(Length<f64>, f64)],
    wavelength: Length<f64>,
    thetas: &[f64],
) -> Vec<Area<f64>> {
    let mut out = vec![Area::new(0.0); thetas.len()];
    for &(radius, w) in samples {
        for (acc, &theta) in out.iter_mut().zip(thetas.iter()) {
            let (s, p) = caustic.differential(radius, wavelength, theta);
            *acc = Area::new(acc.value() + w * 0.5 * (s.value() + p.value()));
        }
    }
    out
}
