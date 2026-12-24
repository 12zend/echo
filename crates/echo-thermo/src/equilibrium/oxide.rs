//! Parabolic oxide growth and thin-film interference colours (tempering colours).
//!
//! Oxide thickness obeys the parabolic law `x^2 = k_p t` with Arrhenius rate
//! `k_p = A exp(-Q / (R T))` (Wagner 1933, book edition unverified). The model integrates
//! `dx/dt = k_p / (2x)` by Crank–Nicolson and also evaluates the Airy reflectance of a
//! dielectric film of index `n_f` on an absorbing substrate of complex index `N_s = n_s - i k_s`
//! with the `exp(+i omega t)` convention of `echo_optmat::thinfilm` (ADR-0005):
//!
//! ```text
//! r = (r01 + r12 exp(-2 i delta)) / (1 + r01 r12 exp(-2 i delta)),
//! delta = 2 pi n_f d / lambda,   R = |r|^2
//! ```
//!
//! Terms: PH-06-062

use echo_core::math::complex::Complex64;
use echo_core::units::{Length, Temperature, Time};

use super::{EquilibriumError, finite, positive};

/// Parabolic oxidation model with Arrhenius rate constant.
///
/// Terms: PH-06-062
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParabolicOxidation {
    /// Pre-exponential factor of `k_p`, m^2 s^-1.
    pub pre_exponential: f64,
    /// Activation energy `Q`, J mol^-1.
    pub activation_energy: f64,
    /// Molar gas constant, J mol^-1 K^-1.
    pub gas_constant: f64,
    /// Counterfactual multiplier of `k_p` (default 1).
    pub growth_scale: f64,
}

impl ParabolicOxidation {
    /// Creates a validated model.
    ///
    /// Terms: PH-06-062
    pub fn new(
        pre_exponential: f64,
        activation_energy: f64,
        gas_constant: f64,
        growth_scale: f64,
    ) -> Result<Self, EquilibriumError> {
        let a = positive(pre_exponential, "oxide pre-exponential factor")?;
        let q = positive(activation_energy, "oxide activation energy")?;
        let r = positive(gas_constant, "gas constant")?;
        let s = finite(growth_scale, "oxide growth scale")?;
        if s < 0.0 {
            return Err(EquilibriumError::OutOfRange {
                quantity: "oxide growth scale",
                bound: ">= 0",
            });
        }
        Ok(Self {
            pre_exponential: a,
            activation_energy: q,
            gas_constant: r,
            growth_scale: s,
        })
    }

    /// Parabolic rate constant `k_p` at temperature `t`, m^2 s^-1.
    ///
    /// Terms: PH-06-062
    pub fn rate_constant(&self, t: Temperature) -> Result<f64, EquilibriumError> {
        let temp = positive(t.value(), "oxide temperature")?;
        Ok(self.growth_scale
            * self.pre_exponential
            * (-self.activation_energy / (self.gas_constant * temp)).exp())
    }

    /// Oxide thickness at time `t` by Crank–Nicolson integration of `dx/dt = k_p/(2x)`.
    ///
    /// Terms: PH-06-062
    pub fn thickness_numeric(
        &self,
        temperature: Temperature,
        time: Time,
        steps: usize,
    ) -> Result<Length, EquilibriumError> {
        let t_end = positive(time.value(), "oxidation time")?;
        let k = self.rate_constant(temperature)?;
        if steps == 0 {
            return Err(EquilibriumError::Invalid { quantity: "steps" });
        }
        if k <= 0.0 {
            return Err(EquilibriumError::OutOfRange {
                quantity: "oxide rate constant",
                bound: "> 0",
            });
        }
        // Start at a tiny fraction of the total time to avoid the singular x = 0 point,
        // and use geometrically growing time steps so the Crank-Nicolson ratio dt/x^2 stays
        // small while the initial transient is crossed.
        let t0 = t_end * 1e-8;
        let x0 = (k * t0).sqrt();
        let ratio = (t_end / t0).powf(1.0 / steps as f64);
        let mut t = t0;
        let mut x = x0;
        for _ in 0..steps {
            let t_next = t * ratio;
            let dt = t_next - t;
            // x_new - x = dt/2 * [k/(2x) + k/(2 x_new)].
            let a = x + dt * k / (4.0 * x);
            let disc = a * a + dt * k;
            x = 0.5 * (a + disc.sqrt());
            t = t_next;
        }
        Ok(Length::new(x))
    }
}

/// Airy reflectance of a non-absorbing film of index `n_film` and thickness `thickness`
/// on a substrate with complex index `n - i k`, in air.
///
/// Terms: PH-06-062
pub fn airy_reflectance(
    n_film: f64,
    thickness: Length,
    wavelength: Length,
    substrate: Complex64,
) -> Result<f64, EquilibriumError> {
    let nf = positive(n_film, "film refractive index")?;
    let d = finite(thickness.value(), "film thickness")?;
    if d < 0.0 {
        return Err(EquilibriumError::OutOfRange {
            quantity: "film thickness",
            bound: ">= 0",
        });
    }
    let lambda = positive(wavelength.value(), "wavelength")?;
    let r01 = (1.0 - nf) / (1.0 + nf);
    let nf_c = Complex64::real(nf);
    let r12 = (nf_c - substrate) / (nf_c + substrate);
    let delta = 2.0 * core::f64::consts::PI * nf * d / lambda;
    let phase = Complex64::from_polar(1.0, -2.0 * delta);
    let numerator = Complex64::new(r01, 0.0) + r12 * phase;
    let denominator = Complex64::new(1.0, 0.0) + Complex64::new(r01, 0.0) * r12 * phase;
    let r = numerator / denominator;
    Ok(r.norm_sqr())
}
