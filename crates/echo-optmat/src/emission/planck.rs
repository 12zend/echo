//! Planck's law for blackbody spectral radiance (CPU reference implementation, f64).
//!
//! ```text
//! B_lambda(lambda, T) = 2 h c^2 / lambda^5 * 1 / (exp(h c / (lambda k_B T)) - 1)
//! ```
//!
//! The constants are read from a [`ParamSet`], so scene overrides of `const.h`
//! and the other constants take effect. Defaults come from
//! `params/core/constants.toml`: h, c and k_B are exact SI 2019 values
//! (BIPM SI Brochure, 9th edition, 2019).
//!
//! Terms: PH-08-059, PH-06-004

use echo_core::units::{Dim, Length, Quantity, SpectralRadiance, Temperature, Velocity};
use echo_params::{ParamError, ParamSet};
use typenum::consts::{N1, N2, P1, P2, Z0};

/// Planck constant h, dimension J s = M L^2 T^-1.
///
/// Terms: PH-08-059
pub type Action = Quantity<Dim<P2, P1, N1, Z0, Z0, Z0, Z0>, f64>;

/// Boltzmann constant k_B, dimension J K^-1 = M L^2 T^-2 Θ^-1.
///
/// Terms: PH-08-059
pub type BoltzmannConstant = Quantity<Dim<P2, P1, N2, Z0, N1, Z0, Z0>, f64>;

/// The constants that enter Planck's law, as typed quantities.
///
/// Terms: PH-08-059, PH-06-004
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanckConstants {
    /// Planck constant h (J s).
    pub h: Action,
    /// Speed of light in vacuum c (m s^-1).
    pub c: Velocity,
    /// Boltzmann constant k_B (J K^-1).
    pub k_b: BoltzmannConstant,
    /// `law.blackbody.model`: the classical Rayleigh–Jeans law in place of Planck's (off in
    /// reality).
    pub rayleigh_jeans: bool,
    /// `light.global_spd.exponent`: every thermal spectrum is multiplied by `(λ / 560 nm)^x`
    /// (0 in reality).
    pub spd_exponent: f64,
}

/// Pivot wavelength (m) of `light.global_spd.exponent`: the emission there is unchanged.
pub const SPD_PIVOT_M: f64 = 560.0e-9;

impl PlanckConstants {
    /// Reads `const.h`, `const.c` and `const.k_B` from `params`, so overridden values are used.
    ///
    /// Fails when a constant is missing or its declared unit does not match.
    ///
    /// Terms: PH-08-059
    pub fn from_params(params: &ParamSet) -> Result<Self, ParamError> {
        Ok(Self {
            h: params.get::<Action>("const.h")?,
            c: params.get::<Velocity>("const.c")?,
            k_b: params.get::<BoltzmannConstant>("const.k_B")?,
            rayleigh_jeans: or_real(params.get_f64("law.blackbody.model"), 0.0)? >= 0.5,
            spd_exponent: or_real(params.get_f64("light.global_spd.exponent"), 0.0)?,
        })
    }
}

/// A counterfactual parameter that a small test registry may leave out: absent means reality.
fn or_real(value: Result<f64, ParamError>, real: f64) -> Result<f64, ParamError> {
    match value {
        Err(ParamError::UnknownId(_)) => Ok(real),
        other => other,
    }
}

/// Blackbody spectral radiance per unit wavelength at `wavelength` and temperature `t`.
///
/// The result is in SI units (W sr^-1 m^-2 m^-1). Use
/// [`SpectralRadiance::to_w_per_sr_m2_nm`] for the per-nanometre value.
///
/// `exp_m1` keeps precision when `h c / (lambda k_B T)` is small, which is the
/// Rayleigh-Jeans regime. For `T = 0` the exponent is infinite and the result is 0.
///
/// Terms: PH-08-059, PH-06-004
pub fn spectral_radiance(
    constants: &PlanckConstants,
    wavelength: Length,
    t: Temperature,
) -> SpectralRadiance {
    let h = constants.h.value();
    let speed = constants.c.value();
    let k_b = constants.k_b.value();
    let lambda = wavelength.value();
    let temperature = t.value();

    let exponent = h * speed / (lambda * k_b * temperature);
    let prefactor = 2.0 * h * speed * speed / lambda.powi(5);
    // Written so that the real law keeps its exact rounding: baselines pin it bit by bit.
    let radiance = if constants.rayleigh_jeans {
        prefactor / exponent
    } else {
        prefactor / exponent.exp_m1()
    };
    if constants.spd_exponent == 0.0 {
        return SpectralRadiance::new(radiance);
    }
    let filter = (lambda / SPD_PIVOT_M).powf(constants.spd_exponent);
    SpectralRadiance::new(radiance * filter)
}
