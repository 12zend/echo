//! Simplified Sun: a uniform-temperature blackbody disk with centre-to-limb darkening (T0).
//!
//! The disk radiance per unit wavelength at a point with cosine `mu` to the
//! surface normal is
//!
//! ```text
//! L_lambda(lambda, mu) = B_lambda(lambda, T_eff) * g(mu) / <g>,
//! g(mu) = (2 + 3 mu) / 5,   <g> = 4/5 (disk average of g)
//! ```
//!
//! `g` is the grey-atmosphere Eddington limb-darkening law, I(mu)/I(1) = (2 + 3 mu)/5.
//! The normalisation by `<g>` makes the disk-averaged radiance equal Planck's law
//! `B_lambda(lambda, T_eff)`. Integrated over wavelength, the irradiance at distance
//! `d` is then `sigma T_eff^4 (R / d)^2`.
//!
//! This is the T0 model: grey-atmosphere Eddington approximation, with the linear law
//! `u = 3/5` (`mu` in `[0, 1]`). The observed polynomial fit of Neckel & Labs (1994,
//! Solar Physics 153, 91, DOI 10.1007/BF00712494) is planned as T1 and will replace `g`
//! in a later task. The coefficients `2` and `3` are model constants, not parameters.
//! Stellar models (P2) will replace this disk.
//!
//! Nominal radius and effective temperature come from `params/astro/sun.toml`
//! (IAU 2015 Resolution B3). Planck's law comes from [`crate::emission::planck`].
//!
//! Terms: PH-08-059, PH-08-058

use echo_core::units::{Length, SpectralRadiance, Temperature};
use echo_params::{ParamError, ParamSet};

use crate::emission::planck::{PlanckConstants, spectral_radiance};

/// Disk average of the limb-darkening factor `g(mu) = (2 + 3 mu) / 5` over the projected disk.
///
/// `(1/pi R^2) * integral over disk of g dA = 2 * integral_0^1 g(mu) mu dmu = 4/5`.
///
/// Terms: PH-08-058
pub const DISK_MEAN_GRADIENT: f64 = 4.0 / 5.0;

/// Linear limb-darkening coefficient `u` implied by the T0 law `I(mu)/I(1) = 1 - u (1 - mu)`.
///
/// This is a model constant. It is not a parameter.
///
/// Terms: PH-08-058
pub const LINEAR_LIMB_DARKENING_U: f64 = 3.0 / 5.0;

/// Limb-darkening factor `g(mu) = (2 + 3 mu) / 5` (T0), with `g(1) = 1`.
///
/// `mu` is the cosine of the angle between the line of sight and the surface normal, in `[0, 1]`.
///
/// Terms: PH-08-058
#[inline]
pub fn limb_darkening(mu: f64) -> f64 {
    (2.0 + 3.0 * mu) / 5.0
}

/// The parameters of the simplified Sun, in SI units.
///
/// Terms: PH-08-059, PH-08-058
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SunModel {
    /// Photospheric radius R (nominal, IAU 2015 B3).
    pub radius: Length,
    /// Effective temperature T_eff (nominal, IAU 2015 B3).
    pub t_eff: Temperature,
}

impl SunModel {
    /// Reads `astro.sun.radius` and `astro.sun.effective_temperature` from `params`.
    ///
    /// Fails when a parameter is missing or its declared unit does not match.
    ///
    /// Terms: PH-08-059
    pub fn from_params(params: &ParamSet) -> Result<Self, ParamError> {
        Ok(Self {
            radius: params.get::<Length>("astro.sun.radius")?,
            t_eff: params.get::<Temperature>("astro.sun.effective_temperature")?,
        })
    }

    /// Spectral radiance of the disk at wavelength `wavelength` and cosine `mu` to the normal.
    ///
    /// The disk average over the projected disk equals Planck's law at `T_eff`.
    ///
    /// Terms: PH-08-058, PH-08-059
    #[inline]
    pub fn disk_spectral_radiance(
        &self,
        constants: &PlanckConstants,
        wavelength: Length,
        mu: f64,
    ) -> SpectralRadiance {
        let planck = spectral_radiance(constants, wavelength, self.t_eff);
        SpectralRadiance::new(planck.value() * limb_darkening(mu) / DISK_MEAN_GRADIENT)
    }
}
