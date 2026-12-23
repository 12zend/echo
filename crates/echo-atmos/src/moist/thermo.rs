//! Moist thermodynamics: lapse rates, ascent, condensation and equivalent potential temperature.
//!
//! The equations are those of a dry ideal gas with water vapour and pseudo-adiabatic
//! condensation (condensate is removed immediately):
//!
//! - Dry adiabatic lapse rate: `Gamma_d = g / c_pd` (first law + hydrostatic equilibrium).
//! - Pseudo-adiabatic lapse rate:
//!   `Gamma_m = g (1 + L_v r_s / (R_d T)) / (c_pd + L_v^2 r_s eps / (R_d T^2))`,
//!   with `eps = R_d / R_v` (standard form, e.g. Emanuel 1994; the card PH-09-039 lists
//!   this form and marks the edition unverified).
//! - Saturation vapour pressure is supplied by the caller as `es(T)`. No fixed formula is
//!   built in, so a counterfactual or a different planet can pass its own function.
//!
//! Terms: PH-09-002, PH-09-003, PH-09-007, PH-09-010, PH-09-012, PH-09-039, PH-09-067,
//! PH-06-040

use core::ops::{Div, Mul};
use std::f64::consts::PI;
use std::fmt;

use echo_core::units::{
    Acceleration, Dimensionless, Energy, Frequency, Length, Mass, Pressure, Temperature,
};

/// Specific heat or specific gas constant, J kg^-1 K^-1.
///
/// Terms: PH-09-039
pub type SpecificHeat = <Energy as Div<<Mass as Mul<Temperature>>::Output>>::Output;

/// Specific energy, J kg^-1 (also latent heat).
///
/// Terms: PH-09-039
pub type SpecificEnergy = <Energy as Div<Mass>>::Output;

/// Temperature lapse rate, K m^-1.
///
/// Terms: PH-09-039
pub type LapseRate = <Temperature as Div<Length>>::Output;

/// Pressure gradient, Pa m^-1.
///
/// Terms: PH-09-002, PH-09-003
pub type PressureGradient = <Pressure as Div<Length>>::Output;

/// Squared Brunt-Vaisala frequency, s^-2.
///
/// Terms: PH-09-012
pub type FrequencySquared = <Frequency as Mul<Frequency>>::Output;

/// Errors returned by the moist-thermodynamics routines.
#[derive(Debug, Clone, PartialEq)]
pub enum MoistError {
    /// A field or argument that must be strictly positive was not.
    NonPositive {
        /// Name of the argument or field.
        name: &'static str,
        /// Value supplied.
        value: f64,
    },
    /// A value outside the domain of the model was supplied.
    OutOfRange {
        /// Description of the quantity.
        what: &'static str,
        /// Value supplied.
        value: f64,
    },
    /// A lookup needed a bracket that could not be found.
    NoBracket(&'static str),
    /// A steady gradient-wind solution does not exist (typically an intense high pressure
    /// near the equator).
    NoSteadySolution {
        /// Discriminant `f^2 r^2 - 4 r |grad p| / rho` of the quadratic.
        discriminant: f64,
    },
    /// The atmosphere is unstable (`N^2 < 0`), so no real Brunt-Vaisala frequency exists.
    Unstable {
        /// Negative `N^2` in s^-2.
        n_squared: f64,
    },
    /// An environment profile is malformed.
    InvalidProfile(&'static str),
}

impl fmt::Display for MoistError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositive { name, value } => {
                write!(f, "{name} must be positive, got {value}")
            }
            Self::OutOfRange { what, value } => {
                write!(f, "{what} is out of range: {value}")
            }
            Self::NoBracket(what) => write!(f, "could not bracket {what}"),
            Self::NoSteadySolution { discriminant } => {
                write!(
                    f,
                    "no steady gradient-wind solution (discriminant {discriminant})"
                )
            }
            Self::Unstable { n_squared } => {
                write!(f, "atmosphere is unstable: N^2 = {n_squared} s^-2")
            }
            Self::InvalidProfile(msg) => write!(f, "invalid environment profile: {msg}"),
        }
    }
}

impl std::error::Error for MoistError {}

/// Check that a value is finite and strictly positive.
pub(crate) fn require_positive(name: &'static str, value: f64) -> Result<f64, MoistError> {
    if value > 0.0 && value.is_finite() {
        Ok(value)
    } else {
        Err(MoistError::NonPositive { name, value })
    }
}

/// Thermodynamic constants of a moist ideal-gas atmosphere.
///
/// The card values are passed by the caller (no hidden defaults).
///
/// Terms: PH-09-039, PH-06-040
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoistThermoConstants {
    /// Gravitational acceleration `g`, m s^-2.
    pub gravity: Acceleration,
    /// Specific heat of dry air at constant pressure `c_pd`, J kg^-1 K^-1.
    pub cp_dry: SpecificHeat,
    /// Specific gas constant of dry air `R_d`, J kg^-1 K^-1.
    pub rd: SpecificHeat,
    /// Specific gas constant of water vapour `R_v`, J kg^-1 K^-1.
    pub rv: SpecificHeat,
    /// Latent heat of vaporization `L_v`, J kg^-1.
    pub latent_heat: SpecificEnergy,
    /// Reference pressure `p_0` for potential temperature, Pa.
    pub reference_pressure: Pressure,
}

impl MoistThermoConstants {
    /// `eps = R_d / R_v`, dimensionless.
    ///
    /// Terms: PH-09-039
    pub fn epsilon(&self) -> Result<Dimensionless, MoistError> {
        let rd = require_positive("rd", self.rd.value())?;
        let rv = require_positive("rv", self.rv.value())?;
        Ok(Dimensionless::new(rd / rv))
    }

    /// `kappa = R_d / c_pd`, dimensionless.
    ///
    /// Terms: PH-09-039
    pub fn kappa(&self) -> Result<Dimensionless, MoistError> {
        let rd = require_positive("rd", self.rd.value())?;
        let cp = require_positive("cp_dry", self.cp_dry.value())?;
        Ok(Dimensionless::new(rd / cp))
    }
}

/// Dry adiabatic lapse rate `g / c_pd`.
///
/// Derivation: first law `c_p dT - dp/rho = 0` together with hydrostatic `dp = -rho g dz`.
///
/// Terms: PH-09-039, PH-06-040
pub fn dry_adiabatic_lapse_rate(constants: &MoistThermoConstants) -> Result<LapseRate, MoistError> {
    let g = require_positive("gravity", constants.gravity.value())?;
    let cp = require_positive("cp_dry", constants.cp_dry.value())?;
    Ok(LapseRate::new(g / cp))
}

/// Vapor pressure from mixing ratio `r = eps e / (p - e)`.
///
/// Terms: PH-09-039
pub fn vapor_pressure_from_mixing_ratio(
    constants: &MoistThermoConstants,
    pressure: Pressure,
    mixing_ratio: Dimensionless,
) -> Result<Pressure, MoistError> {
    let p = require_positive("pressure", pressure.value())?;
    let r = mixing_ratio.value();
    if r < 0.0 || !r.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "mixing_ratio",
            value: r,
        });
    }
    let eps = constants.epsilon()?.value();
    Ok(Pressure::new(r * p / (eps + r)))
}

/// Saturation mixing ratio `r_s = eps e_s(T) / (p - e_s(T))`.
///
/// `es` supplies the saturation vapor pressure.
///
/// Terms: PH-09-039
pub fn saturation_mixing_ratio<F>(
    constants: &MoistThermoConstants,
    es: &F,
    temperature: Temperature,
    pressure: Pressure,
) -> Result<Dimensionless, MoistError>
where
    F: Fn(Temperature) -> Pressure,
{
    let t = require_positive("temperature", temperature.value())?;
    let p = require_positive("pressure", pressure.value())?;
    let e = es(Temperature::new(t)).value();
    if e < 0.0 || !e.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "saturation_vapor_pressure",
            value: e,
        });
    }
    if e >= p {
        return Err(MoistError::OutOfRange {
            what: "saturation_vapor_pressure / pressure",
            value: e / p,
        });
    }
    let eps = constants.epsilon()?.value();
    Ok(Dimensionless::new(eps * e / (p - e)))
}

/// Moist (pseudo-adiabatic) lapse rate `Gamma_m`.
///
/// Formula as in card PH-09-039:
/// `Gamma_m = g (1 + L_v r_s / (R_d T)) / (c_pd + L_v^2 r_s eps / (R_d T^2))`.
/// As `r_s -> 0` it reduces to `Gamma_d = g / c_pd`.
///
/// Terms: PH-09-039
pub fn moist_adiabatic_lapse_rate<F>(
    constants: &MoistThermoConstants,
    es: &F,
    temperature: Temperature,
    pressure: Pressure,
) -> Result<LapseRate, MoistError>
where
    F: Fn(Temperature) -> Pressure,
{
    let g = require_positive("gravity", constants.gravity.value())?;
    let cp = require_positive("cp_dry", constants.cp_dry.value())?;
    let rd = require_positive("rd", constants.rd.value())?;
    let lv = require_positive("latent_heat", constants.latent_heat.value())?;
    let t = require_positive("temperature", temperature.value())?;
    let eps = constants.epsilon()?.value();
    let rs = saturation_mixing_ratio(constants, es, Temperature::new(t), pressure)?.value();
    let numerator = g * (1.0 + lv * rs / (rd * t));
    let denominator = cp + lv * lv * rs * eps / (rd * t * t);
    Ok(LapseRate::new(numerator / denominator))
}

/// Potential temperature `theta = T (p_0 / p)^(R_d / c_pd)`.
///
/// Terms: PH-09-012, PH-09-039
pub fn potential_temperature(
    constants: &MoistThermoConstants,
    temperature: Temperature,
    pressure: Pressure,
) -> Result<Temperature, MoistError> {
    let t = require_positive("temperature", temperature.value())?;
    let p = require_positive("pressure", pressure.value())?;
    let p0 = require_positive("reference_pressure", constants.reference_pressure.value())?;
    let kappa = constants.kappa()?.value();
    Ok(Temperature::new(t * (p0 / p).powf(kappa)))
}

/// Temperature from potential temperature: `T = theta (p / p_0)^kappa`.
///
/// Terms: PH-09-012, PH-09-039
pub fn temperature_from_potential_temperature(
    constants: &MoistThermoConstants,
    theta: Temperature,
    pressure: Pressure,
) -> Result<Temperature, MoistError> {
    let th = require_positive("theta", theta.value())?;
    let p = require_positive("pressure", pressure.value())?;
    let p0 = require_positive("reference_pressure", constants.reference_pressure.value())?;
    let kappa = constants.kappa()?.value();
    Ok(Temperature::new(th * (p / p0).powf(kappa)))
}

/// Virtual temperature `T_v = T (1 + r / eps) / (1 + r)`.
///
/// Exact for an ideal mixture of dry air and water vapour with mixing ratio `r`.
///
/// Terms: PH-09-012
pub fn virtual_temperature(
    constants: &MoistThermoConstants,
    temperature: Temperature,
    mixing_ratio: Dimensionless,
) -> Result<Temperature, MoistError> {
    let t = require_positive("temperature", temperature.value())?;
    let r = mixing_ratio.value();
    if r < 0.0 || !r.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "mixing_ratio",
            value: r,
        });
    }
    let eps = constants.epsilon()?.value();
    Ok(Temperature::new(t * (1.0 + r / eps) / (1.0 + r)))
}

/// Virtual potential temperature `theta_v = theta (1 + r / eps) / (1 + r)`.
///
/// Equal to the potential temperature of the virtual temperature.
///
/// Terms: PH-09-012
pub fn virtual_potential_temperature(
    constants: &MoistThermoConstants,
    temperature: Temperature,
    pressure: Pressure,
    mixing_ratio: Dimensionless,
) -> Result<Temperature, MoistError> {
    let theta = potential_temperature(constants, temperature, pressure)?;
    virtual_temperature(constants, theta, mixing_ratio)
}

/// Dew point temperature for a given vapor pressure, by solving `es(T) = e`.
///
/// Terms: PH-09-007, PH-09-039
pub fn dew_point<F>(es: &F, vapor_pressure: Pressure) -> Result<Temperature, MoistError>
where
    F: Fn(Temperature) -> Pressure,
{
    let e = require_positive("vapor_pressure", vapor_pressure.value())?;
    let mut lo = 200.0_f64;
    for _ in 0..64 {
        let el = es(Temperature::new(lo)).value();
        if el.is_finite() && el <= e {
            break;
        }
        lo -= 20.0;
        if lo <= 1.0 {
            return Err(MoistError::NoBracket("dew_point (low T)"));
        }
    }
    let mut hi = 350.0_f64;
    for _ in 0..64 {
        let eh = es(Temperature::new(hi)).value();
        if eh.is_finite() && eh >= e {
            break;
        }
        hi += 20.0;
        if hi >= 3000.0 {
            return Err(MoistError::NoBracket("dew_point (high T)"));
        }
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let em = es(Temperature::new(mid)).value();
        if em < e {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(Temperature::new(0.5 * (lo + hi)))
}

/// Lifting condensation level (state at which a dry-lifted parcel becomes saturated).
///
/// Terms: PH-09-007, PH-09-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiftingCondensationLevel {
    /// Temperature at condensation, K.
    pub temperature: Temperature,
    /// Pressure at condensation, Pa.
    pub pressure: Pressure,
}

/// Computes the LCL from surface temperature, pressure and mixing ratio.
///
/// Solves `r_s(T, p(T)) = r` along the dry adiabat `p(T) = p (T / T_0)^(c_pd / R_d)`.
/// If the parcel is already saturated the input state is returned.
///
/// Terms: PH-09-007, PH-09-039
pub fn lifting_condensation_level<F>(
    constants: &MoistThermoConstants,
    es: &F,
    temperature: Temperature,
    pressure: Pressure,
    mixing_ratio: Dimensionless,
) -> Result<LiftingCondensationLevel, MoistError>
where
    F: Fn(Temperature) -> Pressure,
{
    let t0 = require_positive("temperature", temperature.value())?;
    let p0 = require_positive("pressure", pressure.value())?;
    let r = require_positive("mixing_ratio", mixing_ratio.value())?;
    let e = vapor_pressure_from_mixing_ratio(constants, Pressure::new(p0), Dimensionless::new(r))?
        .value();
    let es0 = es(Temperature::new(t0)).value();
    if !es0.is_finite() || es0 < 0.0 {
        return Err(MoistError::OutOfRange {
            what: "saturation_vapor_pressure",
            value: es0,
        });
    }
    if e >= es0 {
        return Ok(LiftingCondensationLevel {
            temperature: Temperature::new(t0),
            pressure: Pressure::new(p0),
        });
    }
    let cp_over_rd = 1.0 / constants.kappa()?.value();
    // p(T) along the dry adiabat.
    let p_of_t = |t: f64| p0 * (t / t0).powf(cp_over_rd);
    let f = |t: f64| match saturation_mixing_ratio(
        constants,
        es,
        Temperature::new(t),
        Pressure::new(p_of_t(t)),
    ) {
        Ok(rs) => rs.value() - r,
        Err(_) => f64::NAN,
    };
    let td = dew_point(es, Pressure::new(e))?.value();
    let f0 = f(t0);
    if f0.is_nan() || f0 <= 0.0 {
        // Surface stated as unsaturated but saturation mixing ratio is not larger: saturated.
        return Ok(LiftingCondensationLevel {
            temperature: Temperature::new(t0),
            pressure: Pressure::new(p0),
        });
    }
    let mut lo = td * 0.5;
    let mut found = false;
    for _ in 0..128 {
        let flo = f(lo);
        if flo.is_finite() && flo < 0.0 {
            found = true;
            break;
        }
        lo *= 0.5;
        if lo <= 1.0 {
            break;
        }
    }
    if !found {
        return Err(MoistError::NoBracket("lifting_condensation_level"));
    }
    let mut hi = t0;
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if fm.is_nan() {
            return Err(MoistError::OutOfRange {
                what: "lifting_condensation_level",
                value: mid,
            });
        }
        if fm < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let tl = 0.5 * (lo + hi);
    Ok(LiftingCondensationLevel {
        temperature: Temperature::new(tl),
        pressure: Pressure::new(p_of_t(tl)),
    })
}

/// Right-hand side of the pseudo-adiabatic ODE in `ln p`: `dT / d(ln p)`.
pub(crate) fn saturated_dtdlnp<F>(
    constants: &MoistThermoConstants,
    es: &F,
    t: f64,
    p: f64,
) -> Result<f64, MoistError>
where
    F: Fn(Temperature) -> Pressure,
{
    let cp = require_positive("cp_dry", constants.cp_dry.value())?;
    let rd = require_positive("rd", constants.rd.value())?;
    let lv = require_positive("latent_heat", constants.latent_heat.value())?;
    let eps = constants.epsilon()?.value();
    let rs = saturation_mixing_ratio(constants, es, Temperature::new(t), Pressure::new(p))?.value();
    let numerator = rd * t * (1.0 + lv * rs / (rd * t));
    let denominator = cp + lv * lv * rs * eps / (rd * t * t);
    Ok(numerator / denominator)
}

/// Right-hand side of the dry adiabatic ODE in `ln p`: `dT / d(ln p) = R_d T / c_pd`.
pub(crate) fn dry_dtdlnp(constants: &MoistThermoConstants, t: f64) -> Result<f64, MoistError> {
    let rd = require_positive("rd", constants.rd.value())?;
    let cp = require_positive("cp_dry", constants.cp_dry.value())?;
    Ok(rd * t / cp)
}

/// Integrates a temperature ODE `dT/d(ln p)` from `p_start` to `p_end` (p_end < p_start)
/// with fixed-count RK4 in `ln p`.
fn integrate_dtdlnp<F, D>(
    constants: &MoistThermoConstants,
    es: &F,
    t_start: f64,
    p_start: f64,
    p_end: f64,
    steps: usize,
    derivative: D,
) -> Result<f64, MoistError>
where
    F: Fn(Temperature) -> Pressure,
    D: Fn(&MoistThermoConstants, &F, f64, f64) -> Result<f64, MoistError>,
{
    let x0 = require_positive("pressure", p_start)?.ln();
    let x1 = require_positive("pressure", p_end)?.ln();
    let n = steps.max(1);
    let h = (x1 - x0) / n as f64;
    let mut t = t_start;
    let mut x = x0;
    for _ in 0..n {
        let p_a = x.exp();
        let k1 = derivative(constants, es, t, p_a)?;
        let p_b = (x + 0.5 * h).exp();
        let k2 = derivative(constants, es, t + 0.5 * h * k1, p_b)?;
        let k3 = derivative(constants, es, t + 0.5 * h * k2, p_b)?;
        let p_c = (x + h).exp();
        let k4 = derivative(constants, es, t + h * k3, p_c)?;
        t += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if t <= 0.0 || !t.is_finite() {
            return Err(MoistError::OutOfRange {
                what: "parcel temperature during ascent",
                value: t,
            });
        }
        x += h;
    }
    Ok(t)
}

/// Pseudo-equivalent potential temperature `theta_e`.
///
/// Definition used here: the potential temperature a parcel reaches when it is lifted
/// pseudo-adiabatically (condensate removed) until the saturation mixing ratio vanishes,
/// referenced to `constants.reference_pressure`. Along the saturated pseudo-adiabat
/// `d ln theta = -L_v d r_s / (c_pd T)`, which yields the exact invariant of the
/// pseudo-adiabatic ODE used in this module.
///
/// Terms: PH-09-007, PH-09-039
pub fn pseudo_equivalent_potential_temperature<F>(
    constants: &MoistThermoConstants,
    es: &F,
    temperature: Temperature,
    pressure: Pressure,
    mixing_ratio: Dimensionless,
) -> Result<Temperature, MoistError>
where
    F: Fn(Temperature) -> Pressure,
{
    let t = require_positive("temperature", temperature.value())?;
    let p = require_positive("pressure", pressure.value())?;
    let r = require_positive("mixing_ratio", mixing_ratio.value())?;
    let es_t = es(Temperature::new(t)).value();
    let e = vapor_pressure_from_mixing_ratio(constants, Pressure::new(p), Dimensionless::new(r))?
        .value();
    let lcl = if e >= es_t {
        LiftingCondensationLevel {
            temperature: Temperature::new(t),
            pressure: Pressure::new(p),
        }
    } else {
        lifting_condensation_level(
            constants,
            es,
            Temperature::new(t),
            Pressure::new(p),
            Dimensionless::new(r),
        )?
    };
    let tl = lcl.temperature.value();
    let pl = lcl.pressure.value();
    // Integrate toward very low pressure, where r_s is negligible and the parcel follows
    // the dry adiabat; the potential temperature there is the pseudo-equivalent limit.
    let p_end = 1.0e-4_f64;
    if pl <= p_end {
        return potential_temperature(constants, Temperature::new(tl), Pressure::new(pl));
    }
    let t_end = integrate_dtdlnp(constants, es, tl, pl, p_end, 256, saturated_dtdlnp)?;
    potential_temperature(constants, Temperature::new(t_end), Pressure::new(p_end))
}

/// Brunt-Vaisala frequency squared for the dry ideal gas: `N^2 = (g / T)(g / c_pd - Gamma)`.
///
/// Equal to `(g / theta) d(theta)/dz` under hydrostatic equilibrium. Negative in an unstable
/// layer.
///
/// Terms: PH-09-012
pub fn brunt_vaisala_squared_dry(
    constants: &MoistThermoConstants,
    temperature: Temperature,
    environmental_lapse_rate: LapseRate,
) -> Result<FrequencySquared, MoistError> {
    let g = require_positive("gravity", constants.gravity.value())?;
    let t = require_positive("temperature", temperature.value())?;
    let cp = require_positive("cp_dry", constants.cp_dry.value())?;
    let gamma = environmental_lapse_rate.value();
    if !gamma.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "lapse_rate",
            value: gamma,
        });
    }
    Ok(FrequencySquared::new((g / t) * (g / cp - gamma)))
}

/// Brunt-Vaisala frequency squared from a potential temperature gradient:
/// `N^2 = (g / theta) d(theta)/dz`.
///
/// Terms: PH-09-012
pub fn brunt_vaisala_squared_from_theta(
    gravity: Acceleration,
    potential_temperature: Temperature,
    dtheta_dz: LapseRate,
) -> Result<FrequencySquared, MoistError> {
    let g = require_positive("gravity", gravity.value())?;
    let theta = require_positive("potential_temperature", potential_temperature.value())?;
    let gradient = dtheta_dz.value();
    if !gradient.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "dtheta_dz",
            value: gradient,
        });
    }
    Ok(FrequencySquared::new(g * gradient / theta))
}

/// Brunt-Vaisala frequency `N = sqrt(N^2)`; requires a stable or neutral layer.
///
/// Terms: PH-09-012
pub fn brunt_vaisala_frequency(n_squared: FrequencySquared) -> Result<Frequency, MoistError> {
    let n2 = n_squared.value();
    if !n2.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "n_squared",
            value: n2,
        });
    }
    if n2 < 0.0 {
        return Err(MoistError::Unstable { n_squared: n2 });
    }
    Ok(Frequency::new(n2.sqrt()))
}

/// Vertical acceleration of a displaced parcel relative to its environment:
/// `a = g (T_v,parcel - T_v,environment) / T_v,environment` (positive upward).
///
/// Terms: PH-09-012
pub fn buoyancy_acceleration(
    gravity: Acceleration,
    parcel_virtual_temperature: Temperature,
    environment_virtual_temperature: Temperature,
) -> Result<Acceleration, MoistError> {
    let g = require_positive("gravity", gravity.value())?;
    let tp = require_positive(
        "parcel_virtual_temperature",
        parcel_virtual_temperature.value(),
    )?;
    let te = require_positive(
        "environment_virtual_temperature",
        environment_virtual_temperature.value(),
    )?;
    Ok(Acceleration::new(g * (tp - te) / te))
}

/// Result of the two-stage Foehn descent (card PH-09-007, T1).
///
/// Terms: PH-09-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoehnResult {
    /// Lifting condensation level on the windward side.
    pub lcl: LiftingCondensationLevel,
    /// Temperature at the mountain crest (pressure `crest_pressure`).
    pub crest_temperature: Temperature,
    /// Vapor mixing ratio at the crest after condensate has rained out.
    pub crest_mixing_ratio: Dimensionless,
    /// Temperature after dry adiabatic descent to the original pressure.
    pub leeward_temperature: Temperature,
    /// `leeward_temperature - surface_temperature`.
    pub warming: Temperature,
    /// Mixing ratio removed as precipitation (`r_surface - r_crest`).
    pub rained_out: Dimensionless,
}

/// Foehn warming for a parcel crossing a barrier and descending to the original pressure.
///
/// Windward ascent: dry to LCL, then saturated pseudo-adiabatic. Leeward descent: dry.
/// The thermostat result is that the warming equals `L_v * rained_out / c_pd` when the
/// pressure at the crest is reached on both sides by the same pressure path.
///
/// Terms: PH-09-007, PH-09-039
pub fn foehn_pseudo_adiabatic<F>(
    constants: &MoistThermoConstants,
    es: &F,
    surface_temperature: Temperature,
    surface_pressure: Pressure,
    surface_mixing_ratio: Dimensionless,
    crest_pressure: Pressure,
) -> Result<FoehnResult, MoistError>
where
    F: Fn(Temperature) -> Pressure,
{
    let t0 = require_positive("temperature", surface_temperature.value())?;
    let p0 = require_positive("pressure", surface_pressure.value())?;
    let r0 = require_positive("mixing_ratio", surface_mixing_ratio.value())?;
    let pc = require_positive("crest_pressure", crest_pressure.value())?;
    if pc >= p0 {
        return Err(MoistError::OutOfRange {
            what: "crest_pressure (must be below surface pressure)",
            value: pc,
        });
    }
    let lcl = lifting_condensation_level(
        constants,
        es,
        Temperature::new(t0),
        Pressure::new(p0),
        Dimensionless::new(r0),
    )?;
    let (t_crest, r_crest) = if pc >= lcl.pressure.value() {
        // Crest below the LCL: dry ascent only, no condensation.
        let tc = integrate_dtdlnp(constants, es, t0, p0, pc, 512, |c, _e, t, _p| {
            dry_dtdlnp(c, t)
        })?;
        (tc, r0)
    } else {
        let t_l = lcl.temperature.value();
        let p_l = lcl.pressure.value();
        let t_lcl_to_crest = integrate_dtdlnp(constants, es, t_l, p_l, pc, 512, saturated_dtdlnp)?;
        let rc = saturation_mixing_ratio(
            constants,
            es,
            Temperature::new(t_lcl_to_crest),
            Pressure::new(pc),
        )?
        .value();
        (t_lcl_to_crest, rc.min(r0).max(0.0))
    };
    // Dry descent back to p0: potential temperature conserved.
    let leeward = temperature_from_potential_temperature(
        constants,
        potential_temperature(constants, Temperature::new(t_crest), Pressure::new(pc))?,
        Pressure::new(p0),
    )?
    .value();
    Ok(FoehnResult {
        lcl,
        crest_temperature: Temperature::new(t_crest),
        crest_mixing_ratio: Dimensionless::new(r_crest),
        leeward_temperature: Temperature::new(leeward),
        warming: Temperature::new(leeward - t0),
        rained_out: Dimensionless::new((r0 - r_crest).max(0.0)),
    })
}

/// A widely used Businger-Dyer type stability profile constant set.
///
/// The coefficients are passed by the caller (card PH-09-067 marks the values unverified).
///
/// Terms: PH-09-010, PH-09-067
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StabilityParams {
    /// Unstable-side coefficient `gamma` in `x = (1 - gamma z/L)^(1/4)`.
    pub gamma: Dimensionless,
    /// Stable-side coefficient `beta` in `Psi_m = -beta z/L`.
    pub beta: Dimensionless,
}

/// Monin-Obukhov momentum stability function `Psi_m(z/L)`.
///
/// Unstable (`L < 0`): `Psi_m = 2 ln((1+x)/2) + ln((1+x^2)/2) - 2 atan(x) + pi/2`
/// with `x = (1 - gamma z/L)^(1/4)`.
/// Stable (`L > 0`): `Psi_m = -beta z/L`.
/// Neutral (`|L| = infinity`): zero.
///
/// Terms: PH-09-010, PH-09-067
pub fn monin_obukhov_psi_m(
    height: Length,
    obukhov_length: Length,
    params: &StabilityParams,
) -> Result<Dimensionless, MoistError> {
    let z = require_positive("height", height.value())?;
    let l = obukhov_length.value();
    if l.is_infinite() {
        return Ok(Dimensionless::new(0.0));
    }
    if !l.is_finite() || l == 0.0 {
        return Err(MoistError::OutOfRange {
            what: "obukhov_length",
            value: l,
        });
    }
    let zeta = z / l;
    let psi = if zeta < 0.0 {
        let gamma = require_positive("gamma", params.gamma.value())?;
        let base = 1.0 - gamma * zeta;
        if base <= 0.0 {
            return Err(MoistError::OutOfRange {
                what: "1 - gamma z/L",
                value: base,
            });
        }
        let x = base.powf(0.25);
        // The expression is near zero at neutral; add the analytic form.
        2.0 * ((1.0 + x) / 2.0).ln() + ((1.0 + x * x) / 2.0).ln() - 2.0 * x.atan() + PI / 2.0
    } else if zeta > 0.0 {
        let beta = params.beta.value();
        if !beta.is_finite() || beta < 0.0 {
            return Err(MoistError::OutOfRange {
                what: "beta",
                value: beta,
            });
        }
        -beta * zeta
    } else {
        0.0
    };
    Ok(Dimensionless::new(psi))
}

/// Log-law wind speed `U(z) = (u* / kappa) ln(z / z0)` for neutral conditions.
///
/// Returns zero for `z <= z0` (card PH-09-067: the surface is at `z0`).
///
/// Terms: PH-09-010, PH-09-067
pub fn wind_speed_log_law(
    friction_velocity: echo_core::units::Velocity,
    roughness_length: Length,
    height: Length,
    von_karman: Dimensionless,
) -> Result<echo_core::units::Velocity, MoistError> {
    let u_star = friction_velocity.value();
    if u_star < 0.0 || !u_star.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "friction_velocity",
            value: u_star,
        });
    }
    let z0 = require_positive("roughness_length", roughness_length.value())?;
    let kappa = require_positive("von_karman", von_karman.value())?;
    let z = height.value();
    if !z.is_finite() || z < 0.0 {
        return Err(MoistError::OutOfRange {
            what: "height",
            value: z,
        });
    }
    if z <= z0 {
        return Ok(echo_core::units::Velocity::new(0.0));
    }
    Ok(echo_core::units::Velocity::new(
        u_star / kappa * (z / z0).ln(),
    ))
}

/// Monin-Obukhov wind profile `U(z) = (u* / kappa) [ln(z/z0) - Psi_m(z/L)]`.
///
/// Terms: PH-09-010, PH-09-067
pub fn wind_speed_monin_obukhov(
    friction_velocity: echo_core::units::Velocity,
    roughness_length: Length,
    height: Length,
    von_karman: Dimensionless,
    obukhov_length: Length,
    params: &StabilityParams,
) -> Result<echo_core::units::Velocity, MoistError> {
    let u_star = friction_velocity.value();
    if u_star < 0.0 || !u_star.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "friction_velocity",
            value: u_star,
        });
    }
    let z0 = require_positive("roughness_length", roughness_length.value())?;
    let kappa = require_positive("von_karman", von_karman.value())?;
    let z = height.value();
    if !z.is_finite() || z < 0.0 {
        return Err(MoistError::OutOfRange {
            what: "height",
            value: z,
        });
    }
    if z <= z0 {
        return Ok(echo_core::units::Velocity::new(0.0));
    }
    let psi = monin_obukhov_psi_m(height, obukhov_length, params)?;
    let u = u_star / kappa * ((z / z0).ln() - psi.value());
    Ok(echo_core::units::Velocity::new(u))
}

/// Power-law wind profile `U(z) = U_ref (z / z_ref)^alpha` (card PH-09-067, T0).
///
/// Terms: PH-09-067
pub fn wind_speed_power_law(
    reference_speed: echo_core::units::Velocity,
    reference_height: Length,
    height: Length,
    alpha: Dimensionless,
) -> Result<echo_core::units::Velocity, MoistError> {
    let ur = reference_speed.value();
    if ur < 0.0 || !ur.is_finite() {
        return Err(MoistError::OutOfRange {
            what: "reference_speed",
            value: ur,
        });
    }
    let zr = require_positive("reference_height", reference_height.value())?;
    let z = require_positive("height", height.value())?;
    if !alpha.value().is_finite() {
        return Err(MoistError::OutOfRange {
            what: "alpha",
            value: alpha.value(),
        });
    }
    Ok(echo_core::units::Velocity::new(
        ur * (z / zr).powf(alpha.value()),
    ))
}
