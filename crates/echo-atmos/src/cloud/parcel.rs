//! Adiabatic ascent of an air parcel with condensation and Köhler droplet growth.
//!
//! State: height z, temperature T, pressure p, vapour mixing ratio q_v, and for each
//! aerosol class a droplet radius r_k. Per kilogram of dry air the number N_k of each class
//! is fixed (no mixing, no sedimentation).
//!
//! Equations (updraft w, constant):
//! - dz/dt = w
//! - dp/dt = −g p w / (R_d T)                        (hydrostatic, dry)
//! - dr_k/dt = (S − S_eq,k(r_k)) / (r_k F),  F = F_k + F_d   (see `growth`, `kohler`)
//! - dq_l/dt = Σ N_k 4π ρ_w r_k² dr_k/dt               (condensed water)
//! - dq_v/dt = −dq_l/dt
//! - dT/dt = −(g/c_p) w + (L_v/c_p) dq_l/dt
//!
//! Saturation ratio: S = e / e_s(T), with e = p q_v / (ε + (1 − ε) q_v).
//!
//! Numerical scheme. The droplet equation is stiff for the smallest droplets (their
//! relaxation time is far below a second), so each droplet is advanced with a linearly
//! implicit Euler step, and the thermodynamic increments use the exact condensed-water
//! increment Δq_l of that step. Hence the discrete energy h_l = c_p T + g z − L_v q_l and
//! the discrete total water q_v + q_l are conserved to rounding. The scheme is first
//! order in the time step; the observed order is reported in the tests.
//!
//! Terms: PH-09-013 (parcel), PH-09-014 (activation), PH-09-015 (growth)

use echo_core::units::{
    Dim, Dimensionless, Length, Pressure, Quantity, Temperature, Time, Velocity,
};
use typenum::consts::{N1, Z0};

use super::growth;
use super::kohler::{KohlerCurve, kelvin_coefficient_m};
use super::summary::{DropSummary, summarize};
use super::{CloudConstants, CloudError};

/// Number per kilogram of dry air (kg⁻¹).
pub type PerKilogram = Quantity<Dim<Z0, N1, Z0, Z0, Z0, Z0, Z0>>;

/// One aerosol class: a dry radius, a hygroscopicity and its number per kilogram of dry air.
///
/// Terms: PH-09-014
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AerosolClass {
    /// Dry radius r_d.
    pub dry_radius: Length,
    /// Hygroscopicity κ (≥ 0; κ > 0 for activation).
    pub kappa: Dimensionless,
    /// Number per kilogram of dry air.
    pub number_per_mass_air: PerKilogram,
}

/// Fixed settings of a parcel run.
///
/// `saturation_vapor_pressure` gives e_s(T) over liquid water; the caller chooses the
/// formula (Murphy & Koop 2005 is the intended choice).
pub struct ParcelSettings<'a> {
    /// Physical constants.
    pub constants: CloudConstants,
    /// Updraft speed w (constant).
    pub updraft: Velocity,
    /// Saturation vapour pressure over liquid water, e_s(T).
    pub saturation_vapor_pressure: &'a dyn Fn(Temperature) -> Pressure,
    /// Aerosol classes.
    pub classes: Vec<AerosolClass>,
}

/// Initial state of the parcel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParcelInitial {
    /// Height z₀.
    pub height: Length,
    /// Temperature T₀.
    pub temperature: Temperature,
    /// Pressure p₀.
    pub pressure: Pressure,
    /// Vapour mixing ratio q_v,0 (kg kg⁻¹ of dry air).
    pub vapor_mixing_ratio: Dimensionless,
}

/// State of the parcel at one time.
#[derive(Debug, Clone, PartialEq)]
pub struct ParcelState {
    /// Elapsed time.
    pub time: Time,
    /// Height.
    pub height: Length,
    /// Temperature.
    pub temperature: Temperature,
    /// Pressure.
    pub pressure: Pressure,
    /// Vapour mixing ratio q_v.
    pub vapor_mixing_ratio: Dimensionless,
    /// Condensed-water mixing ratio q_l (from the droplet radii).
    pub liquid_mixing_ratio: Dimensionless,
    /// Droplet radius of each aerosol class (same order as `ParcelSettings::classes`).
    pub radii: Vec<Length>,
    /// Saturation ratio S at this state.
    pub saturation_ratio: Dimensionless,
    /// Largest saturation ratio reached during the run.
    pub max_saturation_ratio: Dimensionless,
}

/// Liquid mixing ratio of the initial droplets (the start of each radius is
/// r_d (1 + 10⁻⁶), so this is a small non-zero value).
#[must_use]
pub fn initial_liquid_mixing_ratio(
    constants: &CloudConstants,
    classes: &[AerosolClass],
) -> Dimensionless {
    let rho_w = constants.liquid_density.value();
    let sum: f64 = classes
        .iter()
        .map(|c| {
            let rd = start_radius(c.dry_radius.value());
            c.number_per_mass_air.value() * 4.0 / 3.0
                * std::f64::consts::PI
                * rho_w
                * (rd.powi(3) - c.dry_radius.value().powi(3))
        })
        .sum();
    Dimensionless::new(sum)
}

fn start_radius(rd: f64) -> f64 {
    rd * (1.0 + 1e-6)
}

/// Integrates the parcel from `initial` for `t_end` with steps of about `dt`.
///
/// The number of steps is `round(t_end / dt)`, and the actual step is `t_end / steps`.
///
/// # Errors
/// Returns an error for non-positive times, a negative vapour mixing ratio, or invalid
/// aerosol classes, and propagates errors of the vapour-pressure and growth functions.
///
/// Terms: PH-09-013, PH-09-014, PH-09-015
pub fn integrate(
    settings: &ParcelSettings<'_>,
    initial: &ParcelInitial,
    t_end: Time,
    dt: Time,
) -> Result<ParcelState, CloudError> {
    if super::not_positive(t_end.value()) {
        return Err(CloudError::NonPositive {
            quantity: "end time",
        });
    }
    if super::not_positive(dt.value()) {
        return Err(CloudError::NonPositive {
            quantity: "time step",
        });
    }
    if super::negative(initial.vapor_mixing_ratio.value()) {
        return Err(CloudError::OutOfRange {
            quantity: "vapour mixing ratio",
            detail: "must be zero or positive",
        });
    }
    let steps = (t_end.value() / dt.value()).round().max(1.0) as usize;
    let h = t_end.value() / steps as f64;

    let c = &settings.constants;
    let g = c.gravity.value();
    let cp = c.dry_air_cp.value();
    let lv = c.latent_heat.value();
    let rd_air = c.dry_air_gas_constant().value();
    let eps = c.epsilon().value();
    let rho_w = c.liquid_density.value();
    let w = settings.updraft.value();
    let pi = std::f64::consts::PI;

    let n_cls = settings.classes.len();
    let dry: Vec<f64> = settings
        .classes
        .iter()
        .map(|k| k.dry_radius.value())
        .collect();
    let kappa: Vec<f64> = settings.classes.iter().map(|k| k.kappa.value()).collect();
    let number: Vec<f64> = settings
        .classes
        .iter()
        .map(|k| k.number_per_mass_air.value())
        .collect();
    for (i, &rd) in dry.iter().enumerate() {
        if super::not_positive(rd) {
            return Err(CloudError::NonPositive {
                quantity: "dry radius",
            });
        }
        if super::negative(kappa[i]) || super::negative(number[i]) {
            return Err(CloudError::OutOfRange {
                quantity: "aerosol class",
                detail: "kappa and number must be zero or positive",
            });
        }
    }
    let mut radii: Vec<f64> = dry.iter().map(|&rd| start_radius(rd)).collect();

    let mut t = initial.temperature.value();
    let mut p = initial.pressure.value();
    let mut qv = initial.vapor_mixing_ratio.value();
    let mut z = initial.height.value();
    let mut s_max = f64::NEG_INFINITY;

    for _ in 0..steps {
        let temperature = Temperature::new(t);
        let es = (settings.saturation_vapor_pressure)(temperature).value();
        let e = p * qv / (eps + (1.0 - eps) * qv);
        let s = e / es;
        s_max = s_max.max(s);
        let resistance =
            growth::resistance_terms(c, temperature, Pressure::new(p), Pressure::new(es))?
                .total()
                .value();
        let a = kelvin_coefficient_m(c, t);

        let mut dq_l = 0.0;
        for k in 0..n_cls {
            let r = radii[k];
            let curve = KohlerCurve::from_parts(a, dry[k], kappa[k]);
            let seq = curve.ratio_f64(r);
            let dseq = seq * curve.log_slope_f64(r);
            let rate = (s - seq) / (r * resistance);
            // d(rate)/dr for the linearly implicit step.
            let jac = -dseq / (r * resistance) - (s - seq) / (r * r * resistance);
            let denom = 1.0 - h * jac;
            let dr = if denom > 0.0 {
                h * rate / denom
            } else {
                h * rate
            };
            let r_new = (r + dr).max(dry[k] * (1.0 + 1e-9));
            dq_l += number[k] * 4.0 / 3.0 * pi * rho_w * (r_new.powi(3) - r.powi(3));
            radii[k] = r_new;
        }

        let t_new = t - g / cp * w * h + lv / cp * dq_l;
        p *= 1.0 - g * w * h / (rd_air * t);
        z += w * h;
        qv -= dq_l;
        t = t_new;
    }

    // Saturation at the final state.
    let temperature = Temperature::new(t);
    let es = (settings.saturation_vapor_pressure)(temperature).value();
    let e = p * qv / (eps + (1.0 - eps) * qv);
    let s = e / es;
    s_max = s_max.max(s);
    let ql: f64 = (0..n_cls)
        .map(|k| number[k] * 4.0 / 3.0 * pi * rho_w * (radii[k].powi(3) - dry[k].powi(3)))
        .sum();

    Ok(ParcelState {
        time: Time::new(steps as f64 * h),
        height: Length::new(z),
        temperature,
        pressure: Pressure::new(p),
        vapor_mixing_ratio: Dimensionless::new(qv),
        liquid_mixing_ratio: Dimensionless::new(ql),
        radii: radii.iter().map(|&r| Length::new(r)).collect(),
        saturation_ratio: Dimensionless::new(s),
        max_saturation_ratio: Dimensionless::new(s_max),
    })
}

/// Number per kilogram of dry air of the droplets that have passed their critical radius
/// (activated), at `state`.
///
/// # Errors
/// Propagates [`CloudError`] from the critical-point search (a class with κ = 0 never
/// activates and is counted as not activated, so this only fails on invalid input).
///
/// Terms: PH-09-014
pub fn activated_number(
    settings: &ParcelSettings<'_>,
    state: &ParcelState,
) -> Result<PerKilogram, CloudError> {
    let mut total = 0.0;
    for (class, radius) in settings.classes.iter().zip(&state.radii) {
        if class.kappa.value() <= 0.0 {
            continue;
        }
        let curve = KohlerCurve::new(
            &settings.constants,
            state.temperature,
            class.dry_radius,
            class.kappa,
        )?;
        let critical = curve.critical_point()?;
        if radius.value() >= critical.radius.value() {
            total += class.number_per_mass_air.value();
        }
    }
    Ok(PerKilogram::new(total))
}

/// Number density and optical summary of the droplets at `state`, with dry air density
/// ρ_air = p / (R_d T) (dry-air approximation).
///
/// # Errors
/// Propagates [`CloudError`] from [`summarize`].
///
/// The output is the optical input (number density and effective radius) for later
/// radiative use; it is not the cloud radiative effect itself.
///
/// Terms: PH-09-015
pub fn drop_summary(
    settings: &ParcelSettings<'_>,
    state: &ParcelState,
) -> Result<DropSummary, CloudError> {
    let rho_air = state.pressure.value()
        / (settings.constants.dry_air_gas_constant().value() * state.temperature.value());
    let samples: Vec<(Length, super::NumberDensity)> = settings
        .classes
        .iter()
        .zip(&state.radii)
        .map(|(class, r)| {
            (
                *r,
                super::NumberDensity::new(class.number_per_mass_air.value() * rho_air),
            )
        })
        .collect();
    summarize(&samples, settings.constants.liquid_density)
}
