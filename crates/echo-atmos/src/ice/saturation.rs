//! Saturation vapour pressure helpers and the peak ice supersaturation.
//!
//! The module functions do not embed a fixed saturation curve: callers pass
//! saturation vapour pressure and latent heat as functions of temperature to
//! the process models. Two small analytic helpers are provided here so that
//! callers and tests can build a consistent curve from caller-supplied
//! reference values.
//!
//! Terms: PH-09-016, PH-09-019, PH-09-020

use echo_core::units::{Pressure, Temperature};

use crate::ice::error::{IceResult, positive};
use crate::ice::units::{SpecificEnergy, SpecificHeat};

/// Saturation vapour pressure from the integrated Clausius–Clapeyron equation
/// with a constant effective latent heat.
///
/// `e_s(T) = e_ref exp(-(L / R_v) (1/T - 1/T_ref))`
///
/// This is the ideal-gas, constant-latent-heat approximation; temperature
/// dependence of `L` can be supplied by the caller as a function everywhere
/// else in this module. All reference values and the latent heat are explicit
/// arguments.
///
/// Terms: PH-09-016, PH-09-020
pub fn clausius_clapeyron_pressure(
    temperature: Temperature,
    reference_temperature: Temperature,
    reference_pressure: Pressure,
    latent_heat: SpecificEnergy,
    vapor_gas_constant: SpecificHeat,
) -> IceResult<Pressure> {
    let t = positive(temperature.value(), "temperature")?;
    let t_ref = positive(reference_temperature.value(), "reference_temperature")?;
    let p_ref = positive(reference_pressure.value(), "reference_pressure")?;
    let latent = positive(latent_heat.value(), "latent_heat")?;
    let r_v = positive(vapor_gas_constant.value(), "vapor_gas_constant")?;
    let exponent = -(latent / r_v) * (1.0 / t - 1.0 / t_ref);
    let value = p_ref * exponent.exp();
    if !value.is_finite() || value < 0.0 {
        return Err(crate::ice::IceError::NonFinite(
            "clausius_clapeyron_pressure",
        ));
    }
    Ok(Pressure::new(value))
}

/// Result of searching for the largest water-minus-ice saturation vapour
/// pressure difference between two temperatures.
///
/// Terms: PH-09-016, PH-09-020
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeakSupersaturation {
    /// Temperature at the maximum of `e_sw - e_si`, in kelvin.
    pub temperature: Temperature,
    /// Vapour pressure over water at that temperature.
    pub pressure_over_water: Pressure,
    /// Vapour pressure over ice at that temperature.
    pub pressure_over_ice: Pressure,
    /// The difference `e_sw - e_si` (positive for ice supersaturation).
    pub difference: Pressure,
}

/// Finds the temperature in `[t_low, t_high]` where water-saturated air has
/// the largest absolute supersaturation with respect to ice, `e_sw(T) - e_si(T)`.
///
/// The search is a golden-section maximisation of the caller-supplied
/// saturation curves. It assumes the difference is unimodal on the interval,
/// which holds for the physical saturation curves below the triple point.
/// The caller supplies `saturation_over_water` and `saturation_over_ice` as
/// functions of temperature (in kelvin).
///
/// Terms: PH-09-016, PH-09-020
pub fn peak_supersaturation_over_ice(
    t_low: Temperature,
    t_high: Temperature,
    saturation_over_water: &dyn Fn(Temperature) -> Pressure,
    saturation_over_ice: &dyn Fn(Temperature) -> Pressure,
) -> IceResult<PeakSupersaturation> {
    let mut a = positive(t_low.value(), "t_low")?;
    let mut b = positive(t_high.value(), "t_high")?;
    if b <= a {
        return Err(crate::ice::IceError::InvalidArgument("t_high"));
    }

    let difference = |t: f64| -> IceResult<f64> {
        let ew = positive(
            saturation_over_water(Temperature::new(t)).value(),
            "saturation_over_water",
        )?;
        let ei = positive(
            saturation_over_ice(Temperature::new(t)).value(),
            "saturation_over_ice",
        )?;
        Ok(ew - ei)
    };

    let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0; // 0.618...
    let mut c = b - inv_phi * (b - a);
    let mut d = a + inv_phi * (b - a);
    let mut fc = difference(c)?;
    let mut fd = difference(d)?;

    // 200 iterations shrink the interval by 0.618^200 << 1e-40; stop earlier at
    // a temperature width of 1e-10 K.
    for _ in 0..200 {
        if (b - a) < 1.0e-10 {
            break;
        }
        if fc < fd {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = difference(d)?;
        } else {
            b = d;
            d = c;
            fd = fc;
            c = b - inv_phi * (b - a);
            fc = difference(c)?;
        }
    }

    let t = 0.5 * (a + b);
    let ew = saturation_over_water(Temperature::new(t)).value();
    let ei = saturation_over_ice(Temperature::new(t)).value();
    if !ew.is_finite() || !ei.is_finite() {
        return Err(crate::ice::IceError::NonFinite(
            "peak_supersaturation_over_ice",
        ));
    }
    Ok(PeakSupersaturation {
        temperature: Temperature::new(t),
        pressure_over_water: Pressure::new(ew),
        pressure_over_ice: Pressure::new(ei),
        difference: Pressure::new(ew - ei),
    })
}
