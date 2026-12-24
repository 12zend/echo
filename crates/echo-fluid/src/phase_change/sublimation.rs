//! Sublimation and frost formation from the Murphy-Koop saturation formulas.
//!
//! Saturation vapour pressure over ice and over liquid water (Murphy & Koop 2005,
//! Q. J. R. Meteorol. Soc. 131, 1539-1565; the polynomial coefficients are from
//! memory and are marked unverified). Sublimation uses the same Hertz-Knudsen-
//! Schrage interface flux as evaporation with the ice saturation pressure. Frost
//! deposition is diffusion limited: `j_dep = h_m (rho_v,inf - rho_v,s)` with
//! `rho_v,s = e_i(T_s) / (R_v T_s)`.
//!
//! Terms: PH-05-023, PH-05-024

use echo_core::units::{Pressure, Temperature};

use super::evaporation::interface_mass_flux_with_saturation;
use super::{
    GAS_CONSTANT, MOLAR_MASS_WATER, MassFlux, MassTransferCoefficient, PhaseError,
    SPECIFIC_GAS_CONSTANT_WATER, positive,
};

/// Saturation vapour pressure over ice, Pa (Murphy & Koop 2005; coefficients from memory,
/// unverified).
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] outside 190 K to 273.16 K.
///
/// Terms: PH-05-023, PH-05-024
pub fn ice_saturation_pressure(temperature: Temperature) -> Result<Pressure, PhaseError> {
    let t = positive("temperature", temperature.value())?;
    if !(190.0..=273.16).contains(&t) {
        return Err(PhaseError::OutOfRange {
            quantity: "ice saturation pressure",
            bound: "190 K <= T <= 273.16 K",
        });
    }
    let ln_p = 9.550_426 - 5723.265 / t + 3.530_68 * t.ln() - 0.007_283_32 * t;
    Ok(Pressure::new(ln_p.exp()))
}

/// Saturation vapour pressure over liquid water, Pa (Murphy & Koop 2005; coefficients
/// from memory, unverified).
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] outside 190 K to 373.15 K.
///
/// Terms: PH-05-023, PH-05-024
pub fn water_saturation_pressure(temperature: Temperature) -> Result<Pressure, PhaseError> {
    let t = positive("temperature", temperature.value())?;
    if !(190.0..=373.15).contains(&t) {
        return Err(PhaseError::OutOfRange {
            quantity: "water saturation pressure",
            bound: "190 K <= T <= 373.15 K",
        });
    }
    let tanh = (0.0415 * (t - 218.8)).tanh();
    let ln_p = 54.842_763 - 6763.22 / t - 4.210 * t.ln()
        + 0.000_367 * t
        + tanh * (53.878 - 1331.22 / t - 9.445_23 * t.ln() + 0.014_025 * t);
    Ok(Pressure::new(ln_p.exp()))
}

/// Frost point: temperature where the ice saturation pressure equals `vapour_pressure`, K.
///
/// # Errors
///
/// Returns [`PhaseError::NoSolution`] when the vapour pressure is outside the range
/// reached on 190 K to 273.16 K.
///
/// Terms: PH-05-024
pub fn frost_point(vapour_pressure: Pressure) -> Result<Temperature, PhaseError> {
    let p = positive("vapour pressure", vapour_pressure.value())?;
    let mut lo = 190.0_f64;
    let mut hi = 273.16_f64;
    let f_lo = ice_saturation_pressure(Temperature::new(lo))?.value() - p;
    let f_hi = ice_saturation_pressure(Temperature::new(hi))?.value() - p;
    if f_lo > 0.0 || f_hi < 0.0 {
        return Err(PhaseError::NoSolution {
            quantity: "frost point",
        });
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if ice_saturation_pressure(Temperature::new(mid))?.value() < p {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1.0e-12 {
            break;
        }
    }
    Ok(Temperature::new(0.5 * (lo + hi)))
}

/// Dew point: temperature where the liquid-water saturation pressure equals `vapour_pressure`, K.
///
/// # Errors
///
/// Returns [`PhaseError::NoSolution`] when the vapour pressure is outside the range
/// reached on 190 K to 373.15 K.
///
/// Terms: PH-05-024
pub fn dew_point(vapour_pressure: Pressure) -> Result<Temperature, PhaseError> {
    let p = positive("vapour pressure", vapour_pressure.value())?;
    let mut lo = 190.0_f64;
    let mut hi = 373.15_f64;
    let f_lo = water_saturation_pressure(Temperature::new(lo))?.value() - p;
    let f_hi = water_saturation_pressure(Temperature::new(hi))?.value() - p;
    if f_lo > 0.0 || f_hi < 0.0 {
        return Err(PhaseError::NoSolution {
            quantity: "dew point",
        });
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if water_saturation_pressure(Temperature::new(mid))?.value() < p {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1.0e-12 {
            break;
        }
    }
    Ok(Temperature::new(0.5 * (lo + hi)))
}

/// Sublimation mass flux from ice, kg m^-2 s^-1 (positive if `e_i(T_s) > p_v`).
///
/// # Errors
///
/// Propagates [`ice_saturation_pressure`] and
/// [`interface_mass_flux_with_saturation`].
///
/// Terms: PH-05-023
pub fn sublimation_flux(
    surface_temperature: Temperature,
    vapour_pressure: Pressure,
    accommodation: f64,
) -> Result<MassFlux, PhaseError> {
    let p_sat = ice_saturation_pressure(surface_temperature)?;
    interface_mass_flux_with_saturation(
        surface_temperature,
        vapour_pressure,
        p_sat,
        accommodation,
        MOLAR_MASS_WATER,
        GAS_CONSTANT,
    )
}

/// Frost deposition mass flux onto a surface, kg m^-2 s^-1 (positive deposition).
///
/// `j_dep = h_m (rho_v,inf - rho_v,s)`, `rho_v,inf = p_v / (R_v T_air)`,
/// `rho_v,s = e_i(T_s) / (R_v T_s)`.
///
/// # Errors
///
/// Propagates [`ice_saturation_pressure`] and rejects non-positive inputs.
///
/// Terms: PH-05-024
pub fn frost_deposition_flux(
    surface_temperature: Temperature,
    air_temperature: Temperature,
    vapour_pressure: Pressure,
    mass_transfer_coefficient: MassTransferCoefficient,
) -> Result<MassFlux, PhaseError> {
    let h_m = positive(
        "mass transfer coefficient",
        mass_transfer_coefficient.value(),
    )?;
    let t_air = positive("air temperature", air_temperature.value())?;
    let t_s = positive("surface temperature", surface_temperature.value())?;
    let p_v = positive("vapour pressure", vapour_pressure.value())?;
    let e_s = ice_saturation_pressure(surface_temperature)?.value();
    let rho_inf = p_v / (SPECIFIC_GAS_CONSTANT_WATER * t_air);
    let rho_s = e_s / (SPECIFIC_GAS_CONSTANT_WATER * t_s);
    Ok(MassFlux::new(h_m * (rho_inf - rho_s)))
}

/// Mass deposited per unit area over `duration`, kg m^-2 (constant flux model).
///
/// Terms: PH-05-024
pub fn deposited_mass_per_area(
    flux: MassFlux,
    duration: echo_core::units::Time,
) -> Result<f64, PhaseError> {
    let d = super::non_negative("duration", duration.value())?;
    Ok(flux.value() * d)
}
