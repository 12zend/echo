//! Property table of water and ice Ih at a fixed pressure, from the IAPWS formulations in
//! [`crate::water`].
//!
//! - Enthalpies: liquid from IAPWS-IF97 (liquid properties), ice from [`crate::water::phase::aligned_ice_enthalpy`]
//!   (ice Ih on the liquid reference), so that h_l(T_m) − h_s(T_m) is the latent heat of fusion.
//! - Conductivities: ice from [`crate::water::ice::thermal_conductivity`], liquid from
//!   [`crate::water::transport::thermal_conductivity`].
//!
//! The table is sampled on a uniform grid; its interpolation error against the direct formulation
//! is reported by [`water_table_error`].
//!
//! Terms: PH-06-002, PH-06-008, PH-06-009

use echo_core::units::{Pressure, Temperature};

use super::table::{PropertyTable, TableError};
use crate::water::{WaterError, ice, liquid, phase, transport};

/// Lower limit of the liquid conductivity correlation (the triple point), K.
const KL_T_MIN: f64 = 273.16;

/// Errors from building the water table.
#[derive(Debug)]
pub enum WaterTableError {
    /// An IAPWS formulation rejected a state.
    Water(WaterError),
    /// The table data was rejected.
    Table(TableError),
}

impl std::fmt::Display for WaterTableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Water(e) => write!(f, "{e:?}"),
            Self::Table(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for WaterTableError {}

impl From<WaterError> for WaterTableError {
    fn from(e: WaterError) -> Self {
        Self::Water(e)
    }
}

impl From<TableError> for WaterTableError {
    fn from(e: TableError) -> Self {
        Self::Table(e)
    }
}

/// Build the table on `[t_min, t_max]` (K) at pressure `p`, with the melting temperature T_m as a
/// node, `n` intervals in total, split between the solid and liquid sides.
///
/// The IAPWS liquid formulation starts at 273.15 K and the ice formulation ends at T_m, so each
/// enthalpy is extended past its valid range with the liquid specific heat at T_m (and each
/// conductivity with its value at T_m). The solver uses h_s only below T_m and h_l only above T_m,
/// so the extension is never read. The error report checks only the valid ranges.
///
/// # Errors
/// Returns [`WaterTableError`] if a formulation rejects a state, or the data is not monotone.
///
/// Terms: PH-06-008, PH-06-009
pub fn water_table(
    p: Pressure,
    t_min: f64,
    t_max: f64,
    n: usize,
) -> Result<PropertyTable, WaterTableError> {
    let t_m = phase::melting_temperature(p)?.value();
    let half = (n / 2).max(1);
    let mut temps: Vec<f64> = (0..half)
        .map(|i| t_min + (t_m - t_min) * i as f64 / half as f64)
        .collect();
    let upper = n - half;
    temps.extend((0..=upper).map(|i| t_m + (t_max - t_m) * i as f64 / upper as f64));
    // Reference values at the melting point (valid formulations).
    let hs_m = phase::aligned_ice_enthalpy(Temperature::new(t_m), p)?.value();
    let hl_m = liquid::properties(Temperature::new(t_m), p)?
        .enthalpy
        .value();
    let cp_m = liquid::properties(Temperature::new(t_m), p)?
        .isobaric_heat_capacity
        .value();
    let ks_m = ice::thermal_conductivity(Temperature::new(t_m))?.value();
    // The liquid conductivity correlation starts at the triple point, 273.16 K.
    let kl_m = transport::thermal_conductivity(Temperature::new(KL_T_MIN), p)?.value();
    let mut hs = Vec::with_capacity(temps.len());
    let mut hl = Vec::with_capacity(temps.len());
    let mut ks = Vec::with_capacity(temps.len());
    let mut kl = Vec::with_capacity(temps.len());
    for &t in &temps {
        let temp = Temperature::new(t);
        if t <= t_m {
            hs.push(if t == t_m {
                hs_m
            } else {
                phase::aligned_ice_enthalpy(temp, p)?.value()
            });
            hl.push(hl_m + cp_m * (t - t_m));
            ks.push(if t == t_m {
                ks_m
            } else {
                ice::thermal_conductivity(temp)?.value()
            });
            kl.push(kl_m);
        } else {
            hs.push(hs_m + cp_m * (t - t_m));
            hl.push(liquid::properties(temp, p)?.enthalpy.value());
            ks.push(ks_m);
            kl.push(transport::thermal_conductivity(Temperature::new(t.max(KL_T_MIN)), p)?.value());
        }
    }
    Ok(PropertyTable::new(temps, hs, hl, ks, kl)?)
}

/// Interpolation error of a table against the direct formulations, sampled at `per_cell` points
/// per 0.5 K inside the valid range of each phase: solid enthalpy and conductivity below T_m, liquid
/// enthalpy and conductivity above T_m. Returns (max |Δh_s| J/kg, max |Δh_l| J/kg, max |Δk_s|, max |Δk_l|).
///
/// # Errors
/// Returns [`WaterError`] if a formulation rejects a state.
///
/// Terms: PH-06-008
pub fn water_table_error(
    table: &PropertyTable,
    p: Pressure,
    per_cell: usize,
) -> Result<[f64; 4], WaterError> {
    let (t0, t1) = table.range();
    let t_m = phase::melting_temperature(p)?.value();
    let mut err = [0.0_f64; 4];
    let samples = ((t1 - t0) / 0.5).round() as usize * per_cell.max(1);
    for i in 0..=samples {
        let t = t0 + (t1 - t0) * i as f64 / samples as f64;
        let temp = Temperature::new(t);
        if t < t_m {
            err[0] = err[0]
                .max((table.h_solid(t) - phase::aligned_ice_enthalpy(temp, p)?.value()).abs());
            err[2] =
                err[2].max((table.k_solid(t) - ice::thermal_conductivity(temp)?.value()).abs());
        }
        if t > t_m {
            err[1] = err[1]
                .max((table.h_liquid(t) - liquid::properties(temp, p)?.enthalpy.value()).abs());
        }
        if t >= KL_T_MIN {
            err[3] = err[3]
                .max((table.k_liquid(t) - transport::thermal_conductivity(temp, p)?.value()).abs());
        }
    }
    Ok(err)
}
