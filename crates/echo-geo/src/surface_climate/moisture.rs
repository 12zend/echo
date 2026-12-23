//! Surface moisture budget and annual precipitation from the sea distance and the zonal wind
//! (T-0297).
//!
//! Model. On each latitude row (a periodic ring in longitude) the water vapour column `W`
//! (kg m⁻²) is carried by the zonal wind `u` (m s⁻¹, eastward positive) and changed by
//!
//! - the surface source `S` (kg m⁻² s⁻¹): the potential evaporation over the sea, and the
//!   re-evaporation `β` times the potential evaporation over the land;
//! - the precipitation at the rate `W / τ`, where `τ` is the residence time of the vapour;
//! - the orographic precipitation on the upslope side, `|u| κ W`, with `κ = max(0, dh/ds) / H`
//!   (`ds` the length along the flow, `H` the scale height of the vapour).
//!
//! Along the flow path `s` this is `u dW/ds = S − Q W` with `Q = 1/τ + |u| κ`. Over a cell of
//! length `Δs` with constant `S` and `Q`, the exact solution is
//!
//! `W_out = a W_in + (S/Q)(1 − a)`, `a = exp(−Q Δs / |u|)` (`a = 0` when `u = 0`),
//!
//! and the precipitation of the cell is `P = S − |u| (W_out − W_in) / Δs` (the water that the
//! cell removes, by conservation; it is `≥ 0` because the sink `Q W` is non-negative).
//! Summed over a row, `Σ S Δs = Σ P Δs` exactly, so the global budget closes by construction.
//!
//! Limits of the model. The coast is a flat line in the zonal direction (no meridional
//! transport between rows, so the latitude band precipitation appears as the convergence of
//! each row, `P − E`, not as a prescribed shape). The upslope term is the linear lift of the
//! vapour column, not a dynamical model of the flow over the terrain. Every coefficient of
//! [`MoistureParams::provisional`] and [`provisional_zonal_wind`] is unverified (the sources
//! were not opened); they are fixed values for the planet view, not fits to observations.
//!
//! Terms: PH-08-007, PH-09-035

use std::f64::consts::PI;

use typenum::consts::{N1, N2, P1, Z0};

use echo_core::units::{Dim, InverseLength, Length, Quantity, Time, Velocity};

use crate::surface_climate::ClimateError;
use crate::surface_climate::classes::SECONDS_PER_YEAR;

/// Mass flux (kg m⁻² s⁻¹): evaporation, precipitation, and the surface source.
///
/// Terms: PH-08-007
pub type MassFlux<T = f64> = Quantity<Dim<N2, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Column mass of water vapour (kg m⁻²).
///
/// Terms: PH-08-007
pub type ColumnMass<T = f64> = Quantity<Dim<N2, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Mass rate (kg s⁻¹), the flux integrated over an area.
///
/// Terms: PH-08-007
pub type MassRate<T = f64> = Quantity<Dim<Z0, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Density of liquid water (kg m⁻³), used to convert a depth in mm to a mass per area.
/// Approximate: 999.97 kg m⁻³ at 4 °C, rounded to 1000 (the difference is 3e-4, not used
/// anywhere else in the budget, which is exact for any density).
pub const WATER_DENSITY_KG_M3: f64 = 1000.0;

/// Converts a flux given as a depth per year (mm yr⁻¹) into kg m⁻² s⁻¹.
///
/// Terms: PH-08-007
pub fn mass_flux_from_mm_per_yr(mm_per_yr: f64) -> MassFlux {
    MassFlux::new(mm_per_yr * 1e-3 * WATER_DENSITY_KG_M3 / SECONDS_PER_YEAR)
}

/// Converts a mass flux (kg m⁻² s⁻¹) into a depth per year (mm yr⁻¹).
///
/// Terms: PH-08-007
pub fn mm_per_yr_from_mass_flux(flux: MassFlux) -> f64 {
    flux.value() * SECONDS_PER_YEAR / (1e-3 * WATER_DENSITY_KG_M3)
}

/// Coefficients of the moisture budget.
///
/// Terms: PH-08-007, PH-09-035
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoistureParams {
    /// Residence time of the water vapour in the air column, `τ`. Provisional: 9 days
    /// (unverified; the value of the global mean residence time was not checked against a
    /// published budget).
    pub residence_time: Time,
    /// Scale height of the water vapour, `H`, for the upslope precipitation. Provisional: 2 km
    /// (unverified).
    pub vapour_scale_height: Length,
    /// Re-evaporation fraction over land, `β` (0 to 1). Provisional: 0.5 (unverified; it stands
    /// for the soil and plant supply, which the model does not resolve).
    pub land_reevaporation: f64,
}

impl MoistureParams {
    /// The provisional coefficients of the planet view (all unverified, see the module note).
    ///
    /// Terms: PH-08-007
    pub fn provisional() -> Self {
        Self {
            residence_time: Time::new(9.0 * 86_400.0),
            vapour_scale_height: Length::new(2000.0),
            land_reevaporation: 0.5,
        }
    }

    fn check(&self) -> Result<(), ClimateError> {
        let tau = self.residence_time.value();
        let h = self.vapour_scale_height.value();
        if !(tau.is_finite() && tau > 0.0) {
            return Err(ClimateError("residence time must be positive".into()));
        }
        if !(h.is_finite() && h > 0.0) {
            return Err(ClimateError("vapour scale height must be positive".into()));
        }
        if !(0.0..=1.0).contains(&self.land_reevaporation) {
            return Err(ClimateError("land re-evaporation must be in [0, 1]".into()));
        }
        Ok(())
    }
}

/// Provisional zonal wind (eastward positive): `−7 m s⁻¹ · sin 6φ`, which gives the easterly
/// trades (0° to 30°), the westerlies (30° to 60°) and the polar easterlies (60° to 90°), with
/// zeros at the equator and at ±30°, ±60°, ±90°.
///
/// This is a shape with the signs of the three cells, not a fit to a wind climatology. The
/// amplitude is unverified.
///
/// Terms: PH-08-007
pub fn provisional_zonal_wind(lat: f64) -> Velocity {
    Velocity::new(-7.0 * (6.0 * lat).sin())
}

/// Result of the advection of one row (in the index order of the row).
///
/// Terms: PH-08-007
#[derive(Clone, Debug, PartialEq)]
pub struct RowSolution {
    /// Water vapour column at the downwind edge of each cell (kg m⁻²).
    pub column: Vec<ColumnMass>,
    /// Precipitation of each cell (kg m⁻² s⁻¹), the mean over the cell.
    pub precipitation: Vec<MassFlux>,
}

/// Exact periodic steady state of the vapour column along one row.
///
/// `source` and `uplift` are per cell in index order, `spacing` is the cell length along the row
/// (uniform in a row), `wind` the zonal wind of the row (its sign gives the direction of the
/// flow). `uplift` is the orographic coefficient `κ` of each cell (`max(0, dh/ds) / H`, already
/// taken on the upslope side of the flow).
///
/// The ring is periodic: the column at the start is the fixed point of one turn around the row,
/// `W_start = B / (1 − A)`, where `A` and `B` are the turn map of the update. The fixed point is
/// unique when the residence time is finite.
///
/// # Errors
/// If the lengths of the inputs differ, the row is empty, or a value is negative or not finite.
///
/// Terms: PH-08-007
pub fn advect_row(
    wind: Velocity,
    spacing: Length,
    residence_time: Time,
    source: &[MassFlux],
    uplift: &[InverseLength],
) -> Result<RowSolution, ClimateError> {
    let n = source.len();
    if n == 0 || uplift.len() != n {
        return Err(ClimateError(
            "row inputs must be non-empty and of equal length".into(),
        ));
    }
    let u = wind.value();
    let ds = spacing.value();
    let tau = residence_time.value();
    if !(u.is_finite() && ds.is_finite() && ds > 0.0 && tau.is_finite() && tau > 0.0) {
        return Err(ClimateError(
            "row wind, spacing and residence time must be valid".into(),
        ));
    }
    if source
        .iter()
        .any(|s| !(s.value().is_finite() && s.value() >= 0.0))
    {
        return Err(ClimateError(
            "surface source must be finite and non-negative".into(),
        ));
    }
    if uplift
        .iter()
        .any(|k| !(k.value().is_finite() && k.value() >= 0.0))
    {
        return Err(ClimateError(
            "uplift coefficient must be finite and non-negative".into(),
        ));
    }

    let speed = u.abs();
    // Flow order: index order for eastward wind, reversed for westward wind.
    let order: Vec<usize> = if u >= 0.0 {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };
    // Per cell in flow order: source S, and Q = 1/τ + |u| κ, and log(a) = −Q Δs / |u|.
    let coeffs: Vec<(f64, f64, f64)> = order
        .iter()
        .map(|&k| {
            let s = source[k].value();
            let q = 1.0 / tau + speed * uplift[k].value();
            let log_a = if speed == 0.0 {
                f64::NEG_INFINITY
            } else {
                -q * ds / speed
            };
            (s, q, log_a)
        })
        .collect();

    // One turn of the ring from W = 0 gives B; the product of the a is A.
    let mut log_turn = 0.0;
    let mut w = 0.0;
    for &(s, q, log_a) in &coeffs {
        let a = log_a.exp();
        w = a * w + (s / q) * (1.0 - a);
        log_turn += log_a;
    }
    let b = w;
    // 1 − A = −expm1(Σ log a), exact for A close to 1 (long residence, short row).
    let one_minus_a = -log_turn.exp_m1();
    let mut w_in = b / one_minus_a;

    let mut column = vec![ColumnMass::new(0.0); n];
    let mut precipitation = vec![MassFlux::new(0.0); n];
    for (&k, &(s, q, log_a)) in order.iter().zip(&coeffs) {
        let a = log_a.exp();
        let w_out = a * w_in + (s / q) * (1.0 - a);
        let p = s - speed * (w_out - w_in) / ds;
        // Rounding can leave a tiny negative value where the cell removes almost nothing.
        precipitation[k] = MassFlux::new(p.max(0.0));
        column[k] = ColumnMass::new(w_out);
        w_in = w_out;
    }
    Ok(RowSolution {
        column,
        precipitation,
    })
}

/// Inputs of the gridded budget: a latitude–longitude grid of `nlat × nlon` cells, row-major with
/// the latitude index first (cell centres at `−π/2 + (i + ½) π/nlat` and `−π + (j + ½) 2π/nlon`).
///
/// Terms: PH-08-007, PH-09-035
#[derive(Clone, Debug, PartialEq)]
pub struct MoistureInput {
    /// Number of latitude rows.
    pub nlat: usize,
    /// Number of longitude columns (the ring of each row).
    pub nlon: usize,
    /// Sea (`true`) or land (`false`) per cell.
    pub sea: Vec<bool>,
    /// Terrain elevation per cell (m); the sea cells are taken at zero elevation.
    pub elevation: Vec<Length>,
    /// Potential evaporation per cell (the sea evaporation, or the potential of the land before
    /// the re-evaporation fraction).
    pub potential_evaporation: Vec<MassFlux>,
    /// Zonal wind of each latitude row (eastward positive).
    pub wind: Vec<Velocity>,
}

/// Annual budget on the grid.
///
/// Terms: PH-08-007
#[derive(Clone, Debug, PartialEq)]
pub struct MoistureField {
    /// Number of latitude rows.
    pub nlat: usize,
    /// Number of longitude columns.
    pub nlon: usize,
    /// Precipitation rate of each cell (kg m⁻² s⁻¹).
    pub precipitation: Vec<MassFlux>,
    /// Water vapour column at the downwind edge of each cell (kg m⁻²).
    pub column: Vec<ColumnMass>,
    /// Total surface source over the sphere (kg s⁻¹).
    pub evaporation_total: MassRate,
    /// Total precipitation over the sphere (kg s⁻¹). Equal to the evaporation (conservation).
    pub precipitation_total: MassRate,
}

/// Solves the steady moisture budget on the grid, row by row.
///
/// The sphere radius `radius` gives the cell areas: the row at latitude `φ` has the length
/// `R cos φ Δλ` along the flow and the width `R Δφ` across it.
///
/// # Errors
/// If the input sizes differ, the parameters are invalid, or a row fails.
///
/// Terms: PH-08-007, PH-09-035
pub fn solve_steady_budget(
    input: &MoistureInput,
    params: &MoistureParams,
    radius: Length,
) -> Result<MoistureField, ClimateError> {
    params.check()?;
    let (nlat, nlon) = (input.nlat, input.nlon);
    let cells = nlat * nlon;
    if nlat == 0 || nlon < 3 {
        return Err(ClimateError(
            "the grid needs at least one row and three columns".into(),
        ));
    }
    if input.sea.len() != cells
        || input.elevation.len() != cells
        || input.potential_evaporation.len() != cells
        || input.wind.len() != nlat
    {
        return Err(ClimateError(
            "grid input sizes do not match nlat × nlon".into(),
        ));
    }
    let r = radius.value();
    if !(r.is_finite() && r > 0.0) {
        return Err(ClimateError("radius must be positive".into()));
    }
    let dphi = PI / nlat as f64;
    let dlambda = 2.0 * PI / nlon as f64;
    let beta = params.land_reevaporation;
    let h_scale = params.vapour_scale_height.value();

    let mut precipitation = vec![MassFlux::new(0.0); cells];
    let mut column = vec![ColumnMass::new(0.0); cells];
    let (mut evap_total, mut precip_total) = (0.0, 0.0);
    for i in 0..nlat {
        let lat = -0.5 * PI + (i as f64 + 0.5) * dphi;
        let ds = r * lat.cos() * dlambda;
        let strip = r * dphi;
        let wind = input.wind[i];
        let sign = if wind.value() >= 0.0 { 1.0 } else { -1.0 };
        let row = i * nlon;
        let source: Vec<MassFlux> = (0..nlon)
            .map(|j| {
                let k = row + j;
                let pet = input.potential_evaporation[k].value();
                let s = if input.sea[k] { pet } else { beta * pet };
                MassFlux::new(s)
            })
            .collect();
        // Upslope gradient on the flow: the centred difference of the (land) elevation.
        let height = |j: usize| -> f64 {
            let k = row + j;
            if input.sea[k] {
                0.0
            } else {
                input.elevation[k].value().max(0.0)
            }
        };
        let uplift: Vec<InverseLength> = (0..nlon)
            .map(|j| {
                let jp = (j + 1) % nlon;
                let jm = (j + nlon - 1) % nlon;
                let slope = sign * (height(jp) - height(jm)) / (2.0 * ds);
                InverseLength::new(slope.max(0.0) / h_scale)
            })
            .collect();
        let solution = advect_row(
            wind,
            Length::new(ds),
            params.residence_time,
            &source,
            &uplift,
        )?;
        // The cell area is ds × strip.
        for (j, (&s, &p)) in source.iter().zip(&solution.precipitation).enumerate() {
            let k = row + j;
            precipitation[k] = p;
            column[k] = solution.column[j];
            evap_total += s.value() * ds * strip;
            precip_total += p.value() * ds * strip;
        }
    }
    Ok(MoistureField {
        nlat,
        nlon,
        precipitation,
        column,
        evaporation_total: MassRate::new(evap_total),
        precipitation_total: MassRate::new(precip_total),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_conversion_round_trips_and_one_mm_per_year_is_the_mass() {
        // 1 mm of water per year is 1 kg m⁻² per year.
        let f = mass_flux_from_mm_per_yr(1.0);
        assert!((f.value() * SECONDS_PER_YEAR - 1.0).abs() < 1e-12);
        assert!((mm_per_yr_from_mass_flux(f) - 1.0).abs() < 1e-12);
    }
}
