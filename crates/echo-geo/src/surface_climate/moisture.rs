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
    /// Residence time of the water vapour in the air column, `τ`. Provisional: 9 days.
    /// Source (text opened): van der Ent & Tuinenburg, HESS 21, 779–790 (2017),
    /// <https://hess.copernicus.org/articles/21/779/2017/>, abstract: "we derive a global average
    /// residence time of 8.9 ± 0.4 days" and "the traditional 8–10-day estimate". Their value is
    /// the 2017 derivation; the older 8–10 day figure is attributed to Trenberth (1998), not
    /// checked here. Another study cited there gives 4–5 days (disputed).
    pub residence_time: Time,
    /// Scale height of the water vapour, `H`, for the upslope precipitation. Provisional: 2 km.
    /// Source (text opened): Otárola et al., arXiv:1103.3025 (site fits, Antofagasta, Chile):
    /// the fitted scale heights show a flat peak from 1.5 to 2.3 km, median about 1.7 km at one
    /// site. This is a regional radiosonde fit, not a global value; the 2 km of ITU-R P.835
    /// (reference atmosphere) was seen only in a search snippet, not in the document text.
    pub vapour_scale_height: Length,
    /// Re-evaporation fraction over land, `β` (0 to 1). Provisional: 0.5, unverified. No source
    /// was found with a readable text. Brubaker et al. (1993, NASA report): a search snippet gives
    /// a local recycling ratio of 0.10–0.30 (up to 0.40), but that PDF is a scanned image without
    /// a text layer, so the value is not checked. The value stands for the soil and plant supply, which the
    /// model does not resolve.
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
    /// Sweeps of the iterative solver (0 for the row solver, which is direct).
    pub sweeps: usize,
    /// Largest relative change of the column in the last sweep (0 for the row solver).
    pub relative_change: f64,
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
        sweeps: 0,
        relative_change: 0.0,
    })
}

/// Provisional amplitude of the lower-layer meridional wind (m s⁻¹, unverified).
pub const PROVISIONAL_MERIDIONAL_WIND_M_S: f64 = 1.0;

/// Provisional meridional wind of the lower layer (northward positive): `−1 m s⁻¹ · sin 6φ`.
/// Equatorward in 0° to 30° and 60° to 90°, poleward in 30° to 60° (the Hadley and polar
/// circulation as seen at the surface). It is odd in φ and has the convergence at the equator and
/// at 60°, the divergence at 30°. The amplitude and the shape are unverified.
///
/// Terms: PH-08-007
pub fn provisional_meridional_wind(lat: f64) -> Velocity {
    Velocity::new(-PROVISIONAL_MERIDIONAL_WIND_M_S * (6.0 * lat).sin())
}

/// Stopping rule of the iterative solver.
///
/// Terms: PH-08-007
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveControl {
    /// Largest number of symmetric sweeps.
    pub max_sweeps: usize,
    /// Stop when the largest relative change of the column in one sweep is below this.
    pub tolerance: f64,
}

/// Steady two-dimensional budget on the sphere: `∇·(W V) = S − W (1/τ + κ)`, where `V = (u, v)` is
/// the lower-layer wind, `κ = max(0, V·∇h)/H` the orographic lift of the vapour over land (none over
/// the sea), and the upper-layer return flow carries no vapour.
///
/// Discretisation: a finite-volume grid on the sphere. The zonal face between two cells of a row
/// has the length `R Δφ`, the meridional face between two rows has the length `R cos φ_face Δλ`,
/// and the faces at the poles have length zero. The fluxes are upwind (the vapour of the cell
/// the wind comes from) and conservative, so the sum of the net outflow over the sphere is zero
/// and the global budget closes exactly at convergence. The discrete equation of each cell is
/// `(A·sink + Σ|c_out|) W = A S + Σ |c_in| W_upwind`, solved by symmetric Gauss–Seidel sweeps.
///
/// Accuracy: the upwind scheme is first order in the cell size (numerical diffusion). The
/// convergence in the tests is measured, not assumed.
///
/// `v_faces` has `nlat + 1` entries: the meridional wind at the south edge of row 0, ..., the north
/// edge of the last row (the edges at the poles are not used).
///
/// # Errors
/// If the sizes differ, a value is invalid, or the parameters or the control are out of range.
///
/// Terms: PH-08-007, PH-09-035
pub fn solve_steady_budget_2d(
    input: &MoistureInput,
    v_faces: &[Velocity],
    params: &MoistureParams,
    radius: Length,
    control: SolveControl,
) -> Result<MoistureField, ClimateError> {
    params.check()?;
    let (nlat, nlon) = (input.nlat, input.nlon);
    let cells = nlat * nlon;
    if nlat < 2 || nlon < 3 {
        return Err(ClimateError(
            "the 2D grid needs at least two rows and three columns".into(),
        ));
    }
    if input.sea.len() != cells
        || input.elevation.len() != cells
        || input.potential_evaporation.len() != cells
        || input.wind.len() != nlat
        || v_faces.len() != nlat + 1
    {
        return Err(ClimateError(
            "grid input sizes do not match nlat × nlon (and nlat + 1 faces)".into(),
        ));
    }
    if control.max_sweeps == 0 || !(control.tolerance.is_finite() && control.tolerance > 0.0) {
        return Err(ClimateError(
            "solver control must have sweeps ≥ 1 and a positive tolerance".into(),
        ));
    }
    let r = radius.value();
    if !(r.is_finite() && r > 0.0) {
        return Err(ClimateError("radius must be positive".into()));
    }
    let dphi = PI / nlat as f64;
    let dlambda = 2.0 * PI / nlon as f64;
    let beta = params.land_reevaporation;
    let tau = params.residence_time.value();
    let h_scale = params.vapour_scale_height.value();
    let lat_c: Vec<f64> = (0..nlat)
        .map(|i| -0.5 * PI + (i as f64 + 0.5) * dphi)
        .collect();
    // Zonal face of row i: the meridional edge length R Δφ, the velocity u_i.
    let ly = r * dphi;
    let lx: Vec<f64> = lat_c.iter().map(|&lat| r * lat.cos() * dlambda).collect();
    let zonal_coef: Vec<f64> = (0..nlat).map(|i| input.wind[i].value() * ly).collect();
    // Meridional face k (between rows k−1 and k), k = 0..=nlat: length R cos φ_k Δλ, zero at the poles.
    let face_len: Vec<f64> = (0..=nlat)
        .map(|k| {
            if k == 0 || k == nlat {
                0.0
            } else {
                r * (-0.5 * PI + k as f64 * dphi).cos() * dlambda
            }
        })
        .collect();
    let north_coef: Vec<f64> = (0..nlat)
        .map(|i| face_len[i + 1] * v_faces[i + 1].value())
        .collect();
    let south_coef: Vec<f64> = (0..nlat)
        .map(|i| face_len[i] * v_faces[i].value())
        .collect();

    // Source, the sink (1/τ + κ) and the cell areas.
    let mut source = vec![0.0; cells];
    let mut sink = vec![0.0; cells];
    let mut area = vec![0.0; cells];
    let height = |k: usize| -> f64 {
        if input.sea[k] {
            0.0
        } else {
            input.elevation[k].value().max(0.0)
        }
    };
    for i in 0..nlat {
        for j in 0..nlon {
            let k = i * nlon + j;
            let pet = input.potential_evaporation[k].value();
            source[k] = if input.sea[k] { pet } else { beta * pet };
            area[k] = lx[i] * ly;
            let kappa = if input.sea[k] {
                0.0
            } else {
                let (je, jw) = ((j + 1) % nlon, (j + nlon - 1) % nlon);
                let dhdx = (height(i * nlon + je) - height(i * nlon + jw)) / (2.0 * lx[i]);
                let (in_n, in_s) = (i + 1 < nlat, i > 0);
                let hn = if in_n {
                    height((i + 1) * nlon + j)
                } else {
                    height(k)
                };
                let hs = if in_s {
                    height((i - 1) * nlon + j)
                } else {
                    height(k)
                };
                let dhdy = (hn - hs) / (2.0 * ly);
                let vc = 0.5 * (v_faces[i].value() + v_faces[i + 1].value());
                let g = input.wind[i].value() * dhdx + vc * dhdy;
                g.max(0.0) / h_scale
            };
            sink[k] = 1.0 / tau + kappa;
        }
    }

    // Symmetric Gauss–Seidel: forward then backward sweeps, the diagonal and the upwind terms of
    // each cell as derived in the doc comment.
    let mut w: Vec<f64> = source.iter().map(|&s| s * tau).collect();
    let mut change = f64::INFINITY;
    let mut sweeps = 0;
    let update = |w: &mut Vec<f64>, i: usize, j: usize, worst: &mut f64| {
        let k = i * nlon + j;
        let (je, jw) = ((j + 1) % nlon, (j + nlon - 1) % nlon);
        let a = zonal_coef[i];
        let mut diag = area[k] * sink[k] + a.abs();
        let mut rhs = area[k] * source[k];
        if a < 0.0 {
            rhs += -a * w[i * nlon + je];
        } else {
            rhs += a * w[i * nlon + jw];
        }
        let cn = north_coef[i];
        let cs = south_coef[i];
        diag += cn.max(0.0) + (-cs).max(0.0);
        if cn < 0.0 && i + 1 < nlat {
            rhs += -cn * w[(i + 1) * nlon + j];
        }
        if cs > 0.0 && i > 0 {
            rhs += cs * w[(i - 1) * nlon + j];
        }
        let new = rhs / diag;
        let old = w[k];
        let scale = new.abs().max(f64::MIN_POSITIVE);
        *worst = worst.max((new - old).abs() / scale);
        w[k] = new;
    };
    while sweeps < control.max_sweeps {
        let mut worst = 0.0f64;
        for i in 0..nlat {
            for j in 0..nlon {
                update(&mut w, i, j, &mut worst);
            }
        }
        for i in (0..nlat).rev() {
            for j in (0..nlon).rev() {
                update(&mut w, i, j, &mut worst);
            }
        }
        sweeps += 1;
        change = worst;
        if change < control.tolerance {
            break;
        }
    }

    let precipitation: Vec<MassFlux> = (0..cells).map(|k| MassFlux::new(w[k] * sink[k])).collect();
    let (mut evap_total, mut precip_total) = (0.0, 0.0);
    for k in 0..cells {
        evap_total += source[k] * area[k];
        precip_total += precipitation[k].value() * area[k];
    }
    Ok(MoistureField {
        nlat,
        nlon,
        precipitation,
        column: w.iter().map(|&x| ColumnMass::new(x)).collect(),
        evaporation_total: MassRate::new(evap_total),
        precipitation_total: MassRate::new(precip_total),
        sweeps,
        relative_change: change,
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
