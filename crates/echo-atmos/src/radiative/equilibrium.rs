//! Radiative equilibrium, convective adjustment and radiative-convective
//! equilibrium for a layered column.
//!
//! The longwave heating is linear in the blackbody emissions
//! `E_i = sigma T_i^4`, so the equilibrium equations are solved directly:
//!
//! - [`radiative_equilibrium`] solves `M E = -S_sw` for all layer emissions
//!   and the surface emission, where `M` is the exact angle-integrated
//!   longwave heating operator (summed over the k-distribution bands) and
//!   `S_sw` the shortwave absorption in each layer and at the surface.
//! - [`radiative_convective_equilibrium`] applies a dry convective adjustment
//!   to a caller-supplied lapse rate `Gamma = -dT/dz`. Layers above the
//!   convective top remain in radiative equilibrium; layers from the
//!   convective top to the surface and the surface follow the dry adiabat
//!   `T(z) = T_s - Gamma z`, and the column-integrated energy balance closes
//!   the system. The top of the convective region is adjusted until the
//!   lapse rate just above it is no steeper than `Gamma`.
//!
//! The time evolution [`evolve_radiative_equilibrium`] integrates the same
//! radiative heating with explicit fourth-order Runge-Kutta and caller-supplied
//! areal heat capacities, so it can be compared with the direct equilibrium
//! solve.
//!
//! Terms: PH-09-034, PH-09-035

use echo_core::units::{Dimensionless, Length, Temperature, Time};

use super::column::RadiativeColumn;
use super::linalg::solve_linear;
use super::longwave::{ExactBand, LongwaveFluxes};
use super::shortwave::{ShortwaveResult, TwoStreamScheme};
use super::{
    ArealHeatCapacity, Flux, LapseRate, RadiativeError, StefanBoltzmann, ensure_finite,
    ensure_nonnegative, ensure_positive,
};

/// Solar forcing at the top of the atmosphere.
///
/// `incoming_flux` is the downward solar flux on the horizontal at the top of
/// the atmosphere (for a global mean use `S / 4`). `solar_zenith_cosine` is
/// `mu_0 = cos(theta_0)` in `(0, 1]` used by the direct beam; for a global
/// mean with a transparent atmosphere, `mu_0 = 1` is the usual choice because
/// the direct beam is not attenuated.
///
/// Terms: PH-09-035
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolarForcing {
    /// Downward solar flux at the top of the atmosphere (`W m^-2`).
    pub incoming_flux: Flux,
    /// Cosine of the solar zenith angle in `(0, 1]`.
    pub solar_zenith_cosine: Dimensionless,
    /// Shortwave two-stream closure.
    pub shortwave_scheme: TwoStreamScheme,
}

/// Temperature state of the column.
///
/// `layer_temperatures` has one entry per layer (top to bottom) and the
/// surface temperature is separate.
///
/// Terms: PH-09-034, PH-06-056
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalState {
    /// Layer temperatures (`K`), top to bottom.
    pub layer_temperatures: Vec<Temperature>,
    /// Surface temperature (`K`).
    pub surface_temperature: Temperature,
}

/// Total radiative heating (shortwave plus longwave) of the column.
///
/// Positive values warm a layer or the surface (`W m^-2`).
///
/// Terms: PH-09-035
#[derive(Debug, Clone, PartialEq)]
pub struct RadiativeHeating {
    /// Heating of each atmospheric layer, top to bottom.
    pub layers: Vec<Flux>,
    /// Heating of the surface.
    pub surface: Flux,
}

/// Solution of the radiative or radiative-convective equilibrium.
///
/// Terms: PH-09-034, PH-09-035
#[derive(Debug, Clone, PartialEq)]
pub struct EquilibriumSolution {
    /// Layer temperatures (`K`), top to bottom.
    pub layer_temperatures: Vec<Temperature>,
    /// Surface temperature (`K`).
    pub surface_temperature: Temperature,
    /// Longwave fluxes at all interfaces.
    pub longwave: LongwaveFluxes,
    /// Shortwave fluxes at all interfaces.
    pub shortwave: ShortwaveResult,
    /// Total radiative heating of every layer (near zero for radiative
    /// equilibrium and for the stratospheric layers of a radiative-convective
    /// solution).
    pub layer_radiative_heating: Vec<Flux>,
    /// Total radiative heating of the surface.
    pub surface_radiative_heating: Flux,
    /// Net downward flux at the top of the atmosphere
    /// (`incoming - reflected_shortwave - OLR`); zero in equilibrium.
    pub toa_net_downward: Flux,
    /// Index of the first convective layer, or `None` for a purely radiative
    /// solution.
    pub convective_top_layer: Option<usize>,
}

/// Result of a time integration toward radiative equilibrium.
///
/// Terms: PH-09-034
#[derive(Debug, Clone, PartialEq)]
pub struct EvolutionResult {
    /// Final temperature state.
    pub state: ThermalState,
    /// Elapsed time.
    pub elapsed: Time,
    /// Number of time steps taken.
    pub steps: usize,
    /// Radiative heating at the final state.
    pub final_heating: RadiativeHeating,
}

fn validate_forcing(forcing: SolarForcing) -> Result<(), RadiativeError> {
    ensure_nonnegative("incoming_flux", forcing.incoming_flux.value())?;
    let mu0 = forcing.solar_zenith_cosine.value();
    ensure_finite("solar_zenith_cosine", mu0)?;
    if mu0 <= 0.0 || mu0 > 1.0 {
        return Err(RadiativeError::InvalidInput(format!(
            "solar_zenith_cosine must be in (0, 1], got {mu0}"
        )));
    }
    Ok(())
}

fn shortwave_sources(sw: &ShortwaveResult) -> Vec<f64> {
    let mut sources: Vec<f64> = sw.layer_absorption.iter().map(|f| f.value()).collect();
    sources.push(sw.surface_absorption.value());
    sources
}

/// Builds the longwave heating matrix (nodes x sources) for the column.
pub(crate) fn heating_matrix(column: &RadiativeColumn) -> Result<Vec<Vec<f64>>, RadiativeError> {
    let n = column.layer_count();
    let eps = column.surface_longwave_emissivity.value();
    let mut matrix = vec![vec![0.0; n + 1]; n + 1];
    let taus_all = column.longwave_optical_depths();
    for (band, taus) in column.longwave_bands.iter().zip(taus_all) {
        let weight = band.weight.value();
        let raw: Vec<f64> = taus.iter().map(|t| t.value()).collect();
        let kernel = ExactBand::new(&raw)?;
        let band_matrix = kernel.heating_matrix(eps);
        for i in 0..=n {
            for j in 0..=n {
                matrix[i][j] += weight * band_matrix[i][j];
            }
        }
    }
    Ok(matrix)
}

fn solve_emissions(matrix: &[Vec<f64>], sw_sources: &[f64]) -> Result<Vec<f64>, RadiativeError> {
    let n = sw_sources.len();
    let mut a = matrix.to_vec();
    let mut rhs: Vec<f64> = sw_sources.iter().map(|&v| -v).collect();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        return Err(RadiativeError::InvalidInput(
            "heating matrix size does not match shortwave sources".to_owned(),
        ));
    }
    solve_linear(&mut a, &mut rhs)
}

fn temperatures_from_emissions(
    emissions: &[f64],
    sigma: f64,
) -> Result<(Vec<f64>, f64), RadiativeError> {
    if emissions.len() < 2 {
        return Err(RadiativeError::InvalidInput(
            "emission vector must include layers and surface".to_owned(),
        ));
    }
    let n = emissions.len() - 1;
    let scale = emissions
        .iter()
        .fold(0.0_f64, |acc, &e| acc.max(e.abs()))
        .max(1.0);
    let mut temps = Vec::with_capacity(n);
    for (i, &e) in emissions.iter().enumerate() {
        if e < -1.0e-7 * scale {
            return Err(RadiativeError::NoConvergence(format!(
                "negative equilibrium blackbody emission at node {i}: {e}"
            )));
        }
        let e = e.max(0.0);
        let t = (e / sigma).powf(0.25);
        if i < n {
            temps.push(t);
        } else {
            return Ok((temps, t));
        }
    }
    Err(RadiativeError::NoConvergence(
        "surface emission missing".to_owned(),
    ))
}

fn build_solution(
    column: &RadiativeColumn,
    forcing: SolarForcing,
    sigma: StefanBoltzmann,
    temperatures: &[Temperature],
    surface_temperature: Temperature,
    convective_top_layer: Option<usize>,
) -> Result<EquilibriumSolution, RadiativeError> {
    let shortwave = column.shortwave_fluxes(
        forcing.incoming_flux,
        forcing.solar_zenith_cosine,
        forcing.shortwave_scheme,
    )?;
    let longwave = column.longwave_fluxes(temperatures, surface_temperature, sigma)?;
    let lw_heating = longwave.layer_heating();
    let n = column.layer_count();
    let layer_heating: Vec<Flux> = shortwave
        .layer_absorption
        .iter()
        .zip(&lw_heating)
        .take(n)
        .map(|(&sw, &lw)| sw + lw)
        .collect();
    let surface_heating = shortwave.surface_absorption + longwave.surface_heating();
    let toa_net_downward = forcing.incoming_flux - shortwave.reflected - longwave.olr();
    Ok(EquilibriumSolution {
        layer_temperatures: temperatures.to_vec(),
        surface_temperature,
        longwave,
        shortwave,
        layer_radiative_heating: layer_heating,
        surface_radiative_heating: surface_heating,
        toa_net_downward,
        convective_top_layer,
    })
}

/// Direct radiative equilibrium of the column.
///
/// Solves for the layer and surface temperatures at which every atmospheric
/// layer and the surface have zero net radiative heating (shortwave plus
/// longwave). The longwave transfer is the exact angle-integrated operator of
/// [`crate::radiative::longwave_exact`] summed over the column bands; the
/// shortwave field is the two-stream solution of
/// [`crate::radiative::shortwave_two_stream`].
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for an invalid column or forcing,
/// [`RadiativeError::SingularMatrix`] when the radiative operator is singular
/// (for example a transparent atmosphere with no absorbing bands), and
/// [`RadiativeError::NoConvergence`] if the solved emissions are negative.
///
/// Terms: PH-09-034, PH-09-035
pub fn radiative_equilibrium(
    column: &RadiativeColumn,
    forcing: SolarForcing,
    sigma: StefanBoltzmann,
) -> Result<EquilibriumSolution, RadiativeError> {
    column.validate(Some(forcing.shortwave_scheme))?;
    validate_forcing(forcing)?;
    let sigma_v = sigma.value();
    ensure_positive("sigma", sigma_v)?;
    if column.surface_longwave_emissivity.value() <= 0.0 {
        return Err(RadiativeError::InvalidInput(
            "surface_longwave_emissivity must be positive for radiative equilibrium".to_owned(),
        ));
    }

    let shortwave = column.shortwave_fluxes(
        forcing.incoming_flux,
        forcing.solar_zenith_cosine,
        forcing.shortwave_scheme,
    )?;
    let sw_sources = shortwave_sources(&shortwave);
    let matrix = heating_matrix(column)?;
    let emissions = solve_emissions(&matrix, &sw_sources)?;
    let (layer_t, surface_t) = temperatures_from_emissions(&emissions, sigma_v)?;
    let temperatures: Vec<Temperature> = layer_t.into_iter().map(Temperature::new).collect();
    build_solution(
        column,
        forcing,
        sigma,
        &temperatures,
        Temperature::new(surface_t),
        None,
    )
}

/// Total radiative heating of every layer and the surface at a given state.
///
/// Positive values warm the layer or surface. Shortwave and longwave heating
/// are evaluated with [`RadiativeColumn::shortwave_fluxes`] and
/// [`RadiativeColumn::longwave_fluxes`].
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for invalid column, state,
/// forcing or constant.
///
/// Terms: PH-09-035
pub fn radiative_heating(
    column: &RadiativeColumn,
    layer_temperatures: &[Temperature],
    surface_temperature: Temperature,
    forcing: SolarForcing,
    sigma: StefanBoltzmann,
) -> Result<RadiativeHeating, RadiativeError> {
    column.validate(Some(forcing.shortwave_scheme))?;
    validate_forcing(forcing)?;
    ensure_positive("sigma", sigma.value())?;
    let n = column.layer_count();
    if layer_temperatures.len() != n {
        return Err(RadiativeError::InvalidInput(format!(
            "layer temperatures have {} entries, expected {n}",
            layer_temperatures.len()
        )));
    }
    let shortwave = column.shortwave_fluxes(
        forcing.incoming_flux,
        forcing.solar_zenith_cosine,
        forcing.shortwave_scheme,
    )?;
    let longwave = column.longwave_fluxes(layer_temperatures, surface_temperature, sigma)?;
    let lw_layer = longwave.layer_heating();
    let layers = (0..n)
        .map(|i| shortwave.layer_absorption[i] + lw_layer[i])
        .collect();
    let surface = shortwave.surface_absorption + longwave.surface_heating();
    Ok(RadiativeHeating { layers, surface })
}

/// Effective emission height of the outgoing longwave radiation.
///
/// The outgoing longwave flux is linear in the layer and surface blackbody
/// emissions. Its contribution from each source is obtained from the columns
/// of the longwave heating matrix (`-sum of heating / OLR`), and the effective
/// emission height is the emission-weighted mean geometric height of those
/// sources, taking the surface at height 0 and each layer at its centre
/// height. A transparent atmosphere gives 0 (surface emission), while an
/// optically thick atmosphere moves the height toward the layers where the
/// optical depth from the top is of order one.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for invalid column, temperatures
/// or constants, and [`RadiativeError::NoConvergence`] if the total outgoing
/// longwave flux is not positive.
///
/// Terms: PH-09-034, PH-09-035
pub fn effective_emission_height(
    column: &RadiativeColumn,
    layer_temperatures: &[Temperature],
    surface_temperature: Temperature,
    sigma: StefanBoltzmann,
) -> Result<Length, RadiativeError> {
    column.validate(None)?;
    let sigma_v = sigma.value();
    ensure_positive("sigma", sigma_v)?;
    let n = column.layer_count();
    if layer_temperatures.len() != n {
        return Err(RadiativeError::InvalidInput(format!(
            "layer temperatures have {} entries, expected {n}",
            layer_temperatures.len()
        )));
    }
    let mut emissions = Vec::with_capacity(n + 1);
    for &t in layer_temperatures {
        let tv = t.value();
        ensure_nonnegative("temperature", tv)?;
        emissions.push(sigma_v * tv.powi(4));
    }
    let ts = surface_temperature.value();
    ensure_nonnegative("surface_temperature", ts)?;
    emissions.push(sigma_v * ts.powi(4));

    let matrix = heating_matrix(column)?;
    let mut total = 0.0;
    let mut weighted = 0.0;
    let heights = column.layer_center_heights();
    for (source, &emission) in emissions.iter().enumerate() {
        let mut column_sum = 0.0;
        for row in &matrix {
            column_sum += row[source];
        }
        let olr_part = -column_sum * emission;
        if !olr_part.is_finite() {
            return Err(RadiativeError::NoConvergence(
                "non-finite OLR contribution".to_owned(),
            ));
        }
        total += olr_part;
        if source < n {
            weighted += heights[source].value() * olr_part;
        }
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(RadiativeError::NoConvergence(format!(
            "outgoing longwave flux must be positive, got {total}"
        )));
    }
    Ok(Length::new(weighted / total))
}

fn lapse_unstable_upper(
    temps: &[f64],
    surface_t: f64,
    heights: &[f64],
    gamma: f64,
    k_strat: usize,
) -> Option<usize> {
    let n = temps.len();
    for i in 0..n {
        if i >= k_strat {
            break;
        }
        let upper_t = temps[i];
        let upper_z = heights[i];
        if i + 1 < n {
            let lower_t = temps[i + 1];
            let lower_z = heights[i + 1];
            let dz = upper_z - lower_z;
            if dz > 0.0 {
                let lapse = (lower_t - upper_t) / dz;
                if lapse > gamma + 1.0e-9 {
                    return Some(i);
                }
            }
        } else if k_strat == n {
            // Lowest layer over the surface (only reached when all layers are
            // stratospheric and the surface is not part of the convective zone).
            let lapse = (surface_t - upper_t) / upper_z.max(1.0e-12);
            if lapse > gamma + 1.0e-9 {
                return Some(i);
            }
        }
    }
    None
}

/// Solves the equilibrium with `k` convective layers from the top (layers
/// `k..n` and the surface convective); `k < n`.
fn solve_convective_active_set(
    matrix: &[Vec<f64>],
    sw_sources: &[f64],
    heights: &[f64],
    gamma: f64,
    sigma: f64,
    k: usize,
    initial_ts: f64,
) -> Result<(Vec<f64>, f64), RadiativeError> {
    let n = heights.len();
    debug_assert!(k < n);
    let nodes = n + 1;
    let mut convective_height_max = 0.0_f64;
    for &z in &heights[k..n] {
        convective_height_max = convective_height_max.max(z);
    }
    let min_physical_ts = gamma * convective_height_max + 1.0e-6;

    let evaluate = |ts: f64| -> Result<(f64, Vec<f64>), RadiativeError> {
        let mut emissions = vec![0.0; nodes];
        for j in k..n {
            let t = ts - gamma * heights[j];
            if t <= 0.0 {
                return Err(RadiativeError::InvalidInput(format!(
                    "convective temperature is non-positive at layer {j} (T_s={ts})"
                )));
            }
            emissions[j] = sigma * t.powi(4);
        }
        emissions[n] = sigma * ts.powi(4);

        // Stratospheric layers (0..k) in radiative equilibrium.
        if k > 0 {
            let mut a = vec![vec![0.0; k]; k];
            let mut rhs = vec![0.0; k];
            for i in 0..k {
                for l in 0..k {
                    a[i][l] = matrix[i][l];
                }
                let mut forcing = sw_sources[i];
                for j in k..=n {
                    forcing += matrix[i][j] * emissions[j];
                }
                rhs[i] = -forcing;
            }
            let strat = solve_linear(&mut a, &mut rhs)?;
            for (i, val) in strat.into_iter().enumerate() {
                emissions[i] = val;
            }
        }

        let mut total = sw_sources[k..=n].iter().sum::<f64>();
        for (j, &e) in emissions.iter().enumerate() {
            let col_sum: f64 = matrix.iter().skip(k).map(|row| row[j]).sum();
            total += col_sum * e;
        }
        Ok((total, emissions))
    };

    let mut lo = min_physical_ts;
    let (f_lo, _) = evaluate(lo)?;
    if f_lo <= 0.0 {
        return Err(RadiativeError::NoConvergence(format!(
            "no convective-equilibrium root above physical lower bound (residual {f_lo})"
        )));
    }
    let mut hi = initial_ts.max(lo + 10.0);
    let (mut f_hi, _) = evaluate(hi)?;
    let mut guard = 0;
    while f_hi > 0.0 {
        guard += 1;
        if guard > 200 {
            return Err(RadiativeError::NoConvergence(
                "could not bracket radiative-convective surface temperature".to_owned(),
            ));
        }
        hi = lo + 2.0 * (hi - lo);
        let (value, _) = evaluate(hi)?;
        f_hi = value;
    }
    let mut iterations = 0;
    while (hi - lo) > 1.0e-13 * hi.max(1.0) {
        let mid = 0.5 * (lo + hi);
        let (f_mid, _) = evaluate(mid)?;
        if f_mid > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        iterations += 1;
        if iterations > 200 {
            break;
        }
    }
    let ts = 0.5 * (lo + hi);
    let (_, emissions) = evaluate(ts)?;
    Ok((emissions, ts))
}

/// Radiative-convective equilibrium with dry convective adjustment to `lapse_rate`.
///
/// `lapse_rate` is the critical temperature lapse rate `Gamma = -dT/dz` in
/// `K m^-1` (a caller-supplied parameter, for example `6.5e-3 K m^-1` for the
/// troposphere; not a built-in constant). Layers follow `T(z) = T_s - Gamma z`
/// where convection is active; elsewhere the layer is in radiative
/// equilibrium. The convective top is found by an active-set search.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for invalid column, forcing, or a
/// non-positive/non-finite lapse rate; [`RadiativeError::SingularMatrix`] or
/// [`RadiativeError::NoConvergence`] if an active-set solve fails.
///
/// Terms: PH-09-034, PH-09-038
pub fn radiative_convective_equilibrium(
    column: &RadiativeColumn,
    forcing: SolarForcing,
    lapse_rate: LapseRate,
    sigma: StefanBoltzmann,
) -> Result<EquilibriumSolution, RadiativeError> {
    column.validate(Some(forcing.shortwave_scheme))?;
    validate_forcing(forcing)?;
    let sigma_v = sigma.value();
    ensure_positive("sigma", sigma_v)?;
    if column.surface_longwave_emissivity.value() <= 0.0 {
        return Err(RadiativeError::InvalidInput(
            "surface_longwave_emissivity must be positive for radiative-convective equilibrium"
                .to_owned(),
        ));
    }
    let gamma = lapse_rate.value();
    ensure_positive("lapse_rate", gamma)?;

    let shortwave = column.shortwave_fluxes(
        forcing.incoming_flux,
        forcing.solar_zenith_cosine,
        forcing.shortwave_scheme,
    )?;
    let sw_sources = shortwave_sources(&shortwave);
    let matrix = heating_matrix(column)?;
    let n = column.layer_count();
    let heights: Vec<f64> = column
        .layer_center_heights()
        .iter()
        .map(|h| h.value())
        .collect();

    let pure_emissions = solve_emissions(&matrix, &sw_sources)?;
    let (mut temps_vec, mut ts) = temperatures_from_emissions(&pure_emissions, sigma_v)?;
    let mut k = n;

    loop {
        match lapse_unstable_upper(&temps_vec, ts, &heights, gamma, k) {
            None => {
                let layer_temperatures: Vec<Temperature> =
                    temps_vec.into_iter().map(Temperature::new).collect();
                let convective_top_layer = if k == n { None } else { Some(k) };
                return build_solution(
                    column,
                    forcing,
                    sigma,
                    &layer_temperatures,
                    Temperature::new(ts),
                    convective_top_layer,
                );
            }
            Some(upper) => {
                if upper >= k {
                    return Err(RadiativeError::NoConvergence(format!(
                        "convective active set did not advance (k={k}, unstable layer {upper})"
                    )));
                }
                k = upper;
                let (emissions, new_ts) = solve_convective_active_set(
                    &matrix,
                    &sw_sources,
                    &heights,
                    gamma,
                    sigma_v,
                    k,
                    ts,
                )?;
                let scale = emissions
                    .iter()
                    .fold(0.0_f64, |acc, &e| acc.max(e.abs()))
                    .max(1.0);
                let mut new_temps = Vec::with_capacity(n);
                for i in 0..n {
                    if i < k {
                        if emissions[i] < -1.0e-7 * scale {
                            return Err(RadiativeError::NoConvergence(format!(
                                "negative stratospheric emission in layer {i}"
                            )));
                        }
                        new_temps.push((emissions[i].max(0.0) / sigma_v).powf(0.25));
                    } else {
                        new_temps.push(new_ts - gamma * heights[i]);
                    }
                }
                temps_vec = new_temps;
                ts = new_ts;
            }
        }
    }
}

fn validate_heat_capacities(
    n: usize,
    layer_caps: &[ArealHeatCapacity],
    surface_cap: ArealHeatCapacity,
) -> Result<(), RadiativeError> {
    if layer_caps.len() != n {
        return Err(RadiativeError::InvalidInput(format!(
            "layer heat capacities have {} entries, expected {n}",
            layer_caps.len()
        )));
    }
    for &c in layer_caps {
        ensure_positive("layer_heat_capacity", c.value())?;
    }
    ensure_positive("surface_heat_capacity", surface_cap.value())?;
    Ok(())
}

/// Time evolution of the column under radiative heating (explicit RK4).
///
/// Each layer and the surface have the supplied areal heat capacities
/// (`J m^-2 K^-1`); the temperature tendencies are `Q / C` with `Q` the
/// shortwave plus longwave radiative heating from [`radiative_heating`]. No
/// convection is applied in this integrator: it is the time-dependent form of
/// the pure radiative model, used to verify that the direct solve of
/// [`radiative_equilibrium`] is the long-time limit.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for invalid column, forcing,
/// initial state, heat capacities, time step or step count, and
/// [`RadiativeError::NoConvergence`] if a stage temperature becomes
/// non-positive (the time step is too large) or non-finite.
///
/// Terms: PH-09-034
#[allow(clippy::too_many_arguments)]
pub fn evolve_radiative_equilibrium(
    column: &RadiativeColumn,
    initial: &ThermalState,
    forcing: SolarForcing,
    sigma: StefanBoltzmann,
    layer_heat_capacities: &[ArealHeatCapacity],
    surface_heat_capacity: ArealHeatCapacity,
    dt: Time,
    steps: usize,
) -> Result<EvolutionResult, RadiativeError> {
    column.validate(Some(forcing.shortwave_scheme))?;
    validate_forcing(forcing)?;
    let sigma_v = sigma.value();
    ensure_positive("sigma", sigma_v)?;
    let n = column.layer_count();
    if initial.layer_temperatures.len() != n {
        return Err(RadiativeError::InvalidInput(format!(
            "initial temperatures have {} entries, expected {n}",
            initial.layer_temperatures.len()
        )));
    }
    let mut temps: Vec<f64> = Vec::with_capacity(n);
    for &t in &initial.layer_temperatures {
        let v = t.value();
        ensure_nonnegative("initial temperature", v)?;
        temps.push(v);
    }
    let ts0 = initial.surface_temperature.value();
    ensure_nonnegative("initial surface temperature", ts0)?;
    validate_heat_capacities(n, layer_heat_capacities, surface_heat_capacity)?;
    let dt_v = dt.value();
    ensure_positive("time_step", dt_v)?;
    if steps == 0 {
        return Err(RadiativeError::InvalidInput(
            "steps must be at least 1".to_owned(),
        ));
    }
    let layer_caps: Vec<f64> = layer_heat_capacities.iter().map(|c| c.value()).collect();
    let surface_cap = surface_heat_capacity.value();

    let shortwave = column.shortwave_fluxes(
        forcing.incoming_flux,
        forcing.solar_zenith_cosine,
        forcing.shortwave_scheme,
    )?;
    let sw_sources = shortwave_sources(&shortwave);
    let matrix = heating_matrix(column)?;

    let rates = |layer_t: &[f64], surface_t: f64| -> Result<(Vec<f64>, f64), RadiativeError> {
        if surface_t <= 0.0 || layer_t.iter().any(|&t| t <= 0.0) {
            return Err(RadiativeError::NoConvergence(
                "temperature became non-positive during time integration; reduce time step"
                    .to_owned(),
            ));
        }
        let mut emissions = Vec::with_capacity(n + 1);
        for &t in layer_t {
            emissions.push(sigma_v * t.powi(4));
        }
        emissions.push(sigma_v * surface_t.powi(4));
        let mut node_tend = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let mut heating = sw_sources[i];
            for (j, &e) in emissions.iter().enumerate() {
                heating += matrix[i][j] * e;
            }
            node_tend.push(heating);
        }
        let mut layer_rates = Vec::with_capacity(n);
        for i in 0..n {
            layer_rates.push(node_tend[i] / layer_caps[i]);
        }
        Ok((layer_rates, node_tend[n] / surface_cap))
    };

    let mut ts = ts0;
    for _ in 0..steps {
        let (k1_l, k1_s) = rates(&temps, ts)?;
        let stage2_l: Vec<f64> = temps
            .iter()
            .zip(&k1_l)
            .map(|(&t, &k)| t + 0.5 * dt_v * k)
            .collect();
        let (k2_l, k2_s) = rates(&stage2_l, ts + 0.5 * dt_v * k1_s)?;
        let stage3_l: Vec<f64> = temps
            .iter()
            .zip(&k2_l)
            .map(|(&t, &k)| t + 0.5 * dt_v * k)
            .collect();
        let (k3_l, k3_s) = rates(&stage3_l, ts + 0.5 * dt_v * k2_s)?;
        let stage4_l: Vec<f64> = temps
            .iter()
            .zip(&k3_l)
            .map(|(&t, &k)| t + dt_v * k)
            .collect();
        let (k4_l, k4_s) = rates(&stage4_l, ts + dt_v * k3_s)?;
        for i in 0..n {
            temps[i] += dt_v / 6.0 * (k1_l[i] + 2.0 * k2_l[i] + 2.0 * k3_l[i] + k4_l[i]);
        }
        ts += dt_v / 6.0 * (k1_s + 2.0 * k2_s + 2.0 * k3_s + k4_s);
        if temps.iter().any(|&t| !t.is_finite() || t <= 0.0) || !ts.is_finite() || ts <= 0.0 {
            return Err(RadiativeError::NoConvergence(
                "temperature became non-positive or non-finite; reduce time step".to_owned(),
            ));
        }
    }

    let layer_temperatures: Vec<Temperature> = temps.into_iter().map(Temperature::new).collect();
    let surface_temperature = Temperature::new(ts);
    let final_heating = radiative_heating(
        column,
        &layer_temperatures,
        surface_temperature,
        forcing,
        sigma,
    )?;
    Ok(EvolutionResult {
        state: ThermalState {
            layer_temperatures,
            surface_temperature,
        },
        elapsed: Time::new(dt_v * steps as f64),
        steps,
        final_heating,
    })
}
