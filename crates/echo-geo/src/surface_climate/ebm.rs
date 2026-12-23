//! One-dimensional (latitude) energy balance model with a seasonal cycle (T-0237).
//!
//! The model is the North (1975) form with a heat capacity `C(x)` that depends on latitude:
//!
//! `C(x) ∂T/∂t = Q(x, t) (1 − α(x, T)) − (A + B T_C) + ∂/∂x [ (1 − x²) D ∂T/∂x ]`
//!
//! with `x = sin φ`, `T_C` the temperature in degrees Celsius, `Q` the incoming shortwave flux
//! at the top of the atmosphere (W m⁻²), `α` the albedo, `A`, `B`, `D` the longwave and
//! diffusion coefficients. The diffusion term is the Legendre operator: `P_ℓ(x)` is an
//! eigenfunction with eigenvalue `−ℓ(ℓ + 1)`, so for constant albedo and a steady forcing the
//! mode `ℓ` has the response `Q_ℓ (1 − α) / (B + ℓ(ℓ + 1) D)`.
//!
//! Discretization: a finite-volume grid with `n` equal cells in `x` (area weights are the cell
//! widths, because the area element of a sphere is `dx dλ`). The diffusive flux vanishes at the
//! poles (`1 − x² = 0`), so the global heat is conserved by the diffusion exactly. Time is
//! integrated with the classical fourth-order Runge–Kutta method with a step that respects the
//! stiffness `λ ≈ (B + D n²) / C` (the largest eigenvalue of the discrete operator, bounded).
//!
//! The albedo is `α(T) = α_free + (α_ice − α_free) r(T)` with a linear ramp `r` from 1 (ice) to 0
//! (ice-free) over `ice_ramp_width_k` around `ice_temperature_c`. The ramp is continuous, so
//! the model has no discontinuity; the ice edge is still a region of multiple solutions (see the
//! tests for two steady states under one forcing).
//!
//! Terms: PH-09-035

use crate::surface_climate::orbit::Orbit;
use crate::surface_climate::{ClimateError, KELVIN_OFFSET};

/// Coefficients of the energy balance model.
///
/// The defaults of [`EbmParams::north_1975`] are the values commonly quoted for the North (1975)
/// model; the text of the sources was not opened for this implementation, so every value is
/// recorded as unverified in the metadata of the planet view.
///
/// Terms: PH-09-035
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EbmParams {
    /// Outgoing longwave flux at 0 °C, `A` (W m⁻²).
    pub outgoing_a_w_m2: f64,
    /// Slope of the outgoing longwave flux with the temperature in °C, `B` (W m⁻² K⁻¹).
    pub outgoing_b_w_m2_k: f64,
    /// Diffusion coefficient `D` in the `x = sin φ` coordinate (W m⁻² K⁻¹).
    pub diffusion_w_m2_k: f64,
    /// Albedo of the ice-free surface, `α_free`.
    pub albedo_ice_free: f64,
    /// Albedo of the ice- or snow-covered surface, `α_ice`.
    pub albedo_ice: f64,
    /// Centre of the ice ramp (°C).
    pub ice_temperature_c: f64,
    /// Width of the ice ramp (K). The albedo is fully ice-covered below `ice − width/2`.
    pub ice_ramp_width_k: f64,
    /// Heat capacity of land (J m⁻² K⁻¹), a provisional value (a few metres of moist soil).
    pub heat_capacity_land_j_m2_k: f64,
    /// Heat capacity of the ocean (J m⁻² K⁻¹), a provisional value (a mixed layer of tens of metres).
    pub heat_capacity_ocean_j_m2_k: f64,
}

impl EbmParams {
    /// The coefficients commonly quoted for the North (1975) model: `A = 202 W m⁻²`,
    /// `B = 1.9 W m⁻² K⁻¹`, `D = 0.649 W m⁻² K⁻¹` (unverified text), and the ice albedo values
    /// `0.62` (ice) and `0.32` (ice-free) with a ramp of 10 K around −10 °C (assumed; unverified).
    /// The heat capacities are provisional values with no source.
    ///
    /// Terms: PH-09-035
    pub fn north_1975() -> Self {
        Self {
            outgoing_a_w_m2: 202.0,
            outgoing_b_w_m2_k: 1.9,
            diffusion_w_m2_k: 0.649,
            albedo_ice_free: 0.32,
            albedo_ice: 0.62,
            ice_temperature_c: -10.0,
            ice_ramp_width_k: 10.0,
            heat_capacity_land_j_m2_k: 1.0e7,
            heat_capacity_ocean_j_m2_k: 1.0e8,
        }
    }

    fn validate(&self) -> Result<(), ClimateError> {
        let finite = [
            self.outgoing_a_w_m2,
            self.outgoing_b_w_m2_k,
            self.diffusion_w_m2_k,
            self.albedo_ice_free,
            self.albedo_ice,
            self.ice_temperature_c,
            self.ice_ramp_width_k,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !finite {
            return Err(ClimateError("EBM coefficients must be finite".into()));
        }
        if self.outgoing_b_w_m2_k <= 0.0 {
            return Err(ClimateError("B must be positive".into()));
        }
        if self.diffusion_w_m2_k < 0.0 {
            return Err(ClimateError("D must not be negative".into()));
        }
        for a in [self.albedo_ice_free, self.albedo_ice] {
            if !(0.0..=1.0).contains(&a) {
                return Err(ClimateError("albedo must be in [0, 1]".into()));
            }
        }
        if self.ice_ramp_width_k <= 0.0 {
            return Err(ClimateError("the ice ramp width must be positive".into()));
        }
        if !(self.heat_capacity_land_j_m2_k > 0.0 && self.heat_capacity_ocean_j_m2_k > 0.0) {
            return Err(ClimateError("heat capacities must be positive".into()));
        }
        Ok(())
    }
}

/// The energy balance model on a grid of `n` cells in `x = sin φ`.
///
/// Terms: PH-09-035
#[derive(Clone, Debug, PartialEq)]
pub struct Ebm {
    params: EbmParams,
    /// Cell centres `x_i`.
    x: Vec<f64>,
    /// Heat capacity of each cell (J m⁻² K⁻¹).
    capacity: Vec<f64>,
}

impl Ebm {
    /// Creates the model with `land_fraction[i]` (in `[0, 1]`) for each latitude cell, from south
    /// to north. The heat capacity of a cell is the land–ocean mix of the two capacities.
    ///
    /// # Errors
    /// If there are fewer than 4 cells, a land fraction is outside `[0, 1]`, or a coefficient is
    /// outside its range.
    ///
    /// Terms: PH-09-035
    pub fn new(params: EbmParams, land_fraction: &[f64]) -> Result<Self, ClimateError> {
        params.validate()?;
        let n = land_fraction.len();
        if n < 4 {
            return Err(ClimateError("the grid needs at least 4 cells".into()));
        }
        if land_fraction.iter().any(|f| !(0.0..=1.0).contains(f)) {
            return Err(ClimateError("land fraction must be in [0, 1]".into()));
        }
        let dx = 2.0 / n as f64;
        let x = (0..n).map(|i| -1.0 + (i as f64 + 0.5) * dx).collect();
        let capacity = land_fraction
            .iter()
            .map(|f| {
                f * params.heat_capacity_land_j_m2_k + (1.0 - f) * params.heat_capacity_ocean_j_m2_k
            })
            .collect();
        Ok(Self {
            params,
            x,
            capacity,
        })
    }

    /// Number of cells.
    pub fn len(&self) -> usize {
        self.x.len()
    }

    /// `true` if there are no cells (never, after [`Ebm::new`]).
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Cell-centre values of `x = sin φ`.
    pub fn x(&self) -> &[f64] {
        &self.x
    }

    /// Cell-centre latitudes (rad).
    pub fn latitudes_rad(&self) -> Vec<f64> {
        self.x.iter().map(|x| x.asin()).collect()
    }

    /// Heat capacity of each cell (J m⁻² K⁻¹).
    pub fn capacity(&self) -> &[f64] {
        &self.capacity
    }

    /// The coefficients in use.
    pub fn params(&self) -> &EbmParams {
        &self.params
    }

    /// Albedo of a surface at temperature `temperature_k` (K).
    ///
    /// Terms: PH-09-035
    pub fn albedo(&self, temperature_k: f64) -> f64 {
        let p = &self.params;
        let t_c = temperature_k - KELVIN_OFFSET;
        let ramp = ((p.ice_temperature_c - t_c) / p.ice_ramp_width_k + 0.5).clamp(0.0, 1.0);
        p.albedo_ice_free + (p.albedo_ice - p.albedo_ice_free) * ramp
    }

    /// Sum over the cells of the net source `Q(1−α) − OLR` (W m⁻²) for the forcing `q`.
    fn source_sum(&self, t: &[f64], q: &[f64]) -> f64 {
        let b = self.params.outgoing_b_w_m2_k;
        let a = self.params.outgoing_a_w_m2;
        t.iter()
            .zip(q)
            .map(|(&ti, &qi)| qi * (1.0 - self.albedo(ti)) - (a + b * (ti - KELVIN_OFFSET)))
            .sum()
    }

    /// Time derivative of the temperature field (K s⁻¹) for the forcing `q[i]` (incoming
    /// shortwave, W m⁻²) and the temperature `t` (K).
    fn rhs(&self, t: &[f64], q: &[f64], out: &mut [f64]) {
        let n = t.len();
        let dx = 2.0 / n as f64;
        let d = self.params.diffusion_w_m2_k;
        let a = self.params.outgoing_a_w_m2;
        let b = self.params.outgoing_b_w_m2_k;
        // Diffusive flux at the interior faces x_{i+1/2}; zero at the poles.
        for i in 0..n {
            let flux_plus = if i + 1 < n {
                let x_face = -1.0 + (i as f64 + 1.0) * dx;
                (1.0 - x_face * x_face) * d * (t[i + 1] - t[i]) / dx
            } else {
                0.0
            };
            let flux_minus = if i > 0 {
                let x_face = -1.0 + i as f64 * dx;
                (1.0 - x_face * x_face) * d * (t[i] - t[i - 1]) / dx
            } else {
                0.0
            };
            let divergence = (flux_plus - flux_minus) / dx;
            let absorbed = q[i] * (1.0 - self.albedo(t[i]));
            let outgoing = a + b * (t[i] - KELVIN_OFFSET);
            out[i] = (absorbed - outgoing + divergence) / self.capacity[i];
        }
    }

    /// Integrates the temperature from `t_start` to `t_end` (s) with `steps` equal steps.
    ///
    /// `forcing(t, i)` is the incoming shortwave flux (W m⁻²) of cell `i` at time `t` (s). The
    /// `observe(t, temperature)` closure is called after every step (not at the start).
    /// Returns the temperature (K) at `t_end`.
    ///
    /// # Errors
    /// If the initial state has the wrong length, the step count is zero, or the step is too
    /// large for the stiffest cell (`dt · max λ` above 2.7, the RK4 stability limit).
    ///
    /// Terms: PH-09-035
    pub fn integrate<F, O>(
        &self,
        initial_k: &[f64],
        t_start: f64,
        t_end: f64,
        steps: usize,
        forcing: F,
        observe: O,
    ) -> Result<Vec<f64>, ClimateError>
    where
        F: Fn(f64, usize) -> f64,
        O: FnMut(f64, &[f64]),
    {
        self.integrate_with_budget(initial_k, t_start, t_end, steps, forcing, observe)
            .map(|(temperature, _)| temperature)
    }

    /// As [`Ebm::integrate`], and also returns the time-integrated net source of the scheme,
    /// `Σ_i ∫ (Q(1−α) − OLR) dt` over the cells (W s m⁻² summed over cells).
    ///
    /// The Runge–Kutta weights give exactly `Σ_i C_i ΔT_i = Σ_i ∫ S_i dt` for each step, because
    /// the diffusive fluxes cancel over the cells. The returned value is therefore the heat that
    /// the scheme has put in the column: the energy balance is closed by construction, and the
    /// test checks it against the heat content.
    ///
    /// # Errors
    /// As [`Ebm::integrate`].
    ///
    /// Terms: PH-09-035
    pub fn integrate_with_budget<F, O>(
        &self,
        initial_k: &[f64],
        t_start: f64,
        t_end: f64,
        steps: usize,
        forcing: F,
        mut observe: O,
    ) -> Result<(Vec<f64>, f64), ClimateError>
    where
        F: Fn(f64, usize) -> f64,
        O: FnMut(f64, &[f64]),
    {
        let n = self.len();
        if initial_k.len() != n {
            return Err(ClimateError("initial state has the wrong length".into()));
        }
        if steps == 0 || t_end.is_nan() || t_end <= t_start {
            return Err(ClimateError("need a positive time span and steps".into()));
        }
        let dt = (t_end - t_start) / steps as f64;
        let dx = 2.0 / n as f64;
        let d = self.params.diffusion_w_m2_k;
        let b = self.params.outgoing_b_w_m2_k;
        // Largest eigenvalue bound: (B + D·4/dx²)/C; the diffusion bound is 4D/dx² (Gershgorin).
        let max_rate = self
            .capacity
            .iter()
            .map(|c| (b + 4.0 * d / (dx * dx)) / c)
            .fold(0.0_f64, f64::max);
        if dt * max_rate > 2.7 {
            return Err(ClimateError(format!(
                "step {dt} s is too large for the stiffest cell (limit {} s)",
                2.7 / max_rate
            )));
        }

        let mut temp = initial_k.to_vec();
        let mut q_start = vec![0.0; n];
        let mut q_mid = vec![0.0; n];
        let mut q_end = vec![0.0; n];
        let mut k1 = vec![0.0; n];
        let mut k2 = vec![0.0; n];
        let mut k3 = vec![0.0; n];
        let mut k4 = vec![0.0; n];
        let mut stage = vec![0.0; n];
        let mut time = t_start;
        let mut budget = 0.0;
        for _ in 0..steps {
            // The forcing is evaluated at the stage times t, t + dt/2 and t + dt.
            for i in 0..n {
                q_start[i] = forcing(time, i);
                q_mid[i] = forcing(time + 0.5 * dt, i);
                q_end[i] = forcing(time + dt, i);
            }
            let s1 = self.source_sum(&temp, &q_start);
            self.rhs(&temp, &q_start, &mut k1);
            for i in 0..n {
                stage[i] = temp[i] + 0.5 * dt * k1[i];
            }
            let s2 = self.source_sum(&stage, &q_mid);
            self.rhs(&stage, &q_mid, &mut k2);
            for i in 0..n {
                stage[i] = temp[i] + 0.5 * dt * k2[i];
            }
            let s3 = self.source_sum(&stage, &q_mid);
            self.rhs(&stage, &q_mid, &mut k3);
            for i in 0..n {
                stage[i] = temp[i] + dt * k3[i];
            }
            let s4 = self.source_sum(&stage, &q_end);
            self.rhs(&stage, &q_end, &mut k4);
            for i in 0..n {
                temp[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            budget += dt / 6.0 * (s1 + 2.0 * s2 + 2.0 * s3 + s4);
            time += dt;
            observe(time, &temp);
        }
        Ok((temp, budget))
    }
}

/// Zonal (latitude-only) climatology of the model over one recorded year.
///
/// Terms: PH-09-035
#[derive(Clone, Debug, PartialEq)]
pub struct ZonalClimate {
    /// Cell-centre latitudes (rad), south to north.
    pub latitude_rad: Vec<f64>,
    /// Annual mean temperature (°C).
    pub annual_mean_c: Vec<f64>,
    /// Temperature of the warmest monthly mean (°C).
    pub warmest_month_c: Vec<f64>,
    /// Temperature of the coldest monthly mean (°C).
    pub coldest_month_c: Vec<f64>,
    /// Mean temperature (°C) of each twelfth of the year, counted from perihelion, for every cell.
    pub monthly_mean_c: Vec<Vec<f64>>,
    /// Annual mean absorbed shortwave `Q(1 − α)` (W m⁻²).
    pub annual_mean_absorbed_w_m2: Vec<f64>,
    /// Annual mean outgoing longwave `A + B T_C` (W m⁻²).
    pub annual_mean_outgoing_w_m2: Vec<f64>,
    /// Final temperature field (K) at the end of the recorded year.
    pub final_temperature_k: Vec<f64>,
}

impl ZonalClimate {
    /// Area-weighted global mean of a zonal field (weights are the cell widths in `x`).
    ///
    /// Terms: PH-09-035
    pub fn global_mean(&self, values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len() as f64
    }

    /// Temperature (°C) of cell `i` at the fraction `f` of the year from perihelion, linear between
    /// the centres of the months and periodic over the year.
    ///
    /// Terms: PH-09-035
    pub fn temperature_at(&self, i: usize, f: f64) -> f64 {
        let u = f.rem_euclid(1.0) * 12.0 - 0.5;
        let k = u.floor();
        let t = u - k;
        let month = |m: f64| self.monthly_mean_c[m.rem_euclid(12.0) as usize][i];
        month(k) * (1.0 - t) + month(k + 1.0) * t
    }
}

/// Runs the model with an annual forcing from `orbit` for `spin_up_years` years (to reach the
/// seasonal cycle), then records one year, binning the temperature into 12 months of equal length
/// measured from perihelion.
///
/// `latitudes` must be the cell centres of `ebm`. `steps_per_year` sets the time step.
///
/// # Errors
/// If the years or steps are zero, or the integrator rejects the setup.
///
/// Terms: PH-09-035
pub fn annual_climatology(
    ebm: &Ebm,
    orbit: &Orbit,
    year_s: f64,
    spin_up_years: u32,
    steps_per_year: usize,
    initial_k: &[f64],
) -> Result<ZonalClimate, ClimateError> {
    if spin_up_years == 0 || steps_per_year < 12 || year_s.is_nan() || year_s <= 0.0 {
        return Err(ClimateError(
            "need spin-up years, at least 12 steps per year and a year".into(),
        ));
    }
    let lat = ebm.latitudes_rad();
    let states_of = |t: f64| orbit.state_at_year_fraction((t / year_s).rem_euclid(1.0));
    let forcing = |t: f64, i: usize| {
        let s = states_of(t);
        orbit.daily_mean_insolation_si(lat[i], s)
    };
    let spin_steps = spin_up_years as usize * steps_per_year;
    let spin_end = spin_up_years as f64 * year_s;
    let mid = ebm.integrate(initial_k, 0.0, spin_end, spin_steps, forcing, |_, _| {})?;
    let n = ebm.len();
    let mut sum_c = vec![0.0; n];
    let mut sum_abs = vec![0.0; n];
    let mut sum_out = vec![0.0; n];
    let mut month_sum = vec![vec![0.0; n]; 12];
    let mut month_count = [0usize; 12];
    let mut count = 0usize;
    let mut prev_t = spin_end;
    let final_k = ebm.integrate(
        &mid,
        spin_end,
        spin_end + year_s,
        steps_per_year,
        forcing,
        |t, temp| {
            // Sample at the end of the step, and attribute the step to the month of its midpoint.
            let mid_t = 0.5 * (t + prev_t) - spin_end;
            prev_t = t;
            let month = ((mid_t / year_s * 12.0).floor() as usize).min(11);
            month_count[month] += 1;
            count += 1;
            for i in 0..n {
                let tc = temp[i] - KELVIN_OFFSET;
                month_sum[month][i] += tc;
                sum_c[i] += tc;
                let s = states_of(t);
                let q = orbit.daily_mean_insolation_si(lat[i], s);
                sum_abs[i] += q * (1.0 - ebm.albedo(temp[i]));
                sum_out[i] += ebm.params().outgoing_a_w_m2 + ebm.params().outgoing_b_w_m2_k * tc;
            }
        },
    )?;
    let mut warmest = vec![f64::NEG_INFINITY; n];
    let mut coldest = vec![f64::INFINITY; n];
    for m in 0..12 {
        if month_count[m] == 0 {
            continue;
        }
        for i in 0..n {
            let mean = month_sum[m][i] / month_count[m] as f64;
            warmest[i] = warmest[i].max(mean);
            coldest[i] = coldest[i].min(mean);
        }
    }
    let c = count as f64;
    for (sums, &n_steps) in month_sum.iter_mut().zip(&month_count) {
        for v in sums.iter_mut() {
            *v /= n_steps.max(1) as f64;
        }
    }
    Ok(ZonalClimate {
        monthly_mean_c: month_sum,
        latitude_rad: lat,
        annual_mean_c: sum_c.iter().map(|s| s / c).collect(),
        warmest_month_c: warmest,
        coldest_month_c: coldest,
        annual_mean_absorbed_w_m2: sum_abs.iter().map(|s| s / c).collect(),
        annual_mean_outgoing_w_m2: sum_out.iter().map(|s| s / c).collect(),
        final_temperature_k: final_k,
    })
}
