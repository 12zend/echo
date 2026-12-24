//! Permafrost active-layer thaw: Stefan depth, seasonal Stefan-Kudryavtsev depth,
//! and a one-dimensional enthalpy method.
//!
//! Terms: PH-10-018

use echo_core::units::{Density, Length, Temperature, Time};

use super::{
    ArealEnergy, CryosphereError, SpecificEnergy, ThermalConductivity, VolumetricHeatCapacity,
    VolumetricLatentHeat, finite, non_negative, positive,
};

/// Kelvin offset of 0 °C, K (exact definition of the degree Celsius).
///
/// Terms: PH-10-018
pub const ZERO_CELSIUS_K: f64 = 273.15;

/// Volumetric latent heat `L_v = ρ_w L θ_i` in J m^-3.
///
/// `ice_volume_fraction` is the volume of the frozen water per volume of ground expressed as
/// liquid water (m^3 m^-3, hence the factor `ρ_w`); the ice itself occupies `ρ_w/ρ_i` times more.
/// It is not a mass fraction.
///
/// Terms: PH-10-018
pub fn volumetric_latent_heat(
    water_density: Density,
    latent_heat: SpecificEnergy,
    ice_volume_fraction: f64,
) -> Result<VolumetricLatentHeat, CryosphereError> {
    let rho = positive(water_density.value(), "water density")?;
    let l = positive(latent_heat.value(), "latent heat")?;
    let theta = finite(ice_volume_fraction, "ice volume fraction")?;
    if !(0.0..=1.0).contains(&theta) {
        return Err(CryosphereError::OutOfRange("ice volume fraction (0..=1)"));
    }
    Ok(VolumetricLatentHeat::new(rho * l * theta))
}

/// Stefan thaw depth `z = sqrt(2 k ΔT t / L_v)`.
///
/// Surface temperature `T_s = T_m + ΔT` held fixed above the melting point, initial
/// ground at `T_m`, sensible heat neglected. Returns zero for `ΔT <= 0`.
///
/// Terms: PH-10-018
pub fn stefan_thaw_depth(
    thermal_conductivity: ThermalConductivity,
    volumetric_latent_heat: VolumetricLatentHeat,
    temperature_difference: Temperature,
    time: Time,
) -> Result<Length, CryosphereError> {
    let k = positive(thermal_conductivity.value(), "thermal conductivity")?;
    let lv = positive(volumetric_latent_heat.value(), "volumetric latent heat")?;
    let dt = finite(temperature_difference.value(), "temperature difference")?;
    let t = non_negative(time.value(), "time")?;
    if dt <= 0.0 || t == 0.0 {
        return Ok(Length::new(0.0));
    }
    Ok(Length::new((2.0 * k * dt * t / lv).sqrt()))
}

/// Seasonal Stefan-Kudryavtsev active-layer depth for a sinusoidal surface
/// temperature `T_s(t) = T_mean + A sin(ω t)`.
///
/// In the quasi-steady limit (negligible sensible heat) the thaw depth satisfies
/// `L_v dz/dt = k (T_s(t) - T_m) / z` while `T_s > T_m`, so
/// `z = sqrt((2 k / L_v) ∫ max(T_s - T_m, 0) dt)` over one thaw season. The positive
/// part of `T_mean - T_m + A sin(ω t)` is integrated analytically. Returns zero when
/// the ground never thaws (`T_mean + A <= T_m`).
///
/// Terms: PH-10-018
pub fn kudryavtsev_active_layer(
    thermal_conductivity: ThermalConductivity,
    volumetric_latent_heat: VolumetricLatentHeat,
    mean_temperature: Temperature,
    amplitude: Temperature,
    period: Time,
) -> Result<Length, CryosphereError> {
    let k = positive(thermal_conductivity.value(), "thermal conductivity")?;
    let lv = positive(volumetric_latent_heat.value(), "volumetric latent heat")?;
    let mean = finite(mean_temperature.value(), "mean temperature")?;
    let amp = positive(amplitude.value(), "temperature amplitude")?;
    let period_s = positive(period.value(), "period")?;
    let delta = mean - ZERO_CELSIUS_K;
    if delta <= -amp {
        return Ok(Length::new(0.0));
    }
    let integral_k_s = if delta >= amp {
        delta * period_s
    } else {
        let s0 = -delta / amp;
        let theta0 = s0.asin();
        let omega = 2.0 * std::f64::consts::PI / period_s;
        (delta * (std::f64::consts::PI - 2.0 * theta0) + 2.0 * amp * (1.0 - s0 * s0).sqrt()) / omega
    };
    if integral_k_s <= 0.0 {
        return Ok(Length::new(0.0));
    }
    Ok(Length::new((2.0 * k * integral_k_s / lv).sqrt()))
}

/// Configuration of the one-dimensional enthalpy column.
///
/// The column is `depth` deep with `cells` uniform finite volumes; the surface at
/// `z = 0` is held at `surface_temperature` and the bottom at `initial_temperature`.
///
/// Terms: PH-10-018
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnthalpyColumnConfig {
    /// Thermal conductivity, W m^-1 K^-1.
    pub conductivity: ThermalConductivity,
    /// Volumetric heat capacity, J m^-3 K^-1.
    pub volumetric_heat_capacity: VolumetricHeatCapacity,
    /// Volumetric latent heat, J m^-3.
    pub volumetric_latent_heat: VolumetricLatentHeat,
    /// Melting temperature, K.
    pub melt_temperature: Temperature,
    /// Surface (Dirichlet) temperature, K.
    pub surface_temperature: Temperature,
    /// Initial ground temperature, K.
    pub initial_temperature: Temperature,
    /// Column depth, m.
    pub depth: Length,
    /// Number of finite-volume cells.
    pub cells: usize,
    /// Time step, s.
    pub time_step: Time,
}

/// Result of the enthalpy column integration.
///
/// Terms: PH-10-018
#[derive(Debug, Clone, PartialEq)]
pub struct EnthalpyColumnResult {
    /// Cell-centre temperatures in K.
    pub temperature: Vec<f64>,
    /// Cell-centre enthalpies relative to frozen soil at the melting point, J m^-3.
    pub enthalpy: Vec<f64>,
    /// Cell-centre liquid fractions (0..=1).
    pub liquid_fraction: Vec<f64>,
    /// Thaw-front depth (liquid fraction 0.5 crossing), m.
    pub front_depth: Length,
    /// Cumulative net heat entering the column through both boundaries, J m^-2.
    pub boundary_heat: ArealEnergy,
}

fn temperature_from_enthalpy(h: f64, tm: f64, cv: f64, lv: f64) -> f64 {
    if h <= 0.0 {
        tm + h / cv
    } else if h < lv {
        tm
    } else {
        tm + (h - lv) / cv
    }
}

fn dtemp_denthalpy(h: f64, cv: f64, lv: f64) -> f64 {
    if h <= 0.0 || h >= lv { 1.0 / cv } else { 0.0 }
}

fn solve_tridiagonal(lower: &[f64], diag: &[f64], upper: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
    let n = diag.len();
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];
    let b = diag[0];
    if b == 0.0 || !b.is_finite() {
        return None;
    }
    c[0] = if n > 1 { upper[0] / b } else { 0.0 };
    d[0] = rhs[0] / b;
    for i in 1..n {
        let a = lower[i - 1];
        let denom = diag[i] - a * c[i - 1];
        if denom == 0.0 || !denom.is_finite() {
            return None;
        }
        c[i] = if i + 1 < n { upper[i] / denom } else { 0.0 };
        d[i] = (rhs[i] - a * d[i - 1]) / denom;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = d[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d[i] - c[i] * x[i + 1];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

/// Integrates the one-dimensional enthalpy equation with backward Euler in time and
/// Newton iterations on the enthalpy variable.
///
/// The enthalpy relation is `H = C_v (T - T_m) + L_v φ` with `φ = 0` for `H <= 0`,
/// `φ = H/L_v` for `0 < H < L_v` at `T = T_m`, and `φ = 1` for `H >= L_v`. The
/// discrete update is conservative, so the change in stored enthalpy equals the
/// integrated boundary heat flux to round-off.
///
/// Terms: PH-10-018
pub fn thaw_column_enthalpy(
    config: &EnthalpyColumnConfig,
    total_time: Time,
) -> Result<EnthalpyColumnResult, CryosphereError> {
    let k = positive(config.conductivity.value(), "thermal conductivity")?;
    let cv = positive(
        config.volumetric_heat_capacity.value(),
        "volumetric heat capacity",
    )?;
    let lv = positive(
        config.volumetric_latent_heat.value(),
        "volumetric latent heat",
    )?;
    let tm = finite(config.melt_temperature.value(), "melt temperature")?;
    let ts = finite(config.surface_temperature.value(), "surface temperature")?;
    let ti = finite(config.initial_temperature.value(), "initial temperature")?;
    let depth = positive(config.depth.value(), "depth")?;
    let n = config.cells;
    if n < 2 {
        return Err(CryosphereError::InvalidParameter("cells"));
    }
    let dt_req = positive(config.time_step.value(), "time step")?;
    let total = non_negative(total_time.value(), "total time")?;
    if total == 0.0 {
        return finish_result(&vec![cv * (ti - tm); n], tm, cv, lv, depth, 0.0, ts);
    }
    let steps = (total / dt_req).ceil().max(1.0) as usize;
    let dt = total / steps as f64;
    let dz = depth / n as f64;
    let r = dt * k / (dz * dz);
    let half = dz / 2.0;

    let mut h = vec![cv * (ti - tm); n];
    let mut boundary_heat = 0.0_f64;
    let scale = lv
        .max(cv * (ts - tm).abs())
        .max(cv * (ti - tm).abs())
        .max(1.0);
    let tol = 1e-11 * scale;

    for _ in 0..steps {
        let h_prev = h.clone();
        let mut iter_ok = false;
        for _ in 0..80 {
            let t: Vec<f64> = h
                .iter()
                .map(|&hi| temperature_from_enthalpy(hi, tm, cv, lv))
                .collect();
            let s: Vec<f64> = h.iter().map(|&hi| dtemp_denthalpy(hi, cv, lv)).collect();
            let mut lower = vec![0.0; n - 1];
            let mut diag = vec![1.0; n];
            let mut upper = vec![0.0; n - 1];
            let mut rhs = vec![0.0; n];
            for i in 0..n {
                let q_left = if i == 0 {
                    k * (ts - t[0]) / half
                } else {
                    k * (t[i - 1] - t[i]) / dz
                };
                let q_right = if i == n - 1 {
                    k * (t[n - 1] - ti) / half
                } else {
                    k * (t[i] - t[i + 1]) / dz
                };
                let residual = h[i] - h_prev[i] - (dt / dz) * (q_left - q_right);
                rhs[i] = -residual;
                let left_coeff = if i == 0 { 2.0 } else { 1.0 };
                let right_coeff = if i == n - 1 { 2.0 } else { 1.0 };
                diag[i] = 1.0 + r * (left_coeff + right_coeff) * s[i];
                if i > 0 {
                    lower[i - 1] = -r * s[i - 1];
                }
                if i + 1 < n {
                    upper[i] = -r * s[i + 1];
                }
            }
            let delta = solve_tridiagonal(&lower, &diag, &upper, &rhs)
                .ok_or(CryosphereError::NoConvergence)?;
            let max_step = delta.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (hi, d) in h.iter_mut().zip(delta.iter()) {
                *hi += *d;
            }
            if max_step <= tol {
                iter_ok = true;
                break;
            }
        }
        if !iter_ok {
            return Err(CryosphereError::NoConvergence);
        }
        let t0 = temperature_from_enthalpy(h[0], tm, cv, lv);
        let tlast = temperature_from_enthalpy(h[n - 1], tm, cv, lv);
        let q_top = k * (ts - t0) / half;
        let q_bottom = k * (ti - tlast) / half;
        boundary_heat += dt * (q_top + q_bottom);
    }

    finish_result(&h, tm, cv, lv, depth, boundary_heat, ts)
}

fn finish_result(
    h: &[f64],
    tm: f64,
    cv: f64,
    lv: f64,
    depth: f64,
    boundary_heat: f64,
    surface_temperature: f64,
) -> Result<EnthalpyColumnResult, CryosphereError> {
    let n = h.len();
    let dz = depth / n as f64;
    let temperature: Vec<f64> = h
        .iter()
        .map(|&hi| temperature_from_enthalpy(hi, tm, cv, lv))
        .collect();
    let liquid_fraction: Vec<f64> = h.iter().map(|&hi| (hi / lv).clamp(0.0, 1.0)).collect();
    let front = if liquid_fraction[0] < 0.5 {
        if surface_temperature > tm {
            let z0 = 0.5 * dz;
            Length::new(z0 * 0.5 / (1.0 - liquid_fraction[0]))
        } else {
            Length::new(0.0)
        }
    } else {
        let mut crossing = None;
        for i in 1..n {
            if liquid_fraction[i] < 0.5 {
                let z_prev = (i as f64 - 0.5) * dz;
                let z_curr = (i as f64 + 0.5) * dz;
                let f_prev = liquid_fraction[i - 1];
                let f_curr = liquid_fraction[i];
                let z = z_prev + (z_curr - z_prev) * (f_prev - 0.5) / (f_prev - f_curr);
                crossing = Some(z);
                break;
            }
        }
        match crossing {
            Some(z) => Length::new(z),
            None => {
                return Err(CryosphereError::OutOfRange(
                    "thaw front beyond column depth",
                ));
            }
        }
    };
    Ok(EnthalpyColumnResult {
        temperature,
        enthalpy: h.to_vec(),
        liquid_fraction,
        front_depth: front,
        boundary_heat: ArealEnergy::new(boundary_heat),
    })
}
