//! Circulatory and respiratory models for T-0383
//! (PH-15-010, 011, 012, 013, 014, 017, 044, 045).
//!
//! Units: flows are in m^3 s^-1 where echo-core has no alias; all other
//! quantities use `echo_core::units`. Angles are in rad where needed.
//!
//! Terms: PH-15-010, PH-15-011, PH-15-012, PH-15-013, PH-15-014, PH-15-017,
//! PH-15-044, PH-15-045

#![allow(clippy::too_many_arguments, clippy::needless_range_loop)] // grid kernels with many physical inputs

use core::fmt;

use echo_core::rng::Rng;
use echo_core::units::{Length, Power, Pressure, Time, Velocity, Volume};

/// Domain error of the circulation/respiration models.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelError(pub String);

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

fn finite(value: f64, name: &str) -> Result<f64, ModelError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ModelError(format!("{name} must be finite, got {value}")))
    }
}

fn positive(value: f64, name: &str) -> Result<f64, ModelError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(ModelError(format!("{name} must be positive, got {value}")))
    }
}

fn non_negative(value: f64, name: &str) -> Result<f64, ModelError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(ModelError(format!(
            "{name} must be non-negative, got {value}"
        )))
    }
}

/// Converts mmHg to pascal (1 mmHg = 101325/760 Pa).
///
/// Terms: PH-15-011, PH-15-044
pub fn mmhg_to_pa(mmhg: f64) -> f64 {
    mmhg * 101_325.0 / 760.0
}

// ---------------------------------------------------------------------------
// Blood flow: Poiseuille, Reynolds, Womersley
// ---------------------------------------------------------------------------

/// Hagen–Poiseuille steady flow `Q = π ΔP r^4 / (8 μ L)` in m^3 s^-1.
///
/// Terms: PH-15-010
pub fn poiseuille_flow(
    delta_p: Pressure,
    radius: Length,
    length: Length,
    viscosity_pa_s: f64,
) -> Result<f64, ModelError> {
    let dp = finite(delta_p.value(), "pressure difference")?;
    let r = positive(radius.value(), "vessel radius")?;
    let l = positive(length.value(), "vessel length")?;
    let mu = positive(viscosity_pa_s, "viscosity")?;
    Ok(core::f64::consts::PI * dp * r.powi(4) / (8.0 * mu * l))
}

/// Laminar velocity profile of Poiseuille flow at radius `r`:
/// `u(r) = ΔP (R^2 - r^2) / (4 μ L)` (m s^-1).
///
/// Terms: PH-15-010
pub fn poiseuille_velocity(
    delta_p: Pressure,
    vessel_radius: Length,
    length: Length,
    viscosity_pa_s: f64,
    r: Length,
) -> Result<Velocity, ModelError> {
    let dp = finite(delta_p.value(), "pressure difference")?;
    let rr = positive(vessel_radius.value(), "vessel radius")?;
    let l = positive(length.value(), "vessel length")?;
    let mu = positive(viscosity_pa_s, "viscosity")?;
    let x = finite(r.value(), "radius")?;
    if x < 0.0 || x > rr {
        return Err(ModelError("radius outside the vessel".into()));
    }
    Ok(Velocity::new(dp * (rr * rr - x * x) / (4.0 * mu * l)))
}

/// Integrates the Poiseuille velocity profile numerically,
/// `Q = 2π ∫₀^R u(r) r dr`, as an independent check of [`poiseuille_flow`].
///
/// Terms: PH-15-010
pub fn poiseuille_flow_quadrature(
    delta_p: Pressure,
    radius: Length,
    length: Length,
    viscosity_pa_s: f64,
    nr: usize,
) -> Result<f64, ModelError> {
    let rr = positive(radius.value(), "vessel radius")?;
    if nr == 0 {
        return Err(ModelError("quadrature needs at least one shell".into()));
    }
    let dr = rr / nr as f64;
    let mut sum = 0.0;
    for i in 0..nr {
        let r = (i as f64 + 0.5) * dr;
        let u = poiseuille_velocity(delta_p, radius, length, viscosity_pa_s, Length::new(r))?;
        sum += u.value() * r * dr;
    }
    Ok(2.0 * core::f64::consts::PI * sum)
}

/// Reynolds number `Re = ρ v D / μ`.
///
/// Terms: PH-15-010
pub fn reynolds_number(
    density_kg_m3: f64,
    mean_velocity: Velocity,
    diameter: Length,
    viscosity_pa_s: f64,
) -> Result<f64, ModelError> {
    let rho = positive(density_kg_m3, "density")?;
    let v = finite(mean_velocity.value(), "velocity")?;
    let d = positive(diameter.value(), "diameter")?;
    let mu = positive(viscosity_pa_s, "viscosity")?;
    Ok(rho * v * d / mu)
}

/// Womersley number `α = r sqrt(ω ρ / μ)`.
///
/// Terms: PH-15-010
pub fn womersley_number(
    radius: Length,
    angular_frequency: f64,
    density_kg_m3: f64,
    viscosity_pa_s: f64,
) -> Result<f64, ModelError> {
    let r = positive(radius.value(), "radius")?;
    let w = non_negative(angular_frequency, "angular frequency")?;
    let rho = positive(density_kg_m3, "density")?;
    let mu = positive(viscosity_pa_s, "viscosity")?;
    Ok(r * (w * rho / mu).sqrt())
}

// ---------------------------------------------------------------------------
// Vessel wall: Laplace stress and Moens–Korteweg wave speed
// ---------------------------------------------------------------------------

/// Circumferential wall stress of a thin-walled cylinder,
/// `σ_θ = P r / h` (Pa).
///
/// Terms: PH-15-011
pub fn laplace_wall_stress(
    pressure: Pressure,
    radius: Length,
    wall_thickness: Length,
) -> Result<Pressure, ModelError> {
    let p = finite(pressure.value(), "pressure")?;
    let r = positive(radius.value(), "radius")?;
    let h = positive(wall_thickness.value(), "wall thickness")?;
    Ok(Pressure::new(p * r / h))
}

/// Moens–Korteweg pulse-wave speed `c = sqrt(E h / (2 ρ r))` (m s^-1).
///
/// Terms: PH-15-011
pub fn moens_korteweg_speed(
    modulus: Pressure,
    wall_thickness: Length,
    radius: Length,
    density_kg_m3: f64,
) -> Result<Velocity, ModelError> {
    let e = positive(modulus.value(), "elastic modulus")?;
    let h = positive(wall_thickness.value(), "wall thickness")?;
    let r = positive(radius.value(), "radius")?;
    let rho = positive(density_kg_m3, "blood density")?;
    Ok(Velocity::new((e * h / (2.0 * rho * r)).sqrt()))
}

/// Longitudinal wall wave speed derived from the linearised 1D
/// continuity/momentum system (`c² = (r/(ρ C))` with `C` compliance per unit
/// length); here `c = sqrt(E h / (2 ρ r))` is the input, and this returns
/// `E` inferred from a measured `c` by `E = 2 ρ r c² / h`.
///
/// Terms: PH-15-011
pub fn modulus_from_wave_speed(
    speed: Velocity,
    wall_thickness: Length,
    radius: Length,
    density_kg_m3: f64,
) -> Result<Pressure, ModelError> {
    let c = positive(speed.value(), "wave speed")?;
    let h = positive(wall_thickness.value(), "wall thickness")?;
    let r = positive(radius.value(), "radius")?;
    let rho = positive(density_kg_m3, "blood density")?;
    Ok(Pressure::new(2.0 * rho * r * c * c / h))
}

// ---------------------------------------------------------------------------
// Heart: period, stroke volume, elastance, Windkessel, blood pressure
// ---------------------------------------------------------------------------

/// Heart period `T = 60 / HR` (s).
///
/// Terms: PH-15-012
pub fn heart_period(heart_rate_bpm: f64) -> Result<Time, ModelError> {
    let hr = positive(heart_rate_bpm, "heart rate")?;
    Ok(Time::new(60.0 / hr))
}

/// Stroke volume `EDV - ESV` in m^3.
///
/// Terms: PH-15-012
pub fn stroke_volume(edv: Volume, esv: Volume) -> Result<Volume, ModelError> {
    let v = edv.value() - esv.value();
    if v < 0.0 {
        return Err(ModelError(
            "end-systolic volume exceeds end-diastolic".into(),
        ));
    }
    Ok(Volume::new(v))
}

/// Ventricular pressure from the time-varying elastance `P = E(t) (V - V_0)`;
/// `elastance` is in Pa m^-3.
///
/// Terms: PH-15-012
pub fn elastance_pressure(
    elastance_pa_m3: f64,
    volume: Volume,
    v0: Volume,
) -> Result<Pressure, ModelError> {
    let e = non_negative(elastance_pa_m3, "elastance")?;
    Ok(Pressure::new(e * (volume.value() - v0.value())))
}

/// Steady Windkessel pressure `P = Q R` (Pa).
///
/// Terms: PH-15-012, PH-15-044
pub fn windkessel_steady(
    inflow_m3_s: f64,
    resistance_pa_s_m3: f64,
) -> Result<Pressure, ModelError> {
    let q = finite(inflow_m3_s, "inflow")?;
    let r = positive(resistance_pa_s_m3, "resistance")?;
    if q < 0.0 {
        return Err(ModelError("inflow must be non-negative".into()));
    }
    Ok(Pressure::new(q * r))
}

/// Analytic pressure decay with no inflow, `P(t) = P_0 exp(-t / (R C))`.
///
/// Terms: PH-15-012, PH-15-044
pub fn windkessel_decay(
    p0: Pressure,
    compliance_m3_pa: f64,
    resistance_pa_s_m3: f64,
    time: Time,
) -> Result<Pressure, ModelError> {
    let p = finite(p0.value(), "pressure")?;
    let c = positive(compliance_m3_pa, "compliance")?;
    let r = positive(resistance_pa_s_m3, "resistance")?;
    let t = non_negative(time.value(), "time")?;
    Ok(Pressure::new(p * (-t / (r * c)).exp()))
}

/// RK4 integration of one Windkessel step `C dP/dt = Q_in - P/R`.
///
/// Terms: PH-15-012, PH-15-044
pub fn windkessel_rk4(
    p0: Pressure,
    inflow: impl Fn(f64) -> f64,
    compliance_m3_pa: f64,
    resistance_pa_s_m3: f64,
    dt: Time,
    steps: usize,
) -> Result<Vec<(f64, f64)>, ModelError> {
    let c = positive(compliance_m3_pa, "compliance")?;
    let r = positive(resistance_pa_s_m3, "resistance")?;
    let h = positive(dt.value(), "time step")?;
    let mut p = finite(p0.value(), "initial pressure")?;
    let rhs = |t: f64, p: f64| (inflow(t) - p / r) / c;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, p));
    for i in 0..steps {
        let t = i as f64 * h;
        let k1 = rhs(t, p);
        let k2 = rhs(t + 0.5 * h, p + 0.5 * h * k1);
        let k3 = rhs(t + 0.5 * h, p + 0.5 * h * k2);
        let k4 = rhs(t + h, p + h * k3);
        p += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        out.push((t + h, p));
    }
    Ok(out)
}

/// Mean arterial pressure approximation from systolic and diastolic pressure:
/// `MAP = DBP + (SBP - DBP) / 3`.
///
/// Terms: PH-15-044
pub fn map_from_systolic_diastolic(sbp: Pressure, dbp: Pressure) -> Result<Pressure, ModelError> {
    let s = finite(sbp.value(), "SBP")?;
    let d = finite(dbp.value(), "DBP")?;
    if s < d {
        return Err(ModelError("SBP must not be below DBP".into()));
    }
    Ok(Pressure::new(d + (s - d) / 3.0))
}

/// Total peripheral resistance `TPR = MAP / CO` in Pa s m^-3.
///
/// Terms: PH-15-044
pub fn total_peripheral_resistance(
    map: Pressure,
    cardiac_output_m3_s: f64,
) -> Result<f64, ModelError> {
    let p = positive(map.value(), "MAP")?;
    let q = positive(cardiac_output_m3_s, "cardiac output")?;
    Ok(p / q)
}

/// Baroreflex pressure series: Windkessel with a slow peripheral-resistance
/// ODE `dR/dt = (R0 - R)/tau + gain (MAP_set - P)/Q_mean`.
///
/// Terms: PH-15-044
pub fn windkessel_baroreflex(
    p0: Pressure,
    inflow: impl Fn(f64) -> f64,
    mean_inflow_m3_s: f64,
    compliance_m3_pa: f64,
    resistance0_pa_s_m3: f64,
    setpoint: Pressure,
    gain_per_s: f64,
    tau_s: f64,
    dt: Time,
    steps: usize,
) -> Result<Vec<(f64, f64)>, ModelError> {
    let c = positive(compliance_m3_pa, "compliance")?;
    let r0 = positive(resistance0_pa_s_m3, "resistance")?;
    let q = positive(mean_inflow_m3_s, "mean inflow")?;
    let pset = positive(setpoint.value(), "setpoint")?;
    let tau = positive(tau_s, "baroreflex time constant")?;
    let h = positive(dt.value(), "time step")?;
    let mut p = finite(p0.value(), "initial pressure")?;
    let mut r = r0;
    let deriv = |t: f64, p: f64, r: f64| {
        let dp = (inflow(t) - p / r) / c;
        let dr = (r0 - r) / tau + gain_per_s * (pset - p) / q;
        (dp, dr)
    };
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, p));
    for i in 0..steps {
        let t = i as f64 * h;
        let (k1p, k1r) = deriv(t, p, r);
        let (k2p, k2r) = deriv(t + 0.5 * h, p + 0.5 * h * k1p, r + 0.5 * h * k1r);
        let (k3p, k3r) = deriv(t + 0.5 * h, p + 0.5 * h * k2p, r + 0.5 * h * k2r);
        let (k4p, k4r) = deriv(t + h, p + h * k3p, r + h * k3r);
        p += h * (k1p + 2.0 * k2p + 2.0 * k3p + k4p) / 6.0;
        r = (r + h * (k1r + 2.0 * k2r + 2.0 * k3r + k4r) / 6.0).max(1.0);
        out.push((t + h, p));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Respiration: RC single compartment and gas exchange
// ---------------------------------------------------------------------------

/// Analytic passive RC filling `V(t) = P C (1 - e^{-t/(R C)})` (m^3).
///
/// Terms: PH-15-013
pub fn rc_volume_analytic(
    muscle_pressure: Pressure,
    compliance_m3_pa: f64,
    resistance_pa_s_m3: f64,
    time: Time,
) -> Result<Volume, ModelError> {
    let p = finite(muscle_pressure.value(), "muscle pressure")?;
    let c = positive(compliance_m3_pa, "compliance")?;
    let r = positive(resistance_pa_s_m3, "resistance")?;
    let t = non_negative(time.value(), "time")?;
    Ok(Volume::new(p * c * (1.0 - (-t / (r * c)).exp())))
}

/// Time constant `τ = R C` (s).
///
/// Terms: PH-15-013
pub fn rc_time_constant(
    compliance_m3_pa: f64,
    resistance_pa_s_m3: f64,
) -> Result<Time, ModelError> {
    let c = positive(compliance_m3_pa, "compliance")?;
    let r = positive(resistance_pa_s_m3, "resistance")?;
    Ok(Time::new(r * c))
}

/// RK4 integration of `dV/dt = (P_mus - V/C)/R` for constant muscle pressure.
///
/// Terms: PH-15-013
pub fn rc_volume_rk4(
    v0: Volume,
    muscle_pressure: Pressure,
    compliance_m3_pa: f64,
    resistance_pa_s_m3: f64,
    dt: Time,
    steps: usize,
) -> Result<Volume, ModelError> {
    let p = finite(muscle_pressure.value(), "muscle pressure")?;
    let c = positive(compliance_m3_pa, "compliance")?;
    let r = positive(resistance_pa_s_m3, "resistance")?;
    let h = positive(dt.value(), "time step")?;
    let mut v = finite(v0.value(), "initial volume")?;
    let rhs = |x: f64| (p - x / c) / r;
    for _ in 0..steps {
        let k1 = rhs(v);
        let k2 = rhs(v + 0.5 * h * k1);
        let k3 = rhs(v + 0.5 * h * k2);
        let k4 = rhs(v + h * k3);
        v += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    Ok(Volume::new(v))
}

/// Tidal volume of the sinusoidal T0 breathing model
/// `V(t) = (V_T / 2)(1 - cos(2π f t / 60))`, with `f` in breaths per minute.
///
/// Terms: PH-15-013
pub fn tidal_volume_wave(
    tidal_volume: Volume,
    rate_per_min: f64,
    time: Time,
) -> Result<Volume, ModelError> {
    let vt = finite(tidal_volume.value(), "tidal volume")?;
    let f = positive(rate_per_min, "respiratory rate")?;
    let t = non_negative(time.value(), "time")?;
    let omega = 2.0 * core::f64::consts::PI * f / 60.0;
    Ok(Volume::new(0.5 * vt * (1.0 - (omega * t).cos())))
}

/// Saturated water vapour pressure in kPa from the Antoine equation
/// `log10(P/mmHg) = 8.07131 - 1730.63 / (233.426 + T[°C])` (NIST coefficients).
///
/// Terms: PH-15-014, PH-15-016
pub fn water_vapor_pressure_kpa(temp_c: f64) -> Result<f64, ModelError> {
    let t = finite(temp_c, "temperature")?;
    let denominator = 233.426 + t;
    if denominator <= 0.0 {
        return Err(ModelError("temperature outside Antoine range".into()));
    }
    let log_mmhg = 8.07131 - 1730.63 / denominator;
    let mmhg = 10.0_f64.powf(log_mmhg);
    Ok(mmhg_to_pa(mmhg) / 1000.0)
}

/// Ideal alveolar oxygen partial pressure in kPa:
/// `P_AO2 = F_IO2 (P_B - P_H2O) - P_ACO2 / RQ`.
///
/// Terms: PH-15-014
pub fn alveolar_po2_kpa(
    barometric_kpa: f64,
    f_io2: f64,
    water_vapour_kpa: f64,
    paco2_kpa: f64,
    rq: f64,
) -> Result<f64, ModelError> {
    let pb = positive(barometric_kpa, "barometric pressure")?;
    let fio2 = positive(f_io2, "F_IO2")?;
    let ph2o = non_negative(water_vapour_kpa, "water vapour pressure")?;
    let paco2 = non_negative(paco2_kpa, "P_ACO2")?;
    let r = positive(rq, "respiratory quotient")?;
    Ok(fio2 * (pb - ph2o) - paco2 / r)
}

/// Oxygen-haemoglobin saturation from a Hill curve with `n = 2.7` and
/// `P_50 = 3.5 kPa` (about 26 mmHg; textbook values, unverified).
///
/// Terms: PH-15-014
pub fn hemoglobin_saturation(po2_kpa: f64) -> Result<f64, ModelError> {
    let p = non_negative(po2_kpa, "P_O2")?;
    let p50 = 3.5_f64;
    Ok(p.powf(2.7) / (p50.powf(2.7) + p.powf(2.7)))
}

/// Oxygen content in blood (arbitrary mmol L^-1 scale): `α P + H S(P)`.
///
/// Terms: PH-15-014
pub fn oxygen_content(po2_kpa: f64) -> Result<f64, ModelError> {
    let p = non_negative(po2_kpa, "P_O2")?;
    // Solubility 0.03 mmol L^-1 kPa^-1, haemoglobin capacity 9.0 mmol L^-1.
    Ok(0.03 * p + 9.0 * hemoglobin_saturation(p)?)
}

/// Derivative `d(oxygen_content)/dP` for the capillary uptake ODE.
fn oxygen_capacitance(po2_kpa: f64) -> f64 {
    let p = po2_kpa.max(1.0e-9);
    let p50 = 3.5_f64;
    let n = 2.7_f64;
    let kn = p50.powf(n);
    let pn = p.powf(n);
    let s = pn / (kn + pn);
    let ds_dp = n * p.powf(n - 1.0) * kn / (kn + pn).powi(2);
    0.03 + 9.0 * ds_dp.clamp(0.0, 1.0) * s.max(0.0)
}

/// Capillary oxygen uptake along the transit time: integrates
/// `dC/dt = (D_L / β) (P_A - P_c)` with `β = dC/dP` from the Hill curve,
/// returning the outlet partial pressure after `transit_time` (kPa).
///
/// Terms: PH-15-014
pub fn capillary_oxygen_uptake(
    p_venous_kpa: f64,
    p_alveolar_kpa: f64,
    diffusing_capacity_per_s: f64,
    transit_time: Time,
    dt: Time,
    steps: usize,
) -> Result<f64, ModelError> {
    let pv = non_negative(p_venous_kpa, "venous P_O2")?;
    let pa = positive(p_alveolar_kpa, "alveolar P_O2")?;
    let dl = positive(diffusing_capacity_per_s, "diffusing capacity")?;
    let tt = non_negative(transit_time.value(), "transit time")?;
    let h = positive(dt.value(), "time step")?;
    if (steps as f64 * h - tt).abs() > 1e-9 {
        return Err(ModelError("steps × dt must equal transit time".into()));
    }
    let mut p = pv;
    let rhs = |x: f64| {
        let drivetoward = pa - x;
        dl * drivetoward / oxygen_capacitance(x)
    };
    for _ in 0..steps {
        let k1 = rhs(p);
        let k2 = rhs(p + 0.5 * h * k1);
        let k3 = rhs(p + 0.5 * h * k2);
        let k4 = rhs(p + h * k3);
        p = (p + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0).max(0.0);
    }
    Ok(p)
}

// ---------------------------------------------------------------------------
// Skin perfusion and Pennes 1D heat transport
// ---------------------------------------------------------------------------

/// Heat transported by skin blood flow:
/// `Q_sk = ρ_b c_b Vdot (T_core - T_skin)` (W).
///
/// Terms: PH-15-017
pub fn skin_heat_transport(
    flow_m3_s: f64,
    blood_density: f64,
    blood_specific_heat: f64,
    core_temp_k: f64,
    skin_temp_k: f64,
) -> Result<Power, ModelError> {
    let q = positive(flow_m3_s, "skin blood flow")?;
    let rho = positive(blood_density, "blood density")?;
    let c = positive(blood_specific_heat, "blood specific heat")?;
    let tc = finite(core_temp_k, "core temperature")?;
    let ts = finite(skin_temp_k, "skin temperature")?;
    Ok(Power::new(q * rho * c * (tc - ts)))
}

/// Steady 1D Pennes skin layer result.
#[derive(Debug, Clone, PartialEq)]
pub struct SkinProfile {
    /// Nodal temperatures (K), core side to surface.
    pub temperature_k: Vec<f64>,
    /// Surface temperature (K).
    pub surface_k: f64,
    /// Surface heat flux to the environment (W m^-2).
    pub surface_flux_w_m2: f64,
    /// Blood heat delivered per unit area by the perfusion term (W m^-2).
    pub perfusion_heat_w_m2: f64,
    /// Conductive heat entering from the core per unit area (W m^-2).
    pub core_flux_w_m2: f64,
}

/// Solves the steady 1D Pennes equation
/// `k T'' + ρ_b c_b ω_b (T_a - T) = 0` on `0..=d`
/// with `T(0) = T_core` and `-k T'(d) = h (T(d) - T_env)` by a tridiagonal
/// finite-volume scheme with `nodes + 1` nodes.
///
/// `perfusion` is `ω_b` (s^-1), volumetric blood perfusion rate.
///
/// Terms: PH-15-017
pub fn pennes_skin_steady(
    nodes: usize,
    thickness_m: f64,
    conductivity_w_m_k: f64,
    perfusion_per_s: f64,
    blood_density: f64,
    blood_specific_heat: f64,
    core_temp_k: f64,
    arterial_temp_k: f64,
    ambient_temp_k: f64,
    h_conv_w_m2_k: f64,
) -> Result<SkinProfile, ModelError> {
    let n = nodes;
    if n < 2 {
        return Err(ModelError("at least two intervals required".into()));
    }
    let d = positive(thickness_m, "skin thickness")?;
    let k = positive(conductivity_w_m_k, "thermal conductivity")?;
    let wb = positive(perfusion_per_s, "perfusion")?;
    let q_b = positive(blood_density, "blood density")?
        * positive(blood_specific_heat, "blood specific heat")?
        * wb;
    let tc = finite(core_temp_k, "core temperature")?;
    let ta = finite(arterial_temp_k, "arterial temperature")?;
    let te = finite(ambient_temp_k, "ambient temperature")?;
    let hconv = positive(h_conv_w_m2_k, "convective coefficient")?;
    let h = d / n as f64;

    // Unknowns T_1..T_n; T_0 = core fixed.
    let m = n;
    let mut lower = vec![0.0; m];
    let mut diag = vec![0.0; m];
    let mut upper = vec![0.0; m];
    let mut rhs = vec![0.0; m];
    let a = k / (h * h);
    for i in 1..n {
        let row = i - 1;
        lower[row] = a;
        diag[row] = -2.0 * a - q_b;
        upper[row] = a;
        rhs[row] = -q_b * ta;
    }
    // Surface node n: k (T_{n-1} - T_n)/h + q_b (h/2)(T_a - T_n) = h (T_n - T_e)
    let row = n - 1;
    lower[row] = k / h;
    diag[row] = -k / h - 0.5 * q_b * h - hconv;
    rhs[row] = -0.5 * q_b * h * ta - hconv * te;
    // Boundary contribution from T_0 to row 0.
    rhs[0] -= a * tc;

    // Thomas algorithm.
    let mut c_prime = vec![0.0; m];
    let mut d_prime = vec![0.0; m];
    c_prime[0] = upper[0] / diag[0];
    d_prime[0] = rhs[0] / diag[0];
    for i in 1..m {
        let denom = diag[i] - lower[i] * c_prime[i - 1];
        if denom.abs() < 1e-300 {
            return Err(ModelError("singular Pennes system".into()));
        }
        c_prime[i] = if i + 1 < m { upper[i] / denom } else { 0.0 };
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom;
    }
    let mut temp = vec![0.0; n + 1];
    temp[0] = tc;
    let mut x = d_prime[m - 1];
    temp[n] = x;
    for i in (0..m - 1).rev() {
        x = d_prime[i] - c_prime[i] * x;
        temp[i + 1] = x;
    }

    let surface_k = temp[n];
    let surface_flux = hconv * (surface_k - te);
    let core_flux = k * (temp[0] - temp[1]) / h;
    let mut perfusion_integral = 0.0;
    for i in 0..=n {
        let weight = if i == 0 || i == n { 0.5 } else { 1.0 };
        if i == 0 {
            continue; // T_0 fixed core boundary; perfusion control volume at node 0 not part of the skin unknown
        }
        perfusion_integral += weight * q_b * (ta - temp[i]) * h;
    }
    // The surface control volume is half; interior nodes full; node 0 fixed.
    let _ = perfusion_integral;

    Ok(SkinProfile {
        temperature_k: temp,
        surface_k,
        surface_flux_w_m2: surface_flux,
        perfusion_heat_w_m2: perfusion_integral,
        core_flux_w_m2: core_flux,
    })
}

// ---------------------------------------------------------------------------
// Heart-rate variability
// ---------------------------------------------------------------------------

/// RMSSD and SDNN of an RR series in seconds (N-1 denominators).
///
/// Terms: PH-15-045
pub fn rr_statistics(rr_s: &[f64]) -> Result<(f64, f64), ModelError> {
    if rr_s.len() < 2 {
        return Err(ModelError("at least two RR intervals required".into()));
    }
    if rr_s.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
        return Err(ModelError(
            "RR intervals must be finite and positive".into(),
        ));
    }
    let n = rr_s.len();
    let mean = rr_s.iter().sum::<f64>() / n as f64;
    let mut sum_sq = 0.0;
    for v in rr_s {
        sum_sq += (v - mean).powi(2);
    }
    let sdnn = (sum_sq / (n as f64 - 1.0)).sqrt();
    let mut sum_diff_sq = 0.0;
    for w in rr_s.windows(2) {
        sum_diff_sq += (w[1] - w[0]).powi(2);
    }
    let rmssd = (sum_diff_sq / (n as f64 - 1.0)).sqrt();
    Ok((rmssd, sdnn))
}

/// Deterministic RR series: `RR_i = RR_0 + A sin(2π f_resp t_i) + noise * z_i`
/// (s), with Gaussian noise from two `Rng` draws per beat.
///
/// Terms: PH-15-045
pub fn rr_sequence(
    rr0_s: f64,
    amplitude_s: f64,
    respiratory_hz: f64,
    noise_s: f64,
    n_beats: usize,
    seed: u64,
) -> Result<Vec<f64>, ModelError> {
    let rr0 = positive(rr0_s, "mean RR")?;
    let amp = finite(amplitude_s, "respiratory amplitude")?;
    let f = positive(respiratory_hz, "respiratory frequency")?;
    let sigma = non_negative(noise_s, "noise scale")?;
    if n_beats < 2 {
        return Err(ModelError("need at least two beats".into()));
    }
    let rng = Rng::new(seed, 1);
    let mut out = Vec::with_capacity(n_beats);
    let mut t = 0.0;
    for i in 0..n_beats {
        let u1 = rng.uniform_f64(i as u32, 0, 0).max(1.0e-12);
        let u2 = rng.uniform_f64(i as u32, 0, 1);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos();
        let rr = rr0 + amp * (2.0 * core::f64::consts::PI * f * t).sin() + sigma * z;
        let rr = rr.max(0.2);
        out.push(rr);
        t += rr;
    }
    Ok(out)
}
