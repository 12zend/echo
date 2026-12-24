//! Membrane transport, membrane potential, channel gating, osmosis, turgor, vesicles and
//! bioelectric fields (textbook T0–T1 tiers of §14).
//!
//! Public quantities use the typed SI units of `echo_core::units`; scalar coefficients whose
//! dimension is not aliased there are `f64` with the unit stated in the doc comment.
//!
//! Terms: PH-14-005, PH-14-006, PH-14-007, PH-14-008, PH-14-009, PH-14-010, PH-14-011,
//! PH-14-012, PH-14-043, PH-14-044, PH-14-045, PH-14-062, PH-14-069

#![allow(clippy::too_many_arguments)] // grid kernels with many physical inputs

use core::f64::consts::PI;

use echo_core::units::{
    Area, Dim, ElectricCurrent, Energy, Length, Pressure, Quantity, Temperature, Time, Velocity,
    Volume,
};
use typenum::consts::{N1, N2, N3, P1, P2, P3, Z0};

/// Amount concentration, mol m^-3.
///
/// Terms: PH-14-005
pub type MolarConcentration<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, P1, Z0>, T>;

/// Molar energy, J mol^-1.
///
/// Terms: PH-14-005
pub type MolarEnergy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, N1, Z0>, T>;

/// Molar flux, mol m^-2 s^-1.
///
/// Terms: PH-14-005
pub type MolarFlux<T = f64> = Quantity<Dim<N2, Z0, N1, Z0, Z0, P1, Z0>, T>;

/// Electric potential (membrane potential), V.
///
/// Terms: PH-14-010
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Hydraulic conductivity (water permeability), m s^-1 Pa^-1.
///
/// Terms: PH-14-009
pub type HydraulicConductivity<T = f64> = Quantity<Dim<P2, N1, P1, Z0, Z0, Z0, Z0>, T>;

/// Surface tension, N m^-1.
///
/// Terms: PH-14-069
pub type SurfaceTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Electrical resistivity, ohm m.
///
/// Terms: PH-14-069
pub type Resistivity<T = f64> = Quantity<Dim<P3, P1, N3, N2, Z0, Z0, Z0>, T>;

/// Gas constant R, J mol^-1 K^-1 (CODATA 2022 exact).
///
/// Terms: PH-14-005
pub const GAS_CONSTANT: f64 = 8.314_462_618;

/// Faraday constant F, C mol^-1 (CODATA 2022).
///
/// Terms: PH-14-005
pub const FARADAY: f64 = 96_485.332_12;

/// Standard physiological temperature 37 °C, explained in PH-14-005.
///
/// Terms: PH-14-005
pub const BODY_TEMPERATURE: Temperature = Temperature::new(310.15);

/// Standard specific membrane capacitance C_m, F m^-2 (1 µF cm^-2; Hille 2001, 未照合).
///
/// Terms: PH-14-010
pub const SPECIFIC_CAPACITANCE: f64 = 0.01;

// ---------------------------------------------------------------------------
// Electrochemical driving force, Nernst and GHK (PH-14-005, PH-14-010)
// ---------------------------------------------------------------------------

/// Nernst equilibrium potential of ion charge `z` (in units of e): (RT / zF) ln(c_out / c_in).
///
/// The sign convention is `V_in - V_out` (inside relative to outside).
///
/// Terms: PH-14-005
pub fn nernst_potential(
    z: f64,
    c_in: MolarConcentration,
    c_out: MolarConcentration,
    temperature: Temperature,
) -> Voltage {
    let rt = GAS_CONSTANT * temperature.value();
    Voltage::new(rt / (z * FARADAY) * (c_out.value() / c_in.value()).ln())
}

/// Free energy change of moving 1 mol of solute of charge `z` from outside to inside, J mol^-1.
///
/// ΔG = z F (V_in - V_out) + R T ln(c_in / c_out). Negative means spontaneous inflow.
///
/// Terms: PH-14-005
pub fn electrochemical_driving_force(
    z: f64,
    v_in_minus_out: Voltage,
    c_in: MolarConcentration,
    c_out: MolarConcentration,
    temperature: Temperature,
) -> MolarEnergy {
    let rt = GAS_CONSTANT * temperature.value();
    MolarEnergy::new(
        z * FARADAY * v_in_minus_out.value() + rt * (c_in.value() / c_out.value()).ln(),
    )
}

/// Free energy change of moving 1 mol from inside to outside, J mol^-1.
///
/// Terms: PH-14-005
pub fn driving_force_in_to_out(
    z: f64,
    v_in_minus_out: Voltage,
    c_in: MolarConcentration,
    c_out: MolarConcentration,
    temperature: Temperature,
) -> MolarEnergy {
    MolarEnergy::new(
        -electrochemical_driving_force(z, v_in_minus_out, c_in, c_out, temperature).value(),
    )
}

/// Goldman–Hodgkin–Katz resting potential, V, with P_K = 1 and relative permeabilities.
///
/// `p_na_ratio = P_Na / P_K`, `p_cl_ratio = P_Cl / P_K`. Chloride appears on the opposite side
/// of the numerator and denominator because z_Cl = -1.
///
/// Terms: PH-14-010
#[allow(clippy::too_many_arguments)]
pub fn ghk_voltage(
    p_na_ratio: f64,
    p_cl_ratio: f64,
    c_k_in: MolarConcentration,
    c_k_out: MolarConcentration,
    c_na_in: MolarConcentration,
    c_na_out: MolarConcentration,
    c_cl_in: MolarConcentration,
    c_cl_out: MolarConcentration,
    temperature: Temperature,
) -> Voltage {
    let numerator = c_k_out.value() + p_na_ratio * c_na_out.value() + p_cl_ratio * c_cl_in.value();
    let denominator = c_k_in.value() + p_na_ratio * c_na_in.value() + p_cl_ratio * c_cl_out.value();
    let rt_f = GAS_CONSTANT * temperature.value() / FARADAY;
    Voltage::new(rt_f * (numerator / denominator).ln())
}

/// GHK current of one ion species, A m^-2, for the potential `v_in_minus_out` (V).
///
/// `permeability` is P_i in m s^-1, charge `z` is in units of e. This is the current form used
/// to check the closed-form GHK voltage against the zero-total-current condition.
///
/// Terms: PH-14-010
pub fn ghk_current(
    z: f64,
    permeability: Velocity,
    c_in: MolarConcentration,
    c_out: MolarConcentration,
    v_in_minus_out: Voltage,
    temperature: Temperature,
) -> f64 {
    let rt = GAS_CONSTANT * temperature.value();
    let x = z * FARADAY * v_in_minus_out.value() / rt;
    let p = permeability.value();
    let ci = c_in.value();
    let co = c_out.value();
    if x.abs() < 1.0e-8 {
        // Limit V/(1 - exp(-x)) -> RT / (z F).
        return p * z * FARADAY * (ci - co);
    }
    p * z * z * FARADAY * FARADAY * v_in_minus_out.value() / rt * (ci - co * (-x).exp())
        / (1.0 - (-x).exp())
}

/// First-order RC relaxation V(t) = V_inf + (V0 - V_inf) e^(-t/tau), with membrane time
/// constant tau = C_m / g.
///
/// Terms: PH-14-010
pub fn rc_relaxation(v0: Voltage, v_inf: Voltage, tau: Time, t: Time) -> Voltage {
    Voltage::new(v_inf.value() + (v0.value() - v_inf.value()) * (-t.value() / tau.value()).exp())
}

// ---------------------------------------------------------------------------
// Simple and facilitated diffusion, active transport (PH-14-006..008)
// ---------------------------------------------------------------------------

/// Fick flux across a membrane, J = P (c_out - c_in), mol m^-2 s^-1; positive is inflow.
///
/// Terms: PH-14-006
pub fn simple_diffusion_flux(
    permeability: Velocity,
    c_out: MolarConcentration,
    c_in: MolarConcentration,
) -> MolarFlux {
    permeability * (c_out - c_in)
}

/// Time constant of a spherical cell, tau = r / (3 P), s.
///
/// Terms: PH-14-006
pub fn sphere_time_constant(radius: Length, permeability: Velocity) -> Time {
    Time::new(radius.value() / (3.0 * permeability.value()))
}

/// Analytic concentration inside a spherical cell relaxing to c_out, mol m^-3.
///
/// Terms: PH-14-006
pub fn spherical_relaxation(
    c_out: MolarConcentration,
    c_initial: MolarConcentration,
    radius: Length,
    permeability: Velocity,
    t: Time,
) -> MolarConcentration {
    let tau = sphere_time_constant(radius, permeability).value();
    MolarConcentration::new(
        c_out.value() + (c_initial.value() - c_out.value()) * (-t.value() / tau).exp(),
    )
}

/// Symmetric carrier (facilitated diffusion) flux, mol m^-2 s^-1.
///
/// J = (J_max / K_m) (c_out - c_in) / (1 + c_out/K_m + c_in/K_m); positive is inflow.
///
/// Terms: PH-14-007
pub fn facilitated_flux(
    j_max: MolarFlux,
    k_m: MolarConcentration,
    c_out: MolarConcentration,
    c_in: MolarConcentration,
) -> MolarFlux {
    let scale = Velocity::new(j_max.value() / k_m.value());
    let denom = 1.0 + (c_out.value() + c_in.value()) / k_m.value();
    (scale * (c_out - c_in)) / denom
}

/// Minimum free energy per pump cycle of the Na+/K+-ATPase (3 Na+ out, 2 K+ in), J mol^-1.
///
/// Terms: PH-14-008
pub fn sodium_potassium_pump_free_energy(
    na_in: MolarConcentration,
    na_out: MolarConcentration,
    k_in: MolarConcentration,
    k_out: MolarConcentration,
    v_in_minus_out: Voltage,
    temperature: Temperature,
) -> MolarEnergy {
    let dg_na_out =
        driving_force_in_to_out(1.0, v_in_minus_out, na_in, na_out, temperature).value();
    let dg_k_in =
        electrochemical_driving_force(1.0, v_in_minus_out, k_in, k_out, temperature).value();
    MolarEnergy::new(3.0 * dg_na_out + 2.0 * dg_k_in)
}

/// Active pump flux, mol m^-2 s^-1, limited by available ATP free energy and supply.
///
/// `available_energy` is the positive magnitude |ΔG_ATP| available per cycle (J mol^-1).
/// The pump stalls and carries no net flux when `atp_fraction <= 0` or the thermodynamic
/// requirement ΔG_pump <= |ΔG_ATP| fails.
///
/// Terms: PH-14-008
pub fn pump_flux(
    v_max: MolarFlux,
    atp_fraction: f64,
    dg_pump: MolarEnergy,
    available_energy: MolarEnergy,
) -> MolarFlux {
    if atp_fraction <= 0.0 || dg_pump.value() > available_energy.value() {
        MolarFlux::new(0.0)
    } else {
        MolarFlux::new(v_max.value() * atp_fraction)
    }
}

// ---------------------------------------------------------------------------
// Osmosis and turgor (PH-14-009, PH-14-062)
// ---------------------------------------------------------------------------

/// van 't Hoff osmotic pressure Π = i c R T, Pa; `osmolarity` is mol m^-3 (1 mM = 1 mol m^-3).
///
/// Terms: PH-14-009
pub fn van_t_hoff_pressure(
    osmolarity: MolarConcentration,
    dissociation: f64,
    temperature: Temperature,
) -> Pressure {
    Pressure::new(dissociation * osmolarity.value() * GAS_CONSTANT * temperature.value())
}

/// Solute (osmotic) potential ψ_s = -i c R T, Pa (pure water is the zero).
///
/// Terms: PH-14-062
pub fn solute_potential(
    osmolarity: MolarConcentration,
    dissociation: f64,
    temperature: Temperature,
) -> Pressure {
    Pressure::new(-van_t_hoff_pressure(osmolarity, dissociation, temperature).value())
}

/// Water potential ψ_w = ψ_s + P (P is turgor pressure), Pa.
///
/// Terms: PH-14-062
pub fn water_potential(solute: Pressure, turgor: Pressure) -> Pressure {
    solute + turgor
}

/// Water volume flux from Kedem–Katchalsky J_v = L_p (σ Δπ - ΔP), m s^-1; positive is inflow.
///
/// Terms: PH-14-009
pub fn osmotic_flux(
    l_p: HydraulicConductivity,
    reflection: f64,
    delta_pi: Pressure,
    delta_hydrostatic: Pressure,
) -> Velocity {
    l_p * (delta_pi * reflection - delta_hydrostatic)
}

/// Fractional Lockhart growth rate dV/dt / V = φ (P - Y) for P > Y, otherwise 0, s^-1.
///
/// `extensibility` is φ in Pa^-1 s^-1.
///
/// Terms: PH-14-062
pub fn lockhart_growth_rate(turgor: Pressure, yield_pressure: Pressure, extensibility: f64) -> f64 {
    let excess = turgor.value() - yield_pressure.value();
    if excess > 0.0 {
        extensibility * excess
    } else {
        0.0
    }
}

/// Analytic Lockhart volume growth from `v0` at constant turgor, m^3.
///
/// Terms: PH-14-062
pub fn lockhart_volume(
    v0: Volume,
    turgor: Pressure,
    yield_pressure: Pressure,
    extensibility: f64,
    t: Time,
) -> Volume {
    let rate = lockhart_growth_rate(turgor, yield_pressure, extensibility);
    Volume::new(v0.value() * (rate * t.value()).exp())
}

/// Integrate a spherical cell volume with constant area `area` and compliance `compliance`
/// (volume per pressure, m^3 Pa^-1), RK4. Returns (t, V) samples.
///
/// dV/dt = A J_v, J_v = L_p (σ Δπ - ΔP), ΔP = (V - V0) / compliance.
///
/// Terms: PH-14-009
pub fn grow_cell_volume(
    v0: Volume,
    area: Area,
    l_p: HydraulicConductivity,
    reflection: f64,
    delta_pi: Pressure,
    compliance: f64,
    dt: Time,
    steps: usize,
) -> Vec<(f64, f64)> {
    let rate = |v: f64| {
        let delta_p = Pressure::new((v - v0.value()) / compliance);
        let j_v = osmotic_flux(l_p, reflection, delta_pi, delta_p);
        area.value() * j_v.value()
    };
    let mut v = v0.value();
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, v));
    let h = dt.value();
    for i in 1..=steps {
        let k1 = rate(v);
        let k2 = rate(v + 0.5 * h * k1);
        let k3 = rate(v + 0.5 * h * k2);
        let k4 = rate(v + h * k3);
        v += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((i as f64 * h, v));
    }
    out
}

// ---------------------------------------------------------------------------
// Hodgkin–Huxley action potential and channel gating (PH-14-011, PH-14-012)
// ---------------------------------------------------------------------------

/// State of the Hodgkin–Huxley membrane: V in mV (deviation from rest) and gating variables.
///
/// Terms: PH-14-011
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HhState {
    /// Membrane potential deviation from rest, mV.
    pub v: f64,
    /// Na+ activation gate.
    pub m: f64,
    /// Na+ inactivation gate.
    pub h: f64,
    /// K+ activation gate.
    pub n: f64,
}

/// Hodgkin–Huxley parameters: conductances in mS cm^-2, potentials in mV, C_m in µF cm^-2.
///
/// Terms: PH-14-011
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HhParams {
    /// Maximum Na+ conductance, mS cm^-2.
    pub g_na: f64,
    /// Maximum K+ conductance, mS cm^-2.
    pub g_k: f64,
    /// Leak conductance, mS cm^-2.
    pub g_l: f64,
    /// Na+ reversal potential, mV (deviation from rest).
    pub e_na: f64,
    /// K+ reversal potential, mV.
    pub e_k: f64,
    /// Leak reversal potential, mV.
    pub e_l: f64,
    /// Specific capacitance, µF cm^-2.
    pub c_m: f64,
    /// Temperature-rate factor φ (1 at 6.3 °C).
    pub phi: f64,
}

/// Standard HH 1952 parameters (Hodgkin & Huxley 1952, 未照合 for exact edition).
///
/// Terms: PH-14-011
pub fn hh_standard_params() -> HhParams {
    HhParams {
        g_na: 120.0,
        g_k: 36.0,
        g_l: 0.3,
        e_na: 115.0,
        e_k: -12.0,
        e_l: 10.6,
        c_m: 1.0,
        phi: 1.0,
    }
}

/// Temperature factor φ = 3^((T_celsius - 6.3)/10) for the HH 1952 rates.
///
/// Terms: PH-14-011
pub fn hh_temperature_factor(temperature_celsius: f64) -> f64 {
    3.0_f64.powf((temperature_celsius - 6.3) / 10.0)
}

fn x_over_expm1(x: f64) -> f64 {
    if x.abs() < 1.0e-8 {
        1.0 - 0.5 * x + x * x / 12.0
    } else {
        x / (x.exp() - 1.0)
    }
}

/// HH 1952 rate constants at 6.3 °C: (α_m, β_m, α_h, β_h, α_n, β_n), ms^-1.
///
/// `v` is the depolarization from rest in mV, positive when the inside becomes more positive, the
/// convention of [`HhState`]. The 1952 paper counts depolarization as negative, so its formulas
/// are evaluated at `-v`.
///
/// Terms: PH-14-011
pub fn hh_rates(v: f64) -> (f64, f64, f64, f64, f64, f64) {
    let v = -v;
    // The two formulas with removable singularities are written through x/(e^x - 1).
    let alpha_n = 0.1 * x_over_expm1((v + 10.0) / 10.0);
    let beta_n = 0.125 * (v / 80.0).exp();
    let alpha_m = x_over_expm1((v + 25.0) / 10.0);
    let beta_m = 4.0 * (v / 18.0).exp();
    let alpha_h = 0.07 * (v / 20.0).exp();
    let beta_h = 1.0 / (((v + 30.0) / 10.0).exp() + 1.0);
    (alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n)
}

/// Derivatives (dV/dt, dm/dt, dh/dt, dn/dt) in (mV/ms, 1/ms), with stimulus `i_ext` in µA cm^-2.
///
/// Terms: PH-14-011
pub fn hh_derivatives(state: &HhState, params: &HhParams, i_ext: f64) -> [f64; 4] {
    let (am, bm, ah, bh, an, bn) = hh_rates(state.v);
    let phi = params.phi;
    let i_na = params.g_na * state.m.powi(3) * state.h * (state.v - params.e_na);
    let i_k = params.g_k * state.n.powi(4) * (state.v - params.e_k);
    let i_l = params.g_l * (state.v - params.e_l);
    [
        (i_ext - i_na - i_k - i_l) / params.c_m,
        phi * (am * (1.0 - state.m) - bm * state.m),
        phi * (ah * (1.0 - state.h) - bh * state.h),
        phi * (an * (1.0 - state.n) - bn * state.n),
    ]
}

/// One RK4 step of the HH equations, inputs/outputs in ms and mV.
///
/// Terms: PH-14-011
pub fn hh_step(state: HhState, params: &HhParams, i_ext: f64, dt_ms: f64) -> HhState {
    let add = |s: HhState, d: [f64; 4], k: f64| HhState {
        v: s.v + k * d[0],
        m: s.m + k * d[1],
        h: s.h + k * d[2],
        n: s.n + k * d[3],
    };
    let k1 = hh_derivatives(&state, params, i_ext);
    let k2 = hh_derivatives(&add(state, k1, 0.5 * dt_ms), params, i_ext);
    let k3 = hh_derivatives(&add(state, k2, 0.5 * dt_ms), params, i_ext);
    let k4 = hh_derivatives(&add(state, k3, dt_ms), params, i_ext);
    HhState {
        v: state.v + dt_ms / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        m: state.m + dt_ms / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
        h: state.h + dt_ms / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
        n: state.n + dt_ms / 6.0 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]),
    }
}

/// Resting state of the HH equations: V = 0 and gates at their steady values.
///
/// Terms: PH-14-011
pub fn hh_resting_state(params: &HhParams) -> HhState {
    let (am, bm, ah, bh, an, bn) = hh_rates(0.0);
    let _ = params;
    HhState {
        v: 0.0,
        m: am / (am + bm),
        h: ah / (ah + bh),
        n: an / (an + bn),
    }
}

/// Boltzmann open probability of a voltage-gated channel: 1 / (1 + exp(-z F (V - V_h)/(RT))).
///
/// Terms: PH-14-012
pub fn boltzmann_open(
    v: Voltage,
    v_half: Voltage,
    apparent_charge: f64,
    temperature: Temperature,
) -> f64 {
    let x = apparent_charge * FARADAY * (v.value() - v_half.value())
        / (GAS_CONSTANT * temperature.value());
    1.0 / (1.0 + (-x).exp())
}

/// Analytic two-state gate relaxation P(t) = P_inf + (P0 - P_inf) e^(-t/tau).
///
/// Terms: PH-14-012
pub fn gate_relaxation(p0: f64, p_inf: f64, tau: Time, t: Time) -> f64 {
    p_inf + (p0 - p_inf) * (-t.value() / tau.value()).exp()
}

/// Rate constants (alpha, beta) in s^-1 of a two-state gate with steady value `p_inf` and
/// time constant `tau`.
///
/// Terms: PH-14-012
pub fn two_state_rates(p_inf: f64, tau: Time) -> (f64, f64) {
    (p_inf / tau.value(), (1.0 - p_inf) / tau.value())
}

// ---------------------------------------------------------------------------
// Vesicle transport, endocytosis and exocytosis (PH-14-043..045)
// ---------------------------------------------------------------------------

/// Stokes–Einstein diffusion coefficient D = k_B T / (6 π η r), m^2 s^-1.
///
/// `viscosity` is η in Pa s; `temperature` in K.
///
/// Terms: PH-14-043
pub fn stokes_einstein_diffusion(
    radius: Length,
    viscosity: f64,
    temperature: Temperature,
    k_b: f64,
) -> f64 {
    k_b * temperature.value() / (6.0 * PI * viscosity * radius.value())
}

/// Average active run length ℓ = v / k_off, m (`k_off` in s^-1).
///
/// Terms: PH-14-043
pub fn mean_run_length(speed: Velocity, k_off: f64) -> Length {
    Length::new(speed.value() / k_off)
}

/// Mean three-dimensional mean squared displacement <x^2> = 6 D t, m^2.
///
/// Terms: PH-14-043
pub fn msd_3d(diffusion: f64, t: Time) -> f64 {
    6.0 * diffusion * t.value()
}

/// Helfrich bending energy of a sphere, E_b = 8 π κ, J.
///
/// Terms: PH-14-044
pub fn sphere_bending_energy(kappa: Energy) -> Energy {
    Energy::new(8.0 * PI * kappa.value())
}

/// Membrane tension energy of a sphere, E_t = σ 4 π R^2, J.
///
/// Terms: PH-14-044
pub fn tension_energy(tension: SurfaceTension, radius: Length) -> Energy {
    let area = Area::new(4.0 * PI * radius.value() * radius.value());
    tension * area
}

/// Bending energy factor E_b / κ of a triangulated unit sphere using discrete cotangent
/// curvature. Returns E_b / κ (dimensionless solid-angle factor, 8π for the continuum sphere).
///
/// Terms: PH-14-044
pub fn mesh_sphere_bending_factor(subdivisions: usize) -> f64 {
    let t = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let mut verts: Vec<[f64; 3]> = vec![
        [-1.0, t, 0.0],
        [1.0, t, 0.0],
        [-1.0, -t, 0.0],
        [1.0, -t, 0.0],
        [0.0, -1.0, t],
        [0.0, 1.0, t],
        [0.0, -1.0, -t],
        [0.0, 1.0, -t],
        [t, 0.0, -1.0],
        [t, 0.0, 1.0],
        [-t, 0.0, -1.0],
        [-t, 0.0, 1.0],
    ];
    let normalize = |v: [f64; 3]| {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    };
    for v in &mut verts {
        *v = normalize(*v);
    }
    let mut faces: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdivisions {
        let mut cache = std::collections::BTreeMap::new();
        let mut next = Vec::with_capacity(faces.len() * 4);
        for f in &faces {
            let edge = |a: usize,
                        b: usize,
                        verts: &mut Vec<[f64; 3]>,
                        cache: &mut std::collections::BTreeMap<(usize, usize), usize>|
             -> usize {
                let key = if a < b { (a, b) } else { (b, a) };
                if let Some(&idx) = cache.get(&key) {
                    idx
                } else {
                    let va = verts[a];
                    let vb = verts[b];
                    let m = normalize([va[0] + vb[0], va[1] + vb[1], va[2] + vb[2]]);
                    let idx = verts.len();
                    verts.push(m);
                    cache.insert(key, idx);
                    idx
                }
            };
            let ab = edge(f[0], f[1], &mut verts, &mut cache);
            let bc = edge(f[1], f[2], &mut verts, &mut cache);
            let ca = edge(f[2], f[0], &mut verts, &mut cache);
            next.push([f[0], ab, ca]);
            next.push([f[1], bc, ab]);
            next.push([f[2], ca, bc]);
            next.push([ab, bc, ca]);
        }
        faces = next;
    }
    let n = verts.len();
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let norm = |a: [f64; 3]| dot(a, a).sqrt();
    // Vertex area and cotangent weights.
    let mut area = vec![0.0_f64; n];
    let mut laplacian = vec![[0.0_f64; 3]; n];
    for f in &faces {
        let [a, b, c] = *f;
        let ab = sub(verts[b], verts[a]);
        let ac = sub(verts[c], verts[a]);
        let tri_area = 0.5 * norm(cross(ab, ac));
        area[a] += tri_area / 3.0;
        area[b] += tri_area / 3.0;
        area[c] += tri_area / 3.0;
        let mut add_cot = |i: usize, j: usize, k: usize| {
            // Angle at k opposite edge (i,j).
            let ki = sub(verts[i], verts[k]);
            let kj = sub(verts[j], verts[k]);
            let sin_k = norm(cross(ki, kj));
            if sin_k > 1.0e-15 {
                let cot = dot(ki, kj) / sin_k;
                // Vector Laplacian contribution: w (x_j - x_i), w = cot.
                let d = sub(verts[j], verts[i]);
                for x in 0..3 {
                    laplacian[i][x] += cot * d[x];
                    laplacian[j][x] -= cot * d[x];
                }
            }
        };
        add_cot(a, b, c);
        add_cot(b, c, a);
        add_cot(c, a, b);
    }
    let mut total = 0.0;
    for i in 0..n {
        let l = laplacian[i];
        // L_i = Σ cot (x_j - x_i) = 2 A_i Δx_i, so A_i |Δx_i|^2 = |L_i|^2 / (4 A_i).
        // Bending energy factor E_b / κ = (1/2) Σ A_i |Δx_i|^2 = (1/8) Σ |L_i|^2 / A_i.
        total += dot(l, l) / area[i];
    }
    0.125 * total
}

/// Hill release probability p(c) = c^n / (K^n + c^n) for exocytosis (dimensionless).
///
/// Terms: PH-14-045
pub fn hill_release(
    calcium: MolarConcentration,
    half_saturation: MolarConcentration,
    hill_n: f64,
) -> f64 {
    if calcium.value() <= 0.0 {
        return 0.0;
    }
    let r = (calcium.value() / half_saturation.value()).powf(hill_n);
    r / (1.0 + r)
}

/// Steady open probability of a two-state Markov vesicle (fusion k_f, recovery k_r), s^-1.
///
/// Terms: PH-14-045
pub fn markov_release_probability(k_f: f64, k_r: f64) -> f64 {
    k_f / (k_f + k_r)
}

// ---------------------------------------------------------------------------
// Bioelectric field (PH-14-069)
// ---------------------------------------------------------------------------

/// Potential of a point current source in a uniform conductor, V = ρ I / (4 π r), V.
///
/// Terms: PH-14-069
pub fn point_source_potential(
    resistivity: Resistivity,
    current: ElectricCurrent,
    distance: Length,
) -> Voltage {
    let r = Length::new(4.0 * PI * distance.value());
    (resistivity * current) / r
}

/// Potential of a point source and its mirror image in an insulating plane (Neumann boundary),
/// V = ρ I / (4 π) (1/r1 + 1/r2), V.
///
/// Terms: PH-14-069
pub fn mirror_source_potential(
    resistivity: Resistivity,
    current: ElectricCurrent,
    r1: Length,
    r2: Length,
) -> Voltage {
    Voltage::new(
        point_source_potential(resistivity, current, r1).value()
            + point_source_potential(resistivity, current, r2).value(),
    )
}

/// Radial current density of a point source at radius r, I / (4 π r^2), A m^-2.
///
/// Terms: PH-14-069
pub fn radial_current_density(current: ElectricCurrent, radius: Length) -> f64 {
    current.value() / (4.0 * PI * radius.value() * radius.value())
}
