//! Thermal equilibration, entropy, reversible and irreversible ideal-gas processes,
//! and the Helmholtz free energy of an ideal monatomic gas.
//!
//! Two bodies with constant heat capacities `C_A`, `C_B` joined by a conductance `K` obey
//!
//! ```text
//! C_A dT_A/dt = -K (T_A - T_B),   C_B dT_B/dt = K (T_A - T_B)
//! dS_total/dt = C_A (dT_A/dt)/T_A + C_B (dT_B/dt)/T_B = K (T_A - T_B)^2 / (T_A T_B) >= 0
//! ```
//!
//! The reversible adiabatic path of an ideal gas is integrated by RK4 from
//! `dp/dV = -gamma p / V`; the closed form `p V^gamma = const` and the energy balance are
//! checked independently in the lab.
//!
//! Terms: PH-06-010, PH-06-011, PH-06-012, PH-06-013, PH-06-014

use core::f64::consts::PI;
use echo_core::units::{
    AmountOfSubstance, Dim, Energy, Pressure, Quantity, Temperature, Time, Volume,
};
use typenum::consts::{N1, N2, P1, P2, Z0};

use super::{Entropy, EquilibriumError, HeatCapacity, ThermalConductance, finite, positive};
use crate::kinetic::{AVOGADRO, BOLTZMANN, GAS_CONSTANT};

/// Planck constant, J s (SI 2019 exact definition value, BIPM SI Brochure 9th ed.).
///
/// Terms: PH-06-012
pub const PLANCK: f64 = 6.626_070_15e-34;

/// Molar mass, kg mol^-1.
///
/// Terms: PH-06-012
pub type MolarMass<T = f64> = Quantity<Dim<Z0, P1, Z0, Z0, Z0, N1, Z0>, T>;

/// Molar energy, J mol^-1.
///
/// Terms: PH-06-012, PH-06-014
pub type MolarEnergy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, N1, Z0>, T>;

/// One sample of the two-body heat-exchange integration.
///
/// Terms: PH-06-010, PH-06-011, PH-06-013
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExchangeSample {
    /// Time since the start.
    pub time: Time,
    /// Temperature of body A.
    pub temperature_a: Temperature,
    /// Temperature of body B.
    pub temperature_b: Temperature,
    /// Entropy change of the two bodies relative to the initial state, J/K.
    pub entropy_change: Entropy,
    /// Integral of the entropy production rate from the start, J/K.
    pub entropy_production: Entropy,
}

fn check_two_body(
    t_a: Temperature,
    t_b: Temperature,
    c_a: HeatCapacity,
    c_b: HeatCapacity,
    conductance: ThermalConductance,
) -> Result<(f64, f64, f64, f64, f64), EquilibriumError> {
    let ta = positive(t_a.value(), "temperature A")?;
    let tb = positive(t_b.value(), "temperature B")?;
    let ca = positive(c_a.value(), "heat capacity A")?;
    let cb = positive(c_b.value(), "heat capacity B")?;
    let k = positive(conductance.value(), "thermal conductance")?;
    Ok((ta, tb, ca, cb, k))
}

/// Final common temperature of two bodies reaching thermal equilibrium, K.
///
/// `T_eq = (C_A T_A + C_B T_B) / (C_A + C_B)`.
///
/// Terms: PH-06-010
pub fn equilibrium_temperature(
    t_a: Temperature,
    t_b: Temperature,
    c_a: HeatCapacity,
    c_b: HeatCapacity,
) -> Result<Temperature, EquilibriumError> {
    let (ta, tb, ca, cb, _) = check_two_body(t_a, t_b, c_a, c_b, ThermalConductance::new(1.0))?;
    Ok(Temperature::new((ca * ta + cb * tb) / (ca + cb)))
}

/// Analytic temperature difference `T_A(t) - T_B(t)`, K.
///
/// Terms: PH-06-010, PH-06-013
pub fn temperature_difference(
    t_a: Temperature,
    t_b: Temperature,
    c_a: HeatCapacity,
    c_b: HeatCapacity,
    conductance: ThermalConductance,
    time: Time,
) -> Result<f64, EquilibriumError> {
    let (ta, tb, ca, cb, k) = check_two_body(t_a, t_b, c_a, c_b, conductance)?;
    let t = positive(time.value(), "time")?;
    let rate = k * (1.0 / ca + 1.0 / cb);
    Ok((ta - tb) * (-rate * t).exp())
}

/// Analytic total entropy change of the two bodies from the initial state, J/K.
///
/// `Delta S = C_A ln(T_eq / T_A0) + C_B ln(T_eq / T_B0)`.
///
/// Terms: PH-06-011, PH-06-013
pub fn entropy_change_to_equilibrium(
    t_a: Temperature,
    t_b: Temperature,
    c_a: HeatCapacity,
    c_b: HeatCapacity,
) -> Result<Entropy, EquilibriumError> {
    let (ta, tb, ca, cb, _) = check_two_body(t_a, t_b, c_a, c_b, ThermalConductance::new(1.0))?;
    let teq = (ca * ta + cb * tb) / (ca + cb);
    Ok(Entropy::new(ca * (teq / ta).ln() + cb * (teq / tb).ln()))
}

/// Integrates the two-body exchange with fourth-order Runge-Kutta, returning `steps + 1`
/// samples. The entropy production `K (T_A - T_B)^2 / (T_A T_B)` is integrated alongside
/// the temperatures.
///
/// Terms: PH-06-010, PH-06-011, PH-06-013
pub fn simulate_exchange(
    t_a: Temperature,
    t_b: Temperature,
    c_a: HeatCapacity,
    c_b: HeatCapacity,
    conductance: ThermalConductance,
    dt: Time,
    steps: usize,
) -> Result<Vec<ExchangeSample>, EquilibriumError> {
    let (ta0, tb0, ca, cb, k) = check_two_body(t_a, t_b, c_a, c_b, conductance)?;
    let h = positive(dt.value(), "time step")?;
    let mut ta = ta0;
    let mut tb = tb0;
    let mut production = 0.0;
    let entropy = |a: f64, b: f64| ca * (a / ta0).ln() + cb * (b / tb0).ln();
    let rates = |a: f64, b: f64| -> Result<(f64, f64, f64), EquilibriumError> {
        if !(a > 0.0 && b > 0.0) {
            return Err(EquilibriumError::OutOfRange {
                quantity: "temperature during exchange",
                bound: "positive",
            });
        }
        let flux = k * (a - b);
        Ok((-flux / ca, flux / cb, k * (a - b) * (a - b) / (a * b)))
    };
    let mut out = Vec::with_capacity(steps + 1);
    out.push(ExchangeSample {
        time: Time::new(0.0),
        temperature_a: Temperature::new(ta),
        temperature_b: Temperature::new(tb),
        entropy_change: Entropy::new(0.0),
        entropy_production: Entropy::new(0.0),
    });
    for step in 1..=steps {
        let (k1a, k1b, k1s) = rates(ta, tb)?;
        let (k2a, k2b, k2s) = rates(ta + 0.5 * h * k1a, tb + 0.5 * h * k1b)?;
        let (k3a, k3b, k3s) = rates(ta + 0.5 * h * k2a, tb + 0.5 * h * k2b)?;
        let (k4a, k4b, k4s) = rates(ta + h * k3a, tb + h * k3b)?;
        ta += h * (k1a + 2.0 * k2a + 2.0 * k3a + k4a) / 6.0;
        tb += h * (k1b + 2.0 * k2b + 2.0 * k3b + k4b) / 6.0;
        production += h * (k1s + 2.0 * k2s + 2.0 * k3s + k4s) / 6.0;
        out.push(ExchangeSample {
            time: Time::new(step as f64 * h),
            temperature_a: Temperature::new(ta),
            temperature_b: Temperature::new(tb),
            entropy_change: Entropy::new(entropy(ta, tb)),
            entropy_production: Entropy::new(production),
        });
    }
    Ok(out)
}

/// Helmholtz free energy of an ideal monatomic gas, J.
///
/// `F = -N k_B T [ln(V / (N lambda_th^3)) + 1]` with `lambda_th = h / sqrt(2 pi m k_B T)`
/// (Sackur–Tetrode form; Gibbs 1876–1878 / Planck).
///
/// Terms: PH-06-012
pub fn ideal_monatomic_free_energy(
    temperature: Temperature,
    volume: Volume,
    moles: AmountOfSubstance,
    molar_mass: MolarMass,
) -> Result<Energy, EquilibriumError> {
    let t = positive(temperature.value(), "temperature")?;
    let v = positive(volume.value(), "volume")?;
    let n_mol = positive(moles.value(), "amount of substance")?;
    let mass_mol = positive(molar_mass.value(), "molar mass")?;
    let particles = n_mol * AVOGADRO;
    let mass = mass_mol / AVOGADRO;
    let thermal = PLANCK / (2.0 * PI * mass * BOLTZMANN * t).sqrt();
    let density_term = v / (particles * thermal * thermal * thermal);
    if !density_term.is_finite() || density_term <= 0.0 {
        return Err(EquilibriumError::OutOfRange {
            quantity: "ideal-gas Helmholtz free energy",
            bound: "finite positive V / (N lambda_th^3)",
        });
    }
    Ok(Energy::new(
        -particles * BOLTZMANN * t * (density_term.ln() + 1.0),
    ))
}

/// Internal energy of an ideal monatomic gas, J.
///
/// Terms: PH-06-012
pub fn ideal_monatomic_internal_energy(
    temperature: Temperature,
    moles: AmountOfSubstance,
) -> Result<Energy, EquilibriumError> {
    let t = positive(temperature.value(), "temperature")?;
    let n = positive(moles.value(), "amount of substance")?;
    Ok(Energy::new(1.5 * n * AVOGADRO * BOLTZMANN * t))
}

/// Sackur–Tetrode entropy of an ideal monatomic gas, J/K.
///
/// Terms: PH-06-012
pub fn ideal_monatomic_entropy(
    temperature: Temperature,
    volume: Volume,
    moles: AmountOfSubstance,
    molar_mass: MolarMass,
) -> Result<Entropy, EquilibriumError> {
    let t = positive(temperature.value(), "temperature")?;
    let v = positive(volume.value(), "volume")?;
    let n_mol = positive(moles.value(), "amount of substance")?;
    let mass_mol = positive(molar_mass.value(), "molar mass")?;
    let particles = n_mol * AVOGADRO;
    let mass = mass_mol / AVOGADRO;
    let thermal = PLANCK / (2.0 * PI * mass * BOLTZMANN * t).sqrt();
    let density_term = v / (particles * thermal * thermal * thermal);
    if !density_term.is_finite() || density_term <= 0.0 {
        return Err(EquilibriumError::OutOfRange {
            quantity: "ideal-gas entropy",
            bound: "finite positive V / (N lambda_th^3)",
        });
    }
    Ok(Entropy::new(
        particles * BOLTZMANN * (density_term.ln() + 2.5),
    ))
}

/// One point of a reversible adiabatic path of one mole of ideal gas.
///
/// Terms: PH-06-014
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdiabaticPoint {
    /// Volume, m^3 (one mole basis).
    pub volume: Volume,
    /// Pressure, Pa.
    pub pressure: Pressure,
    /// Temperature, K (one mole basis).
    pub temperature: Temperature,
}

/// Reversible adiabatic path of one mole of ideal gas, integrated with RK4 along
/// `d ln p / d ln V = -gamma`.
///
/// Terms: PH-06-014
#[derive(Debug, Clone, PartialEq)]
pub struct AdiabaticPath {
    /// Sampled states from `v1` to `v2`.
    pub points: Vec<AdiabaticPoint>,
    /// Work done by the gas per mole, J/mol (positive in expansion).
    pub work_per_mole: MolarEnergy,
}

/// Integrates the reversible adiabatic path of one mole of ideal gas by RK4.
///
/// Terms: PH-06-014
pub fn ideal_gas_adiabatic_path(
    p1: Pressure,
    v1: Volume,
    v2: Volume,
    gamma: f64,
    steps: usize,
) -> Result<AdiabaticPath, EquilibriumError> {
    let p0 = positive(p1.value(), "initial pressure")?;
    let volume1 = positive(v1.value(), "initial volume")?;
    let volume2 = positive(v2.value(), "final volume")?;
    let g = finite(gamma, "heat capacity ratio")?;
    if g <= 1.0 {
        return Err(EquilibriumError::OutOfRange {
            quantity: "heat capacity ratio gamma",
            bound: "> 1",
        });
    }
    if steps == 0 {
        return Err(EquilibriumError::Invalid { quantity: "steps" });
    }
    let ln_v1 = volume1.ln();
    let ln_v2 = volume2.ln();
    let d_ln_v = (ln_v2 - ln_v1) / steps as f64;
    let mut ln_v = ln_v1;
    let mut p = p0;
    let mut points = Vec::with_capacity(steps + 1);
    points.push(AdiabaticPoint {
        volume: Volume::new(volume1),
        pressure: Pressure::new(p),
        temperature: Temperature::new(p0 * volume1 / GAS_CONSTANT),
    });
    // State (p, W): dp/dt = -gamma p and dW/dt = p V with t = ln V.
    // Let q = p V, then dq/dt = (1 - gamma) q and dW/dt = q.
    let mut q = p0 * volume1;
    let mut work = 0.0;
    let decay = 1.0 - g;
    for _ in 0..steps {
        let q1 = decay * q;
        let w1 = q;
        let q2 = decay * (q + 0.5 * d_ln_v * q1);
        let w2 = q + 0.5 * d_ln_v * q1;
        let q3 = decay * (q + 0.5 * d_ln_v * q2);
        let w3 = q + 0.5 * d_ln_v * q2;
        let q4 = decay * (q + d_ln_v * q3);
        let w4 = q + d_ln_v * q3;
        q += d_ln_v * (q1 + 2.0 * q2 + 2.0 * q3 + q4) / 6.0;
        work += d_ln_v * (w1 + 2.0 * w2 + 2.0 * w3 + w4) / 6.0;
        ln_v += d_ln_v;
        let volume = ln_v.exp();
        p = q / volume;
        points.push(AdiabaticPoint {
            volume: Volume::new(volume),
            pressure: Pressure::new(p),
            temperature: Temperature::new(p * volume / GAS_CONSTANT),
        });
    }
    Ok(AdiabaticPath {
        points,
        work_per_mole: MolarEnergy::new(work),
    })
}

/// Carnot efficiency `1 - T_cold / T_hot`.
///
/// Terms: PH-06-014
pub fn carnot_efficiency(t_hot: Temperature, t_cold: Temperature) -> Result<f64, EquilibriumError> {
    let th = positive(t_hot.value(), "hot temperature")?;
    let tc = positive(t_cold.value(), "cold temperature")?;
    if tc >= th {
        return Err(EquilibriumError::OutOfRange {
            quantity: "Carnot temperatures",
            bound: "0 < T_cold < T_hot",
        });
    }
    Ok(1.0 - tc / th)
}

/// Reversible adiabatic temperature and pressure relations used for checks, K and Pa.
///
/// Returns `(p2, T2)` for one mole of ideal gas.
///
/// Terms: PH-06-014
pub fn adiabatic_end_state(
    p1: Pressure,
    v1: Volume,
    v2: Volume,
    gamma: f64,
) -> Result<(Pressure, Temperature), EquilibriumError> {
    let p = positive(p1.value(), "initial pressure")?;
    let a = positive(v1.value(), "initial volume")?;
    let b = positive(v2.value(), "final volume")?;
    let g = finite(gamma, "heat capacity ratio")?;
    if g <= 1.0 {
        return Err(EquilibriumError::OutOfRange {
            quantity: "heat capacity ratio gamma",
            bound: "> 1",
        });
    }
    let p2 = p * (a / b).powf(g);
    let t2 = p2 * b / GAS_CONSTANT;
    Ok((Pressure::new(p2), Temperature::new(t2)))
}
