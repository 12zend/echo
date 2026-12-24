//! Food physics for cooking: starch gelatinization and retrogradation, enzymatic browning,
//! dough proofing, freeze-thaw drip and chocolate polymorphism.
//!
//! Every material value (activation energy, pre-exponential factor, diffusivity, melting
//! points, rate constants) is passed in as an argument or by a named parameter struct, so the
//! tests and labs state the hypothetical values they use. Values are marked *unverified*
//! where the literature text has not been checked. Models stay phenomenological where the
//! cards mark the mechanism as unknown (AVRAMI kinetics, chocolate form transitions).
//!
//! Terms: PH-27-002, PH-27-003, PH-27-006, PH-27-008, PH-27-010, PH-27-011

#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)] // grid kernels

use core::f64::consts::PI;
use std::fmt;

use echo_core::units::{Dimensionless, Length, Pressure, Temperature, Time, Volume};

use crate::cooking::GAS_CONSTANT;

/// Error for parameters or inputs outside the range where the model applies.
///
/// Terms: PH-27-002
#[derive(Debug, Clone, PartialEq)]
pub enum FoodError {
    /// A parameter is not finite or not in its physical range.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Offending value, in SI units of the parameter.
        value: f64,
    },
    /// The model was asked for a state outside its domain of validity.
    OutOfDomain {
        /// Short description of the violated condition.
        what: &'static str,
    },
}

impl fmt::Display for FoodError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { name, value } => {
                write!(f, "invalid parameter {name} = {value}")
            }
            Self::OutOfDomain { what } => write!(f, "outside the model domain: {what}"),
        }
    }
}

impl std::error::Error for FoodError {}

fn positive(name: &'static str, value: f64) -> Result<f64, FoodError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(FoodError::InvalidParameter { name, value })
    }
}

fn non_negative(name: &'static str, value: f64) -> Result<f64, FoodError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(FoodError::InvalidParameter { name, value })
    }
}

// ---------------------------------------------------------------------------
// Starch gelatinization (PH-27-002) and retrogradation (PH-27-003)
// ---------------------------------------------------------------------------

/// Avrami conversion degree `X = 1 - exp(-k t^n)`.
///
/// Terms: PH-27-002, PH-27-003
pub fn avrami_degree(rate: f64, exponent: f64, time: Time) -> Result<Dimensionless, FoodError> {
    let k = non_negative("rate", rate)?;
    let n = positive("exponent", exponent)?;
    let t = non_negative("time", time.value())?;
    if t == 0.0 {
        return Ok(Dimensionless::new(0.0));
    }
    Ok(Dimensionless::new(1.0 - (-k * t.powf(n)).exp()))
}

/// Time at which the Avrami degree reaches one half, `t_1/2 = (ln 2 / k)^(1/n)`.
///
/// Terms: PH-27-002, PH-27-003
pub fn avrami_half_time(rate: f64, exponent: f64) -> Result<Time, FoodError> {
    let k = positive("rate", rate)?;
    let n = positive("exponent", exponent)?;
    Ok(Time::new((core::f64::consts::LN_2 / k).powf(1.0 / n)))
}

/// Right-hand side of `dX/dt = n k t^(n-1) (1 - X)`, the differential form of Avrami.
///
/// Only valid for `n >= 1` at `t = 0`.
///
/// Terms: PH-27-002, PH-27-003
pub fn avrami_rate(rate: f64, exponent: f64, time: f64, degree: f64) -> f64 {
    if time <= 0.0 {
        if exponent == 1.0 {
            rate * (1.0 - degree)
        } else {
            0.0
        }
    } else {
        exponent * rate * time.powf(exponent - 1.0) * (1.0 - degree)
    }
}

/// Integrates the Avrami ODE with classical RK4 from `X(0) = 0`.
///
/// Terms: PH-27-002, PH-27-003
pub fn integrate_avrami_ode(
    rate: f64,
    exponent: f64,
    duration: Time,
    steps: usize,
) -> Result<Dimensionless, FoodError> {
    let k = non_negative("rate", rate)?;
    let n = positive("exponent", exponent)?;
    if n < 1.0 {
        return Err(FoodError::OutOfDomain {
            what: "Avrami ODE requires n >= 1",
        });
    }
    let total = non_negative("duration", duration.value())?;
    if steps == 0 {
        return Err(FoodError::InvalidParameter {
            name: "steps",
            value: 0.0,
        });
    }
    let h = total / steps as f64;
    let mut x = 0.0_f64;
    for i in 0..steps {
        let t = i as f64 * h;
        let f = |tt: f64, xx: f64| avrami_rate(k, n, tt, xx);
        let k1 = f(t, x);
        let k2 = f(t + 0.5 * h, x + 0.5 * h * k1);
        let k3 = f(t + 0.5 * h, x + 0.5 * h * k2);
        let k4 = f(t + h, x + h * k3);
        x += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    Ok(Dimensionless::new(x))
}

/// Arrhenius rate constant `k(T) = k0 exp(-Ea / (R T))` for Avrami kinetics.
///
/// `k0` has units `s^-n` and `activation_energy` is J mol^-1.
///
/// Terms: PH-27-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AvramiKinetics {
    /// Pre-exponential factor, `s^-n`.
    pub pre_exponential: f64,
    /// Activation energy, J mol^-1.
    pub activation_energy: f64,
    /// Avrami exponent n (dimensionless).
    pub exponent: f64,
}

impl AvramiKinetics {
    /// Validates the kinetic parameters.
    ///
    /// Terms: PH-27-002
    pub fn new(
        pre_exponential: f64,
        activation_energy: f64,
        exponent: f64,
    ) -> Result<Self, FoodError> {
        let k0 = positive("pre_exponential", pre_exponential)?;
        let ea = non_negative("activation_energy", activation_energy)?;
        let n = positive("exponent", exponent)?;
        Ok(Self {
            pre_exponential: k0,
            activation_energy: ea,
            exponent: n,
        })
    }

    /// Rate constant `k(T)`, in `s^-n`.
    ///
    /// Terms: PH-27-002
    pub fn rate_at(&self, temperature: Temperature) -> Result<f64, FoodError> {
        let t = positive("temperature", temperature.value())?;
        Ok(self.pre_exponential * (-self.activation_energy / (GAS_CONSTANT * t)).exp())
    }

    /// Degree `X(T, t)` at constant temperature.
    ///
    /// Terms: PH-27-002
    pub fn degree(&self, temperature: Temperature, time: Time) -> Result<Dimensionless, FoodError> {
        avrami_degree(self.rate_at(temperature)?, self.exponent, time)
    }

    /// Half time at constant temperature.
    ///
    /// Terms: PH-27-002
    pub fn half_time(&self, temperature: Temperature) -> Result<Time, FoodError> {
        avrami_half_time(self.rate_at(temperature)?, self.exponent)
    }
}

/// Fractional water uptake of a sphere of radius `a` at constant surface concentration
/// (Crank, *The Mathematics of Diffusion*, 1975, spherical series solution):
/// `M_t / M_inf = 1 - (6/pi^2) sum_{n>=1} (1/n^2) exp(-n^2 pi^2 D t / a^2)`.
///
/// Terms: PH-27-002
pub fn sphere_uptake_series(
    diffusivity: f64,
    radius: Length,
    time: Time,
    terms: usize,
) -> Result<Dimensionless, FoodError> {
    let d = positive("diffusivity", diffusivity)?;
    let a = positive("radius", radius.value())?;
    let t = non_negative("time", time.value())?;
    if terms == 0 {
        return Err(FoodError::InvalidParameter {
            name: "terms",
            value: 0.0,
        });
    }
    let tau = d * t / (a * a);
    let mut sum = 0.0;
    for n in 1..=terms {
        let m = n as f64;
        sum += (-(m * m) * PI * PI * tau).exp() / (m * m);
    }
    let uptake = 1.0 - (6.0 / (PI * PI)) * sum;
    Ok(Dimensionless::new(uptake.clamp(0.0, 1.0)))
}

/// Numerical spherically symmetric diffusion with fixed surface concentration `1` and
/// initial interior `0`, using finite volumes and explicit time stepping.
///
/// Returns the volume-averaged concentration `M_t / M_inf`.
///
/// Terms: PH-27-002
pub fn sphere_uptake_numerical(
    diffusivity: f64,
    radius: Length,
    time: Time,
    cells: usize,
    steps: usize,
) -> Result<Dimensionless, FoodError> {
    let d = positive("diffusivity", diffusivity)?;
    let a = positive("radius", radius.value())?;
    let t = non_negative("time", time.value())?;
    if cells < 2 || steps == 0 {
        return Err(FoodError::InvalidParameter {
            name: "cells",
            value: cells as f64,
        });
    }
    let dr = a / cells as f64;
    let dt = t / steps as f64;
    let mut c = vec![0.0_f64; cells];
    let faces: Vec<f64> = (0..=cells).map(|i| i as f64 * dr).collect();
    let areas: Vec<f64> = faces.iter().map(|r| 4.0 * PI * r * r).collect();
    let volumes: Vec<f64> = (0..cells)
        .map(|i| 4.0 * PI / 3.0 * (faces[i + 1].powi(3) - faces[i].powi(3)))
        .collect();
    for _ in 0..steps {
        let mut next = c.clone();
        for i in 0..cells {
            let flux_left = if i == 0 {
                0.0
            } else {
                -d * (c[i] - c[i - 1]) / dr * areas[i]
            };
            let flux_right = if i == cells - 1 {
                // Dirichlet c = 1 at the outer surface (face cells).
                -d * (1.0 - c[i]) / (0.5 * dr) * areas[cells]
            } else {
                -d * (c[i + 1] - c[i]) / dr * areas[i + 1]
            };
            next[i] = c[i] + dt * (flux_left - flux_right) / volumes[i];
        }
        c = next;
    }
    let total: f64 = (0..cells).map(|i| c[i] * volumes[i]).sum();
    let sphere = 4.0 * PI / 3.0 * a.powi(3);
    Ok(Dimensionless::new((total / sphere).clamp(0.0, 1.0)))
}

/// Empirical temperature factor of starch retrogradation, largest at low temperature:
/// `k(T) = k_max exp(-0.5 ((T - T_opt) / sigma_T)^2)`.
///
/// The bell shape is a phenomenological stand-in for the measured low-temperature
/// maximum (card PH-27-003 §2); the values are unverified.
///
/// Terms: PH-27-003
pub fn retrograde_rate(
    temperature: Temperature,
    k_max: f64,
    t_opt: Temperature,
    sigma_t: f64,
) -> Result<f64, FoodError> {
    let km = positive("k_max", k_max)?;
    let t = positive("temperature", temperature.value())?;
    let topt = positive("t_opt", t_opt.value())?;
    let s = positive("sigma_t", sigma_t)?;
    let z = (t - topt) / s;
    Ok(km * (-0.5 * z * z).exp())
}

/// Single-stage retrogradation degree with an explicit rate constant.
///
/// Terms: PH-27-003
pub fn retrograde_degree(rate: f64, exponent: f64, time: Time) -> Result<Dimensionless, FoodError> {
    avrami_degree(rate, exponent, time)
}

/// Two-component retrogradation (amylose fast + amylopectin slow):
/// `R = w1 R1 + (1 - w1) R2`, `R_i = 1 - exp(-k_i t^n_i)`.
///
/// Terms: PH-27-003
pub fn retrograde_two_component(
    w1: f64,
    k1: f64,
    n1: f64,
    k2: f64,
    n2: f64,
    time: Time,
) -> Result<Dimensionless, FoodError> {
    if !(w1.is_finite() && (0.0..=1.0).contains(&w1)) {
        return Err(FoodError::InvalidParameter {
            name: "w1",
            value: w1,
        });
    }
    let r1 = avrami_degree(k1, n1, time)?;
    let r2 = avrami_degree(k2, n2, time)?;
    Ok(Dimensionless::new(
        (w1 * r1.value() + (1.0 - w1) * r2.value()).clamp(0.0, 1.0),
    ))
}

// ---------------------------------------------------------------------------
// Enzymatic browning (PH-27-006)
// ---------------------------------------------------------------------------

/// Michaelis-Menten saturation factor `f(C) = C / (K + C)`.
///
/// Terms: PH-27-006
pub fn michaelis_menten(substrate: f64, half_saturation: f64) -> Result<Dimensionless, FoodError> {
    let c = non_negative("substrate", substrate)?;
    let k = positive("half_saturation", half_saturation)?;
    Ok(Dimensionless::new(c / (k + c)))
}

/// Residual enzyme activity after first-order thermal inactivation, `E(t) = exp(-k_d t)`.
///
/// Terms: PH-27-006
pub fn enzyme_activity(inactivation_rate: f64, time: Time) -> Result<Dimensionless, FoodError> {
    let k = non_negative("inactivation_rate", inactivation_rate)?;
    let t = non_negative("time", time.value())?;
    Ok(Dimensionless::new((-k * t).exp()))
}

/// Parameters of the one-dimensional reaction-diffusion model of enzymatic browning.
///
/// Depth `x = 0` is the cut surface (oxygen fixed at `oxygen_surface`), `x = depth` is the
/// tissue interior (zero flux). Oxygen and substrate are in mol m^-3, rates in SI.
///
/// Terms: PH-27-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrowningParams {
    /// Oxygen diffusivity in tissue, m^2 s^-1.
    pub oxygen_diffusivity: f64,
    /// Depth of the modelled tissue slab, m.
    pub depth: Length,
    /// Oxygen concentration at the cut surface, mol m^-3.
    pub oxygen_surface: f64,
    /// Initial substrate (polyphenol) concentration, mol m^-3.
    pub substrate_initial: f64,
    /// Michaelis constant for oxygen, mol m^-3.
    pub km_oxygen: f64,
    /// Apparent enzyme rate coefficient `k_PPO E`, s^-1 (mol m^-3 substrate per s per unit f).
    pub enzyme_rate: f64,
    /// Enzyme thermal inactivation rate, s^-1.
    pub inactivation_rate: f64,
}

/// Computed profiles after a browning duration.
///
/// Terms: PH-27-006
#[derive(Debug, Clone, PartialEq)]
pub struct BrowningProfile {
    /// Cell-centre depths, m.
    pub depth: Vec<f64>,
    /// Oxygen concentration at each cell, mol m^-3.
    pub oxygen: Vec<f64>,
    /// Substrate concentration at each cell, mol m^-3.
    pub substrate: Vec<f64>,
    /// Browning degree `B = 1 - P / P_0` at each cell (0 to 1).
    pub browning: Vec<f64>,
    /// Cumulative oxygen consumed per unit area, mol m^-2.
    pub oxygen_consumed: f64,
    /// Cumulative oxygen entering through the cut surface per unit area, mol m^-2.
    pub surface_uptake: f64,
}

/// Integrates the one-dimensional reaction-diffusion system for enzymatic browning:
/// `dC_O/dt = D d2C_O/dx2 - r`, `dC_P/dt = -r`, `dB/dt = r / P_0`, `r = k_PPO E(t) C_P f(C_O)`.
///
/// Explicit finite differences with no-flux at the interior end and a fixed oxygen
/// concentration at the cut surface. Fails when the time step would violate stability.
///
/// Terms: PH-27-006
pub fn integrate_browning(
    params: &BrowningParams,
    duration: Time,
    steps: usize,
) -> Result<BrowningProfile, FoodError> {
    let _d = positive("oxygen_diffusivity", params.oxygen_diffusivity)?;
    let _depth = positive("depth", params.depth.value())?;
    let _o_surf = positive("oxygen_surface", params.oxygen_surface)?;
    let _p0 = positive("substrate_initial", params.substrate_initial)?;
    let _km = positive("km_oxygen", params.km_oxygen)?;
    let _k_rate = non_negative("enzyme_rate", params.enzyme_rate)?;
    let _k_inact = non_negative("inactivation_rate", params.inactivation_rate)?;
    let total = non_negative("duration", duration.value())?;
    if steps == 0 {
        return Err(FoodError::InvalidParameter {
            name: "steps",
            value: 0.0,
        });
    }
    let snapshots = vec![total];
    let mut history = browning_history(params, Time::new(total), steps, &snapshots)?;
    Ok(history
        .pop()
        .ok_or(FoodError::OutOfDomain {
            what: "no snapshots",
        })?
        .1)
}

/// Runs the browning solver once and returns profiles at the requested times (seconds, sorted,
/// each between 0 and `duration`).
///
/// Terms: PH-27-006
pub fn browning_history(
    params: &BrowningParams,
    duration: Time,
    steps: usize,
    snapshot_times: &[f64],
) -> Result<Vec<(f64, BrowningProfile)>, FoodError> {
    let d = positive("oxygen_diffusivity", params.oxygen_diffusivity)?;
    let depth = positive("depth", params.depth.value())?;
    let o_surf = positive("oxygen_surface", params.oxygen_surface)?;
    let p0 = positive("substrate_initial", params.substrate_initial)?;
    let km = positive("km_oxygen", params.km_oxygen)?;
    let k_rate = non_negative("enzyme_rate", params.enzyme_rate)?;
    let k_inact = non_negative("inactivation_rate", params.inactivation_rate)?;
    let total = non_negative("duration", duration.value())?;
    if steps == 0 {
        return Err(FoodError::InvalidParameter {
            name: "steps",
            value: 0.0,
        });
    }
    for &t in snapshot_times {
        if !(t.is_finite() && (0.0..=total * (1.0 + 1e-12)).contains(&t)) {
            return Err(FoodError::InvalidParameter {
                name: "snapshot_time",
                value: t,
            });
        }
    }
    let cells = 48usize;
    let dx = depth / cells as f64;
    let dt = total / steps as f64;
    if d * dt / (dx * dx) > 0.45 {
        return Err(FoodError::OutOfDomain {
            what: "explicit diffusion step is unstable (D dt / dx^2 > 0.45)",
        });
    }
    let mut oxygen = vec![0.0_f64; cells];
    let mut substrate = vec![p0; cells];
    let mut browning = vec![0.0_f64; cells];
    let mut consumed = 0.0_f64;
    let mut uptake = 0.0_f64;
    let mut next_snapshot = 0usize;
    let mut sorted: Vec<(usize, f64)> = snapshot_times
        .iter()
        .enumerate()
        .map(|(i, &t)| (i, t))
        .collect();
    sorted.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut results: Vec<Option<(f64, BrowningProfile)>> = vec![None; snapshot_times.len()];
    let depth_centres: Vec<f64> = (0..cells).map(|i| (i as f64 + 0.5) * dx).collect();
    let snapshot = |oxygen: &[f64],
                    substrate: &[f64],
                    browning: &[f64],
                    consumed: f64,
                    uptake: f64|
     -> BrowningProfile {
        BrowningProfile {
            depth: depth_centres.clone(),
            oxygen: oxygen.to_vec(),
            substrate: substrate.to_vec(),
            browning: browning.to_vec(),
            oxygen_consumed: consumed,
            surface_uptake: uptake,
        }
    };
    let push_due = |results: &mut Vec<Option<(f64, BrowningProfile)>>,
                    sorted: &[(usize, f64)],
                    next: &mut usize,
                    time_now: f64,
                    oxygen: &[f64],
                    substrate: &[f64],
                    browning: &[f64],
                    consumed: f64,
                    uptake: f64| {
        while *next < sorted.len() && sorted[*next].1 <= time_now * (1.0 + 1e-12) + 1e-12 {
            let (orig, t) = sorted[*next];
            results[orig] = Some((t, snapshot(oxygen, substrate, browning, consumed, uptake)));
            *next += 1;
        }
    };
    while next_snapshot < sorted.len() && sorted[next_snapshot].1 <= 1e-12 {
        let (orig, t) = sorted[next_snapshot];
        results[orig] = Some((
            t,
            snapshot(&oxygen, &substrate, &browning, consumed, uptake),
        ));
        next_snapshot += 1;
    }
    for step in 0..steps {
        let t_mid = (step as f64 + 0.5) * dt;
        let activity = (-k_inact * t_mid).exp();
        let mut next_o = oxygen.clone();
        let mut next_p = substrate.clone();
        for i in 0..cells {
            let flux_left = if i == 0 {
                d * (o_surf - oxygen[0]) / (0.5 * dx)
            } else {
                d * (oxygen[i - 1] - oxygen[i]) / dx
            };
            let flux_right = if i == cells - 1 {
                0.0
            } else {
                d * (oxygen[i] - oxygen[i + 1]) / dx
            };
            // No more oxygen can react in a step than the cell holds and receives.
            let supply = oxygen[i] / dt + (flux_left - flux_right) / dx;
            let f = oxygen[i] / (km + oxygen[i]);
            let r = (k_rate * activity * substrate[i] * f)
                .min(supply)
                .min(substrate[i] / dt);
            consumed += r * dx * dt;
            next_o[i] = dt * (supply - r);
            next_p[i] = (substrate[i] - dt * r).max(0.0);
            browning[i] = (1.0 - next_p[i] / p0).clamp(0.0, 1.0);
        }
        uptake += d * (o_surf - oxygen[0]) / (0.5 * dx) * dt;
        oxygen = next_o;
        substrate = next_p;
        let t_end = (step + 1) as f64 * dt;
        let t_end_clamped = t_end.min(total);
        push_due(
            &mut results,
            &sorted,
            &mut next_snapshot,
            t_end_clamped,
            &oxygen,
            &substrate,
            &browning,
            consumed,
            uptake,
        );
    }
    let out = results
        .into_iter()
        .map(|r| {
            r.ok_or(FoodError::OutOfDomain {
                what: "snapshot not reached",
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Dough proofing (PH-27-008)
// ---------------------------------------------------------------------------

/// Ideal-gas volume `V = n R T / p`.
///
/// Terms: PH-27-008
pub fn ideal_gas_volume(
    moles: f64,
    temperature: Temperature,
    pressure: Pressure,
) -> Result<Volume, FoodError> {
    let n = non_negative("moles", moles)?;
    let t = positive("temperature", temperature.value())?;
    let p = positive("pressure", pressure.value())?;
    Ok(Volume::new(n * GAS_CONSTANT * t / p))
}

/// Laplace pressure of a bubble bounded by a double interface (dough film), `ΔP = 4 γ / r`.
///
/// Terms: PH-27-008
pub fn laplace_pressure_double_interface(
    surface_tension: f64,
    radius: Length,
) -> Result<Pressure, FoodError> {
    let gamma = positive("surface_tension", surface_tension)?;
    let r = positive("radius", radius.value())?;
    Ok(Pressure::new(4.0 * gamma / r))
}

/// Radius of a gas bubble holding `moles` of gas at `temperature` against `external_pressure`
/// with double-interface surface tension `surface_tension`, solving
/// `(p_ext + 4γ/r) (4/3 π r^3) = n R T`.
///
/// Terms: PH-27-008
pub fn bubble_radius(
    moles: f64,
    temperature: Temperature,
    external_pressure: Pressure,
    surface_tension: f64,
) -> Result<Length, FoodError> {
    let n = non_negative("moles", moles)?;
    let t = positive("temperature", temperature.value())?;
    let p = positive("external_pressure", external_pressure.value())?;
    let gamma = non_negative("surface_tension", surface_tension)?;
    let rhs = n * GAS_CONSTANT * t;
    if rhs == 0.0 {
        return Ok(Length::new(0.0));
    }
    // Bracket: f(r) = p (4/3π r^3) + 4γ/r (4/3π r^3) - nRT = p (4/3π r^3) + (16/3)π γ r^2 - nRT.
    let vol_factor = 4.0 / 3.0 * PI;
    let f = |r: f64| p * vol_factor * r.powi(3) + 4.0 * gamma * vol_factor * r * r - rhs;
    let mut hi = (rhs / p / vol_factor).cbrt().max(1e-12);
    while f(hi) < 0.0 {
        hi *= 2.0;
        if hi > 1e9 {
            return Err(FoodError::OutOfDomain {
                what: "bubble radius bracket",
            });
        }
    }
    let mut lo = 0.0_f64;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-15 * hi.max(1.0) {
            break;
        }
    }
    Ok(Length::new(0.5 * (lo + hi)))
}

/// Proofing state of a lump of dough with gas generation and CO2 dissolution.
///
/// Terms: PH-27-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoughProof {
    /// Initial dough volume, m^3.
    pub dough_volume: Volume,
    /// Initial gas volume fraction of the dough, 0 to 1.
    pub initial_gas_fraction: f64,
    /// Initial gas amount, mol.
    pub initial_gas_moles: f64,
    /// CO2 generation rate, mol s^-1.
    pub gas_rate: f64,
    /// Fraction of generated gas dissolved in the dough (Henry's law aggregate), 0 to 1.
    pub dissolved_fraction: f64,
    /// Number of gas bubbles in the modelled dough volume.
    pub bubble_count: f64,
    /// Temperature, K.
    pub temperature: Temperature,
    /// Ambient pressure, Pa.
    pub pressure: Pressure,
    /// Surface tension of the dough film, N m^-1.
    pub surface_tension: f64,
}

/// State of dough proofing at a time.
///
/// Terms: PH-27-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProofState {
    /// Total gas amount (free + dissolved), mol.
    pub total_moles: f64,
    /// Gas amount in bubbles, mol.
    pub free_moles: f64,
    /// Dissolved gas amount, mol.
    pub dissolved_moles: f64,
    /// Bubble gas volume, m^3.
    pub gas_volume: Volume,
    /// Gas volume fraction of the dough, dimensionless.
    pub gas_fraction: f64,
    /// Mean bubble radius for `bubble_count` bubbles, m.
    pub bubble_radius: Length,
}

impl DoughProof {
    /// Advances the proofing state to `time` with constant generation and temperature.
    ///
    /// Terms: PH-27-008
    pub fn state_at(&self, time: Time) -> Result<ProofState, FoodError> {
        let t = non_negative("time", time.value())?;
        let rate = non_negative("gas_rate", self.gas_rate)?;
        let frac = self.dissolved_fraction;
        if !(frac.is_finite() && (0.0..=1.0).contains(&frac)) {
            return Err(FoodError::InvalidParameter {
                name: "dissolved_fraction",
                value: frac,
            });
        }
        positive("initial_gas_fraction", self.initial_gas_fraction)?;
        let v_dough = positive("dough_volume", self.dough_volume.value())?;
        let p = positive("pressure", self.pressure.value())?;
        let temperature = Temperature::new(positive("temperature", self.temperature.value())?);
        let total = self.initial_gas_moles + rate * t;
        let dissolved = frac * total;
        let free = total - dissolved;
        let bubbles = positive("bubble_count", self.bubble_count)?;
        let radius = bubble_radius(
            free / bubbles,
            temperature,
            Pressure::new(p),
            self.surface_tension,
        )?;
        let gas_volume = Volume::new(bubbles * 4.0 / 3.0 * PI * radius.value().powi(3));
        let initial_free = (1.0 - frac) * self.initial_gas_moles;
        let v_bread = v_dough - self.initial_gas_fraction * v_dough
            + ideal_gas_volume(initial_free, temperature, Pressure::new(p))?.value();
        let gas_fraction = gas_volume.value() / (v_bread + gas_volume.value());
        Ok(ProofState {
            total_moles: total,
            free_moles: free,
            dissolved_moles: dissolved,
            gas_volume,
            gas_fraction,
            bubble_radius: radius,
        })
    }
}

// ---------------------------------------------------------------------------
// Freeze-thaw drip (PH-27-010)
// ---------------------------------------------------------------------------

/// Shape of a freezing body for the Plank coefficients.
///
/// Terms: PH-27-010
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlankShape {
    /// Infinite slab cooled from both faces.
    Slab,
    /// Infinite cylinder cooled from the side.
    Cylinder,
    /// Sphere.
    Sphere,
}

impl PlankShape {
    /// Plank geometric coefficients `(P, R)` (classic values, unverified against Plank 1913).
    ///
    /// Terms: PH-27-010
    pub fn coefficients(self) -> (f64, f64) {
        match self {
            Self::Slab => (0.5, 0.125),
            Self::Cylinder => (0.25, 0.0625),
            Self::Sphere => (1.0 / 6.0, 1.0 / 24.0),
        }
    }
}

/// Ice mass fraction of a food as a function of temperature:
/// `f_ice = (1 - f_bound) * clamp((T_f - T) / (T_f - T_end), 0, 1)`.
///
/// Terms: PH-27-010
pub fn ice_mass_fraction(
    temperature: Temperature,
    freezing_temperature: Temperature,
    fully_frozen_temperature: Temperature,
    bound_water_fraction: f64,
) -> Result<Dimensionless, FoodError> {
    let t = temperature.value();
    let tf = positive("freezing_temperature", freezing_temperature.value())?;
    let te = positive("fully_frozen_temperature", fully_frozen_temperature.value())?;
    if !t.is_finite() || te >= tf {
        return Err(FoodError::InvalidParameter {
            name: "fully_frozen_temperature",
            value: te,
        });
    }
    if !(bound_water_fraction.is_finite() && (0.0..=1.0).contains(&bound_water_fraction)) {
        return Err(FoodError::InvalidParameter {
            name: "bound_water_fraction",
            value: bound_water_fraction,
        });
    }
    let f = ((tf - t) / (tf - te)).clamp(0.0, 1.0);
    Ok(Dimensionless::new((1.0 - bound_water_fraction) * f))
}

/// Plank freezing time `t_f = (rho_f w L_f / (T_f - T_a)) (P d / h + R d^2 / k)`.
///
/// `rho_f` kg m^-3, `water_fraction` dimensionless, `latent_heat` J kg^-1,
/// `thickness` m, `h` W m^-2 K^-1, `k` W m^-1 K^-1.
///
/// Terms: PH-27-010
#[allow(clippy::too_many_arguments)]
pub fn plank_freezing_time(
    density: f64,
    water_fraction: f64,
    latent_heat: f64,
    freezing_temperature: Temperature,
    ambient_temperature: Temperature,
    thickness: Length,
    heat_transfer: f64,
    conductivity: f64,
    shape: PlankShape,
) -> Result<Time, FoodError> {
    let rho = positive("density", density)?;
    let w = positive("water_fraction", water_fraction)?;
    let lf = positive("latent_heat", latent_heat)?;
    let tf = positive("freezing_temperature", freezing_temperature.value())?;
    let ta = positive("ambient_temperature", ambient_temperature.value())?;
    let d = positive("thickness", thickness.value())?;
    let h = positive("heat_transfer", heat_transfer)?;
    let k = positive("conductivity", conductivity)?;
    if ta >= tf {
        return Err(FoodError::InvalidParameter {
            name: "ambient_temperature",
            value: ta,
        });
    }
    let (p, r) = shape.coefficients();
    let t = rho * w * lf / (tf - ta) * (p * d / h + r * d * d / k);
    Ok(Time::new(t))
}

/// Cell damage fraction from an accumulated damage integral, `D = 1 - exp(-integral)`.
///
/// Terms: PH-27-010
pub fn cell_damage(damage_integral: f64) -> Result<Dimensionless, FoodError> {
    let x = non_negative("damage_integral", damage_integral)?;
    Ok(Dimensionless::new(1.0 - (-x).exp()))
}

/// Integrates the Arrhenius damage rate `k_d(T) = k0 exp(-Ea/(R T))` over a temperature
/// history `(time_s, temperature_K)` using the trapezoidal rule (piecewise linear `T(t)`).
///
/// Terms: PH-27-010
pub fn integrate_cell_damage(
    pre_exponential: f64,
    activation_energy: f64,
    history: &[(f64, f64)],
) -> Result<Dimensionless, FoodError> {
    let k0 = non_negative("pre_exponential", pre_exponential)?;
    let ea = non_negative("activation_energy", activation_energy)?;
    if history.len() < 2 {
        return Err(FoodError::OutOfDomain {
            what: "temperature history needs at least two samples",
        });
    }
    let rate = |t_k: f64| -> Result<f64, FoodError> {
        let t = positive("temperature", t_k)?;
        Ok(k0 * (-ea / (GAS_CONSTANT * t)).exp())
    };
    let mut integral = 0.0;
    for w in history.windows(2) {
        let (t0, temp0) = w[0];
        let (t1, temp1) = w[1];
        if t1 < t0 {
            return Err(FoodError::OutOfDomain {
                what: "time must be non-decreasing",
            });
        }
        // Simpson in the midpoint temperature for a linear ramp.
        let tm = 0.5 * (temp0 + temp1);
        let avg = (rate(temp0)? + 4.0 * rate(tm)? + rate(temp1)?) / 6.0;
        integral += avg * (t1 - t0);
    }
    cell_damage(integral)
}

/// Numerical 1D enthalpy solution of a slab freezing from both faces (Dirichlet `T_a` at both
/// surfaces, initial `T = T_f`, negligible sensible heat). Returns the time when all latent
/// heat is removed.
///
/// Used to check the quasi-steady Plank formula against a different numerical method.
///
/// Terms: PH-27-010
pub fn freeze_slab_numerical(
    density: f64,
    water_fraction: f64,
    latent_heat: f64,
    freezing_temperature: Temperature,
    ambient_temperature: Temperature,
    thickness: Length,
    conductivity: f64,
    cells: usize,
    time_step: Time,
) -> Result<Time, FoodError> {
    let rho = positive("density", density)?;
    let w = positive("water_fraction", water_fraction)?;
    let lf = positive("latent_heat", latent_heat)?;
    let tf = positive("freezing_temperature", freezing_temperature.value())?;
    let ta = positive("ambient_temperature", ambient_temperature.value())?;
    let d = positive("thickness", thickness.value())?;
    let k = positive("conductivity", conductivity)?;
    let dt = positive("time_step", time_step.value())?;
    if cells < 4 {
        return Err(FoodError::InvalidParameter {
            name: "cells",
            value: cells as f64,
        });
    }
    if ta >= tf {
        return Err(FoodError::InvalidParameter {
            name: "ambient_temperature",
            value: ta,
        });
    }
    let latent_vol = rho * w * lf; // J m^-3
    // Specific heat of ice; sensible heat is kept small by the small temperature gap, but is
    // still included so that the energy bookkeeping is complete.
    let c_solid = 2100.0_f64;
    let dx = d / cells as f64;
    let alpha = k / (rho * c_solid);
    if alpha * dt / (dx * dx) > 0.3 {
        return Err(FoodError::OutOfDomain {
            what: "freezing step too large for stability",
        });
    }
    // Cell enthalpy: H < 0 solid below T_f; 0 <= H <= latent_vol at T_f; H > latent liquid.
    let mut h = vec![latent_vol; cells]; // liquid at the freezing point
    let temperature_of = |hv: f64| -> f64 {
        if hv < 0.0 {
            tf + hv / (rho * c_solid)
        } else {
            tf // two-phase or just thawed: the slab starts at the freezing point
        }
    };
    let max_steps = 2_000_000usize;
    for step in 0..max_steps {
        let mut next = h.clone();
        for i in 0..cells {
            let t_left = if i == 0 { ta } else { temperature_of(h[i - 1]) };
            let t_here = temperature_of(h[i]);
            let t_right = if i == cells - 1 {
                ta
            } else {
                temperature_of(h[i + 1])
            };
            // The cold faces lie half a cell from the outer cell centres.
            let gap = |boundary: bool| if boundary { 0.5 * dx } else { dx };
            let flux_left = -k * (t_here - t_left) / gap(i == 0);
            let flux_right = -k * (t_right - t_here) / gap(i == cells - 1);
            next[i] = h[i] + dt * (flux_left - flux_right) / dx;
        }
        h = next;
        if h.iter().all(|&v| v <= 0.0) {
            // Latent heat is gone; back off by one step for a first-order estimate of completion.
            return Ok(Time::new((step + 1) as f64 * dt));
        }
    }
    Err(FoodError::OutOfDomain {
        what: "freezing did not complete within the step limit",
    })
}

// ---------------------------------------------------------------------------
// Chocolate polymorphism (PH-27-011)
// ---------------------------------------------------------------------------

/// Number of cocoa-butter polymorphic forms (I to VI).
///
/// Terms: PH-27-011
pub const CHOCOLATE_FORMS: usize = 6;

/// Melting temperatures of forms I..VI in K (Wille & Lutton 1966, values unverified).
///
/// Terms: PH-27-011
pub const CHOCOLATE_MELTING_TEMPERATURES: [f64; CHOCOLATE_FORMS] =
    [290.15, 294.15, 298.65, 300.65, 306.65, 309.65];

/// State of the six crystal forms plus the liquid phase; all fractions sum to one.
///
/// Terms: PH-27-011
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChocolateState {
    /// Liquid fraction.
    pub liquid: f64,
    /// Mass fractions of forms I..VI.
    pub forms: [f64; CHOCOLATE_FORMS],
}

impl ChocolateState {
    /// Fully liquid chocolate.
    ///
    /// Terms: PH-27-011
    pub fn liquid() -> Self {
        Self {
            liquid: 1.0,
            forms: [0.0; CHOCOLATE_FORMS],
        }
    }

    /// Sum of all fractions (should be 1).
    ///
    /// Terms: PH-27-011
    pub fn total(&self) -> f64 {
        self.liquid + self.forms.iter().sum::<f64>()
    }

    /// Fraction of stable Form V.
    ///
    /// Terms: PH-27-011
    pub fn form_v(&self) -> f64 {
        self.forms[4]
    }
}

/// Phenomenological kinetic constants of the chocolate form model.
///
/// The rates are deliberately simple and marked unverified: the card notes that the rates
/// are not established in the literature.
///
/// Terms: PH-27-011
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChocolateKinetics {
    /// Crystallisation rate scale, s^-1.
    pub crystal_rate: f64,
    /// Melting rate scale at 10 K above a form's melting point, s^-1.
    pub melt_rate: f64,
    /// Form-to-form solid transition rate at 20 K below the upper form's melting point, s^-1.
    pub transition_rate: f64,
    /// Width of the nucleation window, K.
    pub window_width: f64,
}

impl Default for ChocolateKinetics {
    fn default() -> Self {
        Self {
            crystal_rate: 5.0e-4,
            melt_rate: 2.0e-3,
            transition_rate: 1.0e-5,
            window_width: 4.0,
        }
    }
}

fn nucleation_window(form: usize, temperature: f64) -> f64 {
    // Nucleation temperatures (K) of the forms in the laboratory tempering model.
    const T_NUC: [f64; CHOCOLATE_FORMS] = [288.15, 291.15, 296.15, 299.15, 303.15, 294.15];
    let z = (temperature - T_NUC[form]) / 3.0;
    (-0.5 * z * z).exp()
}

/// Integrates one time step of the chocolate form kinetics at temperature `temperature`.
///
/// Liquid crystallises into the forms (weighted by nucleation windows below each melting
/// point), forms melt above their melting point, and solid forms convert to the next more
/// stable form with a small rate. The fractions are renormalised to one.
///
/// Terms: PH-27-011
pub fn chocolate_step(
    state: &ChocolateState,
    temperature: Temperature,
    dt: Time,
    kinetics: &ChocolateKinetics,
) -> Result<ChocolateState, FoodError> {
    let t = positive("temperature", temperature.value())?;
    let h = positive("dt", dt.value())?;
    let cr = positive("crystal_rate", kinetics.crystal_rate)?;
    let mr = positive("melt_rate", kinetics.melt_rate)?;
    let tr = non_negative("transition_rate", kinetics.transition_rate)?;
    positive("window_width", kinetics.window_width)?;

    let mut next = *state;
    // Solid -> liquid melting above each form's melting point.
    let mut melted = 0.0;
    for i in 0..CHOCOLATE_FORMS {
        let excess = (t - CHOCOLATE_MELTING_TEMPERATURES[i]).max(0.0);
        if excess > 0.0 {
            let rate = mr * (excess / 10.0).powi(2);
            let amount = state.forms[i] * (1.0 - (-rate * h).exp());
            next.forms[i] -= amount;
            melted += amount;
        }
    }
    next.liquid += melted;
    // Liquid -> forms (only where T < T_m and inside the nucleation window).
    let liquid_available = next.liquid;
    let mut weights = [0.0_f64; CHOCOLATE_FORMS];
    let mut wsum = 0.0;
    for i in 0..CHOCOLATE_FORMS {
        if t < CHOCOLATE_MELTING_TEMPERATURES[i] {
            let w = nucleation_window(i, t);
            weights[i] = w;
            wsum += w;
        }
    }
    if wsum > 0.0 && liquid_available > 0.0 {
        let total_rate = cr * liquid_available;
        let fraction = 1.0 - (-total_rate * h).exp();
        let amount = liquid_available * fraction;
        for i in 0..CHOCOLATE_FORMS {
            let share = amount * weights[i] / wsum;
            next.forms[i] += share;
        }
        next.liquid -= amount;
    }
    // Solid -> next more stable form (slow transition), chain I -> II -> ... -> VI.
    let mut gained = [0.0_f64; CHOCOLATE_FORMS];
    for i in 0..CHOCOLATE_FORMS - 1 {
        let rate = tr
            * (-(CHOCOLATE_MELTING_TEMPERATURES[i + 1] - t) / 20.0)
                .exp()
                .min(1.0);
        let moved = state.forms[i] * (1.0 - (-rate * h).exp());
        next.forms[i] -= moved;
        gained[i + 1] += moved;
    }
    for i in 0..CHOCOLATE_FORMS {
        next.forms[i] += gained[i];
    }
    // Renormalise to one.
    let total = next.total();
    if !(total.is_finite() && total > 0.0) {
        return Err(FoodError::OutOfDomain {
            what: "chocolate fraction total",
        });
    }
    next.liquid /= total;
    for f in &mut next.forms {
        *f /= total;
    }
    Ok(next)
}

/// Runs `schedule` of `(temperature_K, duration_s)` blocks and returns the state and history.
///
/// Terms: PH-27-011
pub fn run_chocolate_schedule(
    schedule: &[(f64, f64)],
    kinetics: &ChocolateKinetics,
    dt: Time,
) -> Result<(ChocolateState, Vec<(f64, [f64; CHOCOLATE_FORMS + 1])>), FoodError> {
    let h = positive("dt", dt.value())?;
    if schedule.is_empty() {
        return Err(FoodError::OutOfDomain {
            what: "empty temperature schedule",
        });
    }
    let mut state = ChocolateState::liquid();
    let mut history = Vec::new();
    let mut elapsed = 0.0_f64;
    history.push((
        elapsed,
        [
            state.liquid,
            state.forms[0],
            state.forms[1],
            state.forms[2],
            state.forms[3],
            state.forms[4],
            state.forms[5],
        ],
    ));
    for &(temp_k, duration) in schedule {
        let d = non_negative("duration", duration)?;
        let steps = ((d / h).ceil() as usize).max(1);
        let step_dt = Time::new(d / steps as f64);
        for _ in 0..steps {
            state = chocolate_step(&state, Temperature::new(temp_k), step_dt, kinetics)?;
            elapsed += step_dt.value();
            if history.len() < 4000 {
                history.push((
                    elapsed,
                    [
                        state.liquid,
                        state.forms[0],
                        state.forms[1],
                        state.forms[2],
                        state.forms[3],
                        state.forms[4],
                        state.forms[5],
                    ],
                ));
            }
        }
    }
    Ok((state, history))
}
