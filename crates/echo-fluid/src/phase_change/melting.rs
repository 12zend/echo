//! Melting and solidification: the one-dimensional Stefan problem, the enthalpy
//! method and the Gibbs-Thomson melting-point shift.
//!
//! The Stefan similarity solution uses the transcendental equation
//! `lambda exp(lambda^2) erf(lambda) = Ste / sqrt(pi)` and the front position
//! `s(t) = 2 lambda sqrt(alpha t)` (one-phase, semi-infinite). The numerical
//! solver advances the volumetric enthalpy `H` with explicit finite volumes; the
//! temperature and liquid fraction are derived from `H` at every step.
//!
//! Terms: PH-05-021, PH-05-022

use echo_core::units::{Density, Length, Temperature, Time};
use typenum::consts::{N1, Z0};

use super::{
    PhaseError, SpecificEnergy, SpecificHeat, SurfaceTension, ThermalConductivity, finite,
    non_negative, positive,
};

/// Inverse length (curvature), m^-1.
///
/// Terms: PH-05-022
pub type Curvature<T = f64> =
    echo_core::units::Quantity<echo_core::units::Dim<N1, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Error function, max relative error about 1.2e-7 (Numerical Recipes `erfcc`).
fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * poly.exp();
    let e = 1.0 - erfc;
    if x < 0.0 { -e } else { e }
}

/// Stefan similarity parameter `lambda` for a Stefan number `Ste`.
///
/// Solves `lambda exp(lambda^2) erf(lambda) = Ste / sqrt(pi)` by bisection.
/// Small-Ste asymptotic: `lambda ~ sqrt(Ste/2) (1 - Ste/6)`.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for a non-positive or non-finite Stefan number.
///
/// Terms: PH-05-021, PH-05-022
pub fn stefan_lambda(ste_number: f64) -> Result<f64, PhaseError> {
    let ste = positive("Stefan number", ste_number)?;
    let target = ste / std::f64::consts::PI.sqrt();
    let f = |x: f64| x * (x * x).exp() * erf(x);
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    let mut expansions = 0;
    while f(hi) < target {
        lo = hi;
        hi *= 2.0;
        expansions += 1;
        if expansions > 30 || hi > 20.0 {
            return Err(PhaseError::NoSolution {
                quantity: "Stefan similarity parameter",
            });
        }
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1.0e-14 {
            break;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// One-phase Stefan front position `s = 2 lambda sqrt(alpha t)`, m.
///
/// `alpha` is the thermal diffusivity `k / (rho c)` of the conducting phase, m² s^-1.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive inputs.
///
/// Terms: PH-05-021, PH-05-022
pub fn stefan_front_position(alpha: f64, time: Time, lambda: f64) -> Result<Length, PhaseError> {
    let a = positive("thermal diffusivity", alpha)?;
    let t = positive("time", time.value())?;
    let l = positive("Stefan lambda", lambda)?;
    Ok(Length::new(2.0 * l * (a * t).sqrt()))
}

/// Gibbs-Thomson melting-point depression `Delta T = Gamma kappa`, K.
///
/// `Gamma = gamma_sl T_m / (rho_s L_f)` (K m) and `kappa` is the sum of principal
/// curvatures (2/R for a sphere). A convex solid (kappa > 0) melts below T_m.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive material properties or negative curvature.
///
/// Terms: PH-05-022
pub fn gibbs_thomson_depression(
    curvature: Curvature,
    gamma_sl: SurfaceTension,
    melting_temperature: Temperature,
    solid_density: Density,
    latent_heat: SpecificEnergy,
) -> Result<Temperature, PhaseError> {
    let kappa = non_negative("interface curvature", curvature.value())?;
    let gamma = positive("solid-liquid interface energy", gamma_sl.value())?;
    let tm = positive("melting temperature", melting_temperature.value())?;
    let rho = positive("solid density", solid_density.value())?;
    let l = positive("latent heat", latent_heat.value())?;
    Ok(Temperature::new(gamma * tm / (rho * l) * kappa))
}

/// Material data for the one-dimensional enthalpy solver.
///
/// One density and one conductivity are used (the volume change on melting is
/// neglected, as in `echo-thermo`'s enthalpy method). `specific_heat` is the
/// heat capacity of the conducting phase.
///
/// Terms: PH-05-021, PH-05-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnthalpyMaterial {
    /// Density, kg m^-3.
    ///
    /// Terms: PH-05-021
    pub density: Density,
    /// Specific heat capacity, J kg^-1 K^-1.
    ///
    /// Terms: PH-05-021
    pub specific_heat: SpecificHeat,
    /// Latent heat, J kg^-1.
    ///
    /// Terms: PH-05-021
    pub latent_heat: SpecificEnergy,
    /// Thermal conductivity, W m^-1 K^-1.
    ///
    /// Terms: PH-05-021
    pub conductivity: ThermalConductivity,
    /// Melting temperature, K.
    ///
    /// Terms: PH-05-021
    pub melting_temperature: Temperature,
}

impl EnthalpyMaterial {
    /// Thermal diffusivity `k / (rho c)`, m² s^-1.
    ///
    /// Terms: PH-05-021
    pub fn thermal_diffusivity(&self) -> Result<f64, PhaseError> {
        let rho = positive("density", self.density.value())?;
        let cp = positive("specific heat", self.specific_heat.value())?;
        let k = positive("thermal conductivity", self.conductivity.value())?;
        Ok(k / (rho * cp))
    }

    /// Temperature and liquid fraction from volumetric enthalpy `h_vol` (J m^-3).
    ///
    /// Reference: `h_vol = 0` is solid at the melting temperature.
    ///
    /// Terms: PH-05-021, PH-05-022
    pub fn state_from_enthalpy(&self, h_vol: f64) -> Result<(Temperature, f64), PhaseError> {
        if !h_vol.is_finite() {
            return Err(PhaseError::OutOfRange {
                quantity: "volumetric enthalpy",
                bound: "finite",
            });
        }
        let rho = positive("density", self.density.value())?;
        let cp = positive("specific heat", self.specific_heat.value())?;
        let l = positive("latent heat", self.latent_heat.value())?;
        let tm = finite("melting temperature", self.melting_temperature.value())?;
        let latent_vol = rho * l;
        if h_vol <= 0.0 {
            Ok((Temperature::new(tm + h_vol / (rho * cp)), 0.0))
        } else if h_vol < latent_vol {
            Ok((Temperature::new(tm), h_vol / latent_vol))
        } else {
            Ok((
                Temperature::new(tm + (h_vol - latent_vol) / (rho * cp)),
                1.0,
            ))
        }
    }
}

/// Result of a one-dimensional enthalpy melting or freezing run.
///
/// Terms: PH-05-021, PH-05-022
#[derive(Debug, Clone, PartialEq)]
pub struct StefanRun {
    /// Sample times, s.
    ///
    /// Terms: PH-05-021
    pub times: Vec<f64>,
    /// Front positions at the sample times, m (solidified length for freezing).
    ///
    /// Terms: PH-05-021, PH-05-022
    pub fronts: Vec<f64>,
    /// Final temperature field, K.
    ///
    /// Terms: PH-05-021
    pub final_temperature: Vec<f64>,
    /// Final liquid fraction field.
    ///
    /// Terms: PH-05-021
    pub final_liquid_fraction: Vec<f64>,
    /// Number of time steps taken.
    ///
    /// Terms: PH-05-021
    pub steps: usize,
}

/// Explicit one-dimensional enthalpy solver on `[0, length]` with a wall at `x = 0`.
///
/// The wall is held at `wall_temperature`; the far end is insulated. Initial
/// temperature is uniform `initial_temperature`. For melting the initial state is
/// solid at `T_m` (or below); for freezing it is liquid at `T_m` (or above).
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for invalid grid, time or material values.
///
/// Terms: PH-05-021, PH-05-022
pub fn solve_stefan_1d(
    material: &EnthalpyMaterial,
    initial_temperature: Temperature,
    wall_temperature: Temperature,
    length: Length,
    cells: usize,
    duration: Time,
) -> Result<StefanRun, PhaseError> {
    if cells < 2 {
        return Err(PhaseError::OutOfRange {
            quantity: "cells",
            bound: ">= 2",
        });
    }
    let l_len = positive("domain length", length.value())?;
    let total = positive("duration", duration.value())?;
    let rho = positive("density", material.density.value())?;
    let cp = positive("specific heat", material.specific_heat.value())?;
    let l_f = positive("latent heat", material.latent_heat.value())?;
    let k = positive("thermal conductivity", material.conductivity.value())?;
    let tm = finite("melting temperature", material.melting_temperature.value())?;
    let t_init = finite("initial temperature", initial_temperature.value())?;
    let t_wall = finite("wall temperature", wall_temperature.value())?;
    if (t_wall - tm) * (t_init - tm) < 0.0 {
        return Err(PhaseError::OutOfRange {
            quantity: "initial and wall temperatures",
            bound: "on the same side of T_m",
        });
    }
    let alpha = k / (rho * cp);
    let dx = l_len / cells as f64;
    let dt_max = 0.25 * dx * dx / alpha;
    let steps = ((total / dt_max).ceil() as usize).max(1);
    let dt = total / steps as f64;

    let latent_vol = rho * l_f;
    let mut h = vec![0.0_f64; cells];
    let starts_liquid = t_init > tm || (t_init == tm && t_wall <= tm);
    let init_h = if starts_liquid {
        latent_vol + rho * cp * (t_init - tm)
    } else {
        rho * cp * (t_init - tm)
    };
    h.fill(init_h);

    let sample_every = (steps / 100).max(1);
    let mut times = Vec::new();
    let mut fronts = Vec::new();
    let mut t = vec![0.0_f64; cells];
    let mut f = vec![0.0_f64; cells];

    let update_temp = |h: &[f64], t: &mut [f64], f: &mut [f64]| -> Result<(), PhaseError> {
        for i in 0..cells {
            let (ti, fi) = material.state_from_enthalpy(h[i])?;
            t[i] = ti.value();
            f[i] = fi;
        }
        Ok(())
    };
    let front_of = |f: &[f64]| -> f64 {
        let liquid: f64 = f.iter().sum::<f64>() * dx;
        if t_wall >= tm { liquid } else { l_len - liquid }
    };

    update_temp(&h, &mut t, &mut f)?;
    times.push(0.0);
    fronts.push(front_of(&f));

    let mut next_h = vec![0.0_f64; cells];
    for step in 1..=steps {
        for i in 0..cells {
            let flux_left = if i == 0 {
                k * (t_wall - t[0]) / (0.5 * dx)
            } else {
                k * (t[i - 1] - t[i]) / dx
            };
            let flux_right = if i + 1 == cells {
                0.0
            } else {
                k * (t[i + 1] - t[i]) / dx
            };
            next_h[i] = h[i] + dt * (flux_left + flux_right) / dx;
        }
        h.copy_from_slice(&next_h);
        update_temp(&h, &mut t, &mut f)?;
        if step % sample_every == 0 || step == steps {
            times.push(step as f64 * dt);
            fronts.push(front_of(&f));
        }
    }

    Ok(StefanRun {
        times,
        fronts,
        final_temperature: t,
        final_liquid_fraction: f,
        steps,
    })
}
