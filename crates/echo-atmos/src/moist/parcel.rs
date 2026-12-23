//! Lifted-parcel analysis: LCL, LFC, EL, CAPE and CIN over an environment profile.
//!
//! The parcel is lifted dry-adiabatically to its LCL and pseudo-adiabatically above it, with
//! pressure taken from the environment at the same altitude (quasi-static ascent). Buoyancy
//! uses virtual temperature:
//!
//! `B(z) = g (T_v,parcel - T_v,env) / T_v,env`.
//!
//! CAPE is the integral of positive buoyancy between LFC and EL, CIN the magnitude of the
//! negative-buoyancy integral between the surface and the LFC. Both are reported as
//! specific energy, J kg^-1.
//!
//! Terms: PH-09-007, PH-09-012, PH-09-039

use echo_core::units::{Acceleration, Dimensionless, Length, Pressure, Temperature, Velocity};

use crate::moist::thermo::{
    LiftingCondensationLevel, MoistError, MoistThermoConstants, SpecificEnergy, dry_dtdlnp,
    lifting_condensation_level, potential_temperature, require_positive, saturated_dtdlnp,
    saturation_mixing_ratio, virtual_temperature,
};

/// A level of the environment profile (altitude, pressure, temperature, vapor mixing ratio).
///
/// Terms: PH-09-012
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvironmentLevel {
    /// Altitude above the reference surface, m.
    pub altitude: Length,
    /// Pressure, Pa.
    pub pressure: Pressure,
    /// Temperature, K.
    pub temperature: Temperature,
    /// Water vapor mixing ratio, kg kg^-1.
    pub mixing_ratio: Dimensionless,
}

/// Piecewise-interpolated vertical environment profile.
///
/// Temperature and mixing ratio are linear in altitude; `ln(pressure)` is linear in
/// altitude. Levels must be sorted by strictly increasing altitude and strictly decreasing
/// pressure.
///
/// Terms: PH-09-012
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentProfile {
    levels: Vec<EnvironmentLevel>,
}

impl EnvironmentProfile {
    /// Builds a profile and validates ordering and positivity.
    ///
    /// Terms: PH-09-012
    pub fn new(levels: Vec<EnvironmentLevel>) -> Result<Self, MoistError> {
        if levels.len() < 2 {
            return Err(MoistError::InvalidProfile(
                "at least two levels are required",
            ));
        }
        for w in levels.windows(2) {
            if w[1].altitude.value() <= w[0].altitude.value() {
                return Err(MoistError::InvalidProfile(
                    "altitudes must be strictly increasing",
                ));
            }
            if w[1].pressure.value() >= w[0].pressure.value() {
                return Err(MoistError::InvalidProfile(
                    "pressures must be strictly decreasing",
                ));
            }
        }
        for level in &levels {
            if !(level.pressure.value() > 0.0 && level.pressure.value().is_finite()) {
                return Err(MoistError::InvalidProfile("pressure must be positive"));
            }
            if !(level.temperature.value() > 0.0 && level.temperature.value().is_finite()) {
                return Err(MoistError::InvalidProfile("temperature must be positive"));
            }
            let r = level.mixing_ratio.value();
            if r < 0.0 || !r.is_finite() {
                return Err(MoistError::InvalidProfile(
                    "mixing ratio must be non-negative",
                ));
            }
        }
        Ok(Self { levels })
    }

    /// Returns the levels in increasing altitude order.
    ///
    /// Terms: PH-09-012
    pub fn levels(&self) -> &[EnvironmentLevel] {
        &self.levels
    }

    /// Lowest altitude in the profile.
    ///
    /// Terms: PH-09-012
    pub fn bottom_altitude(&self) -> Length {
        self.levels[0].altitude
    }

    /// Highest altitude in the profile.
    ///
    /// Terms: PH-09-012
    pub fn top_altitude(&self) -> Length {
        self.levels[self.levels.len() - 1].altitude
    }

    fn segment(&self, altitude: Length) -> Result<(usize, f64), MoistError> {
        let z = altitude.value();
        let z0 = self.levels[0].altitude.value();
        let zt = self.levels[self.levels.len() - 1].altitude.value();
        if z < z0 || z > zt {
            return Err(MoistError::OutOfRange {
                what: "altitude in environment profile",
                value: z,
            });
        }
        for i in 0..self.levels.len() - 1 {
            let a = self.levels[i].altitude.value();
            let b = self.levels[i + 1].altitude.value();
            if z <= b {
                let frac = if b > a { (z - a) / (b - a) } else { 0.0 };
                return Ok((i, frac));
            }
        }
        Ok((self.levels.len() - 2, 1.0))
    }

    /// Local `d ln p / dz` of the profile interpolation, m^-1.
    fn dlnp_dz(&self, altitude: Length) -> Result<f64, MoistError> {
        let (i, _) = self.segment(altitude)?;
        let a = self.levels[i];
        let b = self.levels[i + 1];
        let dz = b.altitude.value() - a.altitude.value();
        Ok((b.pressure.value().ln() - a.pressure.value().ln()) / dz)
    }

    /// Temperature at an altitude, linear interpolation.
    ///
    /// Terms: PH-09-012
    pub fn temperature_at(&self, altitude: Length) -> Result<Temperature, MoistError> {
        let (i, f) = self.segment(altitude)?;
        let a = self.levels[i];
        let b = self.levels[i + 1];
        Ok(Temperature::new(
            a.temperature.value() + f * (b.temperature.value() - a.temperature.value()),
        ))
    }

    /// Pressure at an altitude, log-linear interpolation.
    ///
    /// Terms: PH-09-012
    pub fn pressure_at(&self, altitude: Length) -> Result<Pressure, MoistError> {
        let (i, f) = self.segment(altitude)?;
        let a = self.levels[i].pressure.value();
        let b = self.levels[i + 1].pressure.value();
        Ok(Pressure::new((a.ln() + f * (b.ln() - a.ln())).exp()))
    }

    /// Water vapor mixing ratio at an altitude, linear interpolation.
    ///
    /// Terms: PH-09-012
    pub fn mixing_ratio_at(&self, altitude: Length) -> Result<Dimensionless, MoistError> {
        let (i, f) = self.segment(altitude)?;
        let a = self.levels[i].mixing_ratio.value();
        let b = self.levels[i + 1].mixing_ratio.value();
        Ok(Dimensionless::new(a + f * (b - a)))
    }

    /// Altitude where the interpolated pressure equals `pressure`.
    ///
    /// Terms: PH-09-012
    pub fn altitude_at_pressure(&self, pressure: Pressure) -> Result<Length, MoistError> {
        let p = require_positive("pressure", pressure.value())?;
        let p0 = self.levels[0].pressure.value();
        let pt = self.levels[self.levels.len() - 1].pressure.value();
        if p > p0 || p < pt {
            return Err(MoistError::OutOfRange {
                what: "pressure in environment profile",
                value: p,
            });
        }
        for i in 0..self.levels.len() - 1 {
            let a = self.levels[i];
            let b = self.levels[i + 1];
            let pa = a.pressure.value();
            let pb = b.pressure.value();
            if p <= pa && p >= pb {
                let ln_pa = pa.ln();
                let ln_pb = pb.ln();
                let frac = if ln_pa > ln_pb {
                    (ln_pa - p.ln()) / (ln_pa - ln_pb)
                } else {
                    0.0
                };
                let z = a.altitude.value() + frac * (b.altitude.value() - a.altitude.value());
                return Ok(Length::new(z));
            }
        }
        Err(MoistError::OutOfRange {
            what: "pressure in environment profile",
            value: p,
        })
    }
}

/// State of the lifted parcel at one level.
///
/// Terms: PH-09-007, PH-09-012
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParcelState {
    /// Altitude, m.
    pub altitude: Length,
    /// Pressure (taken from the environment), Pa.
    pub pressure: Pressure,
    /// Temperature, K.
    pub temperature: Temperature,
    /// Vapor mixing ratio (saturated value when `saturated`), kg kg^-1.
    pub vapor_mixing_ratio: Dimensionless,
    /// Whether condensation is active.
    pub saturated: bool,
}

/// Result of lifting a parcel through an environment profile.
///
/// Terms: PH-09-007, PH-09-012
#[derive(Debug, Clone, PartialEq)]
pub struct ParcelAnalysis {
    /// Lifting condensation level state.
    pub lcl: LiftingCondensationLevel,
    /// Altitude of the LCL, if it lies within the profile.
    pub lcl_altitude: Option<Length>,
    /// Level of free convection, if any.
    pub lfc: Option<Length>,
    /// Equilibrium level (top of the positive-buoyancy layer), if any.
    pub el: Option<Length>,
    /// Convective available potential energy, J kg^-1 (non-negative).
    pub cape: SpecificEnergy,
    /// Convective inhibition magnitude, J kg^-1 (non-negative).
    pub cin: SpecificEnergy,
    /// Sampled parcel states on the integration grid.
    pub states: Vec<ParcelState>,
}

fn rk4_step<D>(deriv: D, z0: f64, z1: f64, t0: f64) -> Result<f64, MoistError>
where
    D: Fn(f64, f64) -> Result<f64, MoistError>,
{
    let h = z1 - z0;
    if h == 0.0 {
        return Ok(t0);
    }
    let k1 = deriv(z0, t0)?;
    let k2 = deriv(z0 + 0.5 * h, t0 + 0.5 * h * k1)?;
    let k3 = deriv(z0 + 0.5 * h, t0 + 0.5 * h * k2)?;
    let k4 = deriv(z1, t0 + h * k3)?;
    Ok(t0 + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
}

fn buoyancy_at(
    constants: &MoistThermoConstants,
    env: &EnvironmentProfile,
    z: f64,
    parcel_temperature: f64,
    parcel_mixing_ratio: f64,
) -> Result<f64, MoistError> {
    let altitude = Length::new(z);
    let env_t = env.temperature_at(altitude)?;
    let env_r = env.mixing_ratio_at(altitude)?;
    let t_v_parcel = virtual_temperature(
        constants,
        Temperature::new(parcel_temperature),
        Dimensionless::new(parcel_mixing_ratio),
    )?
    .value();
    let t_v_env = virtual_temperature(constants, env_t, env_r)?.value();
    let g = require_positive("gravity", constants.gravity.value())?;
    Ok(g * (t_v_parcel - t_v_env) / t_v_env)
}

fn interpolate_buoyancy(zs: &[f64], bs: &[f64], z: f64) -> f64 {
    if z <= zs[0] {
        return bs[0];
    }
    let n = zs.len();
    if z >= zs[n - 1] {
        return bs[n - 1];
    }
    for i in 0..n - 1 {
        if z <= zs[i + 1] {
            let span = zs[i + 1] - zs[i];
            if span <= 0.0 {
                return bs[i];
            }
            let f = (z - zs[i]) / span;
            return bs[i] + f * (bs[i + 1] - bs[i]);
        }
    }
    bs[n - 1]
}

/// Integrates a piecewise-linear sampled function over `[a, b]`, applying `weight`.
fn integrate_sampled<W>(zs: &[f64], bs: &[f64], a: f64, b: f64, weight: W) -> f64
where
    W: Fn(f64) -> f64,
{
    if b <= a {
        return 0.0;
    }
    let mut points: Vec<(f64, f64)> = Vec::new();
    points.push((a, weight(interpolate_buoyancy(zs, bs, a))));
    for (i, &z) in zs.iter().enumerate() {
        if z > a && z < b {
            points.push((z, weight(bs[i])));
        }
    }
    points.push((b, weight(interpolate_buoyancy(zs, bs, b))));
    let mut sum = 0.0;
    for i in 0..points.len() - 1 {
        let (za, ba) = points[i];
        let (zb, bb) = points[i + 1];
        sum += 0.5 * (ba + bb) * (zb - za);
    }
    sum
}

/// Lifts a surface parcel through an environment profile and computes LCL, LFC, EL, CAPE
/// and CIN.
///
/// The integration step `step` should be positive; halving it reduces the discretization
/// error of CAPE and CIN approximately with second order.
///
/// Terms: PH-09-007, PH-09-012, PH-09-039
pub fn analyze_parcel<F>(
    constants: &MoistThermoConstants,
    es: &F,
    env: &EnvironmentProfile,
    surface_temperature: Temperature,
    surface_mixing_ratio: Dimensionless,
    step: Length,
) -> Result<ParcelAnalysis, MoistError>
where
    F: Fn(Temperature) -> Pressure,
{
    let t0 = require_positive("surface_temperature", surface_temperature.value())?;
    let r0 = require_positive("surface_mixing_ratio", surface_mixing_ratio.value())?;
    let step_m = require_positive("step", step.value())?;
    let zb = env.bottom_altitude().value();
    let zt = env.top_altitude().value();
    let p_bottom = env.pressure_at(Length::new(zb))?.value();
    let lcl = lifting_condensation_level(
        constants,
        es,
        Temperature::new(t0),
        Pressure::new(p_bottom),
        Dimensionless::new(r0),
    )?;
    let p_lcl = lcl.pressure.value();
    let p_top = env.pressure_at(Length::new(zt))?.value();
    let z_sat = if p_lcl >= p_bottom - 1.0e-6 {
        Some(zb)
    } else if p_lcl <= p_top {
        None
    } else {
        Some(env.altitude_at_pressure(Pressure::new(p_lcl))?.value())
    };
    let lcl_altitude = z_sat.map(Length::new);

    let span = zt - zb;
    let n = ((span / step_m).ceil() as usize).max(1);
    let dz = span / n as f64;
    let mut zs = Vec::with_capacity(n + 1);
    let mut ts = Vec::with_capacity(n + 1);
    let mut states = Vec::with_capacity(n + 1);

    let mut z_cur = zb;
    let mut t_cur = t0;
    for i in 0..=n {
        let z = zb + i as f64 * dz;
        if i > 0 {
            let z_prev = z_cur;
            let z_next = z;
            let split = z_sat.filter(|&zz| zz > z_prev && zz < z_next);
            let mut t = t_cur;
            let mut a = z_prev;
            if let Some(zs_edge) = split {
                t = rk4_step(
                    |zz, tt| {
                        let slope = env.dlnp_dz(Length::new(zz))?;
                        Ok(dry_dtdlnp(constants, tt)? * slope)
                    },
                    a,
                    zs_edge,
                    t,
                )?;
                a = zs_edge;
            }
            let sat_phase = match z_sat {
                Some(zz) => a >= zz - 1.0e-9,
                None => false,
            };
            if a < z_next {
                if sat_phase {
                    t = rk4_step(
                        |zz, tt| {
                            let p = env.pressure_at(Length::new(zz))?.value();
                            let slope = env.dlnp_dz(Length::new(zz))?;
                            Ok(saturated_dtdlnp(constants, es, tt, p)? * slope)
                        },
                        a,
                        z_next,
                        t,
                    )?;
                } else {
                    t = rk4_step(
                        |zz, tt| {
                            let slope = env.dlnp_dz(Length::new(zz))?;
                            Ok(dry_dtdlnp(constants, tt)? * slope)
                        },
                        a,
                        z_next,
                        t,
                    )?;
                }
            }
            t_cur = t;
            z_cur = z_next;
        }
        let p = env.pressure_at(Length::new(z))?;
        let saturated = match z_sat {
            Some(zz) => z >= zz,
            None => false,
        };
        let r = if saturated {
            saturation_mixing_ratio(constants, es, Temperature::new(t_cur), p)?.value()
        } else {
            r0
        };
        zs.push(z);
        ts.push(t_cur);
        states.push(ParcelState {
            altitude: Length::new(z),
            pressure: p,
            temperature: Temperature::new(t_cur),
            vapor_mixing_ratio: Dimensionless::new(r),
            saturated,
        });
    }

    let mut bs = Vec::with_capacity(states.len());
    for (i, state) in states.iter().enumerate() {
        let b = buoyancy_at(
            constants,
            env,
            zs[i],
            state.temperature.value(),
            state.vapor_mixing_ratio.value(),
        )?;
        bs.push(b);
    }

    // Find LFC: first positive buoyancy at or above the LCL.
    let mut lfc = None;
    let mut lfc_b = 0.0_f64;
    if let Some(zl) = z_sat {
        let b_lcl = if (zl - zb).abs() <= 1.0e-9 {
            bs[0]
        } else {
            let p_at = env.pressure_at(Length::new(zl))?;
            let r_at = saturation_mixing_ratio(constants, es, lcl.temperature, p_at)?;
            buoyancy_at(
                constants,
                env,
                zl,
                lcl.temperature.value(),
                r_at.value().min(r0),
            )?
        };
        if b_lcl > 0.0 {
            lfc = Some(zl);
            lfc_b = b_lcl;
        } else {
            let mut prev_z = zl;
            let mut prev_b = b_lcl;
            for (i, &z) in zs.iter().enumerate() {
                if z <= zl + 1.0e-12 {
                    continue;
                }
                let b = bs[i];
                if b > 0.0 && prev_b <= 0.0 {
                    let denom = b - prev_b;
                    let zc = if denom > 0.0 {
                        prev_z + (z - prev_z) * (-prev_b) / denom
                    } else {
                        z
                    };
                    lfc = Some(zc);
                    lfc_b = 0.0;
                    break;
                }
                prev_z = z;
                prev_b = b;
            }
        }
    }

    let (el, cape, cin) = match lfc {
        None => {
            let neg = integrate_sampled(&zs, &bs, zb, zt, |b| b.min(0.0));
            (None, 0.0, -neg)
        }
        Some(zlfc) => {
            let mut prev_z = zlfc;
            let mut prev_b = if lfc_b > 0.0 {
                lfc_b
            } else {
                interpolate_buoyancy(&zs, &bs, zlfc)
            };
            let mut el_z = zt;
            let mut found_el = false;
            for (i, &z) in zs.iter().enumerate() {
                if z <= zlfc + 1.0e-12 {
                    continue;
                }
                let b = bs[i];
                if b <= 0.0 {
                    let denom = prev_b - b;
                    let zc = if denom > 0.0 {
                        prev_z + (z - prev_z) * prev_b / denom
                    } else {
                        z
                    };
                    el_z = zc;
                    found_el = true;
                    break;
                }
                prev_z = z;
                prev_b = b;
            }
            if !found_el {
                // Check whether buoyancy at the top is positive; if so, EL is the top.
                el_z = zt;
            }
            let cape = integrate_sampled(&zs, &bs, zlfc, el_z, |b| b.max(0.0));
            let cin = -integrate_sampled(&zs, &bs, zb, zlfc, |b| b.min(0.0));
            (Some(el_z), cape, cin)
        }
    };

    Ok(ParcelAnalysis {
        lcl,
        lcl_altitude,
        lfc: lfc.map(Length::new),
        el: el.map(Length::new),
        cape: SpecificEnergy::new(cape),
        cin: SpecificEnergy::new(cin.max(0.0)),
        states,
    })
}

/// Dry adiabatic parcel temperature at a new pressure (potential temperature conserved).
///
/// Terms: PH-09-039
pub fn dry_parcel_temperature(
    constants: &MoistThermoConstants,
    temperature: Temperature,
    pressure_from: Pressure,
    pressure_to: Pressure,
) -> Result<Temperature, MoistError> {
    let theta = potential_temperature(constants, temperature, pressure_from)?;
    crate::moist::thermo::temperature_from_potential_temperature(constants, theta, pressure_to)
}

/// Vertical velocity scale from a specific energy: `w = sqrt(2 E)`.
///
/// Convenience for turning CAPE into an updraft speed estimate.
///
/// Terms: PH-09-012
pub fn updraft_speed_from_energy(energy: SpecificEnergy) -> Result<Velocity, MoistError> {
    let e = energy.value();
    if !e.is_finite() || e < 0.0 {
        return Err(MoistError::OutOfRange {
            what: "specific energy",
            value: e,
        });
    }
    Ok(Velocity::new((2.0 * e).sqrt()))
}

/// Acceleration due to buoyancy at a pressure state, exposed for tests and diagnostics.
///
/// Terms: PH-09-012
pub fn parcel_buoyancy(
    constants: &MoistThermoConstants,
    parcel_temperature: Temperature,
    parcel_mixing_ratio: Dimensionless,
    environment_temperature: Temperature,
    environment_mixing_ratio: Dimensionless,
) -> Result<Acceleration, MoistError> {
    let tp = virtual_temperature(constants, parcel_temperature, parcel_mixing_ratio)?;
    let te = virtual_temperature(constants, environment_temperature, environment_mixing_ratio)?;
    crate::moist::thermo::buoyancy_acceleration(constants.gravity, tp, te)
}
