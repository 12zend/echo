//! One-dimensional ideal/resistive MHD.
//!
//! A 7-component conservative state `[rho, rho ux, rho uy, rho uz, E, B_y, B_z]`
//! with constant `B_x` (so `div B = 0` holds identically). The fast magnetosonic
//! speed and the Alfvén speed follow the standard MHD characteristic speeds.
//! Two integrators are provided: a second-order central scheme for smooth waves
//! and a Rusanov finite-volume scheme for the Brio–Wu shock tube.
//!
//! References: Brio & Wu, J. Comput. Phys. 75 (1988) 400; Goedbloed & Poedts,
//! *Principles of Magnetohydrodynamics* (2004); Dedner et al. (2002). Editions
//! and pages unverified.
//!
//! Terms: PH-21-007

use echo_core::units::{Density, Frequency, InverseLength, Length, Pressure, Time, Velocity};

use super::{ElectricalConductivity, MhdError};
use crate::plasma::MagneticFluxDensity;
use crate::plasma::constants::MU_0;

/// Primitive MHD state at one cell (SI units).
///
/// Terms: PH-21-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MhdState {
    /// Mass density (kg m^-3).
    pub rho: f64,
    /// Velocity x component (m s^-1).
    pub ux: f64,
    /// Velocity y component (m s^-1).
    pub uy: f64,
    /// Velocity z component (m s^-1).
    pub uz: f64,
    /// Gas pressure (Pa).
    pub pressure: f64,
    /// Magnetic flux density y component (T).
    pub by: f64,
    /// Magnetic flux density z component (T).
    pub bz: f64,
}

impl MhdState {
    /// Uniform resting state with `B_x`, `B_y`, `p` and density `rho`.
    ///
    /// Terms: PH-21-007
    pub fn new(rho: f64, pressure: f64, by: f64, bz: f64) -> Self {
        Self {
            rho,
            ux: 0.0,
            uy: 0.0,
            uz: 0.0,
            pressure,
            by,
            bz,
        }
    }
}

fn finite_positive(value: f64, what: &'static str) -> Result<f64, MhdError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MhdError::InvalidInput(what))
    }
}

fn finite_nonnegative(value: f64, what: &'static str) -> Result<f64, MhdError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(MhdError::InvalidInput(what))
    }
}

/// Alfvén speed `v_A = |B| / sqrt(mu_0 rho)`.
///
/// Terms: PH-21-007
pub fn alfven_speed(field: MagneticFluxDensity, density: Density) -> Result<Velocity, MhdError> {
    let b = finite_nonnegative(field.value(), "magnetic field")?;
    let rho = finite_positive(density.value(), "density")?;
    Ok(Velocity::new(b / (MU_0 * rho).sqrt()))
}

/// Magnetic diffusivity `eta_m = 1 / (mu_0 sigma)` in m^2 s^-1.
///
/// Terms: PH-21-007
pub fn magnetic_diffusivity(conductivity: ElectricalConductivity) -> Result<f64, MhdError> {
    let sigma = finite_positive(conductivity.value(), "conductivity")?;
    Ok(1.0 / (MU_0 * sigma))
}

/// Resistive decay rate `eta_m k^2` in s^-1 (carried as a `Frequency`).
///
/// Terms: PH-21-007
pub fn resistive_decay_rate(
    diffusivity: f64,
    wavenumber: InverseLength,
) -> Result<Frequency, MhdError> {
    let eta = finite_nonnegative(diffusivity, "magnetic diffusivity")?;
    let k = finite_nonnegative(wavenumber.value(), "wavenumber")?;
    Ok(Frequency::new(eta * k * k))
}

fn to_conserved(state: &MhdState, bx: f64, gamma: f64) -> Result<[f64; 7], MhdError> {
    let rho = finite_positive(state.rho, "density")?;
    let p = finite_nonnegative(state.pressure, "pressure")?;
    if !(state.ux.is_finite()
        && state.uy.is_finite()
        && state.uz.is_finite()
        && state.by.is_finite()
        && state.bz.is_finite()
        && bx.is_finite())
    {
        return Err(MhdError::InvalidInput("velocity or magnetic field"));
    }
    let kinetic = 0.5 * rho * (state.ux * state.ux + state.uy * state.uy + state.uz * state.uz);
    let magnetic = (bx * bx + state.by * state.by + state.bz * state.bz) / (2.0 * MU_0);
    Ok([
        rho,
        rho * state.ux,
        rho * state.uy,
        rho * state.uz,
        p / (gamma - 1.0) + kinetic + magnetic,
        state.by,
        state.bz,
    ])
}

fn to_primitive(u: &[f64; 7], bx: f64, gamma: f64) -> Result<MhdState, MhdError> {
    let rho = u[0];
    if !(rho.is_finite() && rho > 0.0) {
        return Err(MhdError::Numerical("non-positive density"));
    }
    let ux = u[1] / rho;
    let uy = u[2] / rho;
    let uz = u[3] / rho;
    let by = u[5];
    let bz = u[6];
    if !(ux.is_finite() && uy.is_finite() && uz.is_finite() && by.is_finite() && bz.is_finite()) {
        return Err(MhdError::Numerical("non-finite primitive state"));
    }
    let kinetic = 0.5 * rho * (ux * ux + uy * uy + uz * uz);
    let magnetic = (bx * bx + by * by + bz * bz) / (2.0 * MU_0);
    let pressure = (gamma - 1.0) * (u[4] - kinetic - magnetic);
    if !(pressure.is_finite() && pressure > 0.0) {
        return Err(MhdError::Numerical("non-positive pressure"));
    }
    Ok(MhdState {
        rho,
        ux,
        uy,
        uz,
        pressure,
        by,
        bz,
    })
}

fn flux(state: &MhdState, bx: f64, gamma: f64) -> [f64; 7] {
    let b2 = bx * bx + state.by * state.by + state.bz * state.bz;
    let magnetic_pressure = b2 / (2.0 * MU_0);
    let p_total = state.pressure + magnetic_pressure;
    let u_dot_b = state.ux * bx + state.uy * state.by + state.uz * state.bz;
    let energy_density = state.pressure / (gamma - 1.0)
        + 0.5 * state.rho * (state.ux * state.ux + state.uy * state.uy + state.uz * state.uz)
        + magnetic_pressure;
    [
        state.rho * state.ux,
        state.rho * state.ux * state.ux + p_total - bx * bx / MU_0,
        state.rho * state.ux * state.uy - bx * state.by / MU_0,
        state.rho * state.ux * state.uz - bx * state.bz / MU_0,
        (energy_density + p_total) * state.ux - bx * u_dot_b / MU_0,
        state.ux * state.by - bx * state.uy,
        state.ux * state.bz - bx * state.uz,
    ]
}

fn fast_speed(state: &MhdState, bx: f64, gamma: f64) -> f64 {
    let rho = state.rho.max(1e-300);
    let a2 = (gamma * state.pressure / rho).max(0.0);
    let b2 = (bx * bx + state.by * state.by + state.bz * state.bz) / (MU_0 * rho);
    let vax2 = bx * bx / (MU_0 * rho);
    let sum = a2 + b2;
    let disc = (sum * sum - 4.0 * a2 * vax2).max(0.0).sqrt();
    (0.5 * (sum + disc)).sqrt()
}

/// One RK2 central-difference step with periodic boundaries and explicit Ohmic
/// diffusion of `B_y` and `B_z`.
///
/// Terms: PH-21-007
pub fn central_step(
    cells: &[MhdState],
    bx: MagneticFluxDensity,
    dx: Length,
    dt: Time,
    gamma: f64,
    diffusivity: f64,
) -> Result<Vec<MhdState>, MhdError> {
    let n = cells.len();
    if n < 4 {
        return Err(MhdError::InvalidInput("at least four cells required"));
    }
    let dxv = finite_positive(dx.value(), "grid spacing")?;
    let dtv = finite_positive(dt.value(), "time step")?;
    let bxv = bx.value();
    if !(bxv.is_finite() && gamma.is_finite() && gamma > 1.0) {
        return Err(MhdError::InvalidInput("Bx or gamma"));
    }
    let eta = finite_nonnegative(diffusivity, "diffusivity")?;
    let mut u = Vec::with_capacity(n);
    for c in cells {
        u.push(to_conserved(c, bxv, gamma)?);
    }
    let rhs = |u: &[[f64; 7]]| -> Result<Vec<[f64; 7]>, MhdError> {
        let mut prim = Vec::with_capacity(n);
        for state in u {
            prim.push(to_primitive(state, bxv, gamma)?);
        }
        let mut out = vec![[0.0; 7]; n];
        for i in 0..n {
            let im = (i + n - 1) % n;
            let ip = (i + 1) % n;
            let f_im = flux(&prim[im], bxv, gamma);
            let f_ip = flux(&prim[ip], bxv, gamma);
            for k in 0..7 {
                out[i][k] = -(f_ip[k] - f_im[k]) / (2.0 * dxv);
            }
            let lap_y = (u[ip][5] - 2.0 * u[i][5] + u[im][5]) / (dxv * dxv);
            let lap_z = (u[ip][6] - 2.0 * u[i][6] + u[im][6]) / (dxv * dxv);
            out[i][5] += eta * lap_y;
            out[i][6] += eta * lap_z;
        }
        Ok(out)
    };
    let k1 = rhs(&u)?;
    let mut um = Vec::with_capacity(n);
    for i in 0..n {
        let mut next = [0.0; 7];
        for k in 0..7 {
            next[k] = u[i][k] + 0.5 * dtv * k1[i][k];
        }
        um.push(next);
    }
    let k2 = rhs(&um)?;
    let mut out_states = Vec::with_capacity(n);
    for i in 0..n {
        let mut next = [0.0; 7];
        for k in 0..7 {
            next[k] = u[i][k] + dtv * k2[i][k];
        }
        out_states.push(to_primitive(&next, bxv, gamma)?);
    }
    Ok(out_states)
}

fn rusanov_rhs(
    u: &[[f64; 7]],
    bx: f64,
    dx: f64,
    gamma: f64,
    eta: f64,
) -> Result<Vec<[f64; 7]>, MhdError> {
    let n = u.len();
    let mut prim = Vec::with_capacity(n);
    for state in u {
        prim.push(to_primitive(state, bx, gamma)?);
    }
    let mut face_fluxes = Vec::with_capacity(n);
    for i in 0..n {
        let j = (i + 1) % n;
        let fl = flux(&prim[i], bx, gamma);
        let fr = flux(&prim[j], bx, gamma);
        let sl = prim[i].ux.abs() + fast_speed(&prim[i], bx, gamma);
        let sr = prim[j].ux.abs() + fast_speed(&prim[j], bx, gamma);
        let smax = sl.max(sr);
        let mut f = [0.0; 7];
        for k in 0..7 {
            f[k] = 0.5 * (fl[k] + fr[k]) - 0.5 * smax * (u[j][k] - u[i][k]);
        }
        f[5] += -eta * (prim[j].by - prim[i].by) / dx;
        f[6] += -eta * (prim[j].bz - prim[i].bz) / dx;
        face_fluxes.push(f);
    }
    let mut out = vec![[0.0; 7]; n];
    for i in 0..n {
        let f_left = face_fluxes[(i + n - 1) % n];
        let f_right = face_fluxes[i];
        for k in 0..7 {
            out[i][k] = -(f_right[k] - f_left[k]) / dx;
        }
    }
    Ok(out)
}

/// One RK2 Rusanov/Godunov-type finite-volume step with periodic boundaries.
///
/// Terms: PH-21-007
pub fn rusanov_step(
    cells: &[MhdState],
    bx: MagneticFluxDensity,
    dx: Length,
    dt: Time,
    gamma: f64,
    diffusivity: f64,
) -> Result<Vec<MhdState>, MhdError> {
    let n = cells.len();
    if n < 4 {
        return Err(MhdError::InvalidInput("at least four cells required"));
    }
    let dxv = finite_positive(dx.value(), "grid spacing")?;
    let dtv = finite_positive(dt.value(), "time step")?;
    let bxv = bx.value();
    if !(bxv.is_finite() && gamma.is_finite() && gamma > 1.0) {
        return Err(MhdError::InvalidInput("Bx or gamma"));
    }
    let eta = finite_nonnegative(diffusivity, "diffusivity")?;
    let mut u = Vec::with_capacity(n);
    for c in cells {
        u.push(to_conserved(c, bxv, gamma)?);
    }
    let k1 = rusanov_rhs(&u, bxv, dxv, gamma, eta)?;
    let mut um = Vec::with_capacity(n);
    for i in 0..n {
        let mut next = [0.0; 7];
        for k in 0..7 {
            next[k] = u[i][k] + 0.5 * dtv * k1[i][k];
        }
        um.push(next);
    }
    let k2 = rusanov_rhs(&um, bxv, dxv, gamma, eta)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut next = [0.0; 7];
        for k in 0..7 {
            next[k] = u[i][k] + dtv * k2[i][k];
        }
        out.push(to_primitive(&next, bxv, gamma)?);
    }
    Ok(out)
}

/// Pressure from a scalar `Pressure` helper kept for type-level docs.
///
/// Terms: PH-21-007
pub fn pressure_value(pressure: Pressure) -> f64 {
    pressure.value()
}
