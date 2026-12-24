//! Spherical bubble dynamics: Minnaert resonance, Rayleigh-Plesset collapse and
//! the adiabatic heating estimate (PH-17-022, PH-17-047).
//!
//! Terms: PH-17-022, PH-17-047

use std::f64::consts::PI;

use echo_core::units::{Density, Frequency, Length, Pressure, Temperature, Time};

use super::NonlinearError;

/// Fluid and gas parameters of a spherical gas bubble in an incompressible liquid.
///
/// The gas pressure is `p_g(R) = p_g_ref (r_ref / R)^(3 γ)`.
/// Terms: PH-17-022, PH-17-047
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BubbleFluid {
    /// Liquid density (kg m⁻³).
    pub density: Density<f64>,
    /// Ambient far-field pressure (Pa).
    pub ambient_pressure: Pressure<f64>,
    /// Liquid dynamic viscosity (Pa s).
    pub viscosity: f64,
    /// Surface tension (N m⁻¹).
    pub surface_tension: f64,
    /// Vapour pressure (Pa).
    pub vapour_pressure: Pressure<f64>,
    /// Gas polytropic index (≈ 1.4 for air).
    pub gamma: f64,
    /// Gas pressure at the reference radius `gas_ref_radius` (Pa).
    pub gas_ref_pressure: Pressure<f64>,
    /// Reference radius where `gas_ref_pressure` is defined (m).
    pub gas_ref_radius: Length<f64>,
}

impl BubbleFluid {
    /// A bubble with no gas pressure, vapour pressure, viscosity or surface tension
    /// (the Rayleigh empty-bubble limit).
    ///
    /// Terms: PH-17-047
    pub fn empty(density: Density<f64>, ambient_pressure: Pressure<f64>) -> Self {
        Self {
            density,
            ambient_pressure,
            viscosity: 0.0,
            surface_tension: 0.0,
            vapour_pressure: Pressure::new(0.0),
            gamma: 1.4,
            gas_ref_pressure: Pressure::new(0.0),
            gas_ref_radius: Length::new(1.0),
        }
    }
}

/// Minnaert resonance frequency `f_M = 1/(2πR) sqrt(3 κ p0 / ρ_l)`.
///
/// `isothermal`/`kappa` is the polytropic index (1.4 for air under adiabatic
/// oscillation, as on the card; unverified against the printed Minnaert 1933).
/// Terms: PH-17-022
pub fn minnaert_frequency(
    radius: Length,
    ambient_pressure: Pressure<f64>,
    density: Density<f64>,
    kappa: f64,
) -> Result<Frequency<f64>, NonlinearError> {
    let r = radius.value();
    let p = ambient_pressure.value();
    let rho = density.value();
    if !(r.is_finite() && r > 0.0)
        || (p <= 0.0 || p.is_nan())
        || (rho <= 0.0 || rho.is_nan())
        || (kappa <= 0.0 || kappa.is_nan())
    {
        return Err(NonlinearError::OutOfRange(
            "radius, pressure, density and kappa must be positive",
        ));
    }
    let f = (1.0 / (2.0 * PI * r)) * (3.0 * kappa * p / rho).sqrt();
    Ok(Frequency::new(f))
}

/// Rayleigh-Plesset right hand side `(dR/dt, d²R/dt²)`.
///
/// `R R̈ + (3/2) Ṙ² = (p_g(R) + p_v − p∞ − 2σ/R − 4μ Ṙ/R) / ρ`.
/// Terms: PH-17-022, PH-17-047
pub fn rp_derivative(r: f64, rdot: f64, b: &BubbleFluid) -> Result<(f64, f64), NonlinearError> {
    if !(r.is_finite() && r > 0.0 && rdot.is_finite()) {
        return Err(NonlinearError::OutOfRange("bubble radius must be positive"));
    }
    let rho = b.density.value();
    if !(rho.is_finite() && rho > 0.0) {
        return Err(NonlinearError::OutOfRange("density must be positive"));
    }
    let r_ref = b.gas_ref_radius.value();
    let p_g = if b.gas_ref_pressure.value() != 0.0 {
        b.gas_ref_pressure.value() * (r_ref / r).powf(3.0 * b.gamma)
    } else {
        0.0
    };
    let drive = p_g + b.vapour_pressure.value()
        - b.ambient_pressure.value()
        - 2.0 * b.surface_tension / r
        - 4.0 * b.viscosity * rdot / r;
    let rddot = (drive / rho - 1.5 * rdot * rdot) / r;
    Ok((rdot, rddot))
}

/// One classical fourth-order Runge-Kutta step of the Rayleigh-Plesset equation.
///
/// Terms: PH-17-022, PH-17-047
pub fn rp_step_rk4(
    r: &mut f64,
    rdot: &mut f64,
    b: &BubbleFluid,
    dt: f64,
) -> Result<(), NonlinearError> {
    if !(dt.is_finite() && dt > 0.0) {
        return Err(NonlinearError::OutOfRange("dt must be positive"));
    }
    let (r0, v0) = (*r, *rdot);
    let (k1r, k1v) = rp_derivative(r0, v0, b)?;
    let (k2r, k2v) = rp_derivative(r0 + 0.5 * dt * k1r, v0 + 0.5 * dt * k1v, b)?;
    let (k3r, k3v) = rp_derivative(r0 + 0.5 * dt * k2r, v0 + 0.5 * dt * k2v, b)?;
    let (k4r, k4v) = rp_derivative(r0 + dt * k3r, v0 + dt * k3v, b)?;
    *r = r0 + dt / 6.0 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r);
    *rdot = v0 + dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
    Ok(())
}

/// Rayleigh empty-bubble collapse time `t_c = 0.915 R_max sqrt(ρ_l / p∞)`.
///
/// Terms: PH-17-022, PH-17-047
pub fn collapse_time_empty(
    r_max: Length,
    density: Density<f64>,
    ambient_pressure: Pressure<f64>,
) -> Result<Time<f64>, NonlinearError> {
    let r = r_max.value();
    let rho = density.value();
    let p = ambient_pressure.value();
    if !(r.is_finite() && r > 0.0) || (rho <= 0.0 || rho.is_nan()) || (p <= 0.0 || p.is_nan()) {
        return Err(NonlinearError::OutOfRange(
            "radius, density and pressure must be positive",
        ));
    }
    Ok(Time::new(0.915 * r * (rho / p).sqrt()))
}

/// Numerically integrates an empty Rayleigh-Plesset bubble from rest at `r_max`
/// until `R = 0.02 R_max` and returns the elapsed time.
///
/// This is an independent numerical evaluation of the Rayleigh-Plesset ODE
/// with zero gas/vapour/viscosity/surface tension; the remaining tail is
/// `O(0.02^{5/2})` of `t_c`.
/// Terms: PH-17-022, PH-17-047
pub fn numerical_collapse_time(
    r_max: f64,
    density: f64,
    ambient_pressure: f64,
) -> Result<f64, NonlinearError> {
    if !(r_max.is_finite() && r_max > 0.0)
        || !(density.is_finite() && density > 0.0)
        || !(ambient_pressure.is_finite() && ambient_pressure > 0.0)
    {
        return Err(NonlinearError::OutOfRange(
            "radius, density and pressure must be positive",
        ));
    }
    let est = 0.915 * r_max * (density / ambient_pressure).sqrt();
    let fluid = BubbleFluid::empty(Density::new(density), Pressure::new(ambient_pressure));
    let (mut r, mut v) = (r_max, 0.0_f64);
    let mut t = 0.0_f64;
    let stop = 0.02 * r_max;
    let mut guard = 0usize;
    while r > stop {
        guard += 1;
        if guard > 2_000_000 {
            return Err(NonlinearError::NotConverged);
        }
        let timescale = if v.abs() > 1e-30 {
            0.005 * r / v.abs()
        } else {
            est
        };
        let dt = timescale.min(est / 50_000.0).max(est * 1e-12);
        rp_step_rk4(&mut r, &mut v, &fluid, dt)?;
        t += dt;
        if r <= 0.0 {
            return Err(NonlinearError::OutOfRange("bubble collapsed past zero"));
        }
    }
    Ok(t)
}

/// Adiabatic gas temperature `T = T₀ (R_max / R)^{3(γ − 1)}` during compression.
///
/// Terms: PH-17-047
pub fn adiabatic_temperature(
    initial_temperature: Temperature<f64>,
    r_max: Length<f64>,
    radius: Length<f64>,
    gamma: f64,
) -> Result<Temperature<f64>, NonlinearError> {
    let t0 = initial_temperature.value();
    let rmax = r_max.value();
    let r = radius.value();
    if !(t0.is_finite() && t0 > 0.0)
        || !(rmax > 0.0 && r > 0.0)
        || !(gamma.is_finite() && gamma >= 1.0)
    {
        return Err(NonlinearError::OutOfRange(
            "temperature, radii and gamma must be physical",
        ));
    }
    Ok(Temperature::new(t0 * (rmax / r).powf(3.0 * (gamma - 1.0))))
}
