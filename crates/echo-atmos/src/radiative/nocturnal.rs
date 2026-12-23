//! Nocturnal ground cooling by heat conduction into the soil and longwave
//! exchange with the atmosphere.
//!
//! A semi-infinite solid (`x > 0` downward) with thermal conductivity `k`,
//! thermal diffusivity `alpha` and initially uniform temperature `T_0` loses
//! heat at its surface with net upward flux `Q(t)` (positive cooling). The
//! exact surface response to a prescribed flux history is the Duhamel
//! integral
//!
//! ```text
//! T_s(t) = T_0 - (sqrt(alpha) / (k sqrt(pi))) integral_0^t Q(tau) / sqrt(t - tau) dtau .
//! ```
//!
//! For a constant net flux `Q_0` this is Brunt's cooling law
//! `T_0 - T_s = (2 Q_0 / k) sqrt(alpha t / pi)`, proportional to `sqrt(t)`
//! (Brunt 1932, Quart. J. R. Meteorol. Soc.; original not opened here,
//! unverified; the result follows directly from the heat equation with a
//! constant-flux boundary condition). For a linearised radiative boundary
//! `Q(T) = Q_0 - h (T_0 - T)` with `h = 4 eps sigma T_0^3`, the integral
//! equation has the closed form
//! `T_0 - T_s(t) = (Q_0 / h) [1 - exp(a t) erfc(sqrt(a t))]`,
//! `a = h^2 alpha / k^2`, which reduces to Brunt's law for small `t`.
//!
//! The numerical solver treats the prescribed net flux as piecewise linear in
//! time and integrates the weakly singular kernel analytically on each time
//! step; with the radiative boundary `Q = eps (sigma T_s^4 - L_down)` it solves
//! the implicit surface temperature at each requested time by Newton iteration.
//!
//! Terms: PH-06-056

use std::f64::consts::PI;

use echo_core::units::{Dimensionless, Temperature, Time};

use super::{
    Flux, RadiativeError, StefanBoltzmann, ThermalConductivity, ThermalDiffusivity, ensure_finite,
    ensure_nonnegative, ensure_positive, ensure_unit_interval,
};

/// Time series of surface temperature during nocturnal cooling.
///
/// Terms: PH-06-056
#[derive(Debug, Clone, PartialEq)]
pub struct CoolingResult {
    /// Requested times, in the same order as the input.
    pub times: Vec<Time>,
    /// Surface temperature at each requested time.
    pub surface_temperatures: Vec<Temperature>,
}

/// Brunt's constant-flux surface cooling drop after `elapsed`.
///
/// `drop = (2 Q / k) sqrt(alpha t / pi)` for a constant net upward flux `Q`
/// (`W m^-2`), conductivity `k` (`W m^-1 K^-1`) and diffusivity `alpha`
/// (`m^2 s^-1`). The returned temperature is the magnitude of the cooling
/// `T_0 - T_s(t)` (positive when heat flows out of the ground).
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for negative/non-finite time or
/// flux, or non-positive/non-finite conductivity/diffusivity.
///
/// Terms: PH-06-056
pub fn brunt_cooling_drop(
    elapsed: Time,
    net_flux: Flux,
    conductivity: ThermalConductivity,
    diffusivity: ThermalDiffusivity,
) -> Result<Temperature, RadiativeError> {
    let t = elapsed.value();
    let q = net_flux.value();
    let k = conductivity.value();
    let alpha = diffusivity.value();
    ensure_nonnegative("elapsed", t)?;
    ensure_finite("net_flux", q)?;
    ensure_positive("conductivity", k)?;
    ensure_positive("diffusivity", alpha)?;
    let drop = 2.0 * q / k * (alpha * t / PI).sqrt();
    Ok(Temperature::new(drop))
}

/// Exact linearised radiative cooling drop.
///
/// The surface loses heat with `Q(T_s) = eps (sigma T_s^4 - L_down)` (constant
/// downward atmospheric flux `L_down`, emissivity `eps`) and the boundary is
/// linearised about `T_0`: `Q ~ Q_0 - h (T_0 - T_s)` with
/// `Q_0 = eps (sigma T_0^4 - L_down)` and `h = 4 eps sigma T_0^3`. The exact
/// surface drop is `(Q_0 / h) [1 - exp(a t) erfc(sqrt(a t))]` with
/// `a = h^2 alpha / k^2`.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for invalid temperatures, fluxes,
/// constants, emissivity or time.
///
/// Terms: PH-06-056
pub fn linearized_cooling_drop(
    elapsed: Time,
    initial_temperature: Temperature,
    downward_flux: Flux,
    emissivity: Dimensionless,
    sigma: StefanBoltzmann,
    conductivity: ThermalConductivity,
    diffusivity: ThermalDiffusivity,
) -> Result<Temperature, RadiativeError> {
    let t = elapsed.value();
    let t0 = initial_temperature.value();
    let l_down = downward_flux.value();
    let eps = emissivity.value();
    let sigma_v = sigma.value();
    let k = conductivity.value();
    let alpha = diffusivity.value();
    ensure_nonnegative("elapsed", t)?;
    ensure_positive("initial_temperature", t0)?;
    ensure_nonnegative("downward_flux", l_down)?;
    ensure_unit_interval("emissivity", eps)?;
    ensure_positive("sigma", sigma_v)?;
    ensure_positive("conductivity", k)?;
    ensure_positive("diffusivity", alpha)?;

    let h = 4.0 * eps * sigma_v * t0.powi(3);
    if h == 0.0 {
        return Ok(Temperature::new(0.0));
    }
    let q0 = eps * (sigma_v * t0.powi(4) - l_down);
    let lambda = h * alpha.sqrt() / k;
    let arg = lambda * t.sqrt();
    let drop = (q0 / h) * (1.0 - erfcx(arg));
    Ok(Temperature::new(drop))
}

/// General conduction solver for a prescribed surface net-loss history.
///
/// `net_loss(T, t)` returns the net upward flux `Q` (`W m^-2`, positive means
/// the surface loses heat) at surface temperature `T` and time `t`. `times`
/// must be strictly increasing and non-negative; the output temperatures
/// correspond to exactly these times. `initial_temperature` is the uniform
/// initial ground temperature at `t = 0`.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for invalid inputs or non-finite
/// flux values, and [`RadiativeError::NoConvergence`] if the implicit surface
/// temperature solve fails at a time step.
///
/// Terms: PH-06-056
pub fn conduction_surface_cooling<F>(
    initial_temperature: Temperature,
    times: &[Time],
    conductivity: ThermalConductivity,
    diffusivity: ThermalDiffusivity,
    net_loss: F,
) -> Result<CoolingResult, RadiativeError>
where
    F: Fn(Temperature, Time) -> Flux,
{
    let t0 = initial_temperature.value();
    let k = conductivity.value();
    let alpha = diffusivity.value();
    ensure_positive("initial_temperature", t0)?;
    ensure_positive("conductivity", k)?;
    ensure_positive("diffusivity", alpha)?;
    if times.is_empty() {
        return Err(RadiativeError::InvalidInput(
            "times must contain at least one entry".to_owned(),
        ));
    }
    let mut prev = -1.0_f64;
    for &tt in times {
        let v = tt.value();
        ensure_nonnegative("time", v)?;
        if v <= prev {
            return Err(RadiativeError::InvalidInput(format!(
                "times must be strictly increasing, got {v} after {prev}"
            )));
        }
        prev = v;
    }

    let c_kernel = alpha.sqrt() / (k * PI.sqrt());
    let initial = Temperature::new(t0);
    let zero_time = Time::new(0.0);
    let q0 = net_loss(initial, zero_time).value();
    ensure_finite("net_loss", q0)?;

    let mut node_times: Vec<f64> = vec![0.0];
    let mut node_temps: Vec<f64> = vec![t0];
    let mut node_q: Vec<f64> = vec![q0];
    let mut out = Vec::with_capacity(times.len());

    for &tt in times {
        let t = tt.value();
        if t == 0.0 {
            out.push(Temperature::new(t0));
            continue;
        }
        let m = node_times.len();
        let mut past_integral = 0.0;
        for j in 0..m.saturating_sub(1) {
            let (coeff_left, coeff_right, _) =
                interval_weights(t, node_times[j], node_times[j + 1])?;
            past_integral += coeff_left * node_q[j] + coeff_right * node_q[j + 1];
        }
        let (c_prev, c_new, _) = interval_weights(t, node_times[m - 1], t)?;
        let base = past_integral + c_prev * node_q[m - 1];

        // Solve surface_temperature = t0 - c_kernel * (base + c_new * Q(T, t)).
        let mut guess = node_temps[m - 1];
        let mut converged = false;
        for _ in 0..100 {
            if guess <= 0.0 || !guess.is_finite() {
                return Err(RadiativeError::NoConvergence(
                    "surface temperature left the positive domain".to_owned(),
                ));
            }
            let q = net_loss(Temperature::new(guess), Time::new(t)).value();
            ensure_finite("net_loss", q)?;
            let residual = guess - t0 + c_kernel * (base + c_new * q);
            if residual.abs() <= 1.0e-11 * guess.max(1.0) {
                converged = true;
                break;
            }
            let step = 1.0e-5 * guess.max(1.0e-3);
            let q_hi = net_loss(Temperature::new(guess + step), Time::new(t)).value();
            ensure_finite("net_loss", q_hi)?;
            let dq_dt = (q_hi - q) / step;
            let derivative = 1.0 + c_kernel * c_new * dq_dt;
            if !derivative.is_finite() || derivative.abs() < 1.0e-14 {
                return Err(RadiativeError::NoConvergence(
                    "singular surface energy-balance derivative".to_owned(),
                ));
            }
            let mut delta = -residual / derivative;
            let max_step = 0.5 * guess;
            if delta.abs() > max_step {
                delta = delta.signum() * max_step;
            }
            guess += delta;
        }
        if !converged {
            return Err(RadiativeError::NoConvergence(format!(
                "surface temperature did not converge at t = {t} s"
            )));
        }
        let q_n = net_loss(Temperature::new(guess), Time::new(t)).value();
        ensure_finite("net_loss", q_n)?;
        node_times.push(t);
        node_temps.push(guess);
        node_q.push(q_n);
        out.push(Temperature::new(guess));
    }

    Ok(CoolingResult {
        times: times.to_vec(),
        surface_temperatures: out,
    })
}

/// Nocturnal radiative cooling with a radiative surface boundary.
///
/// The surface emits `eps sigma T_s^4` upward and absorbs `eps L_down` of the
/// constant downward atmospheric flux `downward_flux`, so the net upward loss
/// is `Q(T_s) = eps (sigma T_s^4 - L_down)`. The conduction response is solved
/// with [`conduction_surface_cooling`].
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for invalid inputs or
/// [`RadiativeError::NoConvergence`] if the surface temperature iteration
/// fails.
///
/// Terms: PH-06-056
pub fn nocturnal_radiative_cooling(
    initial_temperature: Temperature,
    times: &[Time],
    conductivity: ThermalConductivity,
    diffusivity: ThermalDiffusivity,
    emissivity: Dimensionless,
    sigma: StefanBoltzmann,
    downward_flux: Flux,
) -> Result<CoolingResult, RadiativeError> {
    let eps = emissivity.value();
    let sigma_v = sigma.value();
    let l_down = downward_flux.value();
    ensure_unit_interval("emissivity", eps)?;
    ensure_positive("sigma", sigma_v)?;
    ensure_nonnegative("downward_flux", l_down)?;
    ensure_positive("initial_temperature", initial_temperature.value())?;
    let closure = move |temp: Temperature, _time: Time| {
        let t = temp.value();
        Flux::new(eps * (sigma_v * t.powi(4) - l_down))
    };
    conduction_surface_cooling(
        initial_temperature,
        times,
        conductivity,
        diffusivity,
        closure,
    )
}

/// Piecewise-linear flux integral weights on `[t_left, t_right]` at current
/// time `t_now`.
///
/// Returns `(coeff_left, coeff_right, length)` such that
/// `integral_{t_left}^{t_right} Q(tau) / sqrt(t_now - tau) dtau =
/// coeff_left * Q(t_left) + coeff_right * Q(t_right)` for linear `Q`.
fn interval_weights(
    t_now: f64,
    t_left: f64,
    t_right: f64,
) -> Result<(f64, f64, f64), RadiativeError> {
    let delta = t_right - t_left;
    if delta <= 0.0 {
        return Err(RadiativeError::InvalidInput(
            "time interval must be positive".to_owned(),
        ));
    }
    if t_right > t_now {
        return Err(RadiativeError::InvalidInput(
            "interval extends beyond current time".to_owned(),
        ));
    }
    let a = t_now - t_right;
    let b = t_now - t_left;
    let sqrt_a = a.sqrt();
    let sqrt_b = b.sqrt();
    let denom = sqrt_b + sqrt_a;
    let sqrt_diff = if denom > 0.0 { delta / denom } else { 0.0 };
    let j1 = 2.0 * sqrt_diff;
    let j2 = sqrt_diff * ((2.0 / 3.0) * b + (2.0 / 3.0) * (a * b).sqrt() - (4.0 / 3.0) * a);
    let coeff_right = j2 / delta;
    let coeff_left = j1 - coeff_right;
    Ok((coeff_left, coeff_right, delta))
}

/// Scaled complementary error function `exp(x^2) erfc(x)` for `x >= 0`.
fn erfcx(x: f64) -> f64 {
    if x <= 1.5 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;
        for n in 1..=100 {
            term *= -x2 / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1.0e-19 {
                break;
            }
        }
        let erf = 2.0 / PI.sqrt() * sum;
        x2.exp() * (1.0 - erf)
    } else {
        // Laplace continued fraction for sqrt(pi) exp(x^2) erfc(x).
        let mut tail = 0.0;
        for n in (1..=200).rev() {
            tail = (0.5 * n as f64) / (x + tail);
        }
        (1.0 / PI.sqrt()) / (x + tail)
    }
}
