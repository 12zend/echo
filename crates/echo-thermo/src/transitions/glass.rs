//! Vogel–Fulcher–Tammann viscosity, structural relaxation and fictive temperature.
//!
//! `log10(eta) = A + B / (T - T0)` with `T > T0`, and the Tool–Narayanaswamy–
//! Moynihan relaxation of the fictive temperature
//! `dTf/dt = -(Tf - T) / tau(Tf)` with `tau(Tf) = tau0 * 10^(B/(Tf - T0))`.
//!
//! References (bibliographic details unverified): Vogel 1921, Fulcher 1925,
//! Tammann & Hesse 1926, Tool 1946, Narayanaswamy 1971.
//!
//! Terms: PH-06-027

use echo_core::units::{Temperature, Time};

use super::{TransitionsError, Viscosity, finite, positive};
const LN_10: f64 = core::f64::consts::LN_10;

/// VFT logarithm of viscosity `log10(eta / (Pa s))`.
///
/// `b` has the unit K and is the VFT B parameter.
///
/// Terms: PH-06-027
pub fn vft_log10_viscosity(
    a: f64,
    b: Temperature,
    t0: Temperature,
    temperature: Temperature,
) -> Result<f64, TransitionsError> {
    finite(a, "VFT A")?;
    let b = finite(b.value(), "VFT B")?;
    let t0 = finite(t0.value(), "VFT T0")?;
    let t = finite(temperature.value(), "temperature")?;
    if t <= t0 {
        return Err(TransitionsError::OutOfRange {
            quantity: "temperature",
            bound: "T > T0",
        });
    }
    Ok(a + b / (t - t0))
}

/// VFT dynamic viscosity, Pa s.
///
/// Terms: PH-06-027
pub fn vft_viscosity(
    a: f64,
    b: Temperature,
    t0: Temperature,
    temperature: Temperature,
) -> Result<Viscosity, TransitionsError> {
    let log_eta = vft_log10_viscosity(a, b, t0, temperature)?;
    Ok(Viscosity::new(10.0_f64.powf(log_eta)))
}

/// Temperature (K) at which VFT gives a prescribed `log10(eta / (Pa s))`.
///
/// Inverse of [`vft_log10_viscosity`]: `T = T0 + B / (log_eta - A)`.
///
/// Terms: PH-06-027
pub fn vft_temperature_for_log10_viscosity(
    a: f64,
    b: Temperature,
    t0: Temperature,
    log_eta: f64,
) -> Result<Temperature, TransitionsError> {
    finite(a, "VFT A")?;
    let b = finite(b.value(), "VFT B")?;
    let t0 = finite(t0.value(), "VFT T0")?;
    let target = finite(log_eta, "log10 viscosity")?;
    let denominator = target - a;
    if denominator <= 0.0 {
        return Err(TransitionsError::OutOfRange {
            quantity: "log10 viscosity - A",
            bound: "> 0",
        });
    }
    Ok(Temperature::new(t0 + b / denominator))
}

/// VFT structural relaxation time `tau = tau0 * 10^(B / (T - T0))`.
///
/// `tau0` carries the units of time (the `A` factor is absorbed in `tau0`).
///
/// Terms: PH-06-027
pub fn relaxation_time(
    tau0: Time,
    b: Temperature,
    t0: Temperature,
    temperature: Temperature,
) -> Result<Time, TransitionsError> {
    let tau0 = positive(tau0.value(), "tau0")?;
    let b = finite(b.value(), "VFT B")?;
    let t0 = finite(t0.value(), "VFT T0")?;
    let t = finite(temperature.value(), "temperature")?;
    if t <= t0 {
        return Err(TransitionsError::OutOfRange {
            quantity: "temperature",
            bound: "T > T0",
        });
    }
    let exponent = (b / (t - t0)) * LN_10;
    if exponent > 700.0 {
        return Err(TransitionsError::OutOfRange {
            quantity: "relaxation time",
            bound: "finite",
        });
    }
    Ok(Time::new(tau0 * exponent.exp()))
}

/// One linear-cooling trajectory with fictive temperature relaxation.
///
/// The bath temperature cools linearly from `t_start` to `t_end` at
/// `cooling_rate` (K/s); `dt` is the integration step. Returns samples of
/// `(bath temperature, fictive temperature)` at each step.
///
/// Terms: PH-06-027
pub fn cool_with_relaxation(
    t_start: Temperature,
    t_end: Temperature,
    cooling_rate: f64,
    tau0: Time,
    b: Temperature,
    t0: Temperature,
    dt: Time,
) -> Result<Vec<(Temperature, Temperature)>, TransitionsError> {
    let ts = positive(t_start.value(), "start temperature")?;
    let te = finite(t_end.value(), "end temperature")?;
    let rate = positive(cooling_rate, "cooling rate")?;
    let step = positive(dt.value(), "time step")?;
    let t0v = finite(t0.value(), "VFT T0")?;
    if te <= t0v || ts <= te {
        return Err(TransitionsError::OutOfRange {
            quantity: "temperature path",
            bound: "T_start > T_end > T0",
        });
    }
    let _ = positive(tau0.value(), "tau0")?;
    let _ = finite(b.value(), "VFT B")?;
    let total = (ts - te) / rate;
    let steps = ((total / step).ceil() as usize).max(1);
    let h = total / steps as f64;
    let mut tf = ts;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Temperature::new(ts), Temperature::new(tf)));
    let exp = |tau: f64, h: f64| -> f64 { (-h / tau).exp() };
    for i in 0..steps {
        let t_before = ts - rate * i as f64 * h;
        let t_after = t_before - rate * h;
        // Exponential integrator for dTf/dt = -(Tf - T(t)) / tau(Tf) with a
        // linearly cooling bath and tau frozen at Tf over the step. Contractive
        // for arbitrarily stiff tau because exp(-h/tau) lies in (0, 1].
        let tau = relaxation_time(tau0, b, t0, Temperature::new(tf))?.value();
        let decay = exp(tau, h);
        tf = t_after + rate * tau + (tf - t_before - rate * tau) * decay;
        out.push((Temperature::new(t_after), Temperature::new(tf)));
    }
    Ok(out)
}
