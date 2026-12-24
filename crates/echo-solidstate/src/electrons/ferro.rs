//! Ferroelectric Landau–Devonshire model (PH-22-010).
//!
//! Terms: PH-22-010

use super::{ElectronResult, require_finite, require_positive};

/// Landau coefficient `α = 1 / (2 ε_0 C)` from the Curie constant `C` (K).
///
/// Terms: PH-22-010
pub fn landau_alpha(curie_constant_k: f64, eps0: f64) -> ElectronResult<f64> {
    let c = require_positive(curie_constant_k, "Curie constant")?;
    let e0 = require_positive(eps0, "vacuum permittivity")?;
    Ok(1.0 / (2.0 * e0 * c))
}

/// Landau quartic coefficient `β = α (T_0 − T_ref) / (2 P_s(T_ref)²)`.
///
/// Terms: PH-22-010
pub fn landau_beta(alpha: f64, t0: f64, t_ref: f64, ps_ref: f64) -> ElectronResult<f64> {
    let a = require_positive(alpha, "Landau alpha")?;
    let t0v = require_positive(t0, "Curie temperature")?;
    let tr = require_positive(t_ref, "reference temperature")?;
    let ps = require_positive(ps_ref, "spontaneous polarization")?;
    if t0v <= tr {
        return Err(super::ElectronError(
            "T_0 must exceed the reference temperature".into(),
        ));
    }
    Ok(a * (t0v - tr) / (2.0 * ps * ps))
}

/// Spontaneous polarization `P_s = sqrt(α (T_0 − T) / (2 β))` for `T < T_0`, else 0.
///
/// Terms: PH-22-010
pub fn spontaneous_polarization(
    temperature: f64,
    t0: f64,
    alpha: f64,
    beta: f64,
) -> ElectronResult<f64> {
    let t = require_positive(temperature, "temperature")?;
    let t0v = require_finite(t0, "Curie temperature")?;
    let a = require_positive(alpha, "Landau alpha")?;
    let b = require_positive(beta, "Landau beta")?;
    if t >= t0v {
        return Ok(0.0);
    }
    Ok((a * (t0v - t) / (2.0 * b)).sqrt())
}

/// Relative permittivity in the paraelectric phase `ε_r = 1 + 1/(2 α ε_0 (T − T_0))`.
///
/// Terms: PH-22-010
pub fn paraelectric_permittivity(
    temperature: f64,
    t0: f64,
    alpha: f64,
    eps0: f64,
) -> ElectronResult<f64> {
    let t = require_positive(temperature, "temperature")?;
    let t0v = require_finite(t0, "Curie temperature")?;
    let a = require_positive(alpha, "Landau alpha")?;
    let e0 = require_positive(eps0, "vacuum permittivity")?;
    if t <= t0v {
        return Err(super::ElectronError(
            "Curie-Weiss law requires T > T_0".into(),
        ));
    }
    Ok(1.0 + 1.0 / (2.0 * a * e0 * (t - t0v)))
}

/// Uniform Landau–Khalatnikov switching `dP/dt = -Γ (2 α (T − T_0) P + 4 β P³ − E)`.
///
/// Starts at `P = -P_s(T)` and returns the trajectory of `(t, P)` with a constant field `E`.
///
/// Terms: PH-22-010
#[allow(clippy::too_many_arguments)]
pub fn switching_trajectory(
    temperature: f64,
    t0: f64,
    alpha: f64,
    beta: f64,
    gamma: f64,
    field: f64,
    t_end: f64,
    steps: usize,
) -> ElectronResult<Vec<(f64, f64)>> {
    if steps == 0 {
        return Err(super::ElectronError("steps must be positive".into()));
    }
    let t = require_positive(temperature, "temperature")?;
    let t0v = require_finite(t0, "Curie temperature")?;
    let a = require_positive(alpha, "Landau alpha")?;
    let b = require_positive(beta, "Landau beta")?;
    let g = require_positive(gamma, "switching mobility")?;
    let e = require_finite(field, "electric field")?;
    let tend = require_positive(t_end, "end time")?;
    let start = -spontaneous_polarization(t, t0v, a, b)?;
    let rhs = |p: f64| -> f64 { -g * (2.0 * a * (t - t0v) * p + 4.0 * b * p * p * p - e) };
    let dt = tend / steps as f64;
    let mut p = start;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, p));
    for i in 0..steps {
        let k1 = rhs(p);
        let k2 = rhs(p + 0.5 * dt * k1);
        let k3 = rhs(p + 0.5 * dt * k2);
        let k4 = rhs(p + dt * k3);
        p += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push(((i + 1) as f64 * dt, p));
    }
    Ok(out)
}
