//! Stimulated emission: small-signal gain coefficient and saturated propagation.
//!
//! `g = sigma (N2 - (g2/g1) N1)` and `dI/dz = g I / (1 + I/I_sat)` in a two-level
//! amplifier (Einstein 1917; Siegman, *Lasers*, 1986; card PH-08-067).
//!
//! Terms: PH-08-067

use echo_core::units::Length;

use super::{NonlinearError, non_negative, positive};

/// Small-signal gain coefficient (m^-1) of a two-level transition.
///
/// `sigma` is the transition cross section (m^2), `n_upper` and `n_lower` are number
/// densities (m^-3), and `degeneracy_ratio = g2 / g1` (dimensionless).
///
/// Terms: PH-08-067
pub fn gain_coefficient(
    sigma: f64,
    n_upper: f64,
    n_lower: f64,
    degeneracy_ratio: f64,
) -> Result<f64, NonlinearError> {
    let s = non_negative(sigma, "cross section")?;
    let nu = non_negative(n_upper, "upper population")?;
    let nl = non_negative(n_lower, "lower population")?;
    let r = positive(degeneracy_ratio, "degeneracy ratio")?;
    Ok(s * (nu - r * nl))
}

/// Intensity (W/m^2) after propagating `length` through a homogeneously saturated
/// amplifier with small-signal gain `g0` (m^-1), saturation intensity `i_sat` (W/m^2)
/// and input intensity `i_in` (W/m^2).
///
/// The ODE `dI/dz = g0 I / (1 + I/I_sat)` is integrated with classical RK4; `steps`
/// must be positive.
///
/// Terms: PH-08-067
pub fn propagate_saturated(
    i_in: f64,
    g0: f64,
    i_sat: f64,
    length: Length,
    steps: usize,
) -> Result<f64, NonlinearError> {
    let i0 = positive(i_in, "input intensity")?;
    let g = g0;
    if !g.is_finite() {
        return Err(super::invalid("g0 must be finite"));
    }
    let sat = positive(i_sat, "saturation intensity")?;
    let l = positive(length.value(), "length")?;
    if steps == 0 {
        return Err(super::invalid("steps must be positive"));
    }
    let dz = l / steps as f64;
    let f = |i: f64| g * i / (1.0 + i / sat);
    let mut i = i0;
    for _ in 0..steps {
        let k1 = f(i);
        let k2 = f(i + 0.5 * dz * k1);
        let k3 = f(i + 0.5 * dz * k2);
        let k4 = f(i + dz * k3);
        i += dz / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    Ok(i)
}

/// Intensity along `z in [0, length]` of the same saturated amplifier at `steps + 1` nodes.
///
/// Terms: PH-08-067
pub fn saturated_profile(
    i_in: f64,
    g0: f64,
    i_sat: f64,
    length: Length,
    steps: usize,
) -> Result<Vec<(f64, f64)>, NonlinearError> {
    let i0 = positive(i_in, "input intensity")?;
    let sat = positive(i_sat, "saturation intensity")?;
    let l = positive(length.value(), "length")?;
    if !g0.is_finite() {
        return Err(super::invalid("g0 must be finite"));
    }
    if steps == 0 {
        return Err(super::invalid("steps must be positive"));
    }
    let dz = l / steps as f64;
    let f = |i: f64| g0 * i / (1.0 + i / sat);
    let mut i = i0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, i));
    for k in 1..=steps {
        let k1 = f(i);
        let k2 = f(i + 0.5 * dz * k1);
        let k3 = f(i + 0.5 * dz * k2);
        let k4 = f(i + dz * k3);
        i += dz / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((k as f64 * dz, i));
    }
    Ok(out)
}
