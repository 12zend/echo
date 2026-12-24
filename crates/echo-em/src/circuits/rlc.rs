//! Series RLC resonator: analytic solutions for the damping regimes and the
//! free response, used as references for the circuit solver.
//!
//! For a series loop `L q̈ + R q̇ + q/C = 0` with `q(0) = C V₀` and `q̇(0) = 0`:
//!
//! - underdamped (`α < ω₀`): `q = e^{−αt}(q₀ cos ω_d t + (α q₀/ω_d) sin ω_d t)`,
//! - critically damped (`α = ω₀`): `q = q₀ e^{−αt}(1 + αt)`,
//! - overdamped (`α > ω₀`): `q = q₀ (s₁ e^{s₂t} − s₂ e^{s₁t})/(s₁ − s₂)`,
//!
//! with `α = R/(2L)`, `ω₀ = 1/√(LC)`, `ω_d = √(ω₀² − α²)`, and `s₁,₂ = −α ± √(α² − ω₀²)`.
//!
//! Terms: PH-07-066

use echo_core::units::{Frequency, Time};

use super::{Capacitance, CircuitError, Inductance, Resistance, Voltage};

/// Damping regime of a series RLC loop.
///
/// Terms: PH-07-066
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Damping {
    /// Oscillatory decay (`α < ω₀`).
    Under,
    /// Critical damping (`α = ω₀`).
    Critical,
    /// Non-oscillatory decay (`α > ω₀`).
    Over,
}

/// Relative tolerance for deciding that `α` equals `ω₀`.
const CRITICAL_RTOL: f64 = 1e-12;

fn positive(x: f64, what: &'static str) -> Result<f64, CircuitError> {
    if x > 0.0 && x.is_finite() {
        Ok(x)
    } else {
        Err(CircuitError::InvalidParameter(what))
    }
}

/// Undamped natural angular frequency `ω₀ = 1/√(LC)` (rad s⁻¹).
///
/// Terms: PH-07-066
pub fn natural_frequency(l: Inductance, c: Capacitance) -> Result<Frequency<f64>, CircuitError> {
    let l = positive(l.value(), "inductance must be positive")?;
    let c = positive(c.value(), "capacitance must be positive")?;
    Ok(Frequency::new(1.0 / (l * c).sqrt()))
}

/// Quality factor `Q = ω₀ L / R = (1/R)√(L/C)` (dimensionless).
///
/// Terms: PH-07-066
pub fn quality_factor(r: Resistance, l: Inductance, c: Capacitance) -> Result<f64, CircuitError> {
    let r = positive(r.value(), "resistance must be positive")?;
    let l = positive(l.value(), "inductance must be positive")?;
    let c = positive(c.value(), "capacitance must be positive")?;
    Ok((l / c).sqrt() / r)
}

/// Damping regime from `α = R/(2L)` and `ω₀`.
///
/// Terms: PH-07-066
pub fn damping(r: Resistance, l: Inductance, c: Capacitance) -> Result<Damping, CircuitError> {
    let r = positive(r.value(), "resistance must be positive")?;
    let l = positive(l.value(), "inductance must be positive")?;
    let c = positive(c.value(), "capacitance must be positive")?;
    let alpha = r / (2.0 * l);
    let w0 = 1.0 / (l * c).sqrt();
    if (alpha - w0).abs() <= CRITICAL_RTOL * w0 {
        Ok(Damping::Critical)
    } else if alpha < w0 {
        Ok(Damping::Under)
    } else {
        Ok(Damping::Over)
    }
}

/// Capacitor voltage of a free series RLC loop that starts with `V₀` on the
/// capacitor and zero current. The voltage across the capacitor is `q(t)/C`.
///
/// Terms: PH-07-066
pub fn free_capacitor_voltage(
    r: Resistance,
    l: Inductance,
    c: Capacitance,
    v0: Voltage<f64>,
    t: Time<f64>,
) -> Result<Voltage<f64>, CircuitError> {
    let r = positive(r.value(), "resistance must be positive")?;
    let l = positive(l.value(), "inductance must be positive")?;
    let c = positive(c.value(), "capacitance must be positive")?;
    let t = t.value();
    if t < 0.0 || !t.is_finite() {
        return Err(CircuitError::InvalidParameter("time must be non-negative"));
    }
    let v0 = v0.value();
    let alpha = r / (2.0 * l);
    let w0_sq = 1.0 / (l * c);
    let disc = alpha * alpha - w0_sq;
    let v = if disc.abs() <= CRITICAL_RTOL * w0_sq {
        v0 * (-alpha * t).exp() * (1.0 + alpha * t)
    } else if disc < 0.0 {
        let wd = (-disc).sqrt();
        v0 * (-alpha * t).exp() * ((wd * t).cos() + alpha / wd * (wd * t).sin())
    } else {
        let root = disc.sqrt();
        let s1 = -alpha + root;
        let s2 = -alpha - root;
        // q(t)/q₀ = (s₁ e^{s₂t} − s₂ e^{s₁t})/(s₁ − s₂); here s₁ − s₂ = 2√disc.
        v0 * (s1 * (s2 * t).exp() - s2 * (s1 * t).exp()) / (s1 - s2)
    };
    Ok(Voltage::new(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regime_follows_alpha_against_w0() {
        // ω₀ = 316.2 rad/s; the critical resistance is 2√(L/C) = 63.25 Ω.
        let l = Inductance::new(0.1);
        let c = Capacitance::new(1e-4);
        assert_eq!(
            damping(Resistance::new(20.0), l, c).unwrap(),
            Damping::Under
        );
        assert_eq!(
            damping(Resistance::new(2.0 * (1000.0f64).sqrt()), l, c).unwrap(),
            Damping::Critical
        );
        assert_eq!(
            damping(Resistance::new(200.0), l, c).unwrap(),
            Damping::Over
        );
    }
}
