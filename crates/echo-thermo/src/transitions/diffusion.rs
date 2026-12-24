//! Diffusion-controlled phase transformation kinetics: JMAK and LSW coarsening.
//!
//! `X(t) = 1 - exp(-k t^n)` (Kolmogorov 1937; Johnson & Mehl 1939; Avrami 1939)
//! and `r(t)^3 = r0^3 + K t` (Lifshitz & Slyozov 1961; Wagner 1961).
//! Bibliographic details are unverified here.
//!
//! Terms: PH-06-028

use echo_core::units::{Length, Time};

use super::{TransitionsError, finite, non_negative, positive};

/// JMAK transformed fraction `X = 1 - exp(-k t^n)`.
///
/// `k` is in s^-n and `n` is dimensionless.
///
/// Terms: PH-06-028
pub fn jmak_fraction(k: f64, n: f64, time: Time) -> Result<f64, TransitionsError> {
    positive(k, "JMAK rate constant")?;
    positive(n, "JMAK exponent")?;
    let t = non_negative(time.value(), "time")?;
    let exponent = -k * t.powf(n);
    Ok(-exponent.exp_m1())
}

/// Inverse JMAK time for a transformed fraction `x`.
///
/// Terms: PH-06-028
pub fn jmak_time(k: f64, n: f64, fraction: f64) -> Result<Time, TransitionsError> {
    positive(k, "JMAK rate constant")?;
    positive(n, "JMAK exponent")?;
    let x = finite(fraction, "transformed fraction")?;
    if !(0.0..1.0).contains(&x) {
        return Err(TransitionsError::OutOfRange {
            quantity: "transformed fraction",
            bound: "0 <= X < 1",
        });
    }
    let inner = -(1.0 - x).ln();
    Ok(Time::new((inner / k).powf(1.0 / n)))
}

/// LSW mean radius `r(t) = (r0^3 + K t)^(1/3)`; `rate_constant` has unit m^3/s.
///
/// Terms: PH-06-028
pub fn lsw_mean_radius(
    initial_radius: Length,
    rate_constant: f64,
    time: Time,
) -> Result<Length, TransitionsError> {
    let r0 = positive(initial_radius.value(), "initial radius")?;
    let k = positive(rate_constant, "LSW rate constant")?;
    let t = non_negative(time.value(), "time")?;
    Ok(Length::new((r0 * r0 * r0 + k * t).cbrt()))
}
