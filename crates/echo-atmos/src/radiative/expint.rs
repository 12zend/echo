//! Exponential integrals `E_n` and isothermal slab emissivity.
//!
//! The angular integration of plane-parallel emission and absorption uses
//!
//! `E_n(x) = integral_1^inf exp(-x t) / t^n dt = integral_0^1 exp(-x/mu) mu^(n-2) dmu`,
//!
//! for `x >= 0`. The first order is evaluated by its series (small `x`) or
//! continued fraction (large `x`); higher orders follow from
//! `n E_{n+1}(x) = exp(-x) - x E_n(x)` (standard recurrence, DLMF 6.9; text not
//! opened here, unverified). The isothermal slab emissivity `1 - 2 E_3(tau)`
//! is derived in [`longwave`](crate::radiative::longwave).
//!
//! Terms: PH-09-034, PH-09-035

use super::{OpticalDepth, RadiativeError, ensure_nonnegative};

const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// Exponential integral `E_order(x)` for `order` in `1..=4` and `x >= 0`.
///
/// The argument and result are dimensionless (optical depth). `E_1(0)` diverges
/// and returns an error; `E_n(0) = 1/(n-1)` for `n >= 2`.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for an order outside `1..=4`, a
/// negative or non-finite argument, or `order == 1` at `x == 0`.
///
/// Terms: PH-09-034, PH-09-035
pub fn exponential_integral(order: u32, x: OpticalDepth) -> Result<OpticalDepth, RadiativeError> {
    let value = x.value();
    ensure_nonnegative("optical_depth", value)?;
    if !(1..=4).contains(&order) {
        return Err(RadiativeError::InvalidInput(format!(
            "exponential integral order must be in 1..=4, got {order}"
        )));
    }
    if order == 1 && value == 0.0 {
        return Err(RadiativeError::InvalidInput(
            "E_1(x) diverges at x = 0".to_owned(),
        ));
    }
    Ok(OpticalDepth::new(expint_en(order, value)))
}

/// Exact hemispheric transmittance of an isothermal absorbing slab of optical
/// depth `tau`: `2 E_3(tau)`.
///
/// A blackbody surface of flux `sigma T^4` beneath an isothermal slab emits
/// `2 E_3(tau) sigma T^4` at the top of the slab. `tau = 0` gives 1 and
/// `tau -> infinity` gives 0.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for a negative or non-finite optical
/// depth.
///
/// Terms: PH-09-034
pub fn isothermal_transmittance(tau: OpticalDepth) -> Result<OpticalDepth, RadiativeError> {
    let t = tau.value();
    ensure_nonnegative("tau", t)?;
    Ok(OpticalDepth::new(2.0 * expint_en(3, t)))
}

/// Exact emissivity of an isothermal absorbing slab of optical depth `tau`:
/// `1 - 2 E_3(tau)`.
///
/// This is the fraction of a blackbody flux emitted by the slab at either face;
/// it tends to 0 as `tau -> 0` (with slope `2 tau` for small `tau`) and to 1 as
/// `tau -> infinity`. The formula is obtained by integrating
/// `exp(-tau/mu)` over the hemisphere with flux weight `2 mu dmu`.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for a negative or non-finite optical
/// depth.
///
/// Terms: PH-09-034
pub fn isothermal_emissivity(tau: OpticalDepth) -> Result<OpticalDepth, RadiativeError> {
    let t = tau.value();
    ensure_nonnegative("tau", t)?;
    Ok(OpticalDepth::new(1.0 - 2.0 * expint_en(3, t)))
}

/// Evaluates `E_n(x)` after the caller has checked `n` and `x`.
pub(crate) fn expint_en(order: u32, x: f64) -> f64 {
    if x == 0.0 {
        return match order {
            1 => f64::INFINITY,
            2 => 1.0,
            3 => 0.5,
            _ => 1.0 / (order as f64 - 1.0),
        };
    }
    match order {
        1 => expint_e1(x),
        2 => {
            let e1 = expint_e1(x);
            (-x).exp() - x * e1
        }
        3 => {
            let e1 = expint_e1(x);
            0.5 * ((1.0 - x) * (-x).exp() + x * x * e1)
        }
        _ => {
            let e3 = expint_en(3, x);
            ((-x).exp() - x * e3) / 3.0
        }
    }
}

/// `E_1(x)` for `x > 0`.
fn expint_e1(x: f64) -> f64 {
    if x <= 1.0 {
        // E_1(x) = -gamma - ln x - sum_{n>=1} (-x)^n / (n n!).
        let mut term = 1.0;
        let mut sum = 0.0;
        for n in 1..=100 {
            term *= -x / n as f64;
            let add = term / n as f64;
            sum += add;
            if add.abs() < 1.0e-19 {
                break;
            }
        }
        return -EULER_GAMMA - x.ln() - sum;
    }

    // Numerical Recipes continued fraction for E_1(x), x > 1.
    let mut b = x + 1.0;
    let mut c = 1.0e300_f64;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=500 {
        let fi = i as f64;
        let a = -fi * fi;
        b += 2.0;
        d = 1.0 / (a * d + b);
        c = b + a / c;
        let delta = c * d;
        h *= delta;
        if (delta - 1.0).abs() < 1.0e-16 {
            break;
        }
    }
    (-x).exp() * h
}
