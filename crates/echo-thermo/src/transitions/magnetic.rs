//! Mean-field magnetic ordering: Weiss Curie temperature and Bragg–Williams
//! spin-1/2 magnetization.
//!
//! `T_C = z J / k_B`; `m = tanh((T_C / T) m)` below `T_C` (Weiss 1907;
//! bibliographic details unverified).
//!
//! Terms: PH-06-029

use echo_core::units::{Energy, Temperature};

use super::{TransitionsError, finite, positive};

/// Mean-field Curie temperature `T_C = z J / k_B`.
///
/// `exchange` is the effective exchange energy per bond (J) and `k_b` is the
/// Boltzmann constant in J/K (supplied from the parameter registry by callers).
///
/// Terms: PH-06-029
pub fn curie_temperature(
    coordination: f64,
    exchange: Energy,
    k_b: f64,
) -> Result<Temperature, TransitionsError> {
    let z = positive(coordination, "coordination number")?;
    let j = positive(exchange.value(), "exchange energy")?;
    let kb = positive(k_b, "Boltzmann constant")?;
    Ok(Temperature::new(z * j / kb))
}

/// Mean-field spin-1/2 magnetization `m(T)` in `[0, 1]` for zero field.
///
/// Returns 0 at and above `T_C`. The solution below `T_C` is the positive root
/// of `m = tanh((T_C / T) m)` found by bisection.
///
/// Terms: PH-06-029
pub fn mean_field_magnetization(
    temperature: Temperature,
    curie_temperature: Temperature,
) -> Result<f64, TransitionsError> {
    let t = positive(temperature.value(), "temperature")?;
    let tc = positive(curie_temperature.value(), "Curie temperature")?;
    if t >= tc {
        return Ok(0.0);
    }
    let ratio = tc / t;
    let f = |m: f64| ratio * m - m.atanh();
    let mut lo = 0.0_f64;
    let mut hi = 1.0 - 1.0e-15_f64;
    if f(hi) > 0.0 {
        return Err(TransitionsError::NoSolution {
            quantity: "mean-field magnetization",
        });
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Landau/mean-field critical amplitude `m ≈ sqrt(3 (1 - T/T_C))` just below `T_C`.
///
/// Terms: PH-06-029
pub fn mean_field_critical_amplitude(
    temperature: Temperature,
    curie_temperature: Temperature,
) -> Result<f64, TransitionsError> {
    let t = positive(temperature.value(), "temperature")?;
    let tc = positive(curie_temperature.value(), "Curie temperature")?;
    if t >= tc {
        return Ok(0.0);
    }
    Ok((3.0 * (1.0 - t / tc)).sqrt())
}

/// Zero-field susceptibility from the linear response of `m = tanh((h + T_C m) / T)`
/// at small field, `chi = 1 / (T/T_C - 1)` below or above `T_C` (dimensionless).
///
/// Terms: PH-06-029
pub fn reduced_susceptibility(
    temperature: Temperature,
    curie_temperature: Temperature,
) -> Result<f64, TransitionsError> {
    let t = positive(temperature.value(), "temperature")?;
    let tc = positive(curie_temperature.value(), "Curie temperature")?;
    let reduced = t / tc;
    Ok(1.0 / (reduced - 1.0).abs().max(1.0e-12))
}

/// Transverse-field or field-biased magnetization solved from
/// `m = tanh((h + T_C m) / T)` for a dimensionless field `h`.
///
/// Terms: PH-06-029
pub fn magnetization_in_field(
    temperature: Temperature,
    curie_temperature: Temperature,
    field_h: f64,
) -> Result<f64, TransitionsError> {
    let t = positive(temperature.value(), "temperature")?;
    let tc = positive(curie_temperature.value(), "Curie temperature")?;
    let h = finite(field_h, "reduced field")?;
    let ratio = tc / t;
    let offset = h / t;
    // Fixed-point iteration with damping; the map is monotonic and bounded.
    let mut m = (offset + ratio * 0.0).tanh();
    for _ in 0..200 {
        let next = (offset + ratio * m).tanh();
        if (next - m).abs() < 1.0e-14 {
            return Ok(next);
        }
        m = 0.5 * (m + next);
    }
    Err(TransitionsError::NoSolution {
        quantity: "magnetization in field",
    })
}
