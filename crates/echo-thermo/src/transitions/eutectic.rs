//! Eutectic phase fractions (lever rule) and Jackson–Hunt lamellar spacing.
//!
//! At the eutectic temperature the lever rule gives the fractions of alpha and
//! beta from compositions `C_alpha`, `C_E`, `C_beta`; the diffusion-controlled
//! lamellar spacing obeys `lambda^2 V = K` (Jackson & Hunt 1966; details
//! unverified).
//!
//! Terms: PH-06-050

use echo_core::units::Length;

use super::{TransitionsError, finite, positive};

/// Phase fractions `(f_alpha, f_beta)` at overall composition `c0` on the
/// eutectic tie line between `c_alpha` and `c_beta`.
///
/// Terms: PH-06-050
pub fn lever_rule_fractions(
    c0: f64,
    c_alpha: f64,
    c_beta: f64,
) -> Result<(f64, f64), TransitionsError> {
    let c0 = finite(c0, "overall composition")?;
    let ca = finite(c_alpha, "alpha composition")?;
    let cb = finite(c_beta, "beta composition")?;
    if ca >= cb {
        return Err(TransitionsError::OutOfRange {
            quantity: "tie-line compositions",
            bound: "C_alpha < C_beta",
        });
    }
    if c0 < ca || c0 > cb {
        return Err(TransitionsError::OutOfRange {
            quantity: "overall composition",
            bound: "C_alpha <= C0 <= C_beta",
        });
    }
    let f_beta = (c0 - ca) / (cb - ca);
    Ok((1.0 - f_beta, f_beta))
}

/// Fraction of primary alpha and eutectic liquid for a hypoeutectic alloy.
///
/// For `c0 < c_e`, `f_primary = (c_e - c0) / (c_e - c_alpha)` and the rest is
/// eutectic liquid. Returns `(f_primary_alpha, f_eutectic_liquid)`.
///
/// Terms: PH-06-050
pub fn primary_eutectic_fractions(
    c0: f64,
    c_eutectic: f64,
    c_alpha: f64,
) -> Result<(f64, f64), TransitionsError> {
    let c0 = finite(c0, "overall composition")?;
    let ce = finite(c_eutectic, "eutectic composition")?;
    let ca = finite(c_alpha, "alpha composition")?;
    if ca >= ce {
        return Err(TransitionsError::OutOfRange {
            quantity: "eutectic tie-line compositions",
            bound: "C_alpha < C_E",
        });
    }
    if c0 < ca || c0 > ce {
        return Err(TransitionsError::OutOfRange {
            quantity: "overall composition",
            bound: "C_alpha <= C0 <= C_E (hypoeutectic)",
        });
    }
    let f_primary = (ce - c0) / (ce - ca);
    Ok((f_primary, 1.0 - f_primary))
}

/// Jackson–Hunt lamellar spacing `lambda = sqrt(K / V)` for growth speed `V`
/// in m/s and constant `K` in m^3/s.
///
/// Terms: PH-06-050
pub fn lamellar_spacing(velocity: f64, jackson_hunt_k: f64) -> Result<Length, TransitionsError> {
    let v = positive(velocity, "growth velocity")?;
    let k = positive(jackson_hunt_k, "Jackson-Hunt constant")?;
    Ok(Length::new((k / v).sqrt()))
}

/// Composition field of alternating lamellae `c(x) = C_E + A cos(2 pi x / lambda)`
/// clamped to `[0, 1]`; `x` in m.
///
/// Terms: PH-06-050
pub fn lamellar_composition(
    x: f64,
    lambda: Length,
    mean: f64,
    amplitude: f64,
) -> Result<f64, TransitionsError> {
    let x = finite(x, "position")?;
    let lam = positive(lambda.value(), "lamellar spacing")?;
    let mean = finite(mean, "mean composition")?;
    let amp = finite(amplitude, "composition amplitude")?;
    Ok((mean + amp * (2.0 * core::f64::consts::PI * x / lam).cos()).clamp(0.0, 1.0))
}
