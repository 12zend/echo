//! Solute redistribution during directional solidification.
//!
//! With equilibrium partition coefficient `k = C_s / C_l` and initial composition `C₀`,
//! and `f_s` the solid fraction:
//!
//! - Equilibrium (lever rule, complete diffusion in both phases):
//!   `C_s = k C₀ / (1 − f_s (1 − k))`.
//! - Scheil (no diffusion in the solid, complete mixing in the liquid):
//!   `C_s = k C₀ (1 − f_s)^(k − 1)`.
//!
//! The Scheil result also follows from the liquid mass balance
//! `dC_l/df_s = −(k − 1) C_l / (1 − f_s)`, with `C_s = k C_l`. The numerical solution
//! integrates this ODE with a fourth-order Runge–Kutta scheme, which provides an
//! independent check of the closed form.
//!
//! Compositions are mass (or mole) fractions, dimensionless. The partition coefficient
//! `k` is a material value that must be provided; no default is given here.
//!
//! Terms: PH-06-049

use echo_core::units::Dimensionless;

/// Errors from the segregation formulas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SegregationError {
    /// Partition coefficient must be strictly positive.
    NonPositivePartition,
    /// Solid fraction must lie in `[0, 1)` for the Scheil form and `[0, 1]` for the lever rule.
    SolidFractionOutOfRange,
}

fn check(k: f64, fs: f64, upper_inclusive: bool) -> Result<(), SegregationError> {
    if k <= 0.0 {
        return Err(SegregationError::NonPositivePartition);
    }
    let ok = if upper_inclusive {
        (0.0..=1.0).contains(&fs)
    } else {
        (0.0..1.0).contains(&fs)
    };
    if !ok {
        return Err(SegregationError::SolidFractionOutOfRange);
    }
    Ok(())
}

/// Solid composition under the lever rule.
///
/// Terms: PH-06-049
pub fn lever_rule_solid(
    partition: Dimensionless,
    initial: Dimensionless,
    solid_fraction: Dimensionless,
) -> Result<Dimensionless, SegregationError> {
    let (partition, solid_fraction) = (partition.value(), solid_fraction.value());
    check(partition, solid_fraction, true)?;
    let c0 = initial.value();
    Ok(Dimensionless::new(
        partition * c0 / (1.0 - solid_fraction * (1.0 - partition)),
    ))
}

/// Solid composition under the Scheil model (closed form).
///
/// Terms: PH-06-049
pub fn scheil_solid(
    partition: Dimensionless,
    initial: Dimensionless,
    solid_fraction: Dimensionless,
) -> Result<Dimensionless, SegregationError> {
    let (partition, solid_fraction) = (partition.value(), solid_fraction.value());
    check(partition, solid_fraction, false)?;
    let c0 = initial.value();
    Ok(Dimensionless::new(
        partition * c0 * (1.0 - solid_fraction).powf(partition - 1.0),
    ))
}

/// Solid composition under the Scheil model from the liquid balance, integrated by RK4.
///
/// `steps` is the number of RK4 steps over `f_s ∈ [0, solid_fraction]`.
///
/// Terms: PH-06-049
pub fn scheil_solid_numerical(
    partition: Dimensionless,
    initial: Dimensionless,
    solid_fraction: Dimensionless,
    steps: usize,
) -> Result<Dimensionless, SegregationError> {
    let (partition, solid_fraction) = (partition.value(), solid_fraction.value());
    check(partition, solid_fraction, false)?;
    let steps = steps.max(1);
    // dC_l/df = −(k − 1) C_l / (1 − f)
    let rhs = |f: f64, cl: f64| -(partition - 1.0) * cl / (1.0 - f);
    let h = solid_fraction / steps as f64;
    let mut f = 0.0;
    let mut cl = initial.value();
    for _ in 0..steps {
        let k1 = rhs(f, cl);
        let k2 = rhs(f + 0.5 * h, cl + 0.5 * h * k1);
        let k3 = rhs(f + 0.5 * h, cl + 0.5 * h * k2);
        let k4 = rhs(f + h, cl + h * k3);
        cl += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        f += h;
    }
    Ok(Dimensionless::new(partition * cl))
}
