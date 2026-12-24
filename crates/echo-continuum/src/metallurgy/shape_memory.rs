//! Shape memory effect: reverse transformation between A_s and A_f (cosine
//! interpolation, Liang & Rogers type) and the recovered/residual strain.
//!
//! Terms: PH-04-040

use echo_core::units::{Dimensionless, Temperature};

use super::{MetallurgyError, Result, positive};

/// Reverse-transformation fraction `ξ(T)`:
/// 0 at `T ≤ A_s`, 1 at `T ≥ A_f`, and
/// `0.5 [1 − cos(π (T − A_s)/(A_f − A_s))]` in between.
///
/// Terms: PH-04-040
pub fn reverse_fraction(
    temperature: Temperature,
    a_s: Temperature,
    a_f: Temperature,
) -> Result<Dimensionless> {
    let as_ = a_s.value();
    let af = a_f.value();
    let t = temperature.value();
    if !(af > as_ && positive(as_)) {
        return Err(MetallurgyError::InvalidInput(
            "shape-memory temperatures need 0 < A_s < A_f",
        ));
    }
    if t <= as_ {
        return Ok(Dimensionless::new(0.0));
    }
    if t >= af {
        return Ok(Dimensionless::new(1.0));
    }
    let u = (t - as_) / (af - as_);
    let xi = 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
    Ok(Dimensionless::new(xi.clamp(0.0, 1.0)))
}

/// Recovered strain `ε_rec = ε_tr ξ`.
///
/// Terms: PH-04-040
pub fn recovery_strain(
    transformation_strain: Dimensionless,
    reverse_fraction: Dimensionless,
) -> Result<Dimensionless> {
    let e = transformation_strain.value();
    let xi = reverse_fraction.value();
    if e < 0.0 || !(0.0..=1.0).contains(&xi) {
        return Err(MetallurgyError::OutOfRange(
            "recovery needs ε_tr ≥ 0 and 0 ≤ ξ ≤ 1",
        ));
    }
    Ok(Dimensionless::new(e * xi))
}

/// Residual strain `ε_res = ε_tr (1 − ξ)`.
///
/// Terms: PH-04-040
pub fn residual_strain(
    transformation_strain: Dimensionless,
    reverse_fraction: Dimensionless,
) -> Result<Dimensionless> {
    let e = transformation_strain.value();
    let xi = reverse_fraction.value();
    if e < 0.0 || !(0.0..=1.0).contains(&xi) {
        return Err(MetallurgyError::OutOfRange(
            "residual strain needs ε_tr ≥ 0 and 0 ≤ ξ ≤ 1",
        ));
    }
    Ok(Dimensionless::new(e * (1.0 - xi)))
}
