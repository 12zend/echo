//! Uniform (normal) flow in a rectangular channel, discharge in `m^3 s^-1`.
//!
//! The SI Manning formula `Q = (1/n) A R_h^(2/3) S^(1/2)` is from Chow (1959),
//! *Open-Channel Hydraulics*. The edition and table values are unverified against
//! the text.
//!
//! Terms: PH-10-029

use echo_core::units::{Dim, Length, Quantity};
use typenum::{N1, P3, Z0};

use super::RiverError;
use crate::shallow_water::ManningRoughness;

/// Volumetric discharge `Q`, units m^3 s^-1.
///
/// Terms: PH-10-029
pub type VolumetricFlow<T = f64> = Quantity<Dim<P3, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Discharge of a rectangular channel in uniform flow, `Q = (1/n) A R_h^(2/3) S^(1/2)`
/// with `A = B y` and `R_h = B y / (B + 2 y)`.
///
/// `slope` is the dimensionless bed slope `S > 0`.
///
/// Terms: PH-10-029
pub fn uniform_discharge_rectangular(
    depth: Length<f64>,
    width: Length<f64>,
    slope: f64,
    roughness: ManningRoughness,
) -> Result<VolumetricFlow<f64>, RiverError> {
    let y = depth.value();
    let b = width.value();
    let n = roughness.value();
    if ![y, b, slope, n].iter().all(|v| v.is_finite())
        || y <= 0.0
        || b <= 0.0
        || slope <= 0.0
        || n <= 0.0
    {
        return Err(RiverError::OutOfRange);
    }
    let area = b * y;
    let r_h = area / (b + 2.0 * y);
    Ok(VolumetricFlow::new(
        area * r_h.powf(2.0 / 3.0) * slope.sqrt() / n,
    ))
}
