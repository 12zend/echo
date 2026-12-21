//! Paraxial (first-order) trace: effective and back focal lengths.
//!
//! Uses reduced quantities `y` (height) and `nu = n u` (reduced angle).
//! Refraction at a surface: `nu' = nu - y * phi`, with `phi = (n' - n) / R`.
//! Transfer over thickness `t` in medium `n'`: `y' = y + (nu' / n') t`.
//!
//! Terms: PH-08-047

use echo_core::units::Length;

use super::{Lens, LensError};

/// First-order properties of a lens at one wavelength.
///
/// Terms: PH-08-047
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Paraxial {
    /// Effective focal length, measured from the principal plane. Positive for a converging lens.
    pub effective_focal_length: Length<f64>,
    /// Back focal length, measured from the last vertex to the image-side focus.
    pub back_focal_length: Length<f64>,
}

impl Lens {
    /// Paraxial focal lengths for a collimated input (object at infinity) at wavelength `lambda`.
    ///
    /// Terms: PH-08-047
    pub fn paraxial(&self, lambda: Length<f64>) -> Result<Paraxial, LensError> {
        let n = self.refractive_indices(lambda)?;
        let surfaces = self.surfaces();
        let last = surfaces.len() - 1;

        // Unit height at the first surface, zero reduced angle (collimated input).
        let mut y = 1.0_f64;
        let mut nu = 0.0_f64;
        for (i, s) in surfaces.iter().enumerate() {
            let r = s.radius.value();
            let power = if r == 0.0 { 0.0 } else { (n[i + 1] - n[i]) / r };
            nu -= y * power;
            if i < last {
                y += nu / n[i + 1] * s.thickness.value();
            }
        }
        let u_final = nu / n[surfaces.len()];
        Ok(Paraxial {
            effective_focal_length: Length::new(-1.0 / u_final),
            back_focal_length: Length::new(-y / u_final),
        })
    }
}
