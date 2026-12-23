//! On-axis fields of uniformly magnetized cylinders and rectangular prisms.
//!
//! Both shapes are replaced by bound surface current / magnetic charge sheets.
//! For a uniformly magnetized cylinder of radius `R`, length `L` centered at `z = 0`
//! with magnetization `M` along `+z`, the axial flux density everywhere on the axis is
//! `B_z(z) = mu0 M / 2 [ f(z + L/2) - f(z - L/2) ]`, `f(d) = d / sqrt(R^2 + d^2)`.
//! This is the integral of circular loop fields with current sheet `K = M` on the side.
//!
//! For a rectangular prism with half widths `a`, `b` and length `L`:
//! `B_z(z) = mu0 (M + H_z)` with `H_z = M / pi [ F(z - L/2) - F(z + L/2) ]` and
//! `F(d) = atan2(a b, d sqrt(a^2 + b^2 + d^2))` (magnetic charge sheets on the ends).
//!
//! Terms: PH-07-012

use std::f64::consts::PI;

use echo_core::units::Length;

use crate::plasma::constants::MU_0;

use super::positive;
use super::{
    MagneticDipoleMoment, MagneticFieldGradient, MagneticFluxDensity, MagnetismError, Magnetization,
};

/// Uniformly magnetized cylinder (magnetization along the cylinder axis `z`).
///
/// Terms: PH-07-012
#[derive(Debug, Clone, Copy)]
pub struct CylinderMagnet {
    magnetization: Magnetization,
    radius: Length,
    length: Length,
}

impl CylinderMagnet {
    /// Validates `magnetization`, `radius > 0` and `length > 0`.
    ///
    /// Terms: PH-07-012
    pub fn new(
        magnetization: Magnetization,
        radius: Length,
        length: Length,
    ) -> Result<Self, MagnetismError> {
        if !positive(radius.value()) || !radius.value().is_finite() {
            return Err(MagnetismError::InvalidParameter("radius"));
        }
        if !positive(length.value()) || !length.value().is_finite() {
            return Err(MagnetismError::InvalidParameter("length"));
        }
        if !magnetization.value().is_finite() {
            return Err(MagnetismError::InvalidParameter("magnetization"));
        }
        Ok(Self {
            magnetization,
            radius,
            length,
        })
    }

    /// Magnetization, A m^-1.
    ///
    /// Terms: PH-07-012
    pub fn magnetization(&self) -> Magnetization {
        self.magnetization
    }

    /// Radius, m.
    ///
    /// Terms: PH-07-012
    pub fn radius(&self) -> Length {
        self.radius
    }

    /// Length, m.
    ///
    /// Terms: PH-07-012
    pub fn length(&self) -> Length {
        self.length
    }

    /// Total dipole moment `M pi R^2 L` along `+z`, A m^2.
    ///
    /// Terms: PH-07-012
    pub fn dipole_moment(&self) -> MagneticDipoleMoment {
        let r = self.radius.value();
        MagneticDipoleMoment::new(self.magnetization.value() * PI * r * r * self.length.value())
    }

    /// Axial flux density `B_z(z)`, T (includes the material interior).
    ///
    /// Terms: PH-07-012
    pub fn axial_field(&self, z: Length) -> MagneticFluxDensity {
        let r = self.radius.value();
        let half = 0.5 * self.length.value();
        let m = self.magnetization.value();
        let f = |d: f64| d / (r * r + d * d).sqrt();
        let zz = z.value();
        MagneticFluxDensity::new(0.5 * MU_0 * m * (f(zz + half) - f(zz - half)))
    }

    /// Axial gradient `dB_z/dz(z)`, T m^-1.
    ///
    /// Terms: PH-07-012, PH-07-063
    pub fn axial_field_gradient(&self, z: Length) -> MagneticFieldGradient {
        let r = self.radius.value();
        let half = 0.5 * self.length.value();
        let m = self.magnetization.value();
        let df = |d: f64| r * r / (r * r + d * d).powf(1.5);
        let zz = z.value();
        MagneticFieldGradient::new(0.5 * MU_0 * m * (df(zz + half) - df(zz - half)))
    }

    /// Axial field of a stack of `n` identical cylinders along `z`, T.
    ///
    /// Terms: PH-07-012
    pub fn axial_field_stack(&self, n: usize, z: Length) -> MagneticFluxDensity {
        let mut b = 0.0;
        let l = self.length.value();
        for i in 0..n {
            let offset = z.value() - ((i as f64) - 0.5 * (n as f64 - 1.0)) * l;
            b += self.axial_field(Length::new(offset)).value();
        }
        MagneticFluxDensity::new(b)
    }
}

/// Uniformly magnetized rectangular prism (magnetization along `z`).
///
/// Terms: PH-07-012
#[derive(Debug, Clone, Copy)]
pub struct RectangularMagnet {
    magnetization: Magnetization,
    half_width_x: Length,
    half_width_y: Length,
    length: Length,
}

impl RectangularMagnet {
    /// Validates positive widths and length.
    ///
    /// Terms: PH-07-012
    pub fn new(
        magnetization: Magnetization,
        half_width_x: Length,
        half_width_y: Length,
        length: Length,
    ) -> Result<Self, MagnetismError> {
        for (v, name) in [
            (half_width_x.value(), "half_width_x"),
            (half_width_y.value(), "half_width_y"),
            (length.value(), "length"),
        ] {
            if !positive(v) || !v.is_finite() {
                return Err(MagnetismError::InvalidParameter(name));
            }
        }
        if !magnetization.value().is_finite() {
            return Err(MagnetismError::InvalidParameter("magnetization"));
        }
        Ok(Self {
            magnetization,
            half_width_x,
            half_width_y,
            length,
        })
    }

    /// Total dipole moment `M (2a)(2b) L` along `+z`, A m^2.
    ///
    /// Terms: PH-07-012
    pub fn dipole_moment(&self) -> MagneticDipoleMoment {
        MagneticDipoleMoment::new(
            self.magnetization.value()
                * 4.0
                * self.half_width_x.value()
                * self.half_width_y.value()
                * self.length.value(),
        )
    }

    /// Axial flux density `B_z(z)`, T (includes the material interior).
    ///
    /// Terms: PH-07-012
    pub fn axial_field(&self, z: Length) -> MagneticFluxDensity {
        let a = self.half_width_x.value();
        let b = self.half_width_y.value();
        let half = 0.5 * self.length.value();
        let m = self.magnetization.value();
        let big_f = |d: f64| {
            if d == 0.0 {
                0.0
            } else {
                (a * b / (d * (a * a + b * b + d * d).sqrt())).atan()
            }
        };
        let zz = z.value();
        let h = (m / PI) * (big_f(zz - half) - big_f(zz + half));
        let inside = zz.abs() < half;
        MagneticFluxDensity::new(MU_0 * if inside { m + h } else { h })
    }
}
