//! Quantities that vary over a surface or a volume: film thickness, temperature, groove direction.
//!
//! Terms: PH-08-052, PH-08-059

use std::sync::Arc;

use echo_core::formula::Formula;
use echo_core::math::{Mat3, Vec3};

use crate::volume::heterogeneous::Lattice;

/// World-to-local affine map of a placed phenomenon: `x_local = M x_world + t`.
///
/// Fields and volumes are stored in the frame of the object they belong to. A ray keeps its
/// parameter under this map, so distances along it stay in world metres.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToLocal {
    /// Linear part.
    pub linear: Mat3<f64>,
    /// Translation, m.
    pub translation: Vec3<f64>,
}

impl ToLocal {
    /// Identity: the local frame is the world.
    pub fn identity() -> Self {
        Self {
            linear: Mat3::identity(),
            translation: Vec3::zero(),
        }
    }

    /// Point in the local frame.
    pub fn point(&self, p: Vec3<f64>) -> Vec3<f64> {
        self.linear.mul_vec(p) + self.translation
    }

    /// Direction in the local frame (not normalised, so that ray parameters are kept).
    pub fn vector(&self, v: Vec3<f64>) -> Vec3<f64> {
        self.linear.mul_vec(v)
    }

    /// `self` after `first`: the map `x → self(first(x))`.
    pub fn after(&self, first: &Self) -> Self {
        let columns = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ]
        .map(|e| self.vector(first.vector(e)));
        let row = |f: fn(&Vec3<f64>) -> f64| [f(&columns[0]), f(&columns[1]), f(&columns[2])];
        Self {
            linear: Mat3::from_rows([row(|c| c.x), row(|c| c.y), row(|c| c.z)]),
            translation: self.point(first.translation),
        }
    }
}

/// Scalar function of position in the local frame. Tables are linear between their nodes and
/// constant beyond their ends.
///
/// Terms: PH-08-052, PH-08-059
#[derive(Debug, Clone, PartialEq)]
pub enum ScalarField {
    /// The same value everywhere.
    Uniform(f64),
    /// Function of the coordinate along `axis` (unit) from `origin`; node `k` is at `k · step`.
    Axial {
        /// Coordinate zero.
        origin: Vec3<f64>,
        /// Unit direction.
        axis: Vec3<f64>,
        /// Node spacing, m.
        step: f64,
        /// Node values.
        values: Arc<[f64]>,
    },
    /// Function of the distance from the line through `center` along `axis` (unit).
    Radial {
        /// Point of the line.
        center: Vec3<f64>,
        /// Unit direction of the line.
        axis: Vec3<f64>,
        /// Node spacing, m.
        step: f64,
        /// Node values.
        values: Arc<[f64]>,
    },
    /// Trilinear lattice; zero outside.
    Grid(Arc<Lattice>),
    /// Formula of `x`, `y` and `z` limited to values from 0 to `max`.
    Formula {
        /// Formula.
        formula: Arc<Formula>,
        /// Largest value.
        max: f64,
    },
}

impl ScalarField {
    /// Value at the local point `p`.
    ///
    /// Terms: PH-08-052
    pub fn at(&self, p: Vec3<f64>) -> f64 {
        match self {
            Self::Uniform(v) => *v,
            Self::Axial {
                origin,
                axis,
                step,
                values,
            } => table(values, (p - *origin).dot(*axis) / step),
            Self::Radial {
                center,
                axis,
                step,
                values,
            } => {
                let d = p - *center;
                table(values, (d - *axis * d.dot(*axis)).norm() / step)
            }
            Self::Grid(l) => l.trilinear(p),
            Self::Formula { formula, max } => formula.at(&[p.x, p.y, p.z]).clamp(0.0, *max),
        }
    }

    /// Largest value.
    pub fn max(&self) -> f64 {
        match self {
            Self::Uniform(v) => *v,
            Self::Axial { values, .. } | Self::Radial { values, .. } => {
                values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            }
            Self::Grid(l) => l.max(),
            Self::Formula { max, .. } => *max,
        }
    }
}

fn table(values: &[f64], x: f64) -> f64 {
    let last = values.len() - 1;
    if x.is_nan() || x <= 0.0 {
        return values[0];
    }
    let i = x.floor();
    if i >= last as f64 {
        return values[last];
    }
    let (k, f) = (i as usize, x - i);
    values[k] * (1.0 - f) + values[k + 1] * f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_interpolate_and_clamp() {
        let f = ScalarField::Axial {
            origin: Vec3::new(0.0, 1.0, 0.0),
            axis: Vec3::new(0.0, 1.0, 0.0),
            step: 0.5,
            values: vec![2.0, 4.0, 8.0].into(),
        };
        let at = |y: f64| f.at(Vec3::new(9.0, y, -3.0));
        assert_eq!([at(0.0), at(1.25), at(1.75), at(7.0)], [2.0, 3.0, 6.0, 8.0]);
        assert_eq!(f.max(), 8.0);
    }

    #[test]
    fn maps_compose() {
        let a = ToLocal {
            linear: Mat3::from_rows([[0.0, 2.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            translation: Vec3::new(1.0, 0.0, 0.0),
        };
        let b = ToLocal {
            linear: Mat3::from_rows([[1.0, 0.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            translation: Vec3::new(0.0, 5.0, 0.0),
        };
        let p = Vec3::new(0.3, -0.7, 1.1);
        let (x, y) = (a.after(&b).point(p), a.point(b.point(p)));
        assert!((x - y).norm() < 1e-14);
    }
}
