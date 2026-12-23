//! Crystal orientations and orientation distributions.
//!
//! Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
//!
//! An [`Orientation`] is a rotation from the crystal local frame (c-axis = +z)
//! to the world frame (zenith = +z, azimuth 0 = +x). An
//! [`OrientationDistribution`] describes how crystal c-axes are distributed on
//! the unit sphere; the spin angle about the c-axis is always uniform on
//! `[0, 2π)` and independent of the axis.
//!
//! Continuous axis densities (`p(c)` in sr⁻¹) are:
//! - random: `p(c) = 1 / (4π)`;
//! - around zenith (plate tilt spread): von Mises–Fisher distribution
//!   `p(c) = κ exp(κ (c_z − 1)) / (2π (1 − e^{−2κ}))`
//!   (equivalent to `κ/(4π sinh κ) exp(κ c_z)`), whose large-κ rms tilt is
//!   `sqrt(2/κ)` radians;
//! - around horizon (column tilt spread): `p(c) = exp(−κ c_z²) / Z` with
//!   `Z = 2π ∫_{−1}^{1} exp(−κ μ²) dμ = 2π sqrt(π/κ) erf(sqrt κ)`.
//!
//! Exact horizontal plate and horizontal column orientations are degenerate
//! (delta) distributions; they have no finite density and are sampled with
//! the c-axis fixed to `+z` or to the horizontal plane respectively.

use core::f64::consts::PI;

use echo_core::math::{Mat3, Quat, Vec3};
use echo_core::rng::Rng;

use super::HaloError;

const TWO_PI: f64 = 2.0 * PI;

/// A crystal orientation: rotation from the crystal local frame to world.
///
/// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orientation(Quat<f64>);

impl Orientation {
    /// Identity orientation: c-axis along world `+z`, prism face 0 normal along `+x`.
    ///
    /// Terms: PH-08-054
    pub fn identity() -> Self {
        Self(Quat::identity())
    }

    /// Builds an orientation from a quaternion, normalizing it.
    ///
    /// Returns [`HaloError::InvalidOrientation`] when the quaternion is not
    /// finite or has zero norm.
    ///
    /// Terms: PH-08-054
    pub fn from_quat(q: Quat<f64>) -> Result<Self, HaloError> {
        let n = q.norm();
        if !(n.is_finite() && n > 1e-12) {
            return Err(HaloError::InvalidOrientation);
        }
        Ok(Self(q * (1.0 / n)))
    }

    /// Rotation by `angle` radians about `axis` (right-handed, axis need not
    /// be unit).
    ///
    /// Terms: PH-08-054
    pub fn from_axis_angle(axis: Vec3<f64>, angle: f64) -> Result<Self, HaloError> {
        let norm = axis.norm();
        if !(norm.is_finite() && norm > 1e-12) || !angle.is_finite() {
            return Err(HaloError::InvalidOrientation);
        }
        Ok(Self(Quat::from_axis_angle(axis, angle)))
    }

    /// The unit quaternion (local-to-world rotation).
    ///
    /// Terms: PH-08-054
    pub fn quat(self) -> Quat<f64> {
        self.0
    }

    /// Rotates a local-frame vector into world coordinates.
    ///
    /// Terms: PH-08-054
    pub fn local_to_world(self, v: Vec3<f64>) -> Vec3<f64> {
        self.0.rotate(v)
    }

    /// Rotates a world-frame vector into local (crystal) coordinates.
    ///
    /// Terms: PH-08-054
    pub fn world_to_local(self, v: Vec3<f64>) -> Vec3<f64> {
        self.0.conjugate().rotate(v)
    }

    /// The crystal c-axis in world coordinates.
    ///
    /// Terms: PH-08-054
    pub fn c_axis(self) -> Vec3<f64> {
        self.local_to_world(Vec3::new(0.0, 0.0, 1.0))
    }

    /// Composes this orientation with an additional world-frame rotation
    /// applied on the left (`world_rotation * self`).
    ///
    /// Terms: PH-08-054
    pub fn rotated_by(self, world_rotation: Quat<f64>) -> Result<Self, HaloError> {
        Self::from_quat(world_rotation * self.0)
    }

    /// Builds an orientation whose local axis `ez` maps to the given world
    /// `ez_world` and whose local `ex` is rotated by `spin` about it.
    pub(crate) fn from_axis_spin(c_axis: Vec3<f64>, spin: f64) -> Result<Self, HaloError> {
        let c = c_axis.normalized();
        let reference = if c.z.abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let e1 = (reference - c * reference.dot(c)).normalized();
        let e2 = c.cross(e1);
        let (s, cspin) = spin.sin_cos();
        let ex = e1 * cspin + e2 * s;
        let ey = e1 * (-s) + e2 * cspin;
        let m = Mat3::from_rows([[ex.x, ey.x, c.x], [ex.y, ey.y, c.y], [ex.z, ey.z, c.z]]);
        let q = Quat::from_mat3(m);
        Self::from_quat(q)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum AxisModel {
    Uniform,
    PlateHorizontal,
    ColumnHorizontal,
    AroundZenith(f64),
    AroundHorizon(f64),
}

/// Distribution of crystal orientations.
///
/// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientationDistribution {
    model: AxisModel,
}

impl OrientationDistribution {
    /// Uniform random orientation over SO(3) (random c-axis, uniform spin).
    ///
    /// Terms: PH-08-054
    pub fn random() -> Self {
        Self {
            model: AxisModel::Uniform,
        }
    }

    /// Hexagonal plates with basal faces exactly horizontal (c-axis along `+z`,
    /// which represents the crystal line since the right hexagonal prism is
    /// symmetric under `c → −c`), spin uniform.
    ///
    /// This is a degenerate distribution; [`Self::axis_density`] returns
    /// `None`.
    ///
    /// Terms: PH-08-113, PH-08-115
    pub fn plate_horizontal() -> Self {
        Self {
            model: AxisModel::PlateHorizontal,
        }
    }

    /// Hexagonal columns with c-axis exactly horizontal (azimuth uniform),
    /// spin uniform.
    ///
    /// This is a degenerate distribution; [`Self::axis_density`] returns
    /// `None`.
    ///
    /// Terms: PH-08-114
    pub fn column_horizontal() -> Self {
        Self {
            model: AxisModel::ColumnHorizontal,
        }
    }

    /// Tilted plates: von Mises–Fisher concentration `kappa > 0` around the
    /// zenith (`+z`). Larger `kappa` means tighter horizontal alignment; the
    /// rms tilt angle is about `sqrt(2 / kappa)` radians for large `kappa`.
    ///
    /// Terms: PH-08-113, PH-08-115
    pub fn around_zenith(kappa: f64) -> Result<Self, HaloError> {
        if !(kappa.is_finite() && kappa > 0.0) {
            return Err(HaloError::InvalidSpread);
        }
        Ok(Self {
            model: AxisModel::AroundZenith(kappa),
        })
    }

    /// Tilt spread around the horizontal plane with density
    /// `p(c) ∝ exp(−kappa c_z²)`, `kappa > 0`. Larger `kappa` keeps the
    /// c-axis closer to horizontal; rms `|c_z| ≈ 1/sqrt(2 kappa)` for large
    /// `kappa`.
    ///
    /// Terms: PH-08-114
    pub fn around_horizon(kappa: f64) -> Result<Self, HaloError> {
        if !(kappa.is_finite() && kappa > 0.0) {
            return Err(HaloError::InvalidSpread);
        }
        Ok(Self {
            model: AxisModel::AroundHorizon(kappa),
        })
    }

    pub(crate) fn validate(self) -> Result<(), HaloError> {
        match self.model {
            AxisModel::AroundZenith(k) | AxisModel::AroundHorizon(k) => {
                if k.is_finite() && k > 0.0 {
                    Ok(())
                } else {
                    Err(HaloError::InvalidSpread)
                }
            }
            _ => Ok(()),
        }
    }

    /// Axis probability density `p(c)` in sr⁻¹ at unit vector `c` (normalized
    /// internally).
    ///
    /// Returns `None` for the degenerate distributions
    /// [`Self::plate_horizontal`] and [`Self::column_horizontal`].
    ///
    /// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
    pub fn axis_density(&self, c_axis: Vec3<f64>) -> Option<f64> {
        let n = c_axis.norm();
        if !(n.is_finite() && n > 1e-12) {
            return None;
        }
        let mu = (c_axis.z / n).clamp(-1.0, 1.0);
        match self.model {
            AxisModel::Uniform => Some(1.0 / (4.0 * PI)),
            AxisModel::PlateHorizontal | AxisModel::ColumnHorizontal => None,
            AxisModel::AroundZenith(kappa) => {
                // kappa/(4 pi sinh kappa) exp(kappa mu)
                // = kappa exp(kappa (mu - 1)) / (2 pi (1 - exp(-2 kappa))).
                let one_minus = -(-2.0 * kappa).exp_m1();
                Some(kappa * (kappa * (mu - 1.0)).exp() / (TWO_PI * one_minus))
            }
            AxisModel::AroundHorizon(kappa) => {
                let integral = horizon_integral(kappa);
                Some((-kappa * mu * mu).exp() / (TWO_PI * integral))
            }
        }
    }

    /// Orientation probability density on SO(3) (per unit SO(3) volume),
    /// equal to `axis_density(c_axis) / (2π)`.
    ///
    /// Returns `None` for degenerate distributions.
    ///
    /// Terms: PH-08-054
    pub fn orientation_density(&self, orientation: &Orientation) -> Option<f64> {
        self.axis_density(orientation.c_axis()).map(|d| d / TWO_PI)
    }

    /// Samples one orientation using the counter-based generator.
    ///
    /// Dimensions used: 0, 1, 2, 3 (axis samples and spin); the entry-point
    /// sampler in [`super::trace_ray`] uses dimensions 4..=7 so the two can
    /// share the same `(pixel, sample_index)`.
    ///
    /// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
    pub fn sample(&self, rng: &Rng, pixel: u32, sample_index: u32) -> Orientation {
        let u0 = rng.uniform_f64(pixel, sample_index, 0);
        let u1 = rng.uniform_f64(pixel, sample_index, 1);
        let u2 = rng.uniform_f64(pixel, sample_index, 2);
        let spin = TWO_PI * rng.uniform_f64(pixel, sample_index, 3);

        let (axis, spin) = match self.model {
            AxisModel::Uniform => (uniform_sphere(u0, u1), spin),
            AxisModel::PlateHorizontal => (Vec3::new(0.0, 0.0, 1.0), spin),
            AxisModel::ColumnHorizontal => {
                let phi = TWO_PI * u0;
                (Vec3::new(phi.cos(), phi.sin(), 0.0), spin)
            }
            AxisModel::AroundZenith(kappa) => {
                let mu = sample_vmf_mu(kappa, u0);
                let phi = TWO_PI * u1;
                let r = (1.0 - mu * mu).max(0.0).sqrt();
                (Vec3::new(r * phi.cos(), r * phi.sin(), mu), spin)
            }
            AxisModel::AroundHorizon(kappa) => {
                let root = kappa.sqrt();
                let target = u0 * erf(root);
                let x = erf_inv(target);
                let magnitude = (x / root).clamp(0.0, 1.0);
                let mu = if u2 < 0.5 { magnitude } else { -magnitude };
                let phi = TWO_PI * u1;
                let r = (1.0 - mu * mu).max(0.0).sqrt();
                (Vec3::new(r * phi.cos(), r * phi.sin(), mu), spin)
            }
        };
        // `from_axis_spin` can only fail for non-finite inputs; all values
        // above are finite unit vectors. Fall back to identity defensively.
        Orientation::from_axis_spin(axis, spin).unwrap_or_else(|_| Orientation::identity())
    }
}

fn uniform_sphere(u0: f64, u1: f64) -> Vec3<f64> {
    let mu = 2.0 * u0 - 1.0;
    let phi = TWO_PI * u1;
    let r = (1.0 - mu * mu).max(0.0).sqrt();
    Vec3::new(r * phi.cos(), r * phi.sin(), mu)
}

/// Samples `mu` in `[-1, 1]` with density proportional to `exp(kappa mu)`.
fn sample_vmf_mu(kappa: f64, u: f64) -> f64 {
    if kappa < 1e-8 {
        return 2.0 * u - 1.0;
    }
    // Truncated exponential: y = kappa (1 - mu) in [0, 2 kappa].
    let one_minus = -(-2.0 * kappa).exp_m1();
    let z = u * one_minus;
    let y = -(-z).ln_1p();
    (1.0 - y / kappa).clamp(-1.0, 1.0)
}

/// `∫_{-1}^{1} exp(-kappa mu²) dmu`.
fn horizon_integral(kappa: f64) -> f64 {
    if kappa < 1e-4 {
        let k = kappa;
        2.0 * (1.0 - k / 3.0 + k * k / 10.0 - k * k * k / 42.0 + k * k * k * k / 216.0)
    } else {
        (PI / kappa).sqrt() * erf(kappa.sqrt())
    }
}

/// Error function `erf(x)` (max relative error near machine precision):
/// Taylor series for `|x| < 3`, continued fraction for `erf` complement above.
fn erf(x: f64) -> f64 {
    if x < 0.0 {
        return -erf(-x);
    }
    if x < 3.0 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        let mut n = 0.0;
        loop {
            n += 1.0;
            term *= 2.0 * x2 / (2.0 * n + 1.0);
            sum += term;
            if term.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        2.0 / PI.sqrt() * (-x2).exp() * sum
    } else {
        1.0 - erfc_continued_fraction(x)
    }
}

fn erfc_continued_fraction(x: f64) -> f64 {
    let mut f = x;
    for k in (1..=60).rev() {
        f = x + (k as f64 / 2.0) / f;
    }
    (-x * x).exp() / (PI.sqrt() * f)
}

/// Inverse error function for `p` in `[0, 1)`.
fn erf_inv(p: f64) -> f64 {
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 6.0;
    }
    let root_pi_over_2 = 0.5 * PI.sqrt();
    let mut x = if p < 0.2 {
        let p2 = p * p;
        root_pi_over_2 * p * (1.0 + p2 * (PI / 12.0 + p2 * 7.0 * PI * PI / 480.0))
    } else {
        // Winitzki (2008) initial approximation.
        let a = 0.147;
        let ln1p = (1.0 - p * p).ln();
        let t1 = 2.0 / (PI * a) + 0.5 * ln1p;
        let v = t1 * t1 - ln1p / a;
        if v > 0.0 { v.sqrt() - t1 } else { 0.0 }.max(0.0).sqrt()
    };
    // Newton iterations on erf(x) - p = 0.
    let scale = 2.0 / PI.sqrt();
    for _ in 0..12 {
        let f = erf(x) - p;
        let d = scale * (-x * x).exp();
        if !(d.is_finite() && d > 1e-300) {
            break;
        }
        let step = f / d;
        x -= step;
        if step.abs() <= 1e-15 * x.abs().max(1e-300) {
            break;
        }
    }
    x.max(0.0)
}
