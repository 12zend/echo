//! Diamagnetic levitation, Earnshaw's theorem and the linear stability of induced bodies.
//!
//! A small body with volume susceptibility `chi` in a field `B` has energy
//! `U = -chi V B^2 / (2 mu0)` and force `F = (chi V / (2 mu0)) grad(B^2)`.
//! For `chi < 0` the force points toward weaker field. Vertical equilibrium above a
//! magnet requires `|B dB/dz| = mu0 rho g / |chi|`. Because `grad^2(B^2) = 2 |grad B|^2 > 0`
//! in a current-free region, the diamagnetic potential has positive Laplacian and can
//! have a local minimum, whereas a fixed permanent dipole has `U = -m . B` with
//! `grad^2 U = 0` (Earnshaw 1842, edition unverified) and cannot have a strict minimum.
//!
//! Terms: PH-07-021, PH-07-063

use echo_core::units::{Acceleration, Density, Force, Length, Volume};

use crate::plasma::constants::MU_0;

use super::magnet::CylinderMagnet;
use super::{
    B2Gradient, MagneticFieldGradient, MagneticFluxDensity, MagnetismError, ensure_finite,
};
use super::{negative, positive};

/// Vertical equilibrium condition `|B dB/dz| = mu0 rho g / |chi|`, in T^2 m^-1.
///
/// Only valid for `chi != 0`; returns `InvalidParameter` otherwise.
///
/// Terms: PH-07-063
pub fn levitation_required_b_db_dz(
    susceptibility: f64,
    density: Density,
    gravity: Acceleration,
) -> Result<B2Gradient, MagnetismError> {
    if !susceptibility.is_finite() || susceptibility == 0.0 {
        return Err(MagnetismError::InvalidParameter("susceptibility"));
    }
    if !positive(density.value()) || !positive(gravity.value()) {
        return Err(MagnetismError::InvalidParameter("density or gravity"));
    }
    ensure_finite(density.value(), "density")?;
    ensure_finite(gravity.value(), "gravity")?;
    Ok(B2Gradient::new(
        MU_0 * density.value() * gravity.value() / susceptibility.abs(),
    ))
}

/// Force on a linearly induced body from the gradient of `B^2`, N.
///
/// `grad_b_squared` is `grad(B^2)` in T^2 m^-1. `chi > 0` pulls toward stronger field,
/// `chi < 0` pushes toward weaker field.
///
/// Terms: PH-07-021, PH-07-063
pub fn diamagnetic_force(
    susceptibility: f64,
    volume: Volume,
    grad_b_squared: [B2Gradient; 3],
) -> Result<[Force; 3], MagnetismError> {
    if !susceptibility.is_finite() {
        return Err(MagnetismError::InvalidParameter("susceptibility"));
    }
    if !positive(volume.value()) || !volume.value().is_finite() {
        return Err(MagnetismError::InvalidParameter("volume"));
    }
    let pref = susceptibility * volume.value() / (2.0 * MU_0);
    Ok(grad_b_squared.map(|g| Force::new(pref * g.value())))
}

/// Vertical force per unit volume on a diamagnet above the axis of a cylinder magnet,
/// with the body at height `z` above the magnet center, N m^-3.
///
/// The net force is `F_z / V = chi / mu0 * B_z dB_z/dz - rho g`; positive is upward.
///
/// Terms: PH-07-063
pub fn axial_diamagnetic_net_force_per_volume(
    magnet: &CylinderMagnet,
    susceptibility: f64,
    density: Density,
    gravity: Acceleration,
    z: Length,
) -> Result<f64, MagnetismError> {
    ensure_finite(susceptibility, "susceptibility")?;
    ensure_finite(z.value(), "z")?;
    let b = magnet.axial_field(z).value();
    let db = magnet.axial_field_gradient(z).value();
    Ok(susceptibility / MU_0 * b * db - density.value() * gravity.value())
}

/// Finds the stable levitation height `z > L/2` above a cylinder magnet where the net
/// vertical force on a diamagnetic body vanishes.
///
/// The search bracket is `[L/2 + tolerance, z_max]`. A root is accepted only if the
/// force slope is negative (stable vertically, `dF_z/dz < 0`).
///
/// Terms: PH-07-063
pub fn cylinder_levitation_height(
    magnet: &CylinderMagnet,
    susceptibility: f64,
    density: Density,
    gravity: Acceleration,
    z_max: Length,
) -> Result<Length, MagnetismError> {
    if !negative(susceptibility) {
        return Err(MagnetismError::InvalidParameter(
            "diamagnetic body needs susceptibility < 0",
        ));
    }
    let half = 0.5 * magnet.length().value();
    let lo_start = half + 1.0e-9 * magnet.radius().value().max(half);
    let zhi = z_max.value();
    if zhi <= lo_start || !zhi.is_finite() {
        return Err(MagnetismError::InvalidParameter("z_max"));
    }
    let f = |z: f64| -> Result<f64, MagnetismError> {
        axial_diamagnetic_net_force_per_volume(
            magnet,
            susceptibility,
            density,
            gravity,
            Length::new(z),
        )
    };
    // The upward force is positive near the magnet and negative far away when levitation
    // is possible. Scan a coarse grid to find a sign change with negative slope.
    let n = 400;
    let mut prev_z = lo_start;
    let mut prev_f = f(prev_z)?;
    let mut bracket: Option<(f64, f64)> = None;
    for i in 1..=n {
        let z = lo_start + (zhi - lo_start) * i as f64 / n as f64;
        let fz = f(z)?;
        if prev_f > 0.0 && fz <= 0.0 {
            bracket = Some((prev_z, z));
            break;
        }
        prev_z = z;
        prev_f = fz;
    }
    let (mut lo, mut hi) = bracket.ok_or(MagnetismError::NoEquilibrium)?;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid)? > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let root = 0.5 * (lo + hi);
    let eps = 1.0e-6 * root.max(1.0e-3);
    let slope = (f(root + eps)? - f(root - eps)?) / (2.0 * eps);
    if !negative(slope) {
        return Err(MagnetismError::NoEquilibrium);
    }
    Ok(Length::new(root))
}

/// Laplacian of the scalar `B^2` computed with central differences, used to check
/// `grad^2(B^2) = 2 |grad B|^2` (the diamagnetic counterpart of Earnshaw's theorem).
///
/// The field callback returns `B` at a position in metres.
///
/// Terms: PH-07-021, PH-07-063
pub fn laplacian_b_squared<F>(field: F, position: [f64; 3], h: f64) -> Result<f64, MagnetismError>
where
    F: Fn([f64; 3]) -> Result<[MagneticFluxDensity; 3], MagnetismError>,
{
    if !positive(h) || !h.is_finite() {
        return Err(MagnetismError::InvalidParameter("h"));
    }
    let norm2 = |p: [f64; 3]| -> Result<f64, MagnetismError> {
        let b = field(p)?;
        let x = b[0].value();
        let y = b[1].value();
        let z = b[2].value();
        Ok(x * x + y * y + z * z)
    };
    let mut lap = 0.0;
    for k in 0..3 {
        let mut pp = position;
        let mut pm = position;
        pp[k] += h;
        pm[k] -= h;
        lap += (norm2(pp)? - 2.0 * norm2(position)? + norm2(pm)?) / (h * h);
    }
    Ok(lap)
}

/// Central-difference gradient of `B^2`, T^2 m^-1, for tests and diagnostics.
///
/// Terms: PH-07-063
pub fn gradient_b_squared<F>(
    field: F,
    position: [f64; 3],
    h: f64,
) -> Result<[B2Gradient; 3], MagnetismError>
where
    F: Fn([f64; 3]) -> Result<[MagneticFluxDensity; 3], MagnetismError>,
{
    if !positive(h) || !h.is_finite() {
        return Err(MagnetismError::InvalidParameter("h"));
    }
    let norm2 = |p: [f64; 3]| -> Result<f64, MagnetismError> {
        let b = field(p)?;
        Ok(b[0].value().powi(2) + b[1].value().powi(2) + b[2].value().powi(2))
    };
    let mut out = [0.0; 3];
    for k in 0..3 {
        let mut pp = position;
        let mut pm = position;
        pp[k] += h;
        pm[k] -= h;
        out[k] = (norm2(pp)? - norm2(pm)?) / (2.0 * h);
    }
    Ok(out.map(B2Gradient::new))
}

/// Helper returning a field gradient alias dimensioned as `T m^-1` from a numeric value.
///
/// Terms: PH-07-063
pub fn field_gradient(value: f64) -> MagneticFieldGradient {
    MagneticFieldGradient::new(value)
}
