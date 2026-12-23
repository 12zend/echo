//! Magnetic dipoles, wire fields and superposition.
//!
//! Dipole field (Jackson, *Classical Electrodynamics*, 3rd ed., unverified page):
//! `B(r) = (mu0 / 4 pi r^3) (3 (m . r_hat) r_hat - m)`.
//! The force on dipole 2 from dipole 1 at separation `r` is `F = grad(m2 . B1)`:
//! `F = 3 mu0 / (4 pi r^4) [(m1.m2) r_hat + (m1.r_hat) m2 + (m2.r_hat) m1
//!      - 5 (m1.r_hat)(m2.r_hat) r_hat]`.
//! The torque on a dipole is `tau = m x B`.
//!
//! Terms: PH-07-012, PH-07-034

use std::f64::consts::PI;

use echo_core::units::{ElectricCurrent, Energy, Force, Length};

use crate::plasma::constants::MU_0;

use super::{MagneticDipoleMoment, MagneticFluxDensity, MagnetismError, Torque, ensure_finite};

/// A point dipole with a position and a moment vector.
///
/// Terms: PH-07-012
#[derive(Debug, Clone, Copy)]
pub struct Dipole {
    /// Position of the dipole, m.
    pub position: [Length; 3],
    /// Dipole moment vector `(m_x, m_y, m_z)`, A m^2.
    pub moment: [MagneticDipoleMoment; 3],
}

/// Superposition of point dipoles.
///
/// Terms: PH-07-012
#[derive(Debug, Clone, Default)]
pub struct DipoleEnsemble {
    dipoles: Vec<Dipole>,
}

impl DipoleEnsemble {
    /// Creates an empty ensemble.
    ///
    /// Terms: PH-07-012
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a dipole and returns `&mut self` for chaining.
    ///
    /// Terms: PH-07-012
    pub fn push(&mut self, dipole: Dipole) -> &mut Self {
        self.dipoles.push(dipole);
        self
    }

    /// Total dipole moment (sum of all moments), A m^2.
    ///
    /// Terms: PH-07-012
    pub fn total_moment(&self) -> [MagneticDipoleMoment; 3] {
        let mut sum = [0.0; 3];
        for d in &self.dipoles {
            for (acc, m) in sum.iter_mut().zip(d.moment.iter()) {
                *acc += m.value();
            }
        }
        sum.map(MagneticDipoleMoment::new)
    }

    /// Superposed field at `eval`, T.
    ///
    /// Returns `ZeroSeparation` if `eval` coincides with a dipole.
    ///
    /// Terms: PH-07-012
    pub fn field(&self, eval: [Length; 3]) -> Result<[MagneticFluxDensity; 3], MagnetismError> {
        let mut b = [0.0; 3];
        let p = eval.map(|c| c.value());
        for d in &self.dipoles {
            let q = d.position.map(|c| c.value());
            let offset = [
                Length::new(p[0] - q[0]),
                Length::new(p[1] - q[1]),
                Length::new(p[2] - q[2]),
            ];
            let bd = dipole_field_offset(d.moment, offset)?;
            for k in 0..3 {
                b[k] += bd[k].value();
            }
        }
        Ok(b.map(MagneticFluxDensity::new))
    }
}

/// Field of a point dipole at `eval` when the dipole is at `position`, T.
///
/// Returns `ZeroSeparation` at the dipole itself.
///
/// Terms: PH-07-012
pub fn dipole_field_at(
    moment: [MagneticDipoleMoment; 3],
    position: [Length; 3],
    eval: [Length; 3],
) -> Result<[MagneticFluxDensity; 3], MagnetismError> {
    let p = position.map(|c| c.value());
    let e = eval.map(|c| c.value());
    let offset = [
        Length::new(e[0] - p[0]),
        Length::new(e[1] - p[1]),
        Length::new(e[2] - p[2]),
    ];
    dipole_field_offset(moment, offset)
}

/// Field of a point dipole at displacement `offset` from the dipole, T.
///
/// Terms: PH-07-012
pub fn dipole_field_offset(
    moment: [MagneticDipoleMoment; 3],
    offset: [Length; 3],
) -> Result<[MagneticFluxDensity; 3], MagnetismError> {
    let r = offset.map(|c| c.value());
    let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    if r2 == 0.0 {
        return Err(MagnetismError::ZeroSeparation);
    }
    ensure_finite(r2, "offset")?;
    let rn = r2.sqrt();
    let m = moment.map(|c| c.value());
    let m_dot_rhat = (m[0] * r[0] + m[1] * r[1] + m[2] * r[2]) / rn;
    let pref = MU_0 / (4.0 * PI * r2 * rn);
    let mut b = [0.0; 3];
    for k in 0..3 {
        b[k] = pref * (3.0 * m_dot_rhat * r[k] / rn - m[k]);
    }
    Ok(b.map(MagneticFluxDensity::new))
}

/// Potential energy of a dipole with moment `moment` in `field`, J (`U = -m . B`).
///
/// Terms: PH-07-034
pub fn dipole_energy(moment: [MagneticDipoleMoment; 3], field: [MagneticFluxDensity; 3]) -> Energy {
    let mut u = 0.0;
    for k in 0..3 {
        u -= moment[k].value() * field[k].value();
    }
    Energy::new(u)
}

/// Torque on a dipole in a field, N m (`tau = m x B`).
///
/// Terms: PH-07-034
pub fn dipole_torque(
    moment: [MagneticDipoleMoment; 3],
    field: [MagneticFluxDensity; 3],
) -> [Torque; 3] {
    let m = moment.map(|c| c.value());
    let b = field.map(|c| c.value());
    [
        Torque::new(m[1] * b[2] - m[2] * b[1]),
        Torque::new(m[2] * b[0] - m[0] * b[2]),
        Torque::new(m[0] * b[1] - m[1] * b[0]),
    ]
}

/// Force on dipole 2 (moment `m2`) from dipole 1 (moment `m1`), N.
///
/// `separation` is the vector from dipole 1 to dipole 2, m.
///
/// Terms: PH-07-012, PH-07-034
pub fn dipole_force(
    m1: [MagneticDipoleMoment; 3],
    m2: [MagneticDipoleMoment; 3],
    separation: [Length; 3],
) -> Result<[Force; 3], MagnetismError> {
    let r = separation.map(|c| c.value());
    let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    if r2 == 0.0 {
        return Err(MagnetismError::ZeroSeparation);
    }
    ensure_finite(r2, "separation")?;
    let rn = r2.sqrt();
    let rhat = [r[0] / rn, r[1] / rn, r[2] / rn];
    let a = m1.map(|c| c.value());
    let b = m2.map(|c| c.value());
    let a_dot_b = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let a_dot_r = a[0] * rhat[0] + a[1] * rhat[1] + a[2] * rhat[2];
    let b_dot_r = b[0] * rhat[0] + b[1] * rhat[1] + b[2] * rhat[2];
    let pref = 3.0 * MU_0 / (4.0 * PI * r2 * r2);
    let mut f = [0.0; 3];
    for k in 0..3 {
        f[k] = pref
            * (a_dot_b * rhat[k] + a_dot_r * b[k] + b_dot_r * a[k]
                - 5.0 * a_dot_r * b_dot_r * rhat[k]);
    }
    Ok(f.map(Force::new))
}

/// Field of a finite straight current segment `start -> end` at `eval`, T.
///
/// Exact Biot-Savart line integral. Returns `ZeroSeparation` if `eval` lies on the
/// segment or if the segment has zero length.
///
/// Terms: PH-07-012
pub fn finite_wire_field(
    current: ElectricCurrent,
    start: [Length; 3],
    end: [Length; 3],
    eval: [Length; 3],
) -> Result<[MagneticFluxDensity; 3], MagnetismError> {
    let a = start.map(|c| c.value());
    let b = end.map(|c| c.value());
    let e = eval.map(|c| c.value());
    let r1 = [a[0] - e[0], a[1] - e[1], a[2] - e[2]];
    let r2 = [b[0] - e[0], b[1] - e[1], b[2] - e[2]];
    let l1 = (r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]).sqrt();
    let l2 = (r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]).sqrt();
    if l1 == 0.0 || l2 == 0.0 {
        return Err(MagnetismError::ZeroSeparation);
    }
    let dot = r1[0] * r2[0] + r1[1] * r2[1] + r1[2] * r2[2];
    let denom = l1 * l2 * (l1 * l2 + dot);
    if denom.abs() < 1e-300 {
        return Err(MagnetismError::ZeroSeparation);
    }
    let cross = [
        r1[1] * r2[2] - r1[2] * r2[1],
        r1[2] * r2[0] - r1[0] * r2[2],
        r1[0] * r2[1] - r1[1] * r2[0],
    ];
    let pref = MU_0 * current.value() / (4.0 * PI) * (l1 + l2) / denom;
    Ok(cross.map(|c| MagneticFluxDensity::new(pref * c)))
}

/// Field of an infinite straight wire along the `z` axis at `offset` from the wire, T.
///
/// `offset` is `(x, y, z)` relative to the wire; the z component is ignored.
/// `B = mu0 I / (2 pi r) * (-y, x, 0) / r` (right-handed direction for current along +z).
///
/// Terms: PH-07-012
pub fn infinite_wire_field(
    current: ElectricCurrent,
    offset: [Length; 3],
) -> Result<[MagneticFluxDensity; 3], MagnetismError> {
    let r = offset.map(|c| c.value());
    let rho2 = r[0] * r[0] + r[1] * r[1];
    if rho2 == 0.0 {
        return Err(MagnetismError::ZeroSeparation);
    }
    let pref = MU_0 * current.value() / (2.0 * PI * rho2);
    Ok([
        MagneticFluxDensity::new(-pref * r[1]),
        MagneticFluxDensity::new(pref * r[0]),
        MagneticFluxDensity::new(0.0),
    ])
}

/// Axial field of a circular current loop of radius `radius` at height `z` above its plane.
///
/// `B_z = mu0 I R^2 / (2 (R^2 + z^2)^(3/2))`.
///
/// Terms: PH-07-012
pub fn circular_loop_axial_field(
    current: ElectricCurrent,
    radius: Length,
    z: Length,
) -> Result<MagneticFluxDensity, MagnetismError> {
    let r = radius.value();
    if r <= 0.0 || !r.is_finite() {
        return Err(MagnetismError::InvalidParameter("radius"));
    }
    let zz = z.value();
    let denom = 2.0 * (r * r + zz * zz).powf(1.5);
    Ok(MagneticFluxDensity::new(
        MU_0 * current.value() * r * r / denom,
    ))
}
