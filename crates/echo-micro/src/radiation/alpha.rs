//! Alpha decay two-body kinematics (PH-02-024).
//!
//! T0 is the non-relativistic momentum-conserving split
//! `E_α = Q A_D / (A_D + 4)`. T1 uses the exact relativistic two-body
//! energy `E_α = (M_P² + M_α² − M_D²) c² / (2 M_P)`, with
//! `M_P = M_D + M_α + Q / c²`.
//!
//! Terms: PH-02-024

use echo_core::units::Energy;

use crate::radiation::{ATOMIC_MASS_UNIT, SPEED_OF_LIGHT};

/// Non-relativistic alpha kinetic energy `Q A_D / (A_D + 4)`.
///
/// Terms: PH-02-024
pub fn alpha_energy_nonrel(q: Energy, daughter_mass_number: f64) -> Energy {
    Energy::new(q.value() * daughter_mass_number / (daughter_mass_number + 4.0))
}

/// Non-relativistic daughter recoil energy `Q · 4 / (A_D + 4)` from momentum conservation.
///
/// Terms: PH-02-024
pub fn daughter_energy_nonrel(q: Energy, daughter_mass_number: f64) -> Energy {
    Energy::new(q.value() * 4.0 / (daughter_mass_number + 4.0))
}

/// Exact relativistic alpha kinetic energy for a parent at rest.
///
/// `daughter_mass_number` is `A_D = A_P - 4`. The heavy-ion masses are
/// approximated by `A` atomic mass units plus the mass equivalent of `Q`.
///
/// Terms: PH-02-024
pub fn alpha_energy_relativistic(q: Energy, daughter_mass_number: f64) -> Energy {
    let u = ATOMIC_MASS_UNIT.value();
    let c = SPEED_OF_LIGHT.value();
    let m_d = daughter_mass_number * u;
    let m_a = 4.0 * u;
    let m_p = m_d + m_a + q.value() / (c * c);
    let e_total = (m_p * m_p + m_a * m_a - m_d * m_d) * c * c / (2.0 * m_p);
    Energy::new(e_total - m_a * c * c)
}

/// Exact relativistic daughter recoil kinetic energy from the two-body formula.
///
/// `E_D = (M_P² + M_D² − M_α²) c² / (2 M_P) − M_D c²` (the ground-state rest
/// subtraction gives the recoil kinetic energy; in the non-relativistic limit
/// it reduces to `Q · 4 / (A_D + 4)`).
///
/// Terms: PH-02-024
pub fn daughter_energy_relativistic(q: Energy, daughter_mass_number: f64) -> Energy {
    let u = ATOMIC_MASS_UNIT.value();
    let c = SPEED_OF_LIGHT.value();
    let m_d = daughter_mass_number * u;
    let m_a = 4.0 * u;
    let m_p = m_d + m_a + q.value() / (c * c);
    let e_total = (m_p * m_p + m_d * m_d - m_a * m_a) * c * c / (2.0 * m_p);
    Energy::new(e_total - m_d * c * c)
}
