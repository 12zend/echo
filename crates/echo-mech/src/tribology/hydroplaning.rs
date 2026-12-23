//! Hydroplaning of a tyre on a wet road: the stagnation-pressure balance (card PH-25-011,
//! T1) and the empirical speed of Horne & Dreher (T0).
//!
//! - Balance (eq. 2–3): `½ C_L ρ_w v² = p_t`, so `v_p = √(2 p_t / (C_L ρ_w))`.
//!   `C_L` is the lift coefficient of the flow (card: about 0.7; 1 for a fully stagnated
//!   contact area). The model has no tread grooves and no contact length.
//! - Empirical law (eq. 1): `V_p = 9 √p` with `V_p` in knots and `p` in psi, from
//!   Horne & Dreher (1963), NASA TN D-2056. Status: unverified in this implementation.
//!   The card states the value was checked against the NTRS text on 2026-12-23; it was
//!   not re-checked here. The formula is dimensionally inhomogeneous, so the SI form
//!   is written out explicitly with the exact conversions (1 kn = 1.852 km/h, 1 psi =
//!   6.894 757 kPa).
//!
//! Terms: PH-25-011

use echo_core::units::{Density, Dimensionless, Pressure, Velocity};

/// Hydroplaning speed from the stagnation balance `v_p = √(2 p_t/(C_L ρ_w))`.
/// Terms: PH-25-011
pub fn hydroplaning_speed(
    tyre_pressure: Pressure,
    lift_coefficient: Dimensionless,
    water_density: Density,
) -> Velocity {
    let c = lift_coefficient.value();
    let rho = water_density.value();
    Velocity::new((2.0 * tyre_pressure.value() / (c * rho)).sqrt())
}

/// Horne & Dreher speed `V_p = 9 √p` (knots, psi) converted to m s⁻¹.
/// Status: unverified in this implementation (see module doc). Terms: PH-25-011
pub fn horne_dreher_speed(tyre_pressure: Pressure) -> Velocity {
    /// 1 psi in Pa (SI conversion, 7 significant digits).
    const PSI_PA: f64 = 6894.757;
    /// 1 knot in m s⁻¹ (exact: 1852 m per 3600 s).
    const KNOT_M_PER_S: f64 = 1852.0 / 3600.0;
    let p_psi = tyre_pressure.value() / PSI_PA;
    Velocity::new(9.0 * p_psi.sqrt() * KNOT_M_PER_S)
}
