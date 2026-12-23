//! Die swell: kinematic relation and measured Newtonian limits.
//!
//! The exact relation follows from volume conservation between the die of
//! diameter `D_die` (mean velocity `v_die`) and a fully developed jet of
//! diameter `D_jet = B D_die` (mean velocity `v_jet`):
//! `Q = (pi/4) D_die^2 v_die = (pi/4) D_jet^2 v_jet`, hence
//! `B = sqrt(v_die / v_jet)`.
//!
//! The card `PH-05-078` quotes two Newtonian limits as empirical values
//! (Tanner 1970 for `B ~ 1.13` at `Re -> 0`, and `sqrt(3)/2 ~ 0.866` for the
//! momentum balance at high Reynolds number). That primary reference was not
//! opened on this branch, so the constants are labelled unverified and no
//! smooth empirical correlation is invented here.
//!
//! Terms: PH-05-078

use echo_core::units::{Dimensionless, Velocity};

use super::{RheologyError, require_positive};

/// Newtonian creeping-flow die-swell limit quoted by the card (`Tanner 1970`),
/// unverified against the primary source.
///
/// Terms: PH-05-078
pub const NEWTONIAN_CREEPING_SWELL_RATIO: f64 = 1.13;

/// High-Reynolds-number Newtonian die-swell limit `sqrt(3)/2` from momentum
/// balance, quoted by the card (unverified primary source).
///
/// Terms: PH-05-078
pub const NEWTONIAN_HIGH_REYNOLDS_SWELL_RATIO: f64 = 0.866_025_403_784_438_6;

/// Die-swell ratio `B = D_jet / D_die = sqrt(v_die / v_jet)` from volume
/// conservation.
///
/// # Errors
///
/// Rejects non-positive velocities.
///
/// Terms: PH-05-078
pub fn die_swell_ratio(
    die_velocity: Velocity,
    jet_velocity: Velocity,
) -> Result<Dimensionless, RheologyError> {
    let v_die = require_positive(die_velocity.value(), "die velocity")?;
    let v_jet = require_positive(jet_velocity.value(), "jet velocity")?;
    Ok(Dimensionless::new((v_die / v_jet).sqrt()))
}

/// Jet mean velocity from the die velocity and swell ratio:
/// `v_jet = v_die / B^2`.
///
/// # Errors
///
/// Rejects non-positive die velocity and swell ratio.
///
/// Terms: PH-05-078
pub fn jet_velocity_for_ratio(
    die_velocity: Velocity,
    ratio: Dimensionless,
) -> Result<Velocity, RheologyError> {
    let v_die = require_positive(die_velocity.value(), "die velocity")?;
    let b = require_positive(ratio.value(), "swell ratio")?;
    Ok(Velocity::new(v_die / (b * b)))
}
