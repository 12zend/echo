//! Electron capture phenomenology, ⁷Be example (PH-02-040).
//!
//! The card's ⁷Be values (half-life 53.22 d, Q_EC = 861.8 keV, ground-state
//! branch 89.6 %, excited-state branch 10.4 %, 477.6 keV gamma) are used as
//! the default data set; they have not been checked against ENSDF/AME here.
//!
//! Terms: PH-02-040

use echo_core::rng::Rng;
use echo_core::units::{Energy, Time};

use crate::radiation::{ATOMIC_MASS_UNIT, SPEED_OF_LIGHT};

/// ⁷Be half-life in days (card value, not checked against ENSDF).
///
/// Terms: PH-02-040
pub const BE7_HALF_LIFE_DAYS: f64 = 53.22;

/// ⁷Be electron-capture Q value in keV (card value, not checked against AME).
///
/// Terms: PH-02-040
pub const BE7_Q_KEV: f64 = 861.8;

/// ⁷Be ground-state branch (card value).
///
/// Terms: PH-02-040
pub const BE7_BRANCH_GROUND: f64 = 0.896;

/// ⁷Be excited-state branch (card value).
///
/// Terms: PH-02-040
pub const BE7_BRANCH_EXCITED: f64 = 0.104;

/// ⁷Be excited-state gamma energy in keV (card value).
///
/// Terms: PH-02-040
pub const BE7_GAMMA_KEV: f64 = 477.6;

/// Seconds per day used for the card's day-based half-life.
///
/// Terms: PH-02-040
pub const SECONDS_PER_DAY: f64 = 86_400.0;

/// Electron capture is allowed only when `Q_EC > 0`.
///
/// Terms: PH-02-040
pub fn ec_allowed(q: Energy) -> bool {
    q.value() > 0.0
}

/// Atomic mass difference energy `Q_EC = (M_parent - M_daughter) c²` in joules.
///
/// Inputs are atomic masses in unified atomic mass units.
///
/// Terms: PH-02-040
pub fn q_from_atomic_mass_difference(parent_u: f64, daughter_u: f64) -> Energy {
    let c = SPEED_OF_LIGHT.value();
    Energy::new((parent_u - daughter_u) * ATOMIC_MASS_UNIT.value() * c * c)
}

/// Remaining fraction `exp(-ln 2 · t / T½)` (T1 exponential time dependence).
///
/// Terms: PH-02-040
pub fn remaining_fraction(half_life: Time, t: Time) -> f64 {
    (-std::f64::consts::LN_2 * t.value() / half_life.value()).exp()
}

/// Samples `n` nuclei and returns how many survive to time `t` by Bernoulli trials.
///
/// Uses `echo_core::rng::Rng`: nucleus `i` survives when `u < remaining_fraction`.
///
/// Terms: PH-02-040
pub fn sample_survivors(n: u32, half_life: Time, t: Time, seed: u64) -> u32 {
    let rng = Rng::new(seed, 0x4543_4150); // "ECAP"
    let p = remaining_fraction(half_life, t);
    (0..n).filter(|&i| rng.uniform_f64(i, 0, 0) < p).count() as u32
}

/// Samples `n` decays and returns how many go to the excited daughter state.
///
/// Terms: PH-02-040
pub fn sample_excited_branch(n: u32, excited_branch: f64, seed: u64) -> u32 {
    let rng = Rng::new(seed, 0x4543_4252); // "ECBR"
    (0..n)
        .filter(|&i| rng.uniform_f64(i, 0, 2) < excited_branch)
        .count() as u32
}
