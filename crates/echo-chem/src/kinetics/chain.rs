//! Radical chain reaction: a full mechanism and the Bodenstein steady-state approximation.
//!
//! Mechanism (elements X and Y track the radical and the monomer units):
//! - initiation `I → 2R·` with `k_d` (first order),
//! - propagation `R· + M → R· + P` with `k_p` (the radical is regenerated, so the chain
//!   carries on),
//! - termination `2R· → D` with `k_t` (second order in `[R·]`).
//!
//! The radical balance is `d[R·]/dt = 2 k_d [I] − 2 k_t [R·]²`. Its quasi-steady solution
//! (Bodenstein, *Z. Phys. Chem.* 85, 329 (1913); source text unverified) is
//! `[R·]_ss = sqrt(k_d [I] / k_t)`. The kinetic chain length is
//! `ν = r_p / r_i = k_p [M] [R·]_ss / (2 k_d [I])`.
//!
//! The approximation holds when the radical lifetime `1/(2 k_t [R·]_ss)` is short compared with
//! the time over which `[I]` changes, `1/k_d`. The ratio of the full solution to the steady state
//! departs from 1 by a relative amount of order `k_d / (2 k_t [R·]_ss)`.
//!
//! Terms: PH-11-038

use super::KineticsResult;
use super::mechanism::{Mechanism, RateLaw, Reaction, Species};

/// Builds the radical chain mechanism with constant rate constants in s⁻¹ (or the caller's units).
///
/// Species order: `I`, `R`, `M`, `P`, `D`. Elements: `X` (radical units), `Y` (monomer units).
///
/// # Errors
///
/// Propagates the mechanism validation errors (non-finite rates).
///
/// Terms: PH-11-038
pub fn radical_chain(k_d: f64, k_p: f64, k_t: f64) -> KineticsResult<Mechanism> {
    let species = vec![
        Species::new("I", &[2, 0]),
        Species::new("R", &[1, 0]),
        Species::new("M", &[0, 1]),
        Species::new("P", &[0, 1]),
        Species::new("D", &[2, 0]),
    ];
    let reactions = vec![
        Reaction::new(&[(0, 1)], &[(1, 2)], RateLaw::Constant(k_d)),
        Reaction::new(&[(1, 1), (2, 1)], &[(1, 1), (3, 1)], RateLaw::Constant(k_p)),
        Reaction::new(&[(1, 2)], &[(4, 1)], RateLaw::Constant(k_t)),
    ];
    Mechanism::new(&["X", "Y"], species, reactions)
}

/// Bodenstein steady-state radical concentration `sqrt(k_d [I] / k_t)`.
///
/// Terms: PH-11-038
#[must_use]
pub fn bodenstein_radical(k_d: f64, initiator: f64, k_t: f64) -> f64 {
    (k_d * initiator / k_t).sqrt()
}

/// Kinetic chain length `ν = k_p [M] [R·] / (2 k_d [I])`.
///
/// Terms: PH-11-038
#[must_use]
pub fn chain_length(k_p: f64, monomer: f64, radical: f64, k_d: f64, initiator: f64) -> f64 {
    k_p * monomer * radical / (2.0 * k_d * initiator)
}
