//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod equilibrium;
pub mod existing_s06_a;
pub mod existing_s06_b;
pub mod transitions;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(equilibrium::labs());
    all.extend(existing_s06_a::labs());
    all.extend(existing_s06_b::labs());
    all.extend(transitions::labs());
    all
}
