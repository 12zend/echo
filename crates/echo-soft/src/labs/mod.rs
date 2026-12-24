//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod existing_s23_a;
pub mod polymers_membranes;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(existing_s23_a::labs());
    all.extend(polymers_membranes::labs());
    all
}
