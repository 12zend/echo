//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod existing_s17_a;
pub mod existing_s17_b;
pub mod nonlinear_sound;
pub mod structure_sound;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(existing_s17_a::labs());
    all.extend(existing_s17_b::labs());
    all.extend(nonlinear_sound::labs());
    all.extend(structure_sound::labs());
    all
}
