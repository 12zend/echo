//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod existing_s13_a;
pub mod surface_processes;
pub mod tectonics;
pub mod volcanism;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(existing_s13_a::labs());
    all.extend(surface_processes::labs());
    all.extend(tectonics::labs());
    all.extend(volcanism::labs());
    all
}
