//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod aberrations;
pub mod existing_s20_a;
pub mod quantum_measurement;
pub mod recording;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(aberrations::labs());
    all.extend(existing_s20_a::labs());
    all.extend(quantum_measurement::labs());
    all.extend(recording::labs());
    all
}
