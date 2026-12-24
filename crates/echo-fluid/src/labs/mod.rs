//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod drops_and_spray;
pub mod existing_s05_a;
pub mod existing_s05_b;
pub mod existing_s05_c;
pub mod flow_structures;
pub mod instabilities;
pub mod jets_plumes;
pub mod phase_change;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(drops_and_spray::labs());
    all.extend(existing_s05_a::labs());
    all.extend(existing_s05_b::labs());
    all.extend(existing_s05_c::labs());
    all.extend(flow_structures::labs());
    all.extend(instabilities::labs());
    all.extend(jets_plumes::labs());
    all.extend(phase_change::labs());
    all
}
