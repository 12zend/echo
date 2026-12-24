//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod crystals;
pub mod electrons;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(crystals::labs());
    all.extend(electrons::labs());
    all
}
