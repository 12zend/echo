//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod existing_s19_a;
pub mod existing_s19_b;
pub mod networks;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(existing_s19_a::labs());
    all.extend(existing_s19_b::labs());
    all.extend(networks::labs());
    all
}
