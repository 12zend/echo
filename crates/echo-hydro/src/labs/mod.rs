//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod coastal;
pub mod existing_s10_a;
pub mod existing_s10_b;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(coastal::labs());
    all.extend(existing_s10_a::labs());
    all.extend(existing_s10_b::labs());
    all
}
