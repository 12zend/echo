//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod existing_s09_a;
pub mod existing_s09_b;
pub mod global_circulation;
pub mod local_winds;
pub mod storms;
pub mod upper_and_chemistry;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(existing_s09_a::labs());
    all.extend(existing_s09_b::labs());
    all.extend(global_circulation::labs());
    all.extend(local_winds::labs());
    all.extend(storms::labs());
    all.extend(upper_and_chemistry::labs());
    all
}
