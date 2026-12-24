//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod open_problems;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(open_problems::labs());
    all
}
