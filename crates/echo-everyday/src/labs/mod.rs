//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod existing_s27_a;
pub mod food;
pub mod household;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(existing_s27_a::labs());
    all.extend(food::labs());
    all.extend(household::labs());
    all
}
