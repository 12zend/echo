//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod nuclear_appearance;
pub mod particles;
pub mod quantum;
pub mod radiation;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(nuclear_appearance::labs());
    all.extend(particles::labs());
    all.extend(quantum::labs());
    all.extend(radiation::labs());
    all
}
