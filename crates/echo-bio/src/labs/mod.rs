//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod cells;
pub mod ecology_cycles;
pub mod ecology_dynamics;
pub mod genetics;
pub mod membranes;
pub mod metabolism;
pub mod plants_animals;
pub mod populations;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(cells::labs());
    all.extend(ecology_cycles::labs());
    all.extend(ecology_dynamics::labs());
    all.extend(genetics::labs());
    all.extend(membranes::labs());
    all.extend(metabolism::labs());
    all.extend(plants_animals::labs());
    all.extend(populations::labs());
    all
}
