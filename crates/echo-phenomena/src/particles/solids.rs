//! Solids seen by their structure: faces of crystals, gems, semiconductors, liquid crystals.

#[path = "solids_colour.rs"]
mod colour;
#[path = "solids_crystals.rs"]
mod crystals;
#[path = "solids_faces.rs"]
mod faces;
#[path = "solids_led.rs"]
mod led;
#[path = "solids_liquid_crystal.rs"]
mod liquid_crystal;

pub(super) use colour::COLOUR_CENTRES;
pub(super) use crystals::SHAPES;
pub(super) use led::LED;
pub(super) use liquid_crystal::LIQUID_CRYSTAL;
