//! Solids seen by their structure: faces of crystals, gems, semiconductors, liquid crystals.

use crate::Phenomenon;
use crate::gallery::Setting;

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

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    crystals::SHAPES,
    led::LED,
    liquid_crystal::LIQUID_CRYSTAL,
    colour::COLOUR_CENTRES,
];

/// Surroundings of the entries.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[];
