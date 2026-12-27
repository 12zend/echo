//! Plants, cells, skin and bodies.
//!
//! What grows and moves follows simple laws of the domain crates (heat sums, turgor, pigments, blood in the
//! skin); shapes of leaves, faces and limbs are plain forms made for this purpose.
//!
//! Terms: PH-14-065, PH-15-033

mod animals;
mod clot;
mod colonies;
mod face;
mod micro;
mod people;
mod plants;
mod skin;
mod tissue;
mod tools;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    plants::OPENING_FLOWER,
    plants::GERMINATION,
    plants::LEAF_STOMATA,
    plants::WILTED_PLANT,
    plants::AUTUMN_LEAVES,
    plants::PHOTOSYNTHESIS_BUBBLES,
    plants::MIMOSA,
    micro::CELL_DIVISION,
    micro::BLOOD_SMEAR,
    micro::OSMOSIS_CELLS,
    micro::CILIA,
    micro::CHEMOTAXIS,
    clot::BLOOD_CLOT,
    colonies::BACTERIA_COLONY,
    colonies::MYCELIUM,
    colonies::LICHEN_SYMBIOSIS,
    colonies::CORAL,
    skin::VEINS_ENTRY,
    skin::SCAB,
    skin::SWEATING_SKIN,
    skin::WRINKLES,
    face::EYE_CLOSEUP,
    face::HAIR,
    animals::CHAMELEON,
    animals::JELLYFISH,
    people::BREATH_IN_COLD,
    people::SNEEZE,
    people::WALKING_FIGURE,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("opening_flower", Setting::Place("room")),
    ("germination", Setting::Place("room")),
    ("wilted_plant", Setting::Place("room")),
    ("mimosa", Setting::Place("room")),
    ("veins", Setting::Place("room")),
    ("walking_figure", Setting::Place("road")),
    ("eye_closeup", Setting::Place("room")),
    ("scab", Setting::Place("room")),
    ("wrinkles", Setting::Place("room")),
    ("bacteria_colony", Setting::Place("room")),
    ("mycelium", Setting::Ground("turf")),
    ("lichen_symbiosis", Setting::Ground("soil")),
    ("autumn_leaves", Setting::Ground("concrete")),
];
