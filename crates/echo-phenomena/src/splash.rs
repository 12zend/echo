//! Drops, splashes, jets and the instabilities of liquids.

mod drops;
mod layers;
mod pots;
mod sea;
mod tanks;
mod tools;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    drops::CROWN,
    drops::MERGE,
    drops::LEIDENFROST,
    drops::HONEY,
    tanks::HEAVY,
    tanks::BILLOWS,
    tanks::INK,
    layers::FINGERS,
    layers::CELLS,
    layers::TEARS,
    layers::STAIN,
    pots::BOILING,
    pots::VORTEX,
    pots::TAPS,
    pots::PASTE,
    pots::PROPELLER,
    sea::BREAKING,
    sea::FOUNTAIN,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("crown_splash", Setting::Place("room")),
    ("drop_merge", Setting::Ground("turf")),
    ("leidenfrost", Setting::Place("room")),
    ("honey_coil", Setting::Place("room")),
    ("rayleigh_taylor", Setting::Place("room")),
    ("kelvin_helmholtz", Setting::Place("room")),
    ("ink_in_water", Setting::Place("room")),
    ("viscous_fingers", Setting::Place("room")),
    ("benard_cells", Setting::Place("room")),
    ("wine_tears", Setting::Place("room")),
    ("coffee_ring", Setting::Place("room")),
    ("boiling_pot", Setting::Place("room")),
    ("sink_vortex", Setting::Place("room")),
    ("jet_transition", Setting::Place("room")),
    ("cornstarch", Setting::Place("room")),
    ("fountain", Setting::Ground("turf")),
];
