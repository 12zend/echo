//! Plants, cells, skin and bodies.
//!
//! Plants are in `living/plants.rs`, cells and microbes in `living/micro.rs`.

mod micro;
mod plants;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    plants::OPENING_FLOWER,
    plants::GERMINATION,
    plants::AUTUMN_LEAVES,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[("opening_flower", Setting::Place("meadow"))];
