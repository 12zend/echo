//! Tracks of radiation, plasmas and the structure of solids.

mod rays;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    rays::CLOUD_CHAMBER,
    rays::PLASMA_GLOBE,
    rays::ELECTRON_BEAM_RING,
    rays::ELECTRON_DIFFRACTION,
    rays::DOUBLE_SLIT,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("cloud_chamber", Setting::Place("room")),
    ("plasma_globe", Setting::Place("room")),
    ("electron_beam_ring", Setting::Place("room")),
    ("electron_diffraction", Setting::Place("room")),
    ("double_slit", Setting::Place("room")),
];
