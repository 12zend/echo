//! Strings, membranes, shock waves and other waves that can be seen.

use crate::Phenomenon;
use crate::gallery::Setting;

mod vibration;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    vibration::GUITAR_STRING,
    vibration::RUBENS_TUBE,
    vibration::KUNDT_TUBE,
    vibration::TUNING_FORK_WATER,
    vibration::DRUM_HEAD,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[("rubens_tube", Setting::Place("room"))];
