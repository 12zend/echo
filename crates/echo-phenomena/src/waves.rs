//! Strings, membranes, shock waves and other waves that can be seen.

mod fronts;
mod vibration;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    vibration::GUITAR_STRING,
    vibration::RUBENS_TUBE,
    vibration::KUNDT_TUBE,
    vibration::TUNING_FORK_WATER,
    vibration::DRUM_HEAD,
    fronts::TANK,
    fronts::CONE,
    fronts::DOPPLER,
    fronts::DIAMONDS,
    fronts::BULLET,
    fronts::REFRACTION,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("rubens_tube", Setting::Place("room")),
    ("shock_diamonds", Setting::Ground("concrete")),
    ("vapour_cone", Setting::Place("sea")),
];
