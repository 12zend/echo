//! Metals under heat and load, powders, and surfaces in contact.
//!
//! Terms: PH-04-036, PH-04-039, PH-25-001, PH-25-003

mod contact;
mod cracks;
mod heat;
mod kit;
mod micro;
mod powder;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    micro::MARTENSITE,
    micro::AGED_MARKS,
    micro::SHEAR_BAND,
    micro::ETCH_PITS,
    heat::QUENCH,
    heat::COPPER_COILS,
    heat::GLASSY_RIBBON,
    cracks::RUPERT_DROP,
    cracks::HYDROGEN_BOLT,
    cracks::DYE_CRACKS,
    cracks::HEAT_CHECKS,
    powder::SINTERED,
    powder::CRUSHED_ROCK,
    powder::DRYING_FOOTPRINT,
    powder::RISEN_WELL,
    powder::CAKED_SALT,
    powder::HARDENING,
    contact::OIL_RINGS,
    contact::OIL_TUBES,
    contact::FINGER_GLASS,
    contact::WEAR_TRACK,
    contact::FRETTING,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("crushed_rock", Setting::Ground("concrete")),
    ("hardening_concrete", Setting::Ground("concrete")),
    ("finger_glass", Setting::Place("room")),
];

#[cfg(test)]
mod tests;
