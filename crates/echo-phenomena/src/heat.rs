//! Heat, melting, boiling and other changes of phase, in the things that show them: thermometers, sealed
//! tubes, flasks, engines, solder.
//!
//! Terms: PH-06-006, PH-06-021, PH-06-050

mod beds;
#[cfg(test)]
mod checks;
mod cryo;
mod engines;
mod hot;
mod kit;
mod scales;
mod sections;
mod tubes;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    scales::BIMETAL_DIAL,
    scales::WET_AND_DRY,
    tubes::CRITICAL_TUBES,
    tubes::TRIPLE_POINT_CELL,
    tubes::BUMPING_TUBE,
    hot::CURIE_RELEASE,
    hot::FIRE_SYRINGE,
    sections::SOLDER_SECTION,
    sections::IRON_METEORITE,
    beds::CHARCOAL_DECOLOUR,
    beds::MIXED_BEADS,
    cryo::HELIUM_FOUNTAIN,
    cryo::CO2_EXTINGUISHER,
    engines::STIRLING_ENGINE,
    engines::RIJKE_TUBE,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[];
