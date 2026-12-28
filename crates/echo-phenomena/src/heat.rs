//! Heat, melting, boiling and other changes of phase, in the things that show them: thermometers, sealed
//! tubes, flasks, engines, solder.
//!
//! Terms: PH-06-006, PH-06-009, PH-06-021

mod beds;
mod cold;
mod engines;
mod hot;
mod kit;
mod scales;
mod sections;
#[cfg(test)]
mod tests;
mod tubes;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    scales::BIMETAL_DIAL,
    scales::RAIL_GAP,
    scales::ICE_WATER,
    scales::WET_AND_DRY,
    tubes::CRITICAL_TUBES,
    tubes::TRIPLE_POINT_CELL,
    tubes::BUMPING_TUBE,
    hot::GLASS_BLOWING,
    hot::CURIE_RELEASE,
    hot::FIRE_SYRINGE,
    sections::SOLDER_SECTION,
    sections::IRON_METEORITE,
    beds::CHARCOAL_DECOLOUR,
    beds::SOOTY_WALL,
    beds::MIXED_BEADS,
    cold::HELIUM_FOUNTAIN,
    cold::CO2_EXTINGUISHER,
    cold::FROZEN_POND,
    engines::STIRLING_ENGINE,
    engines::RIJKE_TUBE,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[];
