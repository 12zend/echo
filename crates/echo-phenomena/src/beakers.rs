//! Experiments of a chemistry class.
//!
//! The amounts of the substances come from rate laws and equilibria, and the colours from their absorption and
//! scattering in the glass. Nothing here is a recipe: the entries say what is seen, not how to prepare it.
//!
//! Terms: PH-11-008, PH-11-033

mod cells;
mod chains;
mod colours;
mod heat;
mod kit;
mod pantry;
mod parting;
mod solids;
mod sun;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    colours::IODINE_CLOCK,
    colours::BLUE_BOTTLE,
    colours::COPPER_AMMONIA,
    colours::NITROGEN_DIOXIDE,
    parting::SEPARATING_FUNNEL,
    parting::ION_EXCHANGE,
    parting::DISTILLATION,
    parting::AZEOTROPE,
    parting::TEA,
    solids::SOAP_SALTING,
    solids::DELIQUESCENCE,
    solids::HEAVY_ICE,
    solids::CHIRAL_CRYSTALS,
    solids::COPPER_ETCHING,
    solids::ALUMINIUM_FILM,
    chains::NYLON_ROPE,
    chains::STARCH_IODINE,
    chains::STARCH_PASTE,
    heat::ELEPHANT_TOOTHPASTE,
    heat::WOOD_DISTILLATION,
    heat::PYROPHORIC_IRON,
    sun::CYANOTYPE,
    sun::PHOTO_ISOMER,
    sun::RESIN_STEPS,
    pantry::THAWED_MEAT,
    pantry::DRIED_FRUIT,
    cells::FUEL_CELL,
    cells::SUPERCAPACITOR,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[];
