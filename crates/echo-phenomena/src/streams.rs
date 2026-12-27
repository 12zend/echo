//! Flows in pipes and bowls, winds, rain and running water.
//!
//! Terms: PH-05-001, PH-09-001, PH-10-001

mod jets;
mod kit;
mod lab;
mod pastes;
mod rain;
mod waters;
mod winds;
// Parts of other modules that are private there: implicit bodies, tanks and dyes.
#[allow(dead_code, clippy::duplicate_mod)]
#[path = "terrain/common.rs"]
mod common;
#[allow(dead_code, clippy::duplicate_mod)]
#[path = "splash/tools.rs"]
mod tools;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    lab::VANES,
    lab::PLATE,
    lab::PIPE_FLOW,
    lab::UNMIXING,
    lab::FAN,
    jets::ENTRAINED,
    jets::BURST,
    jets::TWO_PHASE,
    jets::DIE,
    pastes::TEA,
    pastes::KETCHUP,
    pastes::TOOTHPASTE,
    pastes::THINNING,
    pastes::MUD,
    rain::DROPS,
    rain::PAINT,
    rain::STONE,
    rain::SOAK,
    winds::RIDGES,
    winds::BREEZE_FRONT,
    winds::RIDGE_CLOUDS,
    winds::FOEHN,
    winds::GRASS,
    winds::WARM_RAIN,
    waters::SURGE,
    waters::EGG,
    waters::BRINICLE,
    waters::JAM,
    waters::THAW,
    waters::SOUR,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("vorticity_vanes", Setting::Place("room")),
    ("pipe_front", Setting::Place("room")),
    ("unmixing_dye", Setting::Place("room")),
    ("fan_ribbons", Setting::Place("room")),
    ("vortex_breakdown", Setting::Place("room")),
    ("two_phase_pipes", Setting::Place("room")),
    ("die_swell", Setting::Place("room")),
    ("raindrop_shapes", Setting::Place("meadow")),
    ("running_paint", Setting::Place("room")),
    ("acid_rain_stone", Setting::Place("gravel")),
    ("rain_on_soils", Setting::Place("room")),
    ("egg_between_waters", Setting::Place("room")),
    ("sour_sea_water", Setting::Place("room")),
    ("tea_leaves", Setting::Place("room")),
    ("ketchup_heaps", Setting::Place("room")),
    ("toothpaste", Setting::Place("room")),
    ("shear_thinning_front", Setting::Place("room")),
    ("settling_jars", Setting::Place("room")),
];
