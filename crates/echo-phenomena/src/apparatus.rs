//! Apparatus that shows charges, fields, radiation and quanta.

mod crystal;
mod kit;
mod magnets;
mod plates;
mod rays;
mod sparks;
mod vessels;
mod waves;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    plates::XRAY,
    plates::STERN_GERLACH,
    plates::RAMAN,
    rays::ELECTROSCOPE,
    rays::PROTON_BEAM,
    rays::PAIR_TRACKS,
    rays::EMANATION,
    waves::AERIAL_LAMPS,
    waves::PRISM_GAP,
    waves::WAVEGUIDE_PAPER,
    waves::LASER_CAVITY,
    sparks::STRUCK_CAR,
    sparks::SPARK_STREAK,
    sparks::FIELD_EMISSION,
    sparks::BALL_LIGHTNING,
    magnets::PERSISTENT_RING,
    magnets::TOURMALINE,
    magnets::NICKEL_FRINGES,
    magnets::WARM_TRANSFORMER,
    vessels::REACTOR_POOL,
    vessels::FUSION_VESSEL,
    crystal::LAUE_FILM,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[("ball_lightning", Setting::Place("meadow"))];
