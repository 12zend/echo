//! Chaos, crowds, phase separation, ecosystems.
//!
//! Terms: PH-19-002, PH-19-004, PH-19-011, PH-23-002, PH-26-008

mod crowds;
mod flowers;
mod grains;
mod growth;
mod kit;
mod life;
mod soft;
mod swinging;
#[cfg(test)]
mod tests;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    swinging::DOUBLE_PENDULUM,
    swinging::METRONOMES,
    grains::RICE_PILE,
    grains::PERCOLATION,
    growth::SNOWFLAKE,
    growth::PHASE_SEPARATION,
    growth::BUBBLE_RAFT,
    crowds::TRAFFIC_JAM,
    crowds::CROWD,
    crowds::MIGRATING_GEESE,
    life::ALGAE_BLOOM,
    life::FOREST_SUCCESSION,
    life::ROTTING_LOG,
    life::DUCKWEED,
    flowers::DANDELION_SEEDS,
    flowers::BEE_POLLINATION,
    soft::CHEESE_CURD,
    soft::SOAP_FOAM,
    soft::ELECTROPHORESIS,
    soft::BROWNIAN_GRAINS,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[("metronomes", Setting::Place("room"))];
