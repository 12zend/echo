//! Waves that travel: ripples in a tank, shock waves in air, and what loud sound does to matter.

#[path = "fronts_ripples.rs"]
mod ripples;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(super) const ENTRIES: &[Phenomenon] = &[ripples::TANK, ripples::DOPPLER, ripples::REFRACTION];

/// Surroundings of the entries in their sample pictures.
pub(super) const SETTINGS: &[(&str, Setting)] = &[];

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}
