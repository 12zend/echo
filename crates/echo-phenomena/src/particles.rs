//! Tracks of radiation, plasmas and the structure of solids.

use crate::Phenomenon;
use crate::gallery::Setting;

mod solids;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = solids::ENTRIES;

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = solids::SETTINGS;
