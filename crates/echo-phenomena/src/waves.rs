//! Strings, membranes, shock waves and other waves that can be seen.

mod fronts;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = fronts::ENTRIES;

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = fronts::SETTINGS;
