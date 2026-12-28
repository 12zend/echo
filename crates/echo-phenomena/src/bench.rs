//! Experiments of an optical bench: laser light through slits and diffusers, glass that splits and
//! guides light, thin gaps that colour it, and things that glow.
//!
//! The parts that every experiment shares (table, posts, screens that show where the light lands)
//! are in [`kit`].

mod glass;
mod glow;
mod kit;
mod laser;
mod polar;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    laser::SLIT,
    laser::SPECKLE,
    glass::NEWTON,
    glass::PRISM,
    glass::FIBRE,
    glow::STARS,
    glow::PENUMBRA,
    polar::BREWSTER,
    polar::CIRCULAR,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("circular_polarizer", Setting::Place("room")),
    ("brewster", Setting::Place("room")),
];
