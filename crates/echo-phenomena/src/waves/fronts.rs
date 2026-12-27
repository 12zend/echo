//! Waves that travel: ripples in a tank, shock waves in air, and what loud sound does to matter.

#[path = "fronts_gas.rs"]
mod gas;
#[path = "fronts_ripples.rs"]
mod ripples;
#[path = "fronts_shocks.rs"]
mod shocks;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(super) const ENTRIES: &[Phenomenon] = &[
    ripples::TANK,
    shocks::CONE,
    ripples::DOPPLER,
    shocks::DIAMONDS,
    shocks::BULLET,
    ripples::REFRACTION,
];

/// Surroundings of the entries in their sample pictures.
pub(super) const SETTINGS: &[(&str, Setting)] = &[
    ("shock_diamonds", Setting::Ground("concrete")),
    ("vapour_cone", Setting::Place("sea")),
];

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}
