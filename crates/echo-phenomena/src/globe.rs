//! Climate, ocean and weather seen from orbit.

use crate::Phenomenon;
use crate::gallery::Setting;

mod cyclones;
mod decks;
mod dust;
mod flashes;
mod jet;
mod land;
mod limb;
mod ocean;
mod orbit;
mod stir;
mod world;

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Air for a picture that shows the ground out to the distance `far` (m) from the origin.
fn air_of_a_view(globe: &orbit::Globe, far: f64) -> orbit::Span {
    let low = globe.point(far, 0.0, 0.0).y;
    let x = globe.point(far, 0.0, 0.0).x;
    let up = 90e3;
    let level = ((up - low) / 4.5e3) as usize + 2;
    (
        crate::shapes::v(-x, low, -x),
        crate::shapes::v(x, up, x),
        [200, level, 200],
    )
}

const SEED: crate::Input = crate::input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    cyclones::HURRICANE,
    cyclones::MIDLATITUDE_CYCLONE,
    jet::JET_CIRRUS,
    land::MONSOON,
    land::RIVER_PLUME,
    land::URBAN_HEAT_SNOW,
    flashes::THUNDERSTORM_FLASHES,
    dust::DUST_PLUME,
    world::GLOBAL_CLOUDS,
    world::SEASONAL_EARTH,
    limb::LIMB_AIRGLOW,
    limb::OZONE_LIMB,
    decks::OPEN_CELLS,
    decks::SHIP_TRACKS,
    decks::KARMAN_ISLANDS,
    decks::GRAVITY_WAVE_CLOUDS,
    ocean::OCEAN_EDDIES,
    ocean::SEA_ICE_EDGE,
    ocean::INTERNAL_WAVES_GLINT,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[];
