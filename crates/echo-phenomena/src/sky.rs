//! Storms, rare lights and shadows of the sky.
//!
//! These entries bring their own sky: a dome with the light that the air scatters ([`heaven`]), the Sun or
//! the Moon as a far disk, and the ground up to the horizon. In a scene they replace its sky.

use crate::Phenomenon;
use crate::gallery::Setting;

mod cold;
mod heaven;
mod lights;
mod night;
mod scenery;
mod storms;

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

const SEED: crate::Input = crate::input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    storms::SANDSTORM,
    storms::SUPERCELL,
    storms::GUST_FRONT,
    storms::COLD_FRONT,
    storms::BILLOWS,
    cold::VALLEY_FOG,
    cold::SMOG,
    cold::DRIFTING,
    cold::RIME,
    cold::WIRES,
    cold::HAIL,
    lights::BELT,
    lights::VOLCANIC,
    lights::PILLAR,
    lights::FLASH,
    lights::RAYS,
    night::NOCTILUCENT,
    night::SPRITES,
    night::AIRGLOW,
    night::ZODIACAL_LIGHT,
    night::EARTHSHINE,
    night::SOLAR,
    night::LUNAR_ECLIPSE,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[];
