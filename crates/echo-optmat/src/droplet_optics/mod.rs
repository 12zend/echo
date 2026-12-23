//! Light scattered by water drops: rainbows, glories and coronae, from the Mie
//! series for single drops and size mixtures, with geometric and Airy models
//! for the rainbow.
//!
//! - [`geometric`]: geometric-optics deviation and rainbow angles for `p` internal
//!   reflections (primary `p = 1`, secondary `p = 2`).
//! - [`airy`]: the Airy function `Ai(z)`.
//! - [`airy_rainbow`]: Airy theory of the rainbow, amplitude fixed by the geometric
//!   bright-side intensity, and the polarization of the rainbow.
//! - [`solar_disk`]: average of a rainbow profile over the solar disk with limb darkening.
//! - [`thin_layer`]: single scattering from an optically thin rain layer, and the sky sum.
//! - [`phase`]: exact Mie differential cross section and polarization of one drop,
//!   and the number-weighted sum over a size mixture.
//!
//! Terms: PH-08-053, PH-08-055, PH-08-112

pub mod airy;
pub mod airy_rainbow;
pub mod geometric;
pub mod phase;
pub mod solar_disk;
pub mod thin_layer;
