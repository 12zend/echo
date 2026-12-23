//! Light scattered by water drops: rainbows, glories and coronae, from the Mie
//! series for single drops and size mixtures.
//!
//! Implemented here:
//! - [`geometric`]: geometric-optics deviation and rainbow angles for `p` internal
//!   reflections (primary `p = 1`, secondary `p = 2`).
//! - [`phase`]: exact Mie differential cross section and polarization of one drop,
//!   and the number-weighted sum over a size mixture.
//!
//! Not implemented yet (see the report of T-0208): the Airy theory of the rainbow,
//! the solar-disk averaging, the rain-curtain radiance and the sky background.
//!
//! Terms: PH-08-053, PH-08-055, PH-08-112

pub mod geometric;
pub mod phase;
