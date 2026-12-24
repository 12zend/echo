//! Coastal and ocean-surface phenomena (T-0363): storm surge, sea-ice drift, rip and
//! longshore currents, tidal bores, tidal eddies, freak waves, ocean acidification and
//! river ice jams.
//!
//! The wave spectrum, linear dispersion and sea-surface synthesis live in
//! [`crate::waves`]; this module adds the coastal models that build on them. Empirical
//! coefficients are passed in as arguments and documented where they are used.
//!
//! Terms: PH-10-008, PH-10-009, PH-10-010, PH-10-013, PH-10-020, PH-10-021, PH-10-023,
//! PH-10-024, PH-10-025, PH-10-026, PH-10-032

pub mod acidification;
pub mod bore;
pub mod currents;
pub mod drift;
pub mod eddy;
pub mod freak;
pub mod ice_jam;
pub mod surge;
