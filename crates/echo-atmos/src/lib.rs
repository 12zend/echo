//! `echo-atmos` — Atmosphere, clouds, weather and climate.
//!
//! 担当分野: §9 大気・気象（`docs/01_architecture.md` §11）。
//!
//! 現在の内容:
//! - U.S. Standard Atmosphere 1976（0〜86 km）の鉛直分布（T-0074）。出典と値の確認は
//!   `data/atmos/us1976/README.md`。
//! - 中緯度オゾンの鉛直分布（Table 18, T-0079）と、球殻の大気に渡す節点表（`profile`）。
//!
//! Terms: PH-09-001, PH-09-038, PH-09-060

pub mod global_circulation;
pub mod labs;
pub mod local_winds;
pub mod storms;
pub mod upper_and_chemistry;

pub mod air;
pub mod altitude;
pub mod cloud;
pub mod constants;
pub mod hydrostatic;
pub mod moist;

pub mod ice;
pub mod ozone;
pub mod profile;
pub mod thunderstorm;

pub mod radiative;
pub mod us1976;

pub use altitude::{GeometricAltitude, GeopotentialAltitude};
pub use constants::{LayerTable, MolarMassRatioTable, Us1976Constants};
pub use ozone::{OzoneProfile, OzoneTableRow};
pub use profile::{AtmosphereProfile, ProfileNode, ProfileSettings};
pub use us1976::{
    AtmosphereError, AtmosphereState, GasConstant, MolarMass, NumberDensity, UsStandardAtmosphere,
};
