//! `echo-atmos` — Atmosphere, clouds, weather and climate.
//!
//! 担当分野: §9 大気・気象（`docs/01_architecture.md` §11）。
//!
//! 現在の内容: U.S. Standard Atmosphere 1976（0〜86 km）の鉛直分布（T-0074）。
//! 出典と値の確認は `data/atmos/us1976/README.md`。
//!
//! Terms: PH-09-001, PH-09-038

pub mod altitude;
pub mod constants;
pub mod hydrostatic;
pub mod us1976;

pub use altitude::{GeometricAltitude, GeopotentialAltitude};
pub use constants::{LayerTable, MolarMassRatioTable, Us1976Constants};
pub use us1976::{
    AtmosphereError, AtmosphereState, GasConstant, MolarMass, NumberDensity, UsStandardAtmosphere,
};
