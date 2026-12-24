//! `echo-fluid` — Fluids: gases and liquids.
//!
//! 担当分野: §5 流体（`docs/01_architecture.md` §11）。
//! 毛細管現象と液滴の形（`capillary`）は §4 の PH-04-019〜022 を担当する。

pub mod drops_and_spray;
pub mod flow_structures;
pub mod instabilities;
pub mod jets_plumes;
pub mod labs;
pub mod phase_change;

pub mod capillary;
pub mod compressible;
pub mod convection;
pub mod dispersed;
pub mod incompressible;
pub mod rheology;
pub mod thin_film;
pub mod wake;
