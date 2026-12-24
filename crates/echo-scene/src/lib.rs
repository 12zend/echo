//! `echo-scene` — Exchange of scenes with other tools: a subset of OpenUSD.
//!
//! 担当分野: シーン記述・外部形式（`docs/01_architecture.md` §11、`docs/09_roadmap.md` P9）。
//!
//! - [`usd::Layer`] is the text form (`.usda`): prims, attributes, metadata. It parses and writes.
//! - [`usd::Stage`] is what echo can use of a layer, in metres with `y` up: meshes, spheres, cubes,
//!   cameras, lights and preview materials. Everything else is listed in `Stage::ignored`, so
//!   nothing is dropped silently.
//!
//! The binary forms (`.usdc`, `.usdz`), references, variants and instancing are outside the subset.

pub mod usd;
