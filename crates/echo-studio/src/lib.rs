//! `echo-studio` — desktop application on top of the echo renderer (T-0300, ADR-0007): load models,
//! place them, light them, and render them through a physical camera.
//!
//! - [`doc`]: the document (objects, materials, world, camera) and undo.
//! - [`library`]: measured optical data that a material can refer to, shared with `echo-phenomena`.
//! - [`import`]: OBJ/MTL and glTF/GLB, and the conversion of their materials to physical ones.
//! - [`phenomena`]: flames, water, clouds, lightning, ... of `echo-phenomena` as objects.
//! - [`own`]: materials, gases and skies from formulas (`echo-ide`).
//! - [`render`]: document to the `RenderSetup` of `echo-cli` (whose renderer does all the light
//!   transport), progressive passes, photometric development.
//! - [`project`]: project file.
//! - [`gui`]: the window.

pub mod doc;
pub mod gui;
pub mod import;
pub mod own;
pub mod phenomena;
pub mod project;
pub mod render;

pub use echo_phenomena::{library, rgb};
