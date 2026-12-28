//! `echo-ide` — block programming whose stage is drawn by the renderer of echo (ADR-0009).
//!
//! A program is built from blocks, kept in a `.echo` file, compiled to a list of instructions and run. The
//! commands build a scene of [`echo_studio::doc::Document`], which echo renders on the spot.
//!
//! This crate is written from scratch. No source code of Scratch, Blockly or anything derived from them was
//! read, copied or consulted; see `README.md` for the rule.
//!
//! - [`blocks`]: the table of all blocks. [`menus`]: what their menus offer.
//! - [`program`]: the project and the `.echo` file.
//! - [`formula`]: numbers that differ from place to place. [`data`]: measured values for them.
//! - [`compile`]: blocks to instructions. [`vm`]: runs them. [`calc`]: numbers, text, lists.
//! - [`stage`]: the scene. [`physics`]: rigid bodies. [`shapes`]: meshes.
//! - [`player`]: runs a program beside the window and feeds the renderer.
//! - [`examples`]: programs to start from.

pub mod blocks;
pub mod calc;
pub mod compile;
pub mod data;
pub mod examples;
pub mod formula;
pub mod gui;
pub mod menus;
pub mod physics;
pub mod player;
pub mod program;
pub mod shapes;
pub mod stage;
pub mod value;
pub mod vm;
