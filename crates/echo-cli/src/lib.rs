//! `echo-cli` — Command line interface.
//!
//! 担当分野: CLI（`docs/01_architecture.md` §11）。T-0037 の最初の画像（太陽・地面・ガラス球 →
//! 薄レンズ → センサー → RAW と sRGB プレビュー）を `render` で出す。
//!
//! Terms: PH-08-087, PH-08-038, PH-28-001, PH-28-004, PH-16-013

use std::fmt::Display;
use std::path::Path;

use echo_params::{Overrides, ParamSet, Registry};

pub mod atmos;
pub mod caustics;
pub mod config;
pub mod develop;
pub mod docs;
pub mod dome;
pub mod ears;
pub mod eye;
pub mod film;
pub mod lab;
pub mod moon;
pub mod objects;
pub mod output;
pub mod phenomena;
pub mod planet_view;
pub mod rainbow;
pub mod reference;
pub mod render;
pub mod screen;
pub mod setup;
pub mod sky;
pub mod sky_cache;
pub mod usd;
pub mod world;

/// Error of the command line tool. Carries a message for the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliError(pub String);

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CliError {}

/// Turns any displayable error into a [`CliError`].
pub fn err<E: Display>(e: E) -> CliError {
    CliError(e.to_string())
}

/// Loads every parameter definition under `dir` (defaults only, no overrides).
///
/// Terms: PH-01-039
pub fn load_registry(dir: &Path) -> Result<Registry, CliError> {
    Registry::load_dir(dir).map_err(err)
}

/// Parameters in effect with no scene overrides.
///
/// Terms: PH-01-039
pub fn default_params(registry: &Registry) -> Result<ParamSet, CliError> {
    registry.with_overrides(&Overrides::new()).map_err(err)
}
