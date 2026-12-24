//! OpenUSD text layers (`.usda`), a subset.
//!
//! Format: "USDA File Format Specification" of the OpenUSD project; schemas `UsdGeom`, `UsdLux` and
//! `UsdShade` (`UsdPreviewSurface`). Written from the published schema documentation.

mod layer;
mod parse;
mod stage;

pub use layer::{Attribute, Layer, Prim, Value};
pub use stage::{
    CameraPrim, CubePrim, DistantLightPrim, MeshPrim, PreviewMaterial, SpherePrim, Stage,
    TaggedPrim,
};

/// Failure to read a layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsdError {
    /// Line of the text, from 1. Zero when the error is not at one place.
    pub line: usize,
    /// What is wrong.
    pub message: String,
}

impl std::fmt::Display for UsdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.line == 0 {
            f.write_str(&self.message)
        } else {
            write!(f, "line {}: {}", self.line, self.message)
        }
    }
}

impl std::error::Error for UsdError {}
