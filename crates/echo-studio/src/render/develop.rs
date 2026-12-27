//! The development of `echo-cli`, for the pictures of the engine.

pub use echo_cli::develop::{encode, linear, rgba8, shutter};

use super::engine::Picture;
use crate::doc::Develop;

/// The picture as the sensor gets it, see [`echo_cli::develop::exposed`].
pub fn exposed(p: &Picture, d: &Develop) -> Vec<[f32; 3]> {
    let negative = echo_cli::develop::Negative {
        size: (p.width, p.height),
        xyz: &p.xyz,
        parts: p.parts.as_ref().map(|(a, b)| (&**a, b.as_slice())),
        pixel_area: p.pixel_area,
    };
    echo_cli::develop::exposed(&negative, d)
}
