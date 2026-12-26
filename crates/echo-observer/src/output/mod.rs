//! Preview output: CIE XYZ pixels → linear sRGB → exposure → sRGB encoding → PPM / PFM.
//!
//! The develop stage here (exposure, clipping, sRGB encoding) is **non-physical**.
//! It only makes the scene-referred values viewable. The physical output is the
//! XYZ or linear values before this stage. Tone mapping is clipping only for now.
//!
//! Units: the input XYZ follows the convention of
//! [`echo_core::spectral::spectrum_to_xyz`]. The caller is responsible for its
//! radiometric scale. This module treats it as a unitless colour value.
//!
//! Terms: PH-28-013, PH-16-013

pub mod color;
pub mod demosaic;
pub mod denoise;
pub mod exr;
pub mod pfm;
pub mod photo;
pub mod ppm;
pub mod white_balance;

use std::fmt;

pub use color::{srgb_decode, srgb_encode, xyz_to_linear_srgb};
pub use pfm::{PfmImage, read_pfm, write_pfm};
pub use ppm::{PpmImage, read_ppm, write_ppm};

/// Error from building or writing a preview image.
#[derive(Debug)]
pub enum OutputError {
    /// The pixel count does not match `width * height`.
    SizeMismatch { expected: usize, actual: usize },
    /// The image is empty (zero width or height).
    Empty,
    /// The input is not a valid PPM or PFM of the expected kind.
    Format(String),
    /// Underlying I/O error.
    Io(std::io::Error),
}

impl fmt::Display for OutputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeMismatch { expected, actual } => {
                write!(f, "pixel count mismatch: expected {expected}, got {actual}")
            }
            Self::Empty => write!(f, "image has zero width or height"),
            Self::Format(msg) => write!(f, "invalid image data: {msg}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for OutputError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for OutputError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Exposure factor applied before encoding. Non-physical develop setting.
///
/// Terms: PH-28-013
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Develop {
    /// Multiplier on linear sRGB values. `1.0` leaves them unchanged.
    pub exposure: f64,
}

impl Default for Develop {
    fn default() -> Self {
        Self { exposure: 1.0 }
    }
}

/// Linear sRGB image, row-major from the top row. Values are unclipped.
///
/// Terms: PH-16-013
#[derive(Debug, Clone, PartialEq)]
pub struct LinearSrgbImage {
    width: usize,
    height: usize,
    pixels: Vec<[f64; 3]>,
}

impl LinearSrgbImage {
    /// Converts CIE XYZ pixels (row-major from the top row) to linear sRGB.
    ///
    /// Terms: PH-16-013
    pub fn from_xyz(width: usize, height: usize, xyz: &[[f64; 3]]) -> Result<Self, OutputError> {
        check_dims(width, height, xyz.len())?;
        Ok(Self {
            width,
            height,
            pixels: xyz.iter().map(|&c| xyz_to_linear_srgb(c)).collect(),
        })
    }

    /// Builds the image from linear sRGB pixels (row-major from the top row).
    pub fn from_linear_srgb(
        width: usize,
        height: usize,
        rgb: Vec<[f64; 3]>,
    ) -> Result<Self, OutputError> {
        check_dims(width, height, rgb.len())?;
        Ok(Self {
            width,
            height,
            pixels: rgb,
        })
    }

    /// Image width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Linear sRGB pixels, row-major from the top row.
    pub fn pixels(&self) -> &[[f64; 3]] {
        &self.pixels
    }
}

fn check_dims(width: usize, height: usize, actual: usize) -> Result<(), OutputError> {
    if width == 0 || height == 0 {
        return Err(OutputError::Empty);
    }
    let expected = width * height;
    if actual != expected {
        return Err(OutputError::SizeMismatch { expected, actual });
    }
    Ok(())
}
