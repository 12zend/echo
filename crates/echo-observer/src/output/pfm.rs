//! 32-bit float linear output as PFM (Portable Float Map, colour `PF`).
//!
//! Values are `f32` of `exposure · linear sRGB`. **No transfer function is
//! applied** and values are not clipped, so the file holds scene-referred
//! linear values after the non-physical exposure factor.
//!
//! Layout written by [`write_pfm`]:
//! - Header: `PF\n<width> <height>\n-1.0\n`. The negative scale marks
//!   **little-endian** data.
//! - Data: `f32` little-endian, three channels per pixel, **scanlines from the
//!   bottom row to the top row** (the PFM convention). [`read_pfm`] flips them
//!   back to top-to-bottom order.
//!
//! [`read_pfm`] accepts both endiannesses (a positive scale means big-endian)
//! and returns the scale without applying it.
//!
//! Terms: PH-28-013, PH-16-013

use std::io::{Read, Write};

use super::ppm::Tokens;
use super::{Develop, LinearSrgbImage, OutputError};

/// Float linear RGB image read back from a PFM file.
#[derive(Debug, Clone, PartialEq)]
pub struct PfmImage {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Scale value from the header (absolute value is the data scale; not applied).
    pub scale: f64,
    /// RGB triples, row-major from the **top** row (already flipped from file order).
    pub pixels: Vec<[f32; 3]>,
}

/// Writes `img` as little-endian PFM after applying `develop`. No transfer
/// function and no clipping.
///
/// Terms: PH-28-013, PH-16-013
pub fn write_pfm<W: Write>(
    img: &LinearSrgbImage,
    develop: Develop,
    out: &mut W,
) -> Result<(), OutputError> {
    let (w, h) = (img.width(), img.height());
    write!(out, "PF\n{w} {h}\n-1.0\n")?;
    let mut buf = Vec::with_capacity(w * h * 12);
    for row in (0..h).rev() {
        for px in &img.pixels()[row * w..(row + 1) * w] {
            for &c in px {
                let v = (c * develop.exposure) as f32;
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    out.write_all(&buf)?;
    Ok(())
}

/// Reads a PFM (`PF`) file in either endianness and returns top-to-bottom pixels.
///
/// Terms: PH-28-013
pub fn read_pfm<R: Read>(input: &mut R) -> Result<PfmImage, OutputError> {
    let mut bytes = Vec::new();
    input.read_to_end(&mut bytes)?;
    let mut tokens = Tokens::new(&bytes);
    if tokens.next_token()? != b"PF" {
        return Err(OutputError::Format("expected PF magic".into()));
    }
    let width = parse_dim(tokens.next_token()?)?;
    let height = parse_dim(tokens.next_token()?)?;
    let scale: f64 = std::str::from_utf8(tokens.next_token()?)
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| OutputError::Format("invalid PFM scale".into()))?;
    if !scale.is_finite() || scale == 0.0 {
        return Err(OutputError::Format(
            "PFM scale must be finite and non-zero".into(),
        ));
    }
    let data = tokens.data_after_single_whitespace()?;
    let expected = width * height * 12;
    if data.len() != expected {
        return Err(OutputError::Format(format!(
            "expected {expected} data bytes, got {}",
            data.len()
        )));
    }
    let little = scale < 0.0;
    let value = |b: &[u8]| -> f32 {
        let arr = [b[0], b[1], b[2], b[3]];
        if little {
            f32::from_le_bytes(arr)
        } else {
            f32::from_be_bytes(arr)
        }
    };
    // File order is bottom row first; flip to top row first.
    let mut pixels = vec![[0.0f32; 3]; width * height];
    for (file_row, chunk) in data.chunks_exact(width * 12).enumerate() {
        let top_row = height - 1 - file_row;
        for (x, px) in chunk.chunks_exact(12).enumerate() {
            pixels[top_row * width + x] = [value(&px[0..4]), value(&px[4..8]), value(&px[8..12])];
        }
    }
    Ok(PfmImage {
        width,
        height,
        scale,
        pixels,
    })
}

fn parse_dim(token: &[u8]) -> Result<usize, OutputError> {
    let n: usize = std::str::from_utf8(token)
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| OutputError::Format("invalid PFM dimension".into()))?;
    if n == 0 {
        return Err(OutputError::Empty);
    }
    Ok(n)
}
