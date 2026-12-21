//! 8-bit sRGB output as binary PPM (Netpbm `P6`, maxval 255).
//!
//! Each channel is `round(255 · encode(clip(exposure · linear, 0, 1)))`, where
//! `encode` is the sRGB transfer function. The file is sRGB-encoded 8-bit data,
//! so viewers read it without a colour transform. A NaN value is written as 0.
//!
//! The header is `P6\n<width> <height>\n255\n`, followed by `width · height`
//! RGB triples, row-major from the top row, no padding.
//!
//! Terms: PH-28-013, PH-16-013

use std::io::{Read, Write};

use super::color::srgb_encode;
use super::{Develop, LinearSrgbImage, OutputError};

/// 8-bit sRGB image read back from a PPM file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PpmImage {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// RGB triples, row-major from the top row.
    pub rgb: Vec<[u8; 3]>,
}

/// Writes `img` as binary PPM after applying `develop` and sRGB encoding.
///
/// Terms: PH-28-013, PH-16-013
pub fn write_ppm<W: Write>(
    img: &LinearSrgbImage,
    develop: Develop,
    out: &mut W,
) -> Result<(), OutputError> {
    write!(out, "P6\n{} {}\n255\n", img.width(), img.height())?;
    let mut buf = Vec::with_capacity(img.pixels().len() * 3);
    for px in img.pixels() {
        for &c in px {
            buf.push(encode_u8(c * develop.exposure));
        }
    }
    out.write_all(&buf)?;
    Ok(())
}

/// Reads a binary PPM (`P6`, maxval 255) written by [`write_ppm`].
///
/// Terms: PH-28-013
pub fn read_ppm<R: Read>(input: &mut R) -> Result<PpmImage, OutputError> {
    let mut bytes = Vec::new();
    input.read_to_end(&mut bytes)?;
    let mut tokens = Tokens::new(&bytes);
    let magic = tokens.next_token()?;
    if magic != b"P6" {
        return Err(OutputError::Format("expected P6 magic".into()));
    }
    let width = parse_usize(tokens.next_token()?)?;
    let height = parse_usize(tokens.next_token()?)?;
    let maxval = parse_usize(tokens.next_token()?)?;
    if maxval != 255 {
        return Err(OutputError::Format(format!("unsupported maxval {maxval}")));
    }
    let data = tokens.data_after_single_whitespace()?;
    if width == 0 || height == 0 {
        return Err(OutputError::Empty);
    }
    let expected = width * height * 3;
    if data.len() != expected {
        return Err(OutputError::Format(format!(
            "expected {expected} data bytes, got {}",
            data.len()
        )));
    }
    let rgb = data.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    Ok(PpmImage { width, height, rgb })
}

fn encode_u8(linear: f64) -> u8 {
    let clipped = linear.clamp(0.0, 1.0);
    (srgb_encode(clipped) * 255.0).round() as u8
}

fn parse_usize(token: &[u8]) -> Result<usize, OutputError> {
    std::str::from_utf8(token)
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or_else(|| OutputError::Format("expected unsigned integer in header".into()))
}

/// Whitespace-separated header tokens, skipping `#` comments.
pub(crate) struct Tokens<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Tokens<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub(crate) fn next_token(&mut self) -> Result<&'a [u8], OutputError> {
        loop {
            match self.bytes.get(self.pos) {
                None => return Err(OutputError::Format("truncated header".into())),
                Some(b) if b.is_ascii_whitespace() => self.pos += 1,
                Some(b'#') => {
                    while self.bytes.get(self.pos).is_some_and(|&b| b != b'\n') {
                        self.pos += 1;
                    }
                }
                Some(_) => break,
            }
        }
        let start = self.pos;
        while self
            .bytes
            .get(self.pos)
            .is_some_and(|b| !b.is_ascii_whitespace())
        {
            self.pos += 1;
        }
        Ok(&self.bytes[start..self.pos])
    }

    /// Consumes exactly one whitespace byte and returns the rest.
    pub(crate) fn data_after_single_whitespace(&mut self) -> Result<&'a [u8], OutputError> {
        match self.bytes.get(self.pos) {
            Some(b) if b.is_ascii_whitespace() => Ok(&self.bytes[self.pos + 1..]),
            _ => Err(OutputError::Format("missing separator before data".into())),
        }
    }
}
