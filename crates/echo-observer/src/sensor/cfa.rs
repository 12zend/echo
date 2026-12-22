//! Colour filter array (Bayer mosaic): which channel each photosite records, and
//! the expected photoelectrons per photosite from a spectral irradiance.
//!
//! This is the physical sampling stage. Demosaicing is a develop stage and lives
//! in `output::demosaic` (ADR-0003 §4). The mosaic is never interpolated here.
//!
//! The quantum efficiency of each channel is a constructor argument. No default
//! QE is provided: a real sensor profile must come with its source.
//!
//! Terms: PH-28-010

use echo_core::spectral::Spectrum;
use echo_core::units::{Area, Length, Time};

use super::SensorError;
use super::expected::{SpectralIrradiance, expected_photoelectrons};

/// A colour channel of the sensor.
///
/// Terms: PH-28-010
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    /// Red.
    R,
    /// Green.
    G,
    /// Blue.
    B,
}

impl Channel {
    /// Index `0`, `1`, `2` for `R`, `G`, `B`.
    pub fn index(self) -> usize {
        match self {
            Self::R => 0,
            Self::G => 1,
            Self::B => 2,
        }
    }
}

/// Bayer 2×2 phase: the channel of the top-left photosite of the repeating tile.
///
/// The four phases are the four cyclic shifts of the Bayer tile. Bayer (US
/// 3,971,065, 1976) describes the pattern; the phase names follow the usual
/// convention of listing the top row first.
///
/// Terms: PH-28-010
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BayerPattern {
    /// Top row R G, bottom row G B.
    Rggb,
    /// Top row G R, bottom row B G.
    Grbg,
    /// Top row G B, bottom row R G.
    Gbrg,
    /// Top row B G, bottom row G R.
    Bggr,
}

impl BayerPattern {
    /// Channel recorded by the photosite at column `x`, row `y` (row 0 at the top).
    ///
    /// Terms: PH-28-010
    pub fn channel_at(self, x: usize, y: usize) -> Channel {
        use Channel::{B, G, R};
        let tile = match self {
            Self::Rggb => [[R, G], [G, B]],
            Self::Grbg => [[G, R], [B, G]],
            Self::Gbrg => [[G, B], [R, G]],
            Self::Bggr => [[B, G], [G, R]],
        };
        tile[y % 2][x % 2]
    }
}

/// Spectral quantum efficiency of the three channels of a colour sensor.
///
/// The values are constructor arguments. Tests use test curves, which are not
/// measured sensor data.
///
/// Terms: PH-28-010, PH-20-004
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelQe {
    qe: [Spectrum; 3],
}

impl ChannelQe {
    /// Builds the per-channel QE from spectra for R, G and B.
    ///
    /// Terms: PH-28-010
    pub fn new(r: Spectrum, g: Spectrum, b: Spectrum) -> Self {
        Self { qe: [r, g, b] }
    }

    /// QE spectrum of `channel`.
    pub fn get(&self, channel: Channel) -> &Spectrum {
        &self.qe[channel.index()]
    }
}

/// Expected photoelectrons per channel for one photosite-sized area.
///
/// `irradiance` is the spectral irradiance at the sensor surface (PH-28-001 output),
/// sampled at ascending wavelengths. The result is `[N_R, N_G, N_B]` for a pixel
/// of area `pixel_area` exposed for `exposure`. Each entry is the expected count
/// of the channel's own response, not of the photosite's colour.
///
/// Terms: PH-28-010, PH-20-004
///
/// # Errors
///
/// Propagates [`SensorError::InvalidSpectrum`] from [`expected_photoelectrons`].
pub fn channel_expected_electrons(
    irradiance: &[(Length, SpectralIrradiance)],
    qe: &ChannelQe,
    pixel_area: Area,
    exposure: Time,
) -> Result<[f64; 3], SensorError> {
    let mut out = [0.0; 3];
    for channel in [Channel::R, Channel::G, Channel::B] {
        out[channel.index()] =
            expected_photoelectrons(irradiance, qe.get(channel), pixel_area, exposure)?;
    }
    Ok(out)
}

/// Samples per-pixel channel values through the colour filter array.
///
/// `per_channel` holds `[value_R, value_G, value_B]` for each pixel, row-major from
/// the top row. The output keeps only the channel that the photosite records.
///
/// Terms: PH-28-010
///
/// # Errors
///
/// Returns [`SensorError::InvalidParameter`] if the width or height is zero, or if
/// `per_channel` does not have `width * height` entries.
pub fn sample_mosaic(
    pattern: BayerPattern,
    width: usize,
    height: usize,
    per_channel: &[[f64; 3]],
) -> Result<Vec<f64>, SensorError> {
    if width == 0 || height == 0 {
        return Err(SensorError::InvalidParameter(
            "image has zero width or height",
        ));
    }
    if per_channel.len() != width * height {
        return Err(SensorError::InvalidParameter(
            "pixel count does not match width * height",
        ));
    }
    let mut mosaic = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let channel = pattern.channel_at(x, y);
            mosaic.push(per_channel[y * width + x][channel.index()]);
        }
    }
    Ok(mosaic)
}
