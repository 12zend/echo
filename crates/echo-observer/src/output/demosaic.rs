//! Demosaicing: reconstruct full RGB from a Bayer mosaic (preview develop stage).
//!
//! This is a non-physical develop stage (ADR-0003 §4). Production outputs (spectral
//! EXR, RAW) do not apply it. Its job is to show the colour aliasing that the
//! mosaic causes (PH-28-010). Aliasing is a real effect, so it is not removed.
//!
//! Two methods are provided:
//!
//! - [`bilinear`]: the reference. Each missing channel is the mean of the nearest
//!   samples of that channel in the 3×3 neighbourhood.
//! - [`malvar_he_cutler`]: 5×5 linear filters from Malvar, He and Cutler,
//!   "High-quality linear interpolation for demosaicing of Bayer-patterned color
//!   images", ICASSP 2004 (IEEE, doi:10.1109/ICASSP.2004.1326587). Their gains
//!   α = 1/2, β = 5/8, γ = 3/4 are the values stated in §3.2 of the paper. The
//!   integer kernels are the equivalent FIR filters of Fig. 2 of the paper.
//!
//! Boundaries use reflection without repeating the edge sample (reflect-101).
//! This keeps the Bayer parity, so a reflected sample has the same channel as the
//! sample it replaces.
//!
//! Terms: PH-28-010

use crate::sensor::cfa::{BayerPattern, Channel};

use super::OutputError;

/// Demosaiced image: `[R, G, B]` per pixel, row-major from the top row.
pub type RgbPixels = Vec<[f64; 3]>;

/// Bilinear demosaicing (reference method).
///
/// `mosaic` holds one recorded value per photosite, row-major from the top row.
/// Each photosite keeps its recorded channel. The other two channels are the mean
/// of the same-channel samples in its 3×3 neighbourhood. These are 4 samples for
/// G at R or B, 2 for R or B at G, and 4 diagonal samples for R at B or B at R.
///
/// Terms: PH-28-010
///
/// # Errors
///
/// Returns [`OutputError::Empty`] for zero width or height, and
/// [`OutputError::SizeMismatch`] if `mosaic` does not have `width * height` entries.
pub fn bilinear(
    pattern: BayerPattern,
    width: usize,
    height: usize,
    mosaic: &[f64],
) -> Result<RgbPixels, OutputError> {
    check_mosaic(width, height, mosaic.len())?;
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let site = pattern.channel_at(x, y);
            let mut rgb = [0.0; 3];
            for channel in [Channel::R, Channel::G, Channel::B] {
                rgb[channel.index()] = if channel == site {
                    mosaic[y * width + x]
                } else {
                    mean_of_neighbours(pattern, width, height, mosaic, x, y, channel)
                };
            }
            out.push(rgb);
        }
    }
    Ok(out)
}

/// Malvar–He–Cutler 5×5 linear demosaicing.
///
/// Recorded channels are kept as they are. Every missing channel is the filter
/// response of the 5×5 kernel for its (site, target) pair. The kernel is chosen by
/// the site channel and the target channel. For G sites, the orientation depends on
/// whether the target sample lies horizontally or vertically.
///
/// Terms: PH-28-010
///
/// # Errors
///
/// Same as [`bilinear`].
pub fn malvar_he_cutler(
    pattern: BayerPattern,
    width: usize,
    height: usize,
    mosaic: &[f64],
) -> Result<RgbPixels, OutputError> {
    check_mosaic(width, height, mosaic.len())?;
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let site = pattern.channel_at(x, y);
            let mut rgb = [0.0; 3];
            for channel in [Channel::R, Channel::G, Channel::B] {
                rgb[channel.index()] = if channel == site {
                    mosaic[y * width + x]
                } else {
                    let kernel = kernel_for(pattern, x, y, site, channel);
                    apply_kernel(&kernel, width, height, mosaic, x, y)
                };
            }
            out.push(rgb);
        }
    }
    Ok(out)
}

/// Divisor of all 5×5 kernels below; every kernel sums to 8.
const KERNEL_DIVISOR: f64 = 8.0;

/// G at an R or B site: gradient-corrected bilinear with α = 1/2.
const KERNEL_G_AT_RB: [[f64; 5]; 5] = [
    [0.0, 0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 2.0, 0.0, 0.0],
    [-1.0, 2.0, 4.0, 2.0, -1.0],
    [0.0, 0.0, 2.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0, 0.0],
];

/// R at a G site in an R row (R samples horizontal), with β = 5/8.
const KERNEL_RB_AT_G_HORIZONTAL: [[f64; 5]; 5] = [
    [0.0, 0.0, 0.5, 0.0, 0.0],
    [0.0, -1.0, 0.0, -1.0, 0.0],
    [-1.0, 4.0, 5.0, 4.0, -1.0],
    [0.0, -1.0, 0.0, -1.0, 0.0],
    [0.0, 0.0, 0.5, 0.0, 0.0],
];

/// R or B at a B or R site (diagonal samples), with γ = 3/4.
const KERNEL_RB_AT_RB: [[f64; 5]; 5] = [
    [0.0, 0.0, -1.5, 0.0, 0.0],
    [0.0, 2.0, 0.0, 2.0, 0.0],
    [-1.5, 0.0, 6.0, 0.0, -1.5],
    [0.0, 2.0, 0.0, 2.0, 0.0],
    [0.0, 0.0, -1.5, 0.0, 0.0],
];

/// Kernel for a missing channel at a site. Indices of the 5×5 array are `[dy + 2][dx + 2]`.
fn kernel_for(
    pattern: BayerPattern,
    x: usize,
    y: usize,
    site: Channel,
    target: Channel,
) -> [[f64; 5]; 5] {
    match (site, target) {
        (Channel::G, _) => {
            // Target samples lie horizontally from a G site if the row neighbour has the target.
            if pattern.channel_at(x + 1, y) == target {
                KERNEL_RB_AT_G_HORIZONTAL
            } else {
                transpose(KERNEL_RB_AT_G_HORIZONTAL)
            }
        }
        (_, Channel::G) => KERNEL_G_AT_RB,
        _ => KERNEL_RB_AT_RB,
    }
}

fn transpose(k: [[f64; 5]; 5]) -> [[f64; 5]; 5] {
    let mut t = [[0.0; 5]; 5];
    for (i, row) in k.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            t[j][i] = v;
        }
    }
    t
}

fn apply_kernel(
    kernel: &[[f64; 5]; 5],
    width: usize,
    height: usize,
    mosaic: &[f64],
    x: usize,
    y: usize,
) -> f64 {
    let mut acc = 0.0;
    for (ky, row) in kernel.iter().enumerate() {
        for (kx, &w) in row.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let sx = reflect(x as isize + kx as isize - 2, width);
            let sy = reflect(y as isize + ky as isize - 2, height);
            acc += w * mosaic[sy * width + sx];
        }
    }
    acc / KERNEL_DIVISOR
}

/// Mean of the samples of `target` in the 3×3 neighbourhood of `(x, y)`.
fn mean_of_neighbours(
    pattern: BayerPattern,
    width: usize,
    height: usize,
    mosaic: &[f64],
    x: usize,
    y: usize,
    target: Channel,
) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for dy in -1isize..=1 {
        for dx in -1isize..=1 {
            let sx = reflect(x as isize + dx, width);
            let sy = reflect(y as isize + dy, height);
            if pattern.channel_at(sx, sy) == target {
                sum += mosaic[sy * width + sx];
                count += 1;
            }
        }
    }
    // Every neighbourhood contains at least one sample of each other channel.
    sum / count as f64
}

/// Reflect-101 index mapping into `0..n`. It preserves the Bayer parity.
fn reflect(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let n = n as isize;
    let period = 2 * (n - 1);
    let mut k = i.rem_euclid(period);
    if k >= n {
        k = period - k;
    }
    k as usize
}

fn check_mosaic(width: usize, height: usize, actual: usize) -> Result<(), OutputError> {
    if width == 0 || height == 0 {
        return Err(OutputError::Empty);
    }
    let expected = width * height;
    if actual != expected {
        return Err(OutputError::SizeMismatch { expected, actual });
    }
    Ok(())
}
