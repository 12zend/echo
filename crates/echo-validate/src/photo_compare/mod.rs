//! L6 real-photo comparison protocol (`docs/06_validation_and_realism.md` §4).
//!
//! The real photographs in `data/reference_photos/` are developed JPEG or PNG files, so their
//! values are transfer-encoded sRGB, not radiance. This module adds what [`crate::photo`] does
//! not have: the sRGB inverse (IEC 61966-2-1:1999), and alignment-free statistics for a fixed
//! protocol (region ratios, chromaticity, edge falloff, vertical gradient, transition width).
//! Histogram, CIEDE2000 and local contrast come from [`crate::photo::analyze`] and are not
//! duplicated here.
//!
//! The protocol is applied identically to every real photograph and every echo render, so no
//! image is measured with a region chosen after looking at its numbers.
//!
//! Terms: PH-30-015

use crate::photo::{LinearImage, PhotoError, Rect, linear_srgb_to_xyz, luminance, region_mean};

/// sRGB electro-optical transfer function: encoded value in `[0, 1]` to linear light.
/// Inputs outside `[0, 1]` are clamped.
///
/// Source: IEC 61966-2-1:1999, eq. (2) (the linear segment threshold 0.04045, slope 12.92).
///
/// Terms: PH-30-015
pub fn srgb_to_linear(encoded: f64) -> f64 {
    let v = encoded.clamp(0.0, 1.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Inverse of [`srgb_to_linear`]: linear light in `[0, 1]` to the encoded value.
///
/// Terms: PH-30-015
pub fn linear_to_srgb(linear: f64) -> f64 {
    let v = linear.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Applies [`srgb_to_linear`] to every sample. Returns `None` only if the image cannot be
/// rebuilt (never for a valid [`LinearImage`]).
///
/// Terms: PH-30-015
pub fn linearize(img: &LinearImage) -> Option<LinearImage> {
    let data = img.data().iter().map(|&v| srgb_to_linear(v)).collect();
    LinearImage::new(img.width(), img.height(), img.channels(), data)
}

/// CIE 1931 chromaticity `(x, y)` of a linear sRGB colour. Returns `None` for zero or
/// negative total tristimulus value.
///
/// Terms: PH-30-015
pub fn chromaticity_xy(rgb: [f64; 3]) -> Option<(f64, f64)> {
    let [x, y, z] = linear_srgb_to_xyz(rgb);
    let s = x + y + z;
    (s > 0.0).then(|| (x / s, y / s))
}

/// Mean BT.709 luminance of a region. `None` for an empty or out-of-bounds region.
///
/// Terms: PH-30-015
pub fn region_luminance(img: &LinearImage, r: Rect) -> Option<f64> {
    region_mean(img, r).map(luminance)
}

/// Mean luminance of each row, top row first.
///
/// Terms: PH-30-015
pub fn row_profile(img: &LinearImage) -> Vec<f64> {
    (0..img.height())
        .map(|y| {
            let sum: f64 = (0..img.width()).map(|x| luminance(img.rgb(x, y))).sum();
            sum / img.width() as f64
        })
        .collect()
}

/// Least-squares slope of `log2(profile)` against the sample index, in stops per sample.
/// Only strictly positive samples are used. `None` when fewer than two are positive.
///
/// Terms: PH-30-015
pub fn log2_slope_per_sample(profile: &[f64]) -> Option<f64> {
    let pts: Vec<(f64, f64)> = profile
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > 0.0)
        .map(|(i, v)| (i as f64, v.log2()))
        .collect();
    if pts.len() < 2 {
        return None;
    }
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx) * (p.0 - mx)).sum();
    let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    (sxx > 0.0).then(|| sxy / sxx)
}

/// 10 % to 90 % width, in samples, of a profile's transition between its minimum and maximum.
///
/// The scan starts at index 0. The direction is rising if the last sample is not below the
/// first, and falling otherwise. Crossings are found by linear interpolation at the first
/// sample that reaches each level. The width is the distance between those two crossings.
/// For a straight ramp of length `L` between two plateaus, the result is `0.8 * L`.
///
/// Terms: PH-30-015
pub fn transition_width_samples(profile: &[f64]) -> Option<f64> {
    let n = profile.len();
    if n < 2 {
        return None;
    }
    let lo = profile.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = profile.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if hi <= lo {
        return None;
    }
    let rising = profile[n - 1] >= profile[0];
    let crossing = |target: f64| -> Option<f64> {
        (1..n).find_map(|i| {
            let (a, b) = (profile[i - 1], profile[i]);
            let hit = if rising {
                a < target && b >= target
            } else {
                a > target && b <= target
            };
            hit.then(|| (i - 1) as f64 + (target - a) / (b - a))
        })
    };
    let t10 = crossing(lo + 0.1 * (hi - lo))?;
    let t90 = crossing(lo + 0.9 * (hi - lo))?;
    Some((t90 - t10).abs())
}

/// Protocol metrics of one linear image, fixed regions as described on [`measure`].
///
/// Terms: PH-30-015
#[derive(Debug, Clone, PartialEq)]
pub struct ProtocolMetrics {
    /// Mean BT.709 luminance of the centre box (the middle third in both directions).
    pub centre_luminance: f64,
    /// Mean luminance of the border ring divided by the centre luminance (edge falloff).
    pub border_to_centre: f64,
    /// Chromaticity `(x, y)` of the top fifth of the image.
    pub top_xy: (f64, f64),
    /// Chromaticity `(x, y)` of the bottom fifth of the image.
    pub bottom_xy: (f64, f64),
    /// Slope of `log2` row-mean luminance, in stops per pixel row (vertical gradient).
    pub vertical_slope_stops_per_row: f64,
    /// 10 % to 90 % transition width of the row-mean luminance, in pixel rows.
    pub transition_width_rows: Option<f64>,
}

/// Measures one linear image with the fixed protocol:
/// - centre box: `[w/3, 2w/3) x [h/3, 2h/3)`;
/// - border ring: pixels within `w/10` of a vertical edge or `h/10` of a horizontal edge;
/// - top fifth `[0, w) x [0, h/5)`, bottom fifth `[0, w) x [4h/5, h)`;
/// - vertical gradient and transition width from the row-mean profile.
///
/// Returns [`PhotoError::Size`] for images smaller than 10 px in either direction and
/// [`PhotoError::Format`] for a zero-luminance centre or chromaticity.
///
/// Terms: PH-30-015
pub fn measure(img: &LinearImage) -> Result<ProtocolMetrics, PhotoError> {
    let (w, h) = (img.width(), img.height());
    if w < 10 || h < 10 {
        return Err(PhotoError::Size("image smaller than 10 px".into()));
    }
    let zero = || PhotoError::Format("zero-luminance region".into());
    let centre = Rect {
        x0: w / 3,
        y0: h / 3,
        x1: 2 * w / 3,
        y1: 2 * h / 3,
    };
    let centre_luminance = region_luminance(img, centre).ok_or_else(zero)?;
    if centre_luminance <= 0.0 {
        return Err(zero());
    }
    let (bx, by) = (w / 10, h / 10);
    let (mut sum, mut n) = (0.0, 0usize);
    for y in 0..h {
        for x in 0..w {
            if x < bx || x >= w - bx || y < by || y >= h - by {
                sum += luminance(img.rgb(x, y));
                n += 1;
            }
        }
    }
    let border_to_centre = (sum / n as f64) / centre_luminance;
    let xy_of = |r: Rect| -> Result<(f64, f64), PhotoError> {
        let m = region_mean(img, r).ok_or_else(zero)?;
        chromaticity_xy(m).ok_or_else(zero)
    };
    let top_xy = xy_of(Rect {
        x0: 0,
        y0: 0,
        x1: w,
        y1: h / 5,
    })?;
    let bottom_xy = xy_of(Rect {
        x0: 0,
        y0: 4 * h / 5,
        x1: w,
        y1: h,
    })?;
    let profile = row_profile(img);
    let vertical_slope_stops_per_row = log2_slope_per_sample(&profile).ok_or_else(zero)?;
    Ok(ProtocolMetrics {
        centre_luminance,
        border_to_centre,
        top_xy,
        bottom_xy,
        vertical_slope_stops_per_row,
        transition_width_rows: transition_width_samples(&profile),
    })
}
