//! L6 photo comparison metrics (`docs/06_validation_and_realism.md` §4).
//!
//! Inputs are **linear** images (PFM `PF`, or 16-bit binary PGM `P5` whose values are
//! treated as linear light after dividing by `maxval`). Nothing here applies a transfer
//! function, so the metrics compare RAW-equivalent data and never the developed JPEG.
//!
//! Metrics (docs §4 item 4):
//! - colour chart difference: CIEDE2000 (Sharma, Wu, Dalal 2005, see [`ciede2000`]);
//! - luminance histogram in stops (log2 bins, linear light);
//! - noise statistics: photon-transfer fit `var = gain * mean + intercept`;
//! - spatial frequency spectrum: exponent `beta` of the radially averaged power `P(f) ~ f^-beta`;
//! - local contrast: RMS of `(I - local mean) / local mean` with a box window.
//!
//! The PFM and PGM readers are implemented here because `echo-validate` does not depend on
//! `echo-observer` (adding that dependency would touch `crates/echo-validate/Cargo.toml`,
//! outside this task's path).
//!
//! Terms: PH-30-015, PH-28-004, PH-20-016

use std::fmt::Write as _;

use crate::report::{Level, Report};

/// Error for reading images and fitting metrics.
///
/// Terms: PH-30-015
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PhotoError {
    /// The byte stream does not follow the PFM or PGM layout.
    #[error("image format error: {0}")]
    Format(String),
    /// The operation needs a power-of-two square size or more samples.
    #[error("unsupported size: {0}")]
    Size(String),
}

/// Linear image, top row first, row-major, `channels` values per pixel (1 or 3).
///
/// Terms: PH-30-015
#[derive(Debug, Clone, PartialEq)]
pub struct LinearImage {
    width: usize,
    height: usize,
    channels: usize,
    data: Vec<f64>,
}

impl LinearImage {
    /// Creates an image. Returns `None` when the data length does not match or the
    /// channel count is not 1 or 3.
    ///
    /// Terms: PH-30-015
    pub fn new(width: usize, height: usize, channels: usize, data: Vec<f64>) -> Option<Self> {
        let ok = (channels == 1 || channels == 3)
            && width > 0
            && height > 0
            && data.len() == width * height * channels;
        ok.then_some(Self {
            width,
            height,
            channels,
            data,
        })
    }

    /// Width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Channels per pixel (1 or 3).
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Raw values, row-major from the top row.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// RGB triple at `(x, y)`; a grey image returns the same value in all three slots.
    ///
    /// Terms: PH-30-015
    pub fn rgb(&self, x: usize, y: usize) -> [f64; 3] {
        let i = (y * self.width + x) * self.channels;
        if self.channels == 1 {
            [self.data[i]; 3]
        } else {
            [self.data[i], self.data[i + 1], self.data[i + 2]]
        }
    }

    /// Grey value per pixel: the mean of the channels.
    fn gray(&self) -> Vec<f64> {
        (0..self.width * self.height)
            .map(|p| {
                let c = &self.data[p * self.channels..(p + 1) * self.channels];
                c.iter().sum::<f64>() / self.channels as f64
            })
            .collect()
    }
}

/// Reads a PFM (`PF`, colour, either endianness) file into a top-first linear image.
///
/// The scale is used only for its sign (negative = little-endian); the data values are
/// returned as stored. Layout reference: Portable Float Map (Pixar specification, 1999,
/// as also described in `crates/echo-observer/src/output/pfm.rs`).
///
/// Terms: PH-30-015
pub fn read_pfm(bytes: &[u8]) -> Result<LinearImage, PhotoError> {
    let mut cur = Tokens::new(bytes);
    if cur.token()? != b"PF" {
        return Err(PhotoError::Format("expected PF magic".into()));
    }
    let width = parse_dim(cur.token()?)?;
    let height = parse_dim(cur.token()?)?;
    let scale: f64 = parse_num(cur.token()?)?;
    if !scale.is_finite() || scale == 0.0 {
        return Err(PhotoError::Format(
            "PFM scale must be finite and non-zero".into(),
        ));
    }
    let data = cur.after_single_whitespace()?;
    let expected = width * height * 12;
    if data.len() != expected {
        return Err(PhotoError::Format(format!(
            "expected {expected} data bytes, got {}",
            data.len()
        )));
    }
    let little = scale < 0.0;
    let value = |b: &[u8]| -> f64 {
        let arr = [b[0], b[1], b[2], b[3]];
        f64::from(if little {
            f32::from_le_bytes(arr)
        } else {
            f32::from_be_bytes(arr)
        })
    };
    // File rows are stored bottom first.
    let mut out = vec![0.0; width * height * 3];
    for (file_row, row) in data.chunks_exact(width * 12).enumerate() {
        let top = height - 1 - file_row;
        for (x, px) in row.chunks_exact(12).enumerate() {
            for c in 0..3 {
                out[(top * width + x) * 3 + c] = value(&px[c * 4..c * 4 + 4]);
            }
        }
    }
    LinearImage::new(width, height, 3, out).ok_or_else(|| PhotoError::Format("bad size".into()))
}

/// Reads a binary 16-bit greyscale PGM (`P5`, maxval 65535, big-endian samples).
///
/// Values are divided by `maxval` and treated as linear. A PGM is linear only when the
/// camera export was made without a transfer curve; the caller must ensure that.
///
/// Terms: PH-30-015
pub fn read_pgm16(bytes: &[u8]) -> Result<LinearImage, PhotoError> {
    let mut cur = Tokens::new(bytes);
    if cur.token()? != b"P5" {
        return Err(PhotoError::Format("expected P5 magic".into()));
    }
    let width = parse_dim(cur.token()?)?;
    let height = parse_dim(cur.token()?)?;
    let maxval: usize = parse_num(cur.token()?)?;
    if maxval != 65535 {
        return Err(PhotoError::Format(format!(
            "only maxval 65535 is supported, got {maxval}"
        )));
    }
    let data = cur.after_single_whitespace()?;
    let expected = width * height * 2;
    if data.len() != expected {
        return Err(PhotoError::Format(format!(
            "expected {expected} data bytes, got {}",
            data.len()
        )));
    }
    let values: Vec<f64> = data
        .chunks_exact(2)
        .map(|b| f64::from(u16::from_be_bytes([b[0], b[1]])) / 65535.0)
        .collect();
    LinearImage::new(width, height, 1, values).ok_or_else(|| PhotoError::Format("bad size".into()))
}

/// Reads PFM or 16-bit PGM, chosen by the magic number.
///
/// Terms: PH-30-015
pub fn read_linear_image(bytes: &[u8]) -> Result<LinearImage, PhotoError> {
    match bytes.get(..2) {
        Some(b"PF") => read_pfm(bytes),
        Some(b"P5") => read_pgm16(bytes),
        _ => Err(PhotoError::Format("unknown magic number".into())),
    }
}

/// Whitespace tokenizer over a header; stops after the header's single trailing whitespace.
struct Tokens<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Tokens<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn token(&mut self) -> Result<&'a [u8], PhotoError> {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        let start = self.pos;
        while self.pos < self.bytes.len() && !self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
        if start == self.pos {
            return Err(PhotoError::Format("unexpected end of header".into()));
        }
        Ok(&self.bytes[start..self.pos])
    }

    /// Skips exactly one whitespace byte and returns the rest (binary data).
    fn after_single_whitespace(&mut self) -> Result<&'a [u8], PhotoError> {
        match self.bytes.get(self.pos) {
            Some(b) if b.is_ascii_whitespace() => Ok(&self.bytes[self.pos + 1..]),
            _ => Err(PhotoError::Format("missing whitespace before data".into())),
        }
    }
}

fn parse_num<T: std::str::FromStr>(token: &[u8]) -> Result<T, PhotoError> {
    std::str::from_utf8(token)
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| PhotoError::Format("invalid number in header".into()))
}

fn parse_dim(token: &[u8]) -> Result<usize, PhotoError> {
    let n: usize = parse_num(token)?;
    if n == 0 {
        return Err(PhotoError::Format("zero dimension".into()));
    }
    Ok(n)
}

// ---------------------------------------------------------------------------
// Colour: sRGB (D65) to CIE 1976 L*a*b*
// ---------------------------------------------------------------------------

/// Linear sRGB (D65) to CIE XYZ matrix, IEC 61966-2-1:1999 (sRGB) with the D65 white.
/// Only the white-point row sums are checked in tests (against the D65 chromaticity).
///
/// Terms: PH-30-015
pub const SRGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.4124, 0.3576, 0.1805],
    [0.2126, 0.7152, 0.0722],
    [0.0193, 0.1192, 0.9505],
];

/// D65 reference white (Y = 1) from the CIE 1931 chromaticity (x, y) = (0.3127, 0.3290),
/// CIE 15:2004 / IEC 61966-2-1: X = x / y, Z = (1 - x - y) / y.
///
/// Terms: PH-30-015
pub const D65_WHITE_XYZ: [f64; 3] = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];

/// Converts linear sRGB (D65) to XYZ with Y in `[0, 1]` for white.
///
/// Terms: PH-30-015
pub fn linear_srgb_to_xyz(rgb: [f64; 3]) -> [f64; 3] {
    let m = SRGB_TO_XYZ;
    [0, 1, 2].map(|r| m[r][0] * rgb[0] + m[r][1] * rgb[1] + m[r][2] * rgb[2])
}

/// Converts XYZ to CIE 1976 L*a*b* relative to the D65 white.
///
/// Terms: PH-30-015
pub fn xyz_to_lab(xyz: [f64; 3]) -> [f64; 3] {
    let delta: f64 = 6.0 / 29.0;
    let f = |t: f64| {
        if t > delta * delta * delta {
            t.cbrt()
        } else {
            t / (3.0 * delta * delta) + 4.0 / 29.0
        }
    };
    let fx = f(xyz[0] / D65_WHITE_XYZ[0]);
    let fy = f(xyz[1] / D65_WHITE_XYZ[1]);
    let fz = f(xyz[2] / D65_WHITE_XYZ[2]);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Linear sRGB (D65) to CIE L*a*b*.
///
/// Terms: PH-30-015
pub fn linear_srgb_to_lab(rgb: [f64; 3]) -> [f64; 3] {
    xyz_to_lab(linear_srgb_to_xyz(rgb))
}

/// CIEDE2000 colour difference with `kL = kC = kH = 1`.
///
/// Implements Sharma, Wu, Dalal, "The CIEDE2000 Color-Difference Formula: Implementation
/// Notes, Supplementary Test Data, and Mathematical Observations", Color Res. Appl. 30(1),
/// 21-30 (2005), DOI 10.1002/col.20070, Eqs. (1)-(22). Choices the paper makes explicit:
/// signed `dC'` and `dH'`; hue in `[0, 360)` with the hue of a zero-chroma colour set to 0;
/// the mean hue boundary case `|h1 - h2| <= 180` with `h1 + h2 = 360` gives 0.
///
/// Terms: PH-30-015
pub fn ciede2000(lab1: [f64; 3], lab2: [f64; 3]) -> f64 {
    let (l1, a1, b1) = (lab1[0], lab1[1], lab1[2]);
    let (l2, a2, b2) = (lab2[0], lab2[1], lab2[2]);
    let c1 = a1.hypot(b1);
    let c2 = a2.hypot(b2);
    let cbar = (c1 + c2) / 2.0;
    let pow7 = |c: f64| c.powi(7);
    let g = 0.5 * (1.0 - (pow7(cbar) / (pow7(cbar) + pow7(25.0))).sqrt());
    let ap1 = (1.0 + g) * a1;
    let ap2 = (1.0 + g) * a2;
    let cp1 = ap1.hypot(b1);
    let cp2 = ap2.hypot(b2);
    let hp1 = hue_deg(b1, ap1);
    let hp2 = hue_deg(b2, ap2);

    let dl = l2 - l1;
    let dc = cp2 - cp1;
    let dh_prime = if cp1 * cp2 == 0.0 {
        0.0
    } else {
        let d = hp2 - hp1;
        if d.abs() <= 180.0 {
            d
        } else if d > 180.0 {
            d - 360.0
        } else {
            d + 360.0
        }
    };
    let dh = 2.0 * (cp1 * cp2).sqrt() * (dh_prime.to_radians() / 2.0).sin();

    let lbar = (l1 + l2) / 2.0;
    let cbar_p = (cp1 + cp2) / 2.0;
    let hbar = mean_hue(hp1, hp2, cp1 * cp2);

    let t = 1.0 - 0.17 * (hbar - 30.0).to_radians().cos()
        + 0.24 * (2.0 * hbar).to_radians().cos()
        + 0.32 * (3.0 * hbar + 6.0).to_radians().cos()
        - 0.20 * (4.0 * hbar - 63.0).to_radians().cos();
    let d_theta = 30.0 * (-((hbar - 275.0) / 25.0).powi(2)).exp();
    let p7 = pow7(cbar_p);
    let rc = 2.0 * (p7 / (p7 + pow7(25.0))).sqrt();
    let sl = 1.0 + 0.015 * (lbar - 50.0).powi(2) / (20.0 + (lbar - 50.0).powi(2)).sqrt();
    let sc = 1.0 + 0.045 * cbar_p;
    let sh = 1.0 + 0.015 * cbar_p * t;
    let rt = -(2.0 * d_theta).to_radians().sin() * rc;

    let tl = dl / sl;
    let tc = dc / sc;
    let th = dh / sh;
    (tl * tl + tc * tc + th * th + rt * tc * th).sqrt()
}

/// Hue angle in degrees in `[0, 360)`; zero when both `b` and `a'` are zero.
fn hue_deg(b: f64, ap: f64) -> f64 {
    if b == 0.0 && ap == 0.0 {
        return 0.0;
    }
    let h = b.atan2(ap).to_degrees();
    if h < 0.0 { h + 360.0 } else { h }
}

/// Mean hue of Eq. (14), with the boundary choice of Sharma et al. 2005 note 5.
fn mean_hue(h1: f64, h2: f64, cc: f64) -> f64 {
    if cc == 0.0 {
        return h1 + h2;
    }
    let d = (h1 - h2).abs();
    let sum = h1 + h2;
    if d <= 180.0 {
        if sum == 360.0 { 0.0 } else { sum / 2.0 }
    } else if sum < 360.0 {
        (sum + 360.0) / 2.0
    } else {
        (sum - 360.0) / 2.0
    }
}

/// Colour difference of each measured patch against its reference Lab value.
///
/// `measured_rgb` are linear sRGB patch means; `reference_lab` are the chart's published
/// L*a*b* values under D65. The two slices must have the same length.
///
/// Terms: PH-30-015
pub fn chart_delta_e(measured_rgb: &[[f64; 3]], reference_lab: &[[f64; 3]]) -> Option<Vec<f64>> {
    (measured_rgb.len() == reference_lab.len()).then(|| {
        measured_rgb
            .iter()
            .zip(reference_lab)
            .map(|(rgb, reference)| ciede2000(linear_srgb_to_lab(*rgb), *reference))
            .collect()
    })
}

// ---------------------------------------------------------------------------
// Histogram and patch statistics
// ---------------------------------------------------------------------------

/// Rectangular region in pixel coordinates, half-open `[x0, x1) x [y0, y1)`.
///
/// Terms: PH-30-015
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    /// Left edge (inclusive).
    pub x0: usize,
    /// Top edge (inclusive).
    pub y0: usize,
    /// Right edge (exclusive).
    pub x1: usize,
    /// Bottom edge (exclusive).
    pub y1: usize,
}

/// Mean RGB of a region (a grey image gives equal channels). Returns `None` for an empty or
/// out-of-bounds region.
///
/// Terms: PH-30-015
pub fn region_mean(img: &LinearImage, r: Rect) -> Option<[f64; 3]> {
    if r.x0 >= r.x1 || r.y0 >= r.y1 || r.x1 > img.width || r.y1 > img.height {
        return None;
    }
    let mut sum = [0.0; 3];
    for y in r.y0..r.y1 {
        for x in r.x0..r.x1 {
            let c = img.rgb(x, y);
            for k in 0..3 {
                sum[k] += c[k];
            }
        }
    }
    let n = ((r.x1 - r.x0) * (r.y1 - r.y0)) as f64;
    Some(sum.map(|s| s / n))
}

/// Luminance with Rec. ITU-R BT.709 coefficients (the Y row of [`SRGB_TO_XYZ`]).
///
/// Terms: PH-30-015
pub fn luminance(rgb: [f64; 3]) -> f64 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

/// Histogram of pixel luminance over `bins` equal bins of log2 (stops) in
/// `[ev_min, ev_max)`. Values below the range go to the first bin, above to the last;
/// non-positive luminance is counted in `below` and not in any bin.
///
/// Returns `(bins, below)`.
///
/// Terms: PH-30-015
pub fn luminance_histogram_ev(
    img: &LinearImage,
    ev_min: f64,
    ev_max: f64,
    bins: usize,
) -> (Vec<u64>, u64) {
    let mut hist = vec![0u64; bins];
    let mut below = 0u64;
    let width = (ev_max - ev_min) / bins as f64;
    for p in 0..img.width * img.height {
        let y = luminance(img.rgb(p % img.width, p / img.width));
        if y <= 0.0 || !y.is_finite() {
            below += 1;
            continue;
        }
        let ev = y.log2();
        let idx = ((ev - ev_min) / width).floor();
        let idx = idx.clamp(0.0, (bins - 1) as f64) as usize;
        hist[idx] += 1;
    }
    (hist, below)
}

/// Local contrast: RMS of `(I - m) / m` where `m` is the mean in a `(2r+1)^2` window
/// (clamped at the border), over the grey image. A flat image gives 0.
///
/// Terms: PH-30-015
pub fn local_contrast(img: &LinearImage, radius: usize) -> f64 {
    let g = img.gray();
    let (w, h) = (img.width, img.height);
    let mut acc = 0.0;
    let mut n = 0usize;
    for y in 0..h {
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(radius), (x + radius + 1).min(w));
            let (y0, y1) = (y.saturating_sub(radius), (y + radius + 1).min(h));
            let mut s = 0.0;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    s += g[yy * w + xx];
                }
            }
            let m = s / ((x1 - x0) * (y1 - y0)) as f64;
            if m > 0.0 {
                let d = (g[y * w + x] - m) / m;
                acc += d * d;
                n += 1;
            }
        }
    }
    if n == 0 { 0.0 } else { (acc / n as f64).sqrt() }
}

// ---------------------------------------------------------------------------
// Noise: photon transfer
// ---------------------------------------------------------------------------

/// Result of a photon-transfer fit.
///
/// Model: `variance_DN = gain * mean_DN + gain^2 * sigma_e^2`, where the first term is shot
/// noise (Poisson, variance = mean in electrons) and `sigma_e` the read noise in electrons.
///
/// Terms: PH-28-004, PH-06-017
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotonTransfer {
    /// Fitted slope in DN per electron.
    pub gain_dn_per_e: f64,
    /// Fitted read noise in electrons, `sqrt(intercept) / slope`.
    pub read_noise_e: f64,
    /// Fitted intercept in DN^2.
    pub intercept_dn2: f64,
}

/// Least-squares photon-transfer fit over flat patches `(mean_DN, variance_DN2)`.
///
/// Returns `None` with fewer than two points, degenerate means, or a negative intercept
/// (which would make the read noise imaginary).
///
/// Terms: PH-28-004
pub fn photon_transfer(points: &[(f64, f64)]) -> Option<PhotonTransfer> {
    let n = points.len();
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let mx = points.iter().map(|p| p.0).sum::<f64>() / nf;
    let my = points.iter().map(|p| p.1).sum::<f64>() / nf;
    let sxx: f64 = points.iter().map(|p| (p.0 - mx).powi(2)).sum();
    if sxx <= 0.0 {
        return None;
    }
    let sxy: f64 = points.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    if slope <= 0.0 || intercept < 0.0 {
        return None;
    }
    Some(PhotonTransfer {
        gain_dn_per_e: slope,
        read_noise_e: intercept.sqrt() / slope,
        intercept_dn2: intercept,
    })
}

/// Sample mean and unbiased variance of a slice (for patch statistics).
///
/// Terms: PH-28-004
pub fn mean_and_variance(values: &[f64]) -> Option<(f64, f64)> {
    if values.len() < 2 {
        return None;
    }
    let n = values.len() as f64;
    let m = values.iter().sum::<f64>() / n;
    let v = values.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
    Some((m, v))
}

// ---------------------------------------------------------------------------
// Spectrum: 2-D FFT and radial power exponent
// ---------------------------------------------------------------------------

/// In-place 2-D complex FFT of a `n x n` array (row-major, `n` a power of two).
/// `inverse` applies the conjugate transform and the `1/n^2` scale.
///
/// Terms: PH-20-016
pub fn fft2_in_place(
    re: &mut [f64],
    im: &mut [f64],
    n: usize,
    inverse: bool,
) -> Result<(), PhotoError> {
    if !n.is_power_of_two() || re.len() != n * n || im.len() != n * n {
        return Err(PhotoError::Size(format!(
            "n={n} must be a power of two with matching buffers"
        )));
    }
    let mut line_re = vec![0.0; n];
    let mut line_im = vec![0.0; n];
    for y in 0..n {
        line_re.copy_from_slice(&re[y * n..(y + 1) * n]);
        line_im.copy_from_slice(&im[y * n..(y + 1) * n]);
        fft1(&mut line_re, &mut line_im, inverse);
        re[y * n..(y + 1) * n].copy_from_slice(&line_re);
        im[y * n..(y + 1) * n].copy_from_slice(&line_im);
    }
    for x in 0..n {
        for y in 0..n {
            line_re[y] = re[y * n + x];
            line_im[y] = im[y * n + x];
        }
        fft1(&mut line_re, &mut line_im, inverse);
        for y in 0..n {
            re[y * n + x] = line_re[y];
            im[y * n + x] = line_im[y];
        }
    }
    Ok(())
}

/// Iterative radix-2 FFT (length a power of two, checked by the caller).
fn fft1(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let ang = sign * 2.0 * std::f64::consts::PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let tr = re[b] * c - im[b] * s;
                let ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
    if inverse {
        let scale = 1.0 / n as f64;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r *= scale;
            *i *= scale;
        }
    }
}

/// Fits the radially averaged power spectrum of a square greyscale image to `P(f) ~ f^-beta`
/// and returns `beta` (natural images are about 2; white noise about 0).
///
/// The mean is removed first. Rings `r` in `[4, n/4]` (in cycles per image) are averaged and
/// a least-squares line is fitted in log-log space with one point per ring. Requires a
/// power-of-two square image.
///
/// Terms: PH-20-016
pub fn spectral_exponent(img: &LinearImage) -> Result<f64, PhotoError> {
    let n = img.width;
    if img.height != n || !n.is_power_of_two() || n < 32 {
        return Err(PhotoError::Size(
            "need a square power-of-two image of at least 32 px".into(),
        ));
    }
    let g = img.gray();
    let mean = g.iter().sum::<f64>() / g.len() as f64;
    let mut re: Vec<f64> = g.iter().map(|v| v - mean).collect();
    let mut im = vec![0.0; n * n];
    fft2_in_place(&mut re, &mut im, n, false)?;
    let rmax = n / 4;
    let mut sum = vec![0.0; rmax + 1];
    let mut cnt = vec![0usize; rmax + 1];
    for ky in 0..n {
        for kx in 0..n {
            let fx = if kx <= n / 2 {
                kx as f64
            } else {
                kx as f64 - n as f64
            };
            let fy = if ky <= n / 2 {
                ky as f64
            } else {
                ky as f64 - n as f64
            };
            let r = (fx * fx + fy * fy).sqrt().round() as usize;
            if (4..=rmax).contains(&r) {
                let p = re[ky * n + kx].powi(2) + im[ky * n + kx].powi(2);
                sum[r] += p;
                cnt[r] += 1;
            }
        }
    }
    let pts: Vec<(f64, f64)> = (4..=rmax)
        .filter(|&r| cnt[r] > 0)
        .map(|r| ((r as f64).ln(), (sum[r] / cnt[r] as f64).ln()))
        .collect();
    let m = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / m;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / m;
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    Ok(-(sxy / sxx))
}

// ---------------------------------------------------------------------------
// Comparison report
// ---------------------------------------------------------------------------

/// Metrics of one image, the output of [`analyze`].
///
/// Terms: PH-30-015
#[derive(Debug, Clone, PartialEq)]
pub struct PhotoMetrics {
    /// CIEDE2000 per chart patch (empty when no chart was given).
    pub delta_e_patches: Vec<f64>,
    /// Luminance histogram counts, `hist_bins` log2 bins over `[hist_ev_min, hist_ev_max)`.
    pub luminance_hist: Vec<u64>,
    /// Non-positive luminance count.
    pub luminance_below: u64,
    /// Local contrast with radius 4 px.
    pub local_contrast: f64,
    /// Spectral exponent beta, when the image is a power-of-two square.
    pub spectral_beta: Option<f64>,
}

/// Histogram range in stops (log2 of linear luminance).
pub const HIST_EV_RANGE: (f64, f64) = (-12.0, 4.0);
/// Number of histogram bins.
pub const HIST_BINS: usize = 16;

/// Computes the L6 metrics of one linear image. `chart` pairs each patch rectangle with its
/// reference Lab value (D65). Patches outside the image are an error.
///
/// Terms: PH-30-015
pub fn analyze(img: &LinearImage, chart: &[(Rect, [f64; 3])]) -> Result<PhotoMetrics, PhotoError> {
    let mut measured = Vec::with_capacity(chart.len());
    let mut refs = Vec::with_capacity(chart.len());
    for (rect, lab) in chart {
        let m = region_mean(img, *rect)
            .ok_or_else(|| PhotoError::Format("chart patch outside the image".into()))?;
        measured.push(m);
        refs.push(*lab);
    }
    let delta_e_patches = chart_delta_e(&measured, &refs).unwrap_or_default();
    let (luminance_hist, luminance_below) =
        luminance_histogram_ev(img, HIST_EV_RANGE.0, HIST_EV_RANGE.1, HIST_BINS);
    let spectral_beta = spectral_exponent(img).ok();
    Ok(PhotoMetrics {
        delta_e_patches,
        luminance_hist,
        luminance_below,
        local_contrast: local_contrast(img, 4),
        spectral_beta,
    })
}

impl PhotoMetrics {
    /// Mean and maximum CIEDE2000 over the chart; `None` without patches.
    pub fn delta_e_summary(&self) -> Option<(f64, f64)> {
        if self.delta_e_patches.is_empty() {
            return None;
        }
        let n = self.delta_e_patches.len() as f64;
        let mean = self.delta_e_patches.iter().sum::<f64>() / n;
        let max = self
            .delta_e_patches
            .iter()
            .copied()
            .fold(f64::MIN, f64::max);
        Some((mean, max))
    }

    /// Converts the scalar metrics to a harness [`Report`] (level L6).
    ///
    /// Terms: PH-30-015
    pub fn to_report(&self, name: &str) -> Report {
        let mut r = Report::new(name, &["PH-30-015"], Level::L6, true)
            .with_metric("local_contrast", self.local_contrast);
        if let Some((mean, max)) = self.delta_e_summary() {
            r = r
                .with_metric("delta_e00_mean", mean)
                .with_metric("delta_e00_max", max);
        }
        if let Some(beta) = self.spectral_beta {
            r = r.with_metric("spectral_beta", beta);
        }
        r
    }
}

/// Markdown side-by-side comparison of a real photograph and an echo render (docs §4).
/// `real` and `echo` are the metrics of the two RAW-equivalent images.
///
/// Terms: PH-30-015
pub fn comparison_markdown(real: &PhotoMetrics, echo: &PhotoMetrics) -> String {
    let mut s = String::new();
    s.push_str("# L6 写真比較レポート\n\n");
    s.push_str("| 指標 | 実写 | echo | 差 (echo - 実写) |\n|---|---|---|---|\n");
    let fmt_opt = |v: Option<f64>| v.map_or("-".to_owned(), |x| format!("{x:.4}"));
    let row = |s: &mut String, name: &str, a: Option<f64>, b: Option<f64>| {
        let diff = match (a, b) {
            (Some(x), Some(y)) => format!("{:.4}", y - x),
            _ => "-".to_owned(),
        };
        let _ = writeln!(s, "| {name} | {} | {} | {diff} |", fmt_opt(a), fmt_opt(b));
    };
    let ra = real.delta_e_summary();
    let eb = echo.delta_e_summary();
    row(
        &mut s,
        "CIEDE2000 平均（カラーチャート）",
        ra.map(|v| v.0),
        eb.map(|v| v.0),
    );
    row(
        &mut s,
        "CIEDE2000 最大（カラーチャート）",
        ra.map(|v| v.1),
        eb.map(|v| v.1),
    );
    row(
        &mut s,
        "局所コントラスト",
        Some(real.local_contrast),
        Some(echo.local_contrast),
    );
    row(
        &mut s,
        "空間スペクトル指数 beta（1/f なら約 2）",
        real.spectral_beta,
        echo.spectral_beta,
    );
    s.push_str("\n## 輝度ヒストグラム（log2 のビン、度数）\n\n| ビン下端 EV | 実写 | echo |\n|---|---|---|\n");
    let width = (HIST_EV_RANGE.1 - HIST_EV_RANGE.0) / HIST_BINS as f64;
    for i in 0..HIST_BINS {
        let lo = HIST_EV_RANGE.0 + width * i as f64;
        let _ = writeln!(
            s,
            "| {lo:.2} | {} | {} |",
            real.luminance_hist[i], echo.luminance_hist[i]
        );
    }
    let _ = writeln!(
        s,
        "\n輝度 0 以下の画素: 実写 {}、echo {}\n",
        real.luminance_below, echo.luminance_below
    );
    s.push_str(
        "注: 指標は合否ではない。外れた箇所は docs §5.2 の表に従って原因を疑い、違和感レポートに記す。\n",
    );
    s
}
