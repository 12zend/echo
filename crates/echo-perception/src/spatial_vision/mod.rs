//! Spatial vision: contrast and lateral inhibition, Mach bands, visual field
//! geometry, eccentricity-dependent acuity and blur, Weber-Fechner scaling,
//! cortical orientation and contrast responses, crowding, masking, Retinex
//! lightness constancy, the Müller-Lyer illusion and the blind spot.
//!
//! Lengths on the visual field are in degrees unless the name says otherwise.
//!
//! Terms: PH-16-020, PH-16-021, PH-16-025, PH-16-026, PH-16-027, PH-16-034,
//! PH-16-036, PH-16-037, PH-16-066, PH-16-067, PH-16-068, PH-16-069, PH-16-070

use core::f64::consts::PI;
use core::fmt;

/// Error of a spatial-vision model call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpatialError(pub String);

impl fmt::Display for SpatialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SpatialError {}

fn err(message: impl Into<String>) -> SpatialError {
    SpatialError(message.into())
}

fn positive(value: f64, name: &str) -> Result<f64, SpatialError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(err(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

fn non_negative(value: f64, name: &str) -> Result<f64, SpatialError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(err(format!(
            "{name} must be finite and non-negative, got {value}"
        )))
    }
}

/// Normalized 1-D Gaussian kernel of length `2 * half + 1` in sample units.
///
/// Terms: PH-16-020, PH-16-067
pub fn gaussian_kernel_1d(sigma: f64, half: usize) -> Result<Vec<f64>, SpatialError> {
    let s = positive(sigma, "sigma")?;
    if half == 0 {
        return Err(err("kernel half-width must be at least 1"));
    }
    let mut kernel = Vec::with_capacity(2 * half + 1);
    let mut sum = 0.0;
    for i in -(half as isize)..=(half as isize) {
        let x = i as f64 / s;
        let w = (-0.5 * x * x).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }
    Ok(kernel)
}

/// 1-D convolution with clamped edges; output has the input length.
///
/// Terms: PH-16-020, PH-16-067
pub fn convolve_1d(input: &[f64], kernel: &[f64]) -> Result<Vec<f64>, SpatialError> {
    if input.is_empty() {
        return Err(err("input slice is empty"));
    }
    if kernel.is_empty() || kernel.len() % 2 == 0 {
        return Err(err("kernel length must be odd and non-zero"));
    }
    let half = (kernel.len() / 2) as isize;
    let n = input.len() as isize;
    let mut out = Vec::with_capacity(input.len());
    for i in 0..n {
        let mut acc = 0.0;
        for (j, &w) in kernel.iter().enumerate() {
            let src = (i + j as isize - half).clamp(0, n - 1) as usize;
            acc += w * input[src];
        }
        out.push(acc);
    }
    Ok(out)
}

/// Separable 2-D Gaussian blur with clamped edges (`image` is row-major `w*h`).
///
/// Terms: PH-16-026, PH-16-027, PH-16-036
pub fn gaussian_blur_2d(
    image: &[f64],
    width: usize,
    height: usize,
    sigma_px: f64,
) -> Result<Vec<f64>, SpatialError> {
    if width == 0 || height == 0 || image.len() != width * height {
        return Err(err("image dimensions do not match the buffer"));
    }
    let s = positive(sigma_px, "sigma")?;
    let half = ((3.0 * s).ceil() as usize).max(1);
    let kernel = gaussian_kernel_1d(s, half)?;
    let mut horiz = vec![0.0; width * height];
    for y in 0..height {
        let row = &image[y * width..(y + 1) * width];
        let blurred = convolve_1d(row, &kernel)?;
        horiz[y * width..(y + 1) * width].copy_from_slice(&blurred);
    }
    let mut out = vec![0.0; width * height];
    for x in 0..width {
        let mut col = Vec::with_capacity(height);
        for y in 0..height {
            col.push(horiz[y * width + x]);
        }
        let blurred = convolve_1d(&col, &kernel)?;
        for y in 0..height {
            out[y * width + x] = blurred[y];
        }
    }
    Ok(out)
}

/// Weber contrast `C = (L_t - L_b) / L_b` (dimensionless).
///
/// Terms: PH-16-020, PH-16-021
pub fn weber_contrast(target: f64, background: f64) -> Result<f64, SpatialError> {
    let t = non_negative(target, "target luminance")?;
    let b = positive(background, "background luminance")?;
    Ok((t - b) / b)
}

/// Lateral inhibition on log luminance:
/// `R = (L - k (G_sigma * L)) / (1 - k)`, so a uniform field is unchanged.
///
/// `sigma` is in samples (pixels). `k` must lie in `0..1`.
///
/// Terms: PH-16-020, PH-16-021
pub fn lateral_inhibition(log_lum: &[f64], k: f64, sigma: f64) -> Result<Vec<f64>, SpatialError> {
    if !(0.0..1.0).contains(&k) || !k.is_finite() {
        return Err(err(format!("inhibition gain {k} outside 0..1")));
    }
    let s = positive(sigma, "surround sigma")?;
    let half = ((3.0 * s).ceil() as usize).max(1);
    let kernel = gaussian_kernel_1d(s, half)?;
    let blurred = convolve_1d(log_lum, &kernel)?;
    Ok(log_lum
        .iter()
        .zip(blurred.iter())
        .map(|(&l, &b)| (l - k * b) / (1.0 - k))
        .collect())
}

/// 2-D lateral inhibition on a log-luminance image (same formula as
/// [`lateral_inhibition`] with a separable Gaussian blur).
///
/// Terms: PH-16-020, PH-16-021
pub fn lateral_inhibition_2d(
    log_lum: &[f64],
    width: usize,
    height: usize,
    k: f64,
    sigma_px: f64,
) -> Result<Vec<f64>, SpatialError> {
    if !(0.0..1.0).contains(&k) || !k.is_finite() {
        return Err(err(format!("inhibition gain {k} outside 0..1")));
    }
    let blurred = gaussian_blur_2d(log_lum, width, height, sigma_px)?;
    Ok(log_lum
        .iter()
        .zip(blurred.iter())
        .map(|(&l, &b)| (l - k * b) / (1.0 - k))
        .collect())
}

/// Mach-band response `R = I * (G_c - kappa G_s)` (two Gaussian kernels).
///
/// Terms: PH-16-067
pub fn mach_band_response(
    input: &[f64],
    kappa: f64,
    sigma_center: f64,
    sigma_surround: f64,
) -> Result<Vec<f64>, SpatialError> {
    let k = non_negative(kappa, "surround gain")?;
    let sc = positive(sigma_center, "centre sigma")?;
    let ss = positive(sigma_surround, "surround sigma")?;
    let half = ((3.0 * sc.max(ss)).ceil() as usize).max(1);
    let kc = gaussian_kernel_1d(sc, half)?;
    let ks = gaussian_kernel_1d(ss, half)?;
    let kernel: Vec<f64> = kc.iter().zip(ks.iter()).map(|(&c, &s)| c - k * s).collect();
    convolve_1d(input, &kernel)
}

/// Visual-field geometry in degrees for the left and right eyes.
///
/// Terms: PH-16-025
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FieldGeometry {
    /// Left eye monocular width `theta_n^L + theta_t^L`.
    pub left_width_deg: f64,
    /// Right eye monocular width `theta_n^R + theta_t^R`.
    pub right_width_deg: f64,
    /// Binocular union width.
    pub union_width_deg: f64,
    /// Binocular overlap width.
    pub overlap_width_deg: f64,
}

/// Binocular visual-field geometry from nasal and temporal half-widths (deg).
///
/// Left eye covers `[-temporal_l, nasal_l]`, right eye `[-nasal_r, temporal_r]`.
///
/// Terms: PH-16-025
pub fn visual_field(
    nasal_l: f64,
    temporal_l: f64,
    nasal_r: f64,
    temporal_r: f64,
) -> Result<FieldGeometry, SpatialError> {
    for (v, n) in [
        (nasal_l, "left nasal"),
        (temporal_l, "left temporal"),
        (nasal_r, "right nasal"),
        (temporal_r, "right temporal"),
    ] {
        non_negative(v, n)?;
    }
    let union_width_deg = nasal_l.max(temporal_r) + temporal_l.max(nasal_r);
    let overlap_width_deg = (nasal_l.min(temporal_r) + temporal_l.min(nasal_r)).max(0.0);
    Ok(FieldGeometry {
        left_width_deg: nasal_l + temporal_l,
        right_width_deg: nasal_r + temporal_r,
        union_width_deg,
        overlap_width_deg,
    })
}

/// Relative acuity at eccentricity `e` (deg): `A(e)/A(0) = 1 / (1 + e/e2)`.
///
/// Terms: PH-16-026, PH-16-027
pub fn relative_acuity(eccentricity_deg: f64, e2_deg: f64) -> Result<f64, SpatialError> {
    let e = non_negative(eccentricity_deg, "eccentricity")?;
    let e2 = positive(e2_deg, "E2")?;
    Ok(1.0 / (1.0 + e / e2))
}

/// Blur width at eccentricity `e`: `sigma(e) = sigma_0 (1 + e/e2)` (deg).
///
/// Terms: PH-16-026, PH-16-027
pub fn blur_sigma_deg(
    eccentricity_deg: f64,
    sigma0_deg: f64,
    e2_deg: f64,
) -> Result<f64, SpatialError> {
    let e = non_negative(eccentricity_deg, "eccentricity")?;
    let s0 = positive(sigma0_deg, "central blur")?;
    let e2 = positive(e2_deg, "E2")?;
    Ok(s0 * (1.0 + e / e2))
}

/// Cortical magnification `M(e) = k ln(1 + e/e2)` (mm deg^-1 for k in mm deg^-1).
///
/// Terms: PH-16-026, PH-16-027
pub fn cortical_magnification(
    eccentricity_deg: f64,
    k_mm_per_deg: f64,
    e2_deg: f64,
) -> Result<f64, SpatialError> {
    let e = non_negative(eccentricity_deg, "eccentricity")?;
    let k = positive(k_mm_per_deg, "magnification scale")?;
    let e2 = positive(e2_deg, "E2")?;
    Ok(k * (1.0 + e / e2).ln())
}

/// Fechner sensation in JND units: `S = ln(I/I0) / ln(1 + k_w)`.
///
/// Terms: PH-16-070
pub fn weber_fechner(intensity: f64, reference: f64, k_w: f64) -> Result<f64, SpatialError> {
    let i = positive(intensity, "intensity")?;
    let i0 = positive(reference, "reference intensity")?;
    let k = positive(k_w, "Weber ratio")?;
    if k >= 1.0 {
        return Err(err("Weber ratio must be below 1"));
    }
    Ok((i / i0).ln() / (1.0 + k).ln())
}

/// Bouma critical spacing `s_c = b e` (deg) at eccentricity `e` (deg).
///
/// Terms: PH-16-068
pub fn crowding_critical_spacing(eccentricity_deg: f64, b: f64) -> Result<f64, SpatialError> {
    let e = positive(eccentricity_deg, "eccentricity")?;
    let b = positive(b, "Bouma coefficient")?;
    Ok(b * e)
}

/// Crowding index `q = s / s_c`; crowding occurs for `q < 1`.
///
/// Terms: PH-16-068
pub fn crowding_index(
    spacing_deg: f64,
    eccentricity_deg: f64,
    b: f64,
) -> Result<f64, SpatialError> {
    let s = non_negative(spacing_deg, "target spacing")?;
    let sc = crowding_critical_spacing(eccentricity_deg, b)?;
    Ok(s / sc)
}

/// Threshold contrast behind a mask:
/// `T(c_m) = T_0 (1 + (c_m / sigma)^q)` (T0/T1 threshold model, PH-16-069).
///
/// Terms: PH-16-069
pub fn masking_threshold(c_mask: f64, t0: f64, sigma: f64, q: f64) -> Result<f64, SpatialError> {
    let cm = non_negative(c_mask, "mask contrast")?;
    let th = positive(t0, "unmasked threshold")?;
    let s = positive(sigma, "mask semi-saturation")?;
    let qq = positive(q, "mask exponent")?;
    Ok(th * (1.0 + (cm / s).powf(qq)))
}

/// Divisive-normalisation response `R = c^p / (sigma^q + c_m^q)`.
///
/// Terms: PH-16-069
pub fn divisive_response(
    target_contrast: f64,
    mask_contrast: f64,
    sigma: f64,
    p: f64,
    q: f64,
) -> Result<f64, SpatialError> {
    let c = non_negative(target_contrast, "target contrast")?;
    let cm = non_negative(mask_contrast, "mask contrast")?;
    let s = positive(sigma, "semi-saturation")?;
    let pp = positive(p, "target exponent")?;
    let qq = positive(q, "mask exponent")?;
    if c == 0.0 {
        return Ok(0.0);
    }
    Ok(c.powf(pp) / (s.powf(qq) + cm.powf(qq)))
}

/// Backward-masking temporal window weight `exp(-(dt/window)^2)` in 0..=1.
///
/// Terms: PH-16-069
pub fn backward_mask_window(dt_s: f64, window_s: f64) -> Result<f64, SpatialError> {
    let dt = non_negative(dt_s, "stimulus onset asynchrony")?;
    let w = positive(window_s, "masking window")?;
    Ok((-(dt / w).powi(2)).exp())
}

/// Contrast-normalised cortical response `R = C^n / (C^n + sigma^n)`.
///
/// Terms: PH-16-034
pub fn contrast_normalization(contrast: f64, sigma: f64, n: f64) -> Result<f64, SpatialError> {
    let c = non_negative(contrast, "contrast")?;
    let s = positive(sigma, "half-saturation contrast")?;
    let nn = positive(n, "exponent")?;
    if c == 0.0 {
        return Ok(0.0);
    }
    let r = (c / s).powf(nn);
    Ok(r / (1.0 + r))
}

/// Odd-sized Gabor kernel (size x size) with preferred orientation `theta`.
///
/// Terms: PH-16-034
pub fn gabor_kernel(
    size: usize,
    wavelength_px: f64,
    sigma_px: f64,
    theta_rad: f64,
    quadrature: bool,
) -> Result<Vec<f64>, SpatialError> {
    if size == 0 || size % 2 == 0 {
        return Err(err("Gabor kernel size must be odd and positive"));
    }
    let lambda = positive(wavelength_px, "wavelength")?;
    let sigma = positive(sigma_px, "sigma")?;
    let c = (size - 1) as f64 / 2.0;
    let (sin_t, cos_t) = theta_rad.sin_cos();
    let mut kernel = vec![0.0; size * size];
    let mut sum = 0.0;
    for y in 0..size {
        for x in 0..size {
            let dx = x as f64 - c;
            let dy = y as f64 - c;
            let along = dx * cos_t + dy * sin_t;
            let across = -dx * sin_t + dy * cos_t;
            let env = (-0.5 * ((along / (0.5 * sigma)).powi(2) + (across / sigma).powi(2))).exp();
            let phase = 2.0 * PI * along / lambda;
            let carrier = if quadrature { phase.sin() } else { phase.cos() };
            let v = env * carrier;
            kernel[y * size + x] = v;
            sum += v;
        }
    }
    // Remove the DC component so that uniform fields give zero response.
    let mean = sum / (size * size) as f64;
    for v in &mut kernel {
        *v -= mean;
    }
    Ok(kernel)
}

/// Orientation energy (mean of squared quadrature responses) of a luminance
/// image to a Gabor filter at orientation `theta_rad`.
///
/// Terms: PH-16-034
pub fn gabor_orientation_energy(
    image: &[f64],
    width: usize,
    height: usize,
    theta_rad: f64,
    wavelength_px: f64,
    sigma_px: f64,
) -> Result<f64, SpatialError> {
    if width == 0 || height == 0 || image.len() != width * height {
        return Err(err("image dimensions do not match the buffer"));
    }
    let half = ((3.0 * positive(sigma_px, "sigma")?).ceil() as usize).max(1);
    let size = 2 * half + 1;
    let kc = gabor_kernel(size, wavelength_px, sigma_px, theta_rad, false)?;
    let ks = gabor_kernel(size, wavelength_px, sigma_px, theta_rad, true)?;
    let mut energy = 0.0;
    for y in half..height.saturating_sub(half) {
        for x in half..width.saturating_sub(half) {
            let mut rc = 0.0;
            let mut rs = 0.0;
            for ky in 0..size {
                for kx in 0..size {
                    let v = image[(y + ky - half) * width + (x + kx - half)];
                    rc += v * kc[ky * size + kx];
                    rs += v * ks[ky * size + kx];
                }
            }
            energy += rc * rc + rs * rs;
        }
    }
    let n = ((height.saturating_sub(2 * half)) * (width.saturating_sub(2 * half))).max(1);
    Ok(energy / n as f64)
}

/// Single-scale Retinex lightness `L = log I - log(G_sigma * I)`.
///
/// `image` must be positive.
///
/// Terms: PH-16-036
pub fn retinex_lightness(
    image: &[f64],
    width: usize,
    height: usize,
    sigma_px: f64,
) -> Result<Vec<f64>, SpatialError> {
    if width == 0 || height == 0 || image.len() != width * height {
        return Err(err("image dimensions do not match the buffer"));
    }
    if image.iter().any(|&v| !(v.is_finite() && v > 0.0)) {
        return Err(err("Retinex needs strictly positive image values"));
    }
    let blurred = gaussian_blur_2d(image, width, height, sigma_px)?;
    Ok(image
        .iter()
        .zip(blurred.iter())
        .map(|(&i, &b)| i.ln() - b.max(1e-30).ln())
        .collect())
}

/// Relative illusion amount `A = (Q - P) / P`.
///
/// Terms: PH-16-037
pub fn illusion_amount(perceived: f64, physical: f64) -> Result<f64, SpatialError> {
    let p = positive(physical, "physical length")?;
    let q = non_negative(perceived, "perceived length")?;
    Ok((q - p) / p)
}

/// Müller-Lyer perceived length from a perspective depth-cue model (T1):
/// `Q = P (1 + g cos(alpha))`, where `alpha` is the wing angle from the shaft.
///
/// Acute wings (fins pointing inward) lengthen the shaft, obtuse wings shorten
/// it, and a wing angle of 90 deg gives no illusion.
///
/// Terms: PH-16-037
pub fn mueller_lyer_perceived_length(
    physical: f64,
    wing_angle_rad: f64,
    depth_gain: f64,
) -> Result<f64, SpatialError> {
    let p = positive(physical, "physical length")?;
    let g = non_negative(depth_gain, "depth gain")?;
    if g >= 1.0 {
        return Err(err("depth gain must be below 1"));
    }
    Ok(p * (1.0 + g * wing_angle_rad.cos()))
}

/// Smooth blind-spot weight in 0..=1 at visual-field coordinates (deg).
///
/// The ellipse is centred at `(cx, cy)` with semi-axes `(rx, ry)`. The weight
/// is 1 inside and falls smoothly to 0 over `edge_deg`.
///
/// Terms: PH-16-066
pub fn blind_spot_weight(
    x_deg: f64,
    y_deg: f64,
    cx_deg: f64,
    cy_deg: f64,
    rx_deg: f64,
    ry_deg: f64,
    edge_deg: f64,
) -> Result<f64, SpatialError> {
    let rx = positive(rx_deg, "blind-spot half width")?;
    let ry = positive(ry_deg, "blind-spot half height")?;
    let edge = non_negative(edge_deg, "blind-spot edge width")?;
    let nx = (x_deg - cx_deg) / rx;
    let ny = (y_deg - cy_deg) / ry;
    let r = (nx * nx + ny * ny).sqrt();
    if r >= 1.0 {
        return Ok(0.0);
    }
    if edge == 0.0 {
        return Ok(1.0);
    }
    let e = (edge / rx.min(ry)).max(1e-12);
    let t = ((1.0 - r) / e).clamp(0.0, 1.0);
    Ok(t * t * (3.0 - 2.0 * t))
}

/// Fills the blind spot by the mean of a surrounding ring (T1 average filling).
///
/// `image` is row-major `w*h`, all pixels positive. Returns the perceived image.
///
/// Terms: PH-16-066
#[allow(clippy::too_many_arguments)]
pub fn fill_blind_spot(
    image: &[f64],
    width: usize,
    height: usize,
    cx_deg: f64,
    cy_deg: f64,
    rx_deg: f64,
    ry_deg: f64,
    edge_deg: f64,
    half_width_deg: f64,
    half_height_deg: f64,
) -> Result<Vec<f64>, SpatialError> {
    if width == 0 || height == 0 || image.len() != width * height {
        return Err(err("image dimensions do not match the buffer"));
    }
    let hw = positive(half_width_deg, "field half width")?;
    let hh = positive(half_height_deg, "field half height")?;
    let mut weights = vec![0.0; width * height];
    let mut ring_sum = 0.0;
    let mut ring_n = 0usize;
    for y in 0..height {
        for x in 0..width {
            let x_deg = (2.0 * (x as f64 + 0.5) / width as f64 - 1.0) * hw;
            let y_deg = (2.0 * (y as f64 + 0.5) / height as f64 - 1.0) * hh;
            let w = blind_spot_weight(x_deg, y_deg, cx_deg, cy_deg, rx_deg, ry_deg, edge_deg)?;
            weights[y * width + x] = w;
            // Ring around the ellipse: normalised radius between 1.05 and 1.3.
            let r =
                (((x_deg - cx_deg) / rx_deg).powi(2) + ((y_deg - cy_deg) / ry_deg).powi(2)).sqrt();
            if (1.05..=1.3).contains(&r) && w == 0.0 {
                ring_sum += image[y * width + x];
                ring_n += 1;
            }
        }
    }
    let fill = if ring_n > 0 {
        ring_sum / ring_n as f64
    } else {
        image.iter().sum::<f64>() / image.len() as f64
    };
    Ok(image
        .iter()
        .zip(weights.iter())
        .map(|(&v, &w)| (1.0 - w) * v + w * fill)
        .collect())
}
