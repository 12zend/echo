//! Depth perception, visual attention, multisensory integration and
//! predictive/synaesthetic observer models.
//!
//! Lengths are SI (`Length` in metres), angles are radians in the public
//! functions whose name says `rad`, and dimensionless quantities are `f64`.
//! All values are observer models; the physics of light is not changed.
//!
//! Terms: PH-16-028, PH-16-029, PH-16-030, PH-16-035, PH-16-063, PH-16-064,
//! PH-16-058, PH-16-059, PH-16-076, PH-16-077

use core::f64::consts::PI;
use core::fmt;

use echo_core::rng::Rng;
use echo_core::units::Length;

/// Error of a depth/attention model call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepthAttentionError(pub String);

impl fmt::Display for DepthAttentionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DepthAttentionError {}

fn err(message: impl Into<String>) -> DepthAttentionError {
    DepthAttentionError(message.into())
}

fn positive(value: f64, name: &str) -> Result<f64, DepthAttentionError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(err(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

fn non_negative(value: f64, name: &str) -> Result<f64, DepthAttentionError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(err(format!(
            "{name} must be finite and non-negative, got {value}"
        )))
    }
}

/// Arcseconds per radian, `180/pi * 3600`.
///
/// Terms: PH-16-028
pub const ARCSEC_PER_RAD: f64 = 180.0 / PI * 3600.0;

// ---------------------------------------------------------------------------
// PH-16-028 Binocular stereopsis
// ---------------------------------------------------------------------------

/// Convergence angle `alpha(d) = 2 atan(I / (2 d))` in radians.
///
/// `ipd` is the interocular distance I and `distance` the target distance d.
///
/// Terms: PH-16-028
pub fn convergence_angle(distance: Length, ipd: Length) -> Result<f64, DepthAttentionError> {
    let d = positive(distance.value(), "distance")?;
    let i = positive(ipd.value(), "interocular distance")?;
    Ok(2.0 * (i / (2.0 * d)).atan())
}

/// Binocular disparity `eta = alpha(D) - alpha(d)` in radians.
///
/// Positive when the target is nearer than the fixation point (crossed
/// disparity). `fixation` is D and `target` is d.
///
/// Terms: PH-16-028
pub fn binocular_disparity(
    fixation: Length,
    target: Length,
    ipd: Length,
) -> Result<f64, DepthAttentionError> {
    Ok(convergence_angle(fixation, ipd)? - convergence_angle(target, ipd)?)
}

/// Small-angle disparity `I * (1/D - 1/d)` in radians.
///
/// Valid for `|d - D| << d`; the difference is the width of the fixation not
/// entering this formula. Kept separate from [`binocular_disparity`] so the
/// approximation error can be tested.
///
/// Terms: PH-16-028
pub fn binocular_disparity_small(
    fixation: Length,
    target: Length,
    ipd: Length,
) -> Result<f64, DepthAttentionError> {
    let d = positive(target.value(), "target distance")?;
    let big_d = positive(fixation.value(), "fixation distance")?;
    let i = positive(ipd.value(), "interocular distance")?;
    Ok(i * (1.0 / big_d - 1.0 / d))
}

/// Minimum depth difference that produces the threshold disparity `eta_min`:
/// `delta_d = eta_min * d^2 / I` (small-angle card T1).
///
/// `disparity_min` is `eta_min` in radians.
///
/// Terms: PH-16-028
pub fn depth_threshold(
    distance: Length,
    ipd: Length,
    disparity_min: f64,
) -> Result<Length, DepthAttentionError> {
    let d = positive(distance.value(), "distance")?;
    let i = positive(ipd.value(), "interocular distance")?;
    let eta = positive(disparity_min, "minimum disparity")?;
    Ok(Length::new(eta * d * d / i))
}

// ---------------------------------------------------------------------------
// PH-16-029 Motion parallax
// ---------------------------------------------------------------------------

/// Exact angular change of a target at distance d when an observer translates
/// laterally by `lateral`, with the eyes rotating to keep the fixation point at
/// distance `fixation` fixed:
///
/// `Delta theta = atan(Delta x / d) - atan(Delta x / D)`.
///
/// Positive means the target moves in the direction of the observer's
/// translation relative to the fixation point (nearer target).
///
/// Terms: PH-16-029
pub fn motion_parallax_exact(
    lateral: Length,
    target: Length,
    fixation: Length,
) -> Result<f64, DepthAttentionError> {
    let dx = lateral.value();
    if !dx.is_finite() {
        return Err(err(format!("lateral translation must be finite, got {dx}")));
    }
    let d = positive(target.value(), "target distance")?;
    let big_d = positive(fixation.value(), "fixation distance")?;
    Ok((dx / d).atan() - (dx / big_d).atan())
}

/// Small-translation parallax `Delta theta = Delta x (1/d - 1/D)`.
///
/// Terms: PH-16-029
pub fn motion_parallax_small(
    lateral: Length,
    target: Length,
    fixation: Length,
) -> Result<f64, DepthAttentionError> {
    let dx = lateral.value();
    if !dx.is_finite() {
        return Err(err(format!("lateral translation must be finite, got {dx}")));
    }
    let d = positive(target.value(), "target distance")?;
    let big_d = positive(fixation.value(), "fixation distance")?;
    Ok(dx * (1.0 / d - 1.0 / big_d))
}

/// Motion-parallax depth estimate from an observed angular shear `theta_rad`
/// for observer translation `lateral` and fixation distance `fixation`.
///
/// From the T1 relation `theta = gain * Delta x (1/d - 1/D)`:
/// `1/d = 1/D + theta / (gain * Delta x)`. `gain` is the cue gain
/// (`0` means the cue is ignored and cannot be inverted).
///
/// Terms: PH-16-029
pub fn motion_parallax_depth(
    theta_rad: f64,
    lateral: Length,
    fixation: Length,
    gain: f64,
) -> Result<Length, DepthAttentionError> {
    if !theta_rad.is_finite() {
        return Err(err(format!("theta must be finite, got {theta_rad}")));
    }
    let dx = positive(lateral.value(), "lateral translation")?;
    let big_d = positive(fixation.value(), "fixation distance")?;
    let g = positive(gain, "parallax gain")?;
    let inv_d = 1.0 / big_d + theta_rad / (g * dx);
    if !(inv_d.is_finite() && inv_d > 0.0) {
        return Err(err(format!(
            "parallax is not invertible to a positive distance: 1/d = {inv_d}"
        )));
    }
    Ok(Length::new(1.0 / inv_d))
}

// ---------------------------------------------------------------------------
// PH-16-030 / PH-16-058 Reliability-weighted cue integration (MLE)
// ---------------------------------------------------------------------------

/// One depth (or other) cue estimate with its standard deviation.
///
/// Terms: PH-16-030, PH-16-058
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cue {
    /// Estimate s_i (m for depth).
    pub value: f64,
    /// Standard deviation sigma_i (m for depth).
    pub sigma: f64,
}

/// Combined estimate from independent Gaussian cues (maximum likelihood /
/// inverse-variance weighting):
///
/// `w_i = (1/sigma_i^2) / sum_j (1/sigma_j^2)`,
/// `s = sum_i w_i s_i`, `sigma = 1/sqrt(sum_i 1/sigma_i^2)`.
///
/// A cue with `sigma = INFINITY` has zero weight (disabled cue); at least one
/// finite positive sigma is required. Returns `(s, sigma)`.
///
/// Terms: PH-16-030, PH-16-058
pub fn integrate_cues(cues: &[Cue]) -> Result<(f64, f64), DepthAttentionError> {
    if cues.is_empty() {
        return Err(err("at least one cue is required"));
    }
    let mut info = 0.0;
    let mut weighted = 0.0;
    for cue in cues {
        if !cue.value.is_finite() {
            return Err(err(format!(
                "cue estimate must be finite, got {}",
                cue.value
            )));
        }
        let sigma = cue.sigma;
        if sigma.is_nan() || sigma <= 0.0 {
            return Err(err(format!(
                "cue sigma must be positive (or INFINITY to disable), got {sigma}"
            )));
        }
        if sigma.is_finite() {
            let precision = 1.0 / (sigma * sigma);
            info += precision;
            weighted += precision * cue.value;
        }
    }
    if !(info.is_finite() && info > 0.0) {
        return Err(err("all cues have infinite sigma"));
    }
    Ok((weighted / info, 1.0 / info.sqrt()))
}

/// Reliability of a stereoscopic depth cue with base `sigma` scaled by
/// `reliability_scale`: effective `sigma_eff = sigma / reliability_scale`.
///
/// `reliability_scale = 0` returns `INFINITY`, disabling the cue.
///
/// Terms: PH-16-030
pub fn stereo_cue(
    value_m: f64,
    base_sigma_m: f64,
    reliability_scale: f64,
) -> Result<Cue, DepthAttentionError> {
    let base = positive(base_sigma_m, "base stereo sigma")?;
    let scale = non_negative(reliability_scale, "reliability scale")?;
    let sigma = if scale == 0.0 {
        f64::INFINITY
    } else {
        base / scale
    };
    Ok(Cue {
        value: value_m,
        sigma,
    })
}

// ---------------------------------------------------------------------------
// PH-16-035 Visual attention (saliency)
// ---------------------------------------------------------------------------

fn gaussian_kernel_1d(sigma: f64) -> Vec<f64> {
    let radius = (3.0 * sigma).ceil().max(1.0) as usize;
    let mut kernel = Vec::with_capacity(2 * radius + 1);
    let mut sum = 0.0;
    for i in 0..=2 * radius {
        let x = i as f64 - radius as f64;
        let k = (-0.5 * (x / sigma).powi(2)).exp();
        kernel.push(k);
        sum += k;
    }
    for k in &mut kernel {
        *k /= sum;
    }
    kernel
}

fn blur_separable(map: &[f64], width: usize, height: usize, sigma: f64) -> Vec<f64> {
    let kernel = gaussian_kernel_1d(sigma);
    let radius = (kernel.len() - 1) / 2;
    let mut tmp = vec![0.0; map.len()];
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0;
            for (j, &k) in kernel.iter().enumerate() {
                let sx = (x as isize + j as isize - radius as isize).clamp(0, width as isize - 1)
                    as usize;
                acc += k * map[y * width + sx];
            }
            tmp[y * width + x] = acc;
        }
    }
    let mut out = vec![0.0; map.len()];
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0;
            for (j, &k) in kernel.iter().enumerate() {
                let sy = (y as isize + j as isize - radius as isize).clamp(0, height as isize - 1)
                    as usize;
                acc += k * tmp[sy * width + x];
            }
            out[y * width + x] = acc;
        }
    }
    out
}

/// Center-surround response `f_c - f_s` of a scalar feature map using
/// Gaussian blurs with scales `sigma_c < sigma_s`. Negative values are clamped
/// to zero (rectified contrast).
///
/// Mirror boundary (index clamped to the edge), which keeps a uniform map at
/// exactly zero response.
///
/// Terms: PH-16-035
pub fn center_surround(
    map: &[f64],
    width: usize,
    height: usize,
    sigma_c: f64,
    sigma_s: f64,
) -> Result<Vec<f64>, DepthAttentionError> {
    if width == 0 || height == 0 || map.len() != width * height {
        return Err(err(format!(
            "feature map size {} does not match {width}x{height}",
            map.len()
        )));
    }
    if map.iter().any(|v| !v.is_finite()) {
        return Err(err("feature map contains non-finite values"));
    }
    let sc = positive(sigma_c, "center sigma")?;
    let ss = positive(sigma_s, "surround sigma")?;
    if sc >= ss {
        return Err(err(format!(
            "center sigma {sc} must be smaller than surround sigma {ss}"
        )));
    }
    let center = blur_separable(map, width, height, sc);
    let surround = blur_separable(map, width, height, ss);
    Ok(center
        .iter()
        .zip(surround.iter())
        .map(|(c, s)| (c - s).max(0.0))
        .collect())
}

/// Normalises a saliency map to `0..=1` by dividing by its maximum.
///
/// A constant map has no salient location and stays all zeros.
///
/// Terms: PH-16-035
pub fn normalize_saliency(map: &mut [f64]) -> Result<(), DepthAttentionError> {
    if map.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(err("saliency must be finite and non-negative"));
    }
    let max = map.iter().copied().fold(0.0_f64, f64::max);
    if max > 0.0 {
        for v in map.iter_mut() {
            *v /= max;
        }
    }
    Ok(())
}

/// Sums normalised feature maps with weights: `S = sum_k g_k N(f_k)`.
///
/// Each feature map is normalised first; the sum is then normalised to
/// `0..=1`. All maps must have the same length, and at least one weight must
/// be positive.
///
/// Terms: PH-16-035
pub fn saliency_sum(
    features: &[Vec<f64>],
    weights: &[f64],
) -> Result<Vec<f64>, DepthAttentionError> {
    if features.is_empty() || features.len() != weights.len() {
        return Err(err(
            "features and weights must be non-empty and equal length",
        ));
    }
    let len = features[0].len();
    if len == 0 {
        return Err(err("feature maps must not be empty"));
    }
    let mut out = vec![0.0; len];
    let mut any_weight = false;
    for (map, &g) in features.iter().zip(weights) {
        if map.len() != len {
            return Err(err("feature maps have different lengths"));
        }
        let w = non_negative(g, "feature weight")?;
        let mut norm = map.clone();
        normalize_saliency(&mut norm)?;
        if w > 0.0 {
            any_weight = true;
        }
        for (acc, v) in out.iter_mut().zip(norm) {
            *acc += w * v;
        }
    }
    if !any_weight {
        return Err(err("at least one feature weight must be positive"));
    }
    normalize_saliency(&mut out)?;
    Ok(out)
}

/// Attention gain map `G = 1 + gain_scale * S` (multiplicative processing gain
/// of the attended locations; the default gain scale 1 leaves `1 + S`).
///
/// Terms: PH-16-035
pub fn attention_gain(saliency: &[f64], gain_scale: f64) -> Result<Vec<f64>, DepthAttentionError> {
    let scale = non_negative(gain_scale, "attention gain scale")?;
    if saliency.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(err("saliency must be finite and non-negative"));
    }
    Ok(saliency.iter().map(|s| 1.0 + scale * s).collect())
}

// ---------------------------------------------------------------------------
// PH-16-063 Change blindness / PH-16-064 Inattentional blindness
// ---------------------------------------------------------------------------

/// Relative change magnitude at which the change-detection factor `p_0`
/// reaches `1 - 1/e` (T0 placeholder, unverified).
///
/// Terms: PH-16-063
pub const CHANGE_HALF_MAGNITUDE: f64 = 0.2;

/// Probability of detecting a change (card T0 capacity model):
///
/// - if the attention capacity covers all `n_objects` (`capacity >= n_objects`),
///   the change is detected (`p = 1`, card L0);
/// - otherwise `p = (capacity / n_objects) * p_0(delta)` with
///   `p_0(delta) = 1 - exp(-delta / delta_half)`.
///
/// `delta` is the change magnitude (reflectance or position change, >= 0).
///
/// Terms: PH-16-063
pub fn change_detection_probability(
    n_objects: usize,
    capacity: f64,
    delta: f64,
) -> Result<f64, DepthAttentionError> {
    if n_objects == 0 {
        return Err(err("scene must contain at least one object"));
    }
    let k = non_negative(capacity, "attention capacity")?;
    let d = non_negative(delta, "change magnitude")?;
    if k >= n_objects as f64 {
        return Ok(1.0);
    }
    let p0 = 1.0 - (-d / CHANGE_HALF_MAGNITUDE).exp();
    Ok((k / n_objects as f64) * p0)
}

/// Probability that the observer notices a target in the inattentional-blindness
/// model (card T0/T1):
///
/// - attended target (`in_attention_set`): `p = p_a`;
/// - unattended target: `p = p_u0 * exp(-beta * load)`.
///
/// `load` is the task load L (>= 0). `p_a` and `p_u0` are baseline detection
/// probabilities (T0 placeholders, unverified).
///
/// Terms: PH-16-064
pub fn inattentional_detection_probability(
    in_attention_set: bool,
    load: f64,
    p_a: f64,
    p_u0: f64,
    beta: f64,
) -> Result<f64, DepthAttentionError> {
    let l = non_negative(load, "task load")?;
    let pa = positive(p_a, "attended detection probability")?;
    let pu0 = non_negative(p_u0, "unattended detection probability")?;
    let b = non_negative(beta, "load sensitivity")?;
    if pa > 1.0 || pu0 > 1.0 {
        return Err(err("probabilities must not exceed 1"));
    }
    if in_attention_set {
        Ok(pa)
    } else {
        Ok(pu0 * (-b * l).exp())
    }
}

// ---------------------------------------------------------------------------
// PH-16-059 McGurk effect
// ---------------------------------------------------------------------------

/// Posterior phoneme distribution from independent audio and visual evidence
/// (card T0): `P(c | A, V) proportional to P(c | A) * P(c | V)^lambda`.
///
/// Both slices must have the same non-empty length, contain finite
/// non-negative probabilities with a positive sum. `lambda >= 0` is the visual
/// influence; `lambda = 0` returns the normalised audio distribution.
///
/// Terms: PH-16-059
pub fn mcgurk_posterior(
    audio: &[f64],
    video: &[f64],
    lambda: f64,
) -> Result<Vec<f64>, DepthAttentionError> {
    if audio.is_empty() || audio.len() != video.len() {
        return Err(err(
            "audio and video evidence must be non-empty and equal length",
        ));
    }
    let lam = non_negative(lambda, "visual influence")?;
    let mut out = vec![0.0; audio.len()];
    for (i, ((&a, &v), slot)) in audio.iter().zip(video).zip(out.iter_mut()).enumerate() {
        for (name, value) in [("audio", a), ("video", v)] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(err(format!(
                    "{name} evidence at index {i} must be finite and non-negative, got {value}"
                )));
            }
        }
        *slot = a * v.powf(lam);
    }
    let sum: f64 = out.iter().sum();
    if !(sum.is_finite() && sum > 0.0) {
        return Err(err("posterior has zero total evidence"));
    }
    for p in &mut out {
        *p /= sum;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-16-076 Predictive coding (Gaussian conjugate update)
// ---------------------------------------------------------------------------

/// Result of a Gaussian predictive-coding update.
///
/// Terms: PH-16-076
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PosteriorGaussian {
    /// Posterior mean mu_post.
    pub mean: f64,
    /// Posterior variance sigma_post^2.
    pub variance: f64,
}

impl PosteriorGaussian {
    /// Posterior standard deviation sigma_post.
    ///
    /// Terms: PH-16-076
    pub fn std_dev(&self) -> f64 {
        self.variance.sqrt()
    }
}

/// Gaussian conjugate update of a prior `N(mu_0, sigma_0^2)` with a sensory
/// likelihood `N(x, sigma_s^2)`:
///
/// `K = sigma_0^2 / (sigma_0^2 + sigma_s^2)`,
/// `mu_post = mu_0 + K (x - mu_0)`,
/// `sigma_post^2 = (1 - K) sigma_0^2`.
///
/// Terms: PH-16-076
pub fn posterior_gaussian(
    mu_0: f64,
    sigma_0: f64,
    x: f64,
    sigma_s: f64,
) -> Result<PosteriorGaussian, DepthAttentionError> {
    if !mu_0.is_finite() || !x.is_finite() {
        return Err(err("prior mean and sensory input must be finite"));
    }
    let s0 = positive(sigma_0, "prior standard deviation")?;
    let ss = positive(sigma_s, "sensory standard deviation")?;
    let v0 = s0 * s0;
    let vs = ss * ss;
    let k = v0 / (v0 + vs);
    Ok(PosteriorGaussian {
        mean: mu_0 + k * (x - mu_0),
        variance: (1.0 - k) * v0,
    })
}

// ---------------------------------------------------------------------------
// PH-16-077 Synesthesia
// ---------------------------------------------------------------------------

/// Deterministic grapheme-to-colour mapping generated from an observer seed
/// (card T0): 26 Latin letters map to linear sRGB colours in `0..=1` drawn
/// from the counter-based RNG, without aesthetic adjustment.
///
/// Terms: PH-16-077
pub fn grapheme_palette(seed: u64) -> [[f64; 3]; 26] {
    let rng = Rng::new(seed, 16);
    core::array::from_fn(|pixel| {
        let h = rng.uniform_f64(pixel as u32, 0, 0);
        let s = 0.55 + 0.35 * rng.uniform_f64(pixel as u32, 0, 1);
        let v = 0.65 + 0.30 * rng.uniform_f64(pixel as u32, 0, 2);
        hsv_to_linear_rgb(h, s, v)
    })
}

fn hsv_to_linear_rgb(h: f64, s: f64, v: f64) -> [f64; 3] {
    let h6 = h * 6.0;
    let i = h6.floor();
    let f = h6 - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    let (r, g, b) = match (i as i64).rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    // sRGB transfer decoded to linear.
    let decode = |c: f64| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    [decode(r), decode(g), decode(b)]
}

impl From<DepthAttentionError> for echo_lab::LabError {
    fn from(e: DepthAttentionError) -> Self {
        echo_lab::LabError(e.0)
    }
}
