//! Temporal vision: eye movements (saccades, smooth pursuit, saccadic
//! suppression), visual persistence and flicker fusion, temporal integration,
//! vection, apparent motion, stroboscopic aliasing and time perception.
//!
//! Angles in the field are degrees; angular speeds are degrees per second.
//!
//! Terms: PH-16-006, PH-16-007, PH-16-008, PH-16-022, PH-16-023, PH-16-024,
//! PH-16-060, PH-16-061, PH-16-062, PH-16-065, PH-16-074

use core::f64::consts::PI;
use core::fmt;

use echo_core::rng::Rng;
use echo_core::units::Time;

/// Error of a temporal-vision model call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemporalError(pub String);

impl fmt::Display for TemporalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TemporalError {}

fn err(message: impl Into<String>) -> TemporalError {
    TemporalError(message.into())
}

fn positive(value: f64, name: &str) -> Result<f64, TemporalError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(err(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

fn non_negative(value: f64, name: &str) -> Result<f64, TemporalError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(err(format!(
            "{name} must be finite and non-negative, got {value}"
        )))
    }
}

/// Saccade duration `D = offset + slope * A` in seconds (Baloh et al. 1975
/// main-sequence regression, unverified).
///
/// Terms: PH-16-007
pub fn saccade_duration(
    amplitude_deg: f64,
    offset_ms: f64,
    slope_ms_per_deg: f64,
) -> Result<Time, TemporalError> {
    let a = non_negative(amplitude_deg, "saccade amplitude")?;
    let o = positive(offset_ms, "duration offset")?;
    let s = positive(slope_ms_per_deg, "duration slope")?;
    Ok(Time::new((o + s * a) * 1e-3))
}

/// Normalised bell-shaped saccade velocity profile (deg s^-1) with
/// `integral_0^D v(t) dt = amplitude`.
///
/// Terms: PH-16-007
pub fn saccade_velocity(
    amplitude_deg: f64,
    duration_s: f64,
    t_s: f64,
) -> Result<f64, TemporalError> {
    let a = non_negative(amplitude_deg, "saccade amplitude")?;
    let d = positive(duration_s, "saccade duration")?;
    let t = non_negative(t_s, "time")?;
    if t > d {
        return Ok(0.0);
    }
    let u = t / d;
    Ok(a / d * 30.0 * u * u * (1.0 - u) * (1.0 - u))
}

/// Saccade gaze position (deg) from the analytic integral of the velocity
/// profile; 0 at t=0 and `amplitude` at t=duration.
///
/// Terms: PH-16-007
pub fn saccade_position(
    amplitude_deg: f64,
    duration_s: f64,
    t_s: f64,
) -> Result<f64, TemporalError> {
    let a = non_negative(amplitude_deg, "saccade amplitude")?;
    let d = positive(duration_s, "saccade duration")?;
    let t = non_negative(t_s, "time")?;
    if t >= d {
        return Ok(a);
    }
    let u = t / d;
    Ok(a * (6.0 * u.powi(5) - 15.0 * u.powi(4) + 10.0 * u.powi(3)))
}

/// Smooth-pursuit gain `g(v) = g_max / (1 + (v / v_break)^2)`.
///
/// Terms: PH-16-008
pub fn pursuit_gain(
    target_speed: f64,
    max_gain: f64,
    break_speed: f64,
) -> Result<f64, TemporalError> {
    let v = non_negative(target_speed, "target speed")?;
    let gmax = non_negative(max_gain, "maximum gain")?;
    let vb = positive(break_speed, "break speed")?;
    Ok(gmax / (1.0 + (v / vb).powi(2)))
}

/// Eye angular speed during smooth pursuit (deg s^-1).
///
/// Terms: PH-16-008
pub fn pursuit_eye_speed(
    target_speed: f64,
    max_gain: f64,
    break_speed: f64,
) -> Result<f64, TemporalError> {
    let v = non_negative(target_speed, "target speed")?;
    Ok(v * pursuit_gain(v, max_gain, break_speed)?)
}

/// Retinal slip `s = v_target - v_eye` (deg s^-1).
///
/// Terms: PH-16-006, PH-16-008
pub fn retinal_slip(target_speed: f64, eye_speed: f64) -> f64 {
    target_speed - eye_speed
}

/// Positive afterimage decay `R(t) = R0 exp(-t/tau)`.
///
/// Terms: PH-16-022
pub fn afterimage_response(r0: f64, t_s: f64, tau_s: f64) -> Result<f64, TemporalError> {
    if !r0.is_finite() {
        return Err(err("afterimage amplitude must be finite"));
    }
    let t = non_negative(t_s, "time")?;
    let tau = positive(tau_s, "afterimage time constant")?;
    Ok(r0 * (-t / tau).exp())
}

/// Ferry-Porter critical flicker frequency `CFF = a log10(L) + b` (Hz).
///
/// Terms: PH-16-023
pub fn cff_ferry_porter(luminance: f64, a_hz: f64, b_hz: f64) -> Result<f64, TemporalError> {
    let l = positive(luminance, "luminance")?;
    let a = positive(a_hz, "Ferry-Porter slope")?;
    if !b_hz.is_finite() {
        return Err(err("Ferry-Porter intercept must be finite"));
    }
    Ok(a * l.log10() + b_hz)
}

/// Peak response of a leaky integrator to a rectangular pulse of intensity
/// `I` and length `duration`: `R = I (1 - exp(-duration/tau))`.
///
/// Terms: PH-16-024
pub fn leaky_integrator_step(
    intensity: f64,
    duration_s: f64,
    tau_s: f64,
) -> Result<f64, TemporalError> {
    let i = non_negative(intensity, "intensity")?;
    let d = non_negative(duration_s, "pulse duration")?;
    let tau = positive(tau_s, "integration time constant")?;
    Ok(i * (1.0 - (-d / tau).exp()))
}

/// Leaky-integrator response to a rectangular pulse at time `t`:
/// rises during the pulse and decays after it.
///
/// Terms: PH-16-024, PH-16-022
pub fn leaky_integrator_pulse(
    intensity: f64,
    pulse_s: f64,
    t_s: f64,
    tau_s: f64,
) -> Result<f64, TemporalError> {
    let i = non_negative(intensity, "intensity")?;
    let p = non_negative(pulse_s, "pulse duration")?;
    let t = non_negative(t_s, "time")?;
    let tau = positive(tau_s, "integration time constant")?;
    if t <= p {
        Ok(i * (1.0 - (-t / tau).exp()))
    } else {
        Ok(i * ((-(t - p) / tau).exp() - (-t / tau).exp()))
    }
}

/// Response amplitude of the first-order temporal filter to a sinusoidal
/// modulation: `A = m I / sqrt(1 + (2 pi f tau)^2)`.
///
/// Terms: PH-16-023, PH-16-024
pub fn flicker_amplitude(
    mean_intensity: f64,
    modulation: f64,
    frequency_hz: f64,
    tau_s: f64,
) -> Result<f64, TemporalError> {
    let i = non_negative(mean_intensity, "mean intensity")?;
    let m = non_negative(modulation, "modulation")?;
    if m > 1.0 {
        return Err(err("modulation depth must be at most 1"));
    }
    let f = non_negative(frequency_hz, "flicker frequency")?;
    let tau = positive(tau_s, "integration time constant")?;
    Ok(i * m / (1.0 + (2.0 * PI * f * tau).powi(2)).sqrt())
}

/// Optic-flow angular speed of a point at angle `theta_rad` from the heading:
/// `omega = v sin(theta) / r` (rad s^-1).
///
/// Terms: PH-16-060
pub fn vection_angular_velocity(
    speed_m_s: f64,
    distance_m: f64,
    theta_rad: f64,
) -> Result<f64, TemporalError> {
    let v = non_negative(speed_m_s, "translation speed")?;
    let r = positive(distance_m, "distance")?;
    Ok(v * theta_rad.sin() / r)
}

/// Perceived self-motion strength `g_v F |omega|` (dimensionless relative).
///
/// Terms: PH-16-060
pub fn vection_strength(
    gain: f64,
    field_fraction: f64,
    omega_rad_s: f64,
) -> Result<f64, TemporalError> {
    let g = non_negative(gain, "vection gain")?;
    if !(0.0..=1.0).contains(&field_fraction) || !field_fraction.is_finite() {
        return Err(err("field fraction must lie in 0..=1"));
    }
    Ok(g * field_fraction * omega_rad_s.abs())
}

/// Apparent speed of two-frame apparent motion: `v_app = dx / SOA` (deg s^-1).
///
/// Terms: PH-16-061
pub fn apparent_speed(dx_deg: f64, soa_s: f64) -> Result<f64, TemporalError> {
    if !dx_deg.is_finite() {
        return Err(err("displacement must be finite"));
    }
    let soa = positive(soa_s, "stimulus onset asynchrony")?;
    Ok(dx_deg / soa)
}

/// Spatiotemporal motion energy for two Gaussian blobs displaced by `dx_deg`
/// and separated by `soa_s`, evaluated at candidate velocity `v_deg_s`.
///
/// Proportional to `exp(-(dx - v soa)^2 / (4 size^2))`; peaks at `dx / soa`.
///
/// Terms: PH-16-061
pub fn motion_energy(
    dx_deg: f64,
    soa_s: f64,
    v_deg_s: f64,
    size_deg: f64,
) -> Result<f64, TemporalError> {
    if !dx_deg.is_finite() || !v_deg_s.is_finite() {
        return Err(err("displacement and velocity must be finite"));
    }
    let soa = positive(soa_s, "stimulus onset asynchrony")?;
    let size = positive(size_deg, "blob size")?;
    let residual = dx_deg - v_deg_s * soa;
    Ok((-residual * residual / (4.0 * size * size)).exp())
}

/// Result of stroboscopic sampling of a symmetric `N`-spoke wheel.
///
/// Terms: PH-16-062
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrobeResult {
    /// Apparent rotation in revolutions per second (positive = forward).
    pub apparent_rev_hz: f64,
    /// Apparent angular shift per sample in radians (modulo 2 pi / N).
    pub apparent_step_rad: f64,
    /// Exposure attenuation `|sinc(pi N f_r T_e)|`.
    pub attenuation: f64,
}

/// Stroboscopic alias of an `n_spokes` wheel rotating at `rotation_hz` sampled
/// at `sample_hz` with exposure `exposure_s`.
///
/// Terms: PH-16-062
pub fn stroboscopic(
    n_spokes: f64,
    rotation_hz: f64,
    sample_hz: f64,
    exposure_s: f64,
) -> Result<StrobeResult, TemporalError> {
    let n = positive(n_spokes, "number of spokes")?;
    let fr = if rotation_hz.is_finite() {
        rotation_hz
    } else {
        return Err(err("rotation must be finite"));
    };
    let fs = positive(sample_hz, "sampling frequency")?;
    let te = non_negative(exposure_s, "exposure time")?;
    let nf = n * fr;
    let k = (nf / fs).round();
    let residual_hz = nf - k * fs;
    let apparent_rev_hz = residual_hz / n;
    let apparent_step_rad = 2.0 * PI * apparent_rev_hz / fs;
    let attenuation = if nf == 0.0 {
        1.0
    } else {
        let x = PI * nf * te;
        if x == 0.0 { 1.0 } else { (x.sin() / x).abs() }
    };
    Ok(StrobeResult {
        apparent_rev_hz,
        apparent_step_rad,
        attenuation,
    })
}

/// Saccadic suppression sensitivity `S = 1 - d min(1, |omega|/omega_ref)`.
///
/// Terms: PH-16-065
pub fn saccadic_suppression(
    omega_deg_s: f64,
    omega_ref_deg_s: f64,
    depth: f64,
) -> Result<f64, TemporalError> {
    if !omega_deg_s.is_finite() {
        return Err(err("eye speed must be finite"));
    }
    let ref_speed = positive(omega_ref_deg_s, "reference speed")?;
    if !(0.0..=1.0).contains(&depth) || !depth.is_finite() {
        return Err(err("suppression depth must lie in 0..=1"));
    }
    Ok(1.0 - depth * (omega_deg_s.abs() / ref_speed).min(1.0))
}

/// T0 pulse suppression sensitivity `S(t) = 1 - d` during `[t0, t0 + T]`,
/// otherwise 1.
///
/// Terms: PH-16-065
pub fn suppression_pulse(
    t_s: f64,
    t0_s: f64,
    duration_s: f64,
    depth: f64,
) -> Result<f64, TemporalError> {
    if !t_s.is_finite() || !t0_s.is_finite() {
        return Err(err("time must be finite"));
    }
    let d_s = positive(duration_s, "saccade duration")?;
    if !(0.0..=1.0).contains(&depth) || !depth.is_finite() {
        return Err(err("suppression depth must lie in 0..=1"));
    }
    if t_s >= t0_s && t_s <= t0_s + d_s {
        Ok(1.0 - depth)
    } else {
        Ok(1.0)
    }
}

/// One noisy perceived duration under scalar expectancy:
/// `T_hat = T (1 + c z)` with `z` a standard normal draw from the
/// counter-based RNG.
///
/// Terms: PH-16-074
pub fn perceived_duration(
    physical: Time,
    cv: f64,
    rng: Rng,
    index: u32,
) -> Result<Time, TemporalError> {
    let t = positive(physical.value(), "physical duration")?;
    let c = positive(cv, "coefficient of variation")?;
    let u1 = rng.uniform_f64(index, 0, 0).max(1e-12);
    let u2 = rng.uniform_f64(index, 0, 1);
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
    let noisy = t * (1.0 + c * z);
    Ok(Time::new(noisy.max(0.01 * t)))
}
