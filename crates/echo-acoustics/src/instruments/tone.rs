//! Damping, resonance, partials and timbre descriptors, beats, and a WAV writer for the samples.
//!
//! Terms: PH-17-012 (driven resonance), PH-17-025 (beats), PH-17-038 (partials),
//! PH-17-039 (timbre descriptors).

use std::f64::consts::PI;
use std::io::Write;
use std::path::Path;

use echo_core::units::{Acceleration, Frequency, Length, Time};

use super::InstrumentError;

/// Amplitude decay time of a damped mode, τ = 1 / (ζ ω_0), with ω_0 = 2π f.
///
/// The displacement amplitude decays as exp(−t/τ). Terms: PH-17-012
///
/// # Errors
/// [`InstrumentError::OutOfRange`] when `damping_ratio <= 0`.
pub fn decay_time(frequency: Frequency, damping_ratio: f64) -> Result<Time, InstrumentError> {
    if !(damping_ratio > 0.0 && damping_ratio.is_finite()) {
        return Err(InstrumentError::OutOfRange("damping ratio must be > 0"));
    }
    Ok(Time::new(
        1.0 / (damping_ratio * 2.0 * PI * frequency.value()),
    ))
}

/// Ratio of successive peaks of a free damped oscillator, exp(2πζ / √(1 − ζ²)).
///
/// Terms: PH-17-012
///
/// # Errors
/// [`InstrumentError::OutOfRange`] unless `0 < damping_ratio < 1`.
pub fn peak_ratio(damping_ratio: f64) -> Result<f64, InstrumentError> {
    if !(damping_ratio > 0.0 && damping_ratio < 1.0) {
        return Err(InstrumentError::OutOfRange("peak ratio needs 0 < ζ < 1"));
    }
    Ok((2.0 * PI * damping_ratio / (1.0 - damping_ratio * damping_ratio).sqrt()).exp())
}

/// Steady displacement amplitude of a driven damped oscillator at excitation frequency `f`.
///
/// A(ω) = (F_0/m) / sqrt((ω_0² − ω²)² + (2 ζ ω_0 ω)²), where `drive` = F_0/m.
/// Terms: PH-17-012
pub fn driven_amplitude(
    drive: Acceleration,
    natural: Frequency,
    damping_ratio: f64,
    excitation: Frequency,
) -> Length {
    let w0 = 2.0 * PI * natural.value();
    let w = 2.0 * PI * excitation.value();
    let denom = ((w0 * w0 - w * w).powi(2) + (2.0 * damping_ratio * w0 * w).powi(2)).sqrt();
    Length::new(drive.value() / denom)
}

/// Frequency of the displacement-amplitude peak, f_p = f_0 sqrt(1 − 2ζ²), for ζ < 1/√2.
///
/// Terms: PH-17-012
///
/// # Errors
/// [`InstrumentError::OutOfRange`] unless `0 < damping_ratio < 1/√2`.
pub fn resonance_peak_frequency(
    natural: Frequency,
    damping_ratio: f64,
) -> Result<Frequency, InstrumentError> {
    if !(damping_ratio > 0.0 && damping_ratio < 1.0 / 2.0_f64.sqrt()) {
        return Err(InstrumentError::OutOfRange("peak exists for 0 < ζ < 1/√2"));
    }
    Ok(Frequency::new(
        natural.value() * (1.0 - 2.0 * damping_ratio * damping_ratio).sqrt(),
    ))
}

/// Amplitudes 1/n of the first `n_max` partials of a sawtooth wave (index 0 is the fundamental).
///
/// Terms: PH-17-038
pub fn sawtooth_amplitudes(n_max: usize) -> Vec<f64> {
    (1..=n_max).map(|n| 1.0 / n as f64).collect()
}

/// Amplitude-weighted spectral centroid, Σ n f_0 A_n / Σ A_n, for partials `amps[n − 1]` at n f_0.
///
/// Terms: PH-17-039
pub fn spectral_centroid_amplitude(fundamental: Frequency, amps: &[f64]) -> Frequency {
    let f0 = fundamental.value();
    let num: f64 = amps
        .iter()
        .enumerate()
        .map(|(i, a)| (i + 1) as f64 * f0 * a)
        .sum();
    let den: f64 = amps.iter().sum();
    Frequency::new(num / den)
}

/// Power-weighted spectral centroid, Σ n f_0 A_n² / Σ A_n².
///
/// Differs from [`spectral_centroid_amplitude`] for the same partials; the choice must be stated.
///
/// Terms: PH-17-039
pub fn spectral_centroid_power(fundamental: Frequency, amps: &[f64]) -> Frequency {
    let f0 = fundamental.value();
    let num: f64 = amps
        .iter()
        .enumerate()
        .map(|(i, a)| (i + 1) as f64 * f0 * a * a)
        .sum();
    let den: f64 = amps.iter().map(|a| a * a).sum();
    Frequency::new(num / den)
}

/// Beat frequency of two tones, |f_1 − f_2|.
///
/// Terms: PH-17-025
pub fn beat_frequency(f1: Frequency, f2: Frequency) -> Frequency {
    Frequency::new((f1.value() - f2.value()).abs())
}

/// Envelope of A_1 cos(2π f_1 t) + A_2 cos(2π f_2 t) at time `t`:
/// E(t) = sqrt(A_1² + A_2² + 2 A_1 A_2 cos(2π Δf t)).
///
/// This is |A_1 + A_2 e^{i 2π Δf t}|, so the envelope has period 1 / Δf. Amplitudes are pressures (Pa)
/// or any linear amplitude; the result has the same unit.
///
/// Terms: PH-17-025
pub fn beat_envelope(a1: f64, a2: f64, df: Frequency, t: Time) -> f64 {
    let phase = 2.0 * PI * df.value() * t.value();
    (a1 * a1 + a2 * a2 + 2.0 * a1 * a2 * phase.cos())
        .max(0.0)
        .sqrt()
}

/// Modulation depth of a beat, min(A_1, A_2) / max(A_1, A_2): the ratio of the two linear amplitudes.
///
/// Terms: PH-17-025
pub fn beat_modulation_depth(a1: f64, a2: f64) -> f64 {
    a1.abs().min(a2.abs()) / a1.abs().max(a2.abs())
}

/// Writes mono 16-bit PCM WAV. Samples are clipped to [−1, 1].
///
/// Terms: PH-17-038
///
/// # Errors
/// Returns the I/O error from the file system.
pub fn write_wav_mono16(path: &Path, sample_rate: u32, samples: &[f64]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1_u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    let mut file = std::fs::File::create(path)?;
    file.write_all(&out)
}
