//! Pixel readout: shot and dark noise, full-well saturation, read noise,
//! gain, black level and ADC quantization to RAW digital numbers.
//!
//! Order of operations per pixel (`docs/02_light_transport_and_observer.md` §4.3):
//!
//! 1. `n = Poisson(μ) + Poisson(I_dark · t)` electrons (shot and dark noise);
//! 2. `n ← min(n, full_well)` (charge saturates at the full-well capacity);
//! 3. `n ← n + N(0, σ_read²)` (readout noise, electrons rms);
//! 4. `DN = round(n / gain) + black_level`, clipped to `[0, 2^bits − 1]`.
//!
//! Terms: PH-28-004, PH-20-002, PH-20-015, PH-28-008

use echo_core::rng::Rng;
use echo_core::units::{Area, Frequency, Time};

use super::SensorError;
use super::noise::NoiseSource;

/// Sensor parameters for the photon-to-RAW model.
///
/// Values in tests are test values, not measured sensor data.
///
/// Terms: PH-28-004, PH-28-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SensorParams {
    /// Pixel area (m²). Used by the caller to compute expected electrons; the readout does not use it.
    pub pixel_area: Area,
    /// Exposure time (s).
    pub exposure: Time,
    /// Dark current rate (e⁻/s, as a frequency). Its count is Poisson with mean `rate · exposure`.
    pub dark_rate: Frequency,
    /// Full-well capacity (e⁻).
    pub full_well_e: f64,
    /// Conversion gain (e⁻ per DN).
    pub gain_e_per_dn: f64,
    /// Readout noise (e⁻ rms).
    pub read_noise_e_rms: f64,
    /// Black level offset (DN).
    pub black_level_dn: u16,
    /// ADC bit depth, in `1..=16`.
    pub adc_bits: u32,
}

impl SensorParams {
    /// Largest ADC code, `2^bits − 1`.
    ///
    /// Terms: PH-28-008
    pub fn adc_max(&self) -> u16 {
        ((1u32 << self.adc_bits) - 1) as u16
    }

    /// Checks that every parameter is in its valid range.
    ///
    /// Terms: PH-28-008
    pub fn validate(&self) -> Result<(), SensorError> {
        let finite = |x: f64| x.is_finite();
        if !(finite(self.full_well_e) && self.full_well_e > 0.0) {
            return Err(SensorError::InvalidParameter(
                "full_well_e must be positive",
            ));
        }
        if !(finite(self.gain_e_per_dn) && self.gain_e_per_dn > 0.0) {
            return Err(SensorError::InvalidParameter(
                "gain_e_per_dn must be positive",
            ));
        }
        if !(finite(self.read_noise_e_rms) && self.read_noise_e_rms >= 0.0) {
            return Err(SensorError::InvalidParameter(
                "read_noise_e_rms must be non-negative",
            ));
        }
        let dark_mean = self.dark_rate.value() * self.exposure.value();
        if !(finite(dark_mean) && dark_mean >= 0.0) {
            return Err(SensorError::InvalidParameter(
                "dark rate and exposure must give a non-negative dark count",
            ));
        }
        if !(1..=16).contains(&self.adc_bits) {
            return Err(SensorError::InvalidParameter("adc_bits must be in 1..=16"));
        }
        if u32::from(self.black_level_dn) > u32::from(self.adc_max()) {
            return Err(SensorError::InvalidParameter(
                "black_level_dn exceeds the ADC maximum",
            ));
        }
        Ok(())
    }
}

/// Validated sensor model.
///
/// Terms: PH-28-004
#[derive(Debug, Clone, Copy)]
pub struct Sensor {
    params: SensorParams,
}

impl Sensor {
    /// Creates a sensor after validating its parameters.
    ///
    /// Terms: PH-28-008
    pub fn new(params: SensorParams) -> Result<Self, SensorError> {
        params.validate()?;
        Ok(Self { params })
    }

    /// Parameters of this sensor.
    pub fn params(&self) -> &SensorParams {
        &self.params
    }

    /// Reads one pixel whose expected photoelectron count is `expected_e`.
    ///
    /// Terms: PH-20-002, PH-20-015, PH-28-004
    ///
    /// # Panics
    ///
    /// Panics if `expected_e` is negative or not finite.
    pub fn read_pixel(&self, expected_e: f64, noise: &mut NoiseSource) -> u16 {
        assert!(
            expected_e.is_finite() && expected_e >= 0.0,
            "expected photoelectrons must be finite and non-negative, got {expected_e}"
        );
        let p = &self.params;

        let dark_mean = (p.dark_rate * p.exposure).value();
        let shot = noise.poisson(expected_e) as f64;
        let dark = noise.poisson(dark_mean) as f64;
        let saturated = (shot + dark).min(p.full_well_e);

        let read = saturated + p.read_noise_e_rms * noise.standard_normal();
        let code = (read / p.gain_e_per_dn).round() + f64::from(p.black_level_dn);
        code.clamp(0.0, f64::from(p.adc_max())) as u16
    }
}

/// Reads a frame of pixels with expected photoelectron counts `expected_e`.
///
/// Pixel `i` uses counter `pixel = i`, `sample = 0`, so the result does not
/// depend on the order in which pixels are evaluated.
///
/// Terms: PH-28-004
///
/// # Errors
///
/// Returns [`SensorError::InvalidParameter`] if the parameters are invalid or
/// the frame has more than `u32::MAX` pixels.
///
/// # Panics
///
/// Panics if any expected count is negative or not finite.
pub fn read_frame(
    params: &SensorParams,
    expected_e: &[f64],
    seed: u64,
    stream: u32,
) -> Result<Vec<u16>, SensorError> {
    let sensor = Sensor::new(*params)?;
    let rng = Rng::new(seed, stream);
    expected_e
        .iter()
        .enumerate()
        .map(|(i, &mu)| {
            let pixel = u32::try_from(i).map_err(|_| {
                SensorError::InvalidParameter("frame has more than u32::MAX pixels")
            })?;
            let mut noise = NoiseSource::new(rng, pixel, 0);
            Ok(sensor.read_pixel(mu, &mut noise))
        })
        .collect()
}
