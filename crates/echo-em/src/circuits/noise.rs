//! Johnson–Nyquist thermal voltage noise of a resistor.
//!
//! One-sided spectral density `S_V(f) = 4 k_B T R` (V² Hz⁻¹), so the rms voltage in
//! a band `Δf` is `√(4 k_B T R Δf)`. Samples are white Gaussian with variance
//! `4 k_B T R · (f_s/2)` at sample rate `f_s`. They are generated from the
//! counter-based RNG (Box–Muller), so the result is deterministic for a seed.
//!
//! Applies in the classical regime `h f ≪ k_B T`. The quantum correction (PH-07-069,
//! T3) is not implemented.
//!
//! Terms: PH-07-069

use echo_core::rng::Rng;
use echo_core::units::{Frequency, Temperature};

use super::{CircuitError, Resistance, Voltage};
use crate::plasma::constants::BOLTZMANN;

/// Rms thermal voltage across resistance `r` at temperature `t` in a band of width `bandwidth`.
///
/// Terms: PH-07-069
pub fn johnson_rms(
    r: Resistance<f64>,
    t: Temperature<f64>,
    bandwidth: Frequency<f64>,
) -> Result<Voltage<f64>, CircuitError> {
    let (r, t, df) = (r.value(), t.value(), bandwidth.value());
    if !(r > 0.0 && t > 0.0 && df > 0.0 && r.is_finite() && t.is_finite() && df.is_finite()) {
        return Err(CircuitError::InvalidParameter(
            "resistance, temperature and bandwidth must be positive",
        ));
    }
    Ok(Voltage::new((4.0 * BOLTZMANN * t * r * df).sqrt()))
}

/// Deterministic white Gaussian thermal-noise samples of a resistor.
///
/// Sample `k` uses the counter RNG at `(pixel 0, sample k, dimensions 0 and 1)`.
/// The variance of each sample is `4 k_B T R · (f_s/2)`, that is, the band is
/// the Nyquist band `[0, f_s/2]`.
///
/// Terms: PH-07-069
pub fn johnson_samples(
    r: Resistance<f64>,
    t: Temperature<f64>,
    sample_rate: Frequency<f64>,
    rng: &Rng,
    count: u32,
) -> Result<Vec<Voltage<f64>>, CircuitError> {
    let fs = sample_rate.value();
    let sigma = johnson_rms(r, t, Frequency::new(fs / 2.0))?.value();
    let mut out = Vec::with_capacity(count as usize);
    for k in 0..count {
        // u1 in (0, 1] so that ln(u1) is finite.
        let u1 = 1.0 - rng.uniform_f64(0, k, 0);
        let u2 = rng.uniform_f64(0, k, 1);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos();
        out.push(Voltage::new(sigma * z));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_of_a_one_kilohm_resistor_at_room_temperature() {
        // 4 k_B T R Δf with R = 1 kΩ, T = 300 K, Δf = 1 MHz: 4.07 µV.
        let v = johnson_rms(
            Resistance::new(1000.0),
            Temperature::new(300.0),
            Frequency::new(1e6),
        )
        .unwrap();
        assert!((v.value() - 4.07e-6).abs() < 1e-8, "{}", v.value());
    }
}
