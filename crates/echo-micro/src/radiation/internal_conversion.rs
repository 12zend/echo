//! Internal conversion phenomenology, ¹³⁷Cs example (PH-02-041).
//!
//! The card's ¹³⁷Cs values (661.66 keV gamma, 85.1 % gamma intensity,
//! α_total = 0.110, K-shell binding energy from an atomic table) are used as
//! defaults; they have not been checked against ENSDF/BrIcc here.
//!
//! Terms: PH-02-041

use echo_core::rng::Rng;
use echo_core::units::Energy;

/// ¹³⁷Cs 661.66 keV transition energy (card value, not checked against ENSDF).
///
/// Terms: PH-02-041
pub const CS137_GAMMA_KEV: f64 = 661.66;

/// ¹³⁷Cs 661.66 keV gamma intensity per decay (card value, 85.1 %).
///
/// Terms: PH-02-041
pub const CS137_GAMMA_INTENSITY: f64 = 0.851;

/// ¹³⁷Cs total internal conversion coefficient (card value, BrIcc not checked).
///
/// Terms: PH-02-041
pub const CS137_ALPHA_TOTAL: f64 = 0.110;

/// Barium K-shell binding energy in keV (atomic data table, not checked).
///
/// Terms: PH-02-041
pub const BA_K_BINDING_KEV: f64 = 37.44;

/// Total conversion coefficient `α = α_total × alpha_scale`.
///
/// Terms: PH-02-041
pub fn conversion_coefficient(alpha_scale: f64) -> f64 {
    CS137_ALPHA_TOTAL * alpha_scale
}

/// Conversion electrons per source decay `I_γ α` (card formula).
///
/// Terms: PH-02-041
pub fn conversion_electrons_per_decay(gamma_intensity: f64, alpha: f64) -> f64 {
    gamma_intensity * alpha
}

/// Total level transitions per source decay `I_γ (1 + α) = I_γ + I_γ α`.
///
/// Terms: PH-02-041
pub fn transitions_per_decay(gamma_intensity: f64, alpha: f64) -> f64 {
    gamma_intensity + conversion_electrons_per_decay(gamma_intensity, alpha)
}

/// Conversion electron kinetic energy `E_γ - B_shell`.
///
/// Fails when the binding energy exceeds the transition energy.
///
/// Terms: PH-02-041
pub fn conversion_electron_energy(gamma: Energy, binding: Energy) -> Result<Energy, &'static str> {
    let e = gamma.value() - binding.value();
    if e <= 0.0 {
        Err("shell binding energy must be smaller than the transition energy")
    } else {
        Ok(Energy::new(e))
    }
}

/// Samples source decays and counts conversion electrons.
///
/// A level transition occurs with probability `I_γ (1 + α)` (must be <= 1);
/// among those transitions the conversion fraction is `α / (1 + α)`. The
/// product is `I_γ α` conversions per source decay.
///
/// Terms: PH-02-041
pub fn sample_conversion_electrons(n: u32, gamma_intensity: f64, alpha: f64, seed: u64) -> u32 {
    let rng = Rng::new(seed, 0x4943_4f4e); // "ICON"
    let feed = transitions_per_decay(gamma_intensity, alpha);
    let conversion_fraction = alpha / (1.0 + alpha);
    let mut count = 0u32;
    for i in 0..n {
        let u1 = rng.uniform_f64(i, 0, 0);
        if u1 < feed {
            let u2 = rng.uniform_f64(i, 0, 1);
            if u2 < conversion_fraction {
                count += 1;
            }
        }
    }
    count
}
