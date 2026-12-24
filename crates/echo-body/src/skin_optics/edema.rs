//! Oedema (PH-15-035): Starling capillary filtration and tissue-volume
//! balance.
//!
//! Card correction (T-0384): in the card's T1, `dV_i/dt = J_v - J_lymph`
//! mixed a filtration velocity (m s^-1) with a volume rate (m^3 s^-1).
//! Here the capillary surface area `S` (m^2) multiplies `J_v`, so
//! `dV/dt = S J_v - J_lymph` is dimensionally consistent. The card is
//! corrected in the same commit.
//!
//! Terms: PH-15-035

use echo_core::units::{Pressure, Time, Velocity, Volume};

/// Starling filtration velocity:
/// `J_v = K_f [(P_c - P_i) - sigma (pi_c - pi_i)]`.
///
/// `filtration_coefficient` is in m s^-1 Pa^-1 (the card writes
/// m s^-1 mmHg^-1; multiply by 1/133.322 to convert to Pa^-1).
/// Positive `J_v` is filtration out of the capillary.
///
/// Terms: PH-15-035
pub fn starling_velocity(
    filtration_coefficient: f64,
    capillary_pressure: Pressure,
    interstitial_pressure: Pressure,
    reflection_coefficient: f64,
    capillary_oncotic: Pressure,
    interstitial_oncotic: Pressure,
) -> Velocity {
    let net_pressure = (capillary_pressure.value() - interstitial_pressure.value())
        - reflection_coefficient * (capillary_oncotic.value() - interstitial_oncotic.value());
    Velocity::new(filtration_coefficient * net_pressure)
}

/// Integrates the T1 tissue-volume balance
/// `dV/dt = S J_v(V) - k_lymph (V - V0)`, with interstitial pressure rising
/// linearly with volume, `P_i(V) = P_i0 + (V - V0) / C`.
///
/// `surface_area` in m^2, `filtration_coefficient` in m s^-1 Pa^-1,
/// `lymph_clearance` in s^-1, `tissue_compliance` in m^3 Pa^-1.
///
/// Terms: PH-15-035
#[allow(clippy::too_many_arguments)]
pub fn tissue_volume_after(
    initial_volume: Volume,
    surface_area: f64,
    filtration_coefficient: f64,
    capillary_pressure: Pressure,
    interstitial_pressure_0: Pressure,
    reflection_coefficient: f64,
    capillary_oncotic: Pressure,
    interstitial_oncotic: Pressure,
    lymph_clearance: f64,
    tissue_compliance: f64,
    time: Time,
) -> Volume {
    let v0 = initial_volume.value();
    let net_initial = (capillary_pressure.value() - interstitial_pressure_0.value())
        - reflection_coefficient * (capillary_oncotic.value() - interstitial_oncotic.value());
    let source = surface_area * filtration_coefficient * net_initial;
    let stiffness = surface_area * filtration_coefficient / tissue_compliance + lymph_clearance;
    let rhs = |v: f64| source - stiffness * (v - v0);
    let steps = 400usize;
    let dt = time.value() / steps as f64;
    let mut v = v0;
    for _ in 0..steps {
        let k1 = rhs(v);
        let k2 = rhs(v + 0.5 * dt * k1);
        let k3 = rhs(v + 0.5 * dt * k2);
        let k4 = rhs(v + dt * k3);
        v += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    Volume::new(v)
}
