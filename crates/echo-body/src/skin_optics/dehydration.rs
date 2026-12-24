//! Dehydration (PH-15-036): total body water, loss fraction, plasma volume
//! and skin turgor.
//!
//! Terms: PH-15-036

use echo_core::units::{Mass, Time, Volume};

/// Total body water `TBW = f_w M`.
///
/// Terms: PH-15-036
pub fn total_body_water(body_mass: Mass, water_fraction: f64) -> Mass {
    Mass::new(body_mass.value() * water_fraction)
}

/// Fractional loss `r = delta_M / TBW`.
///
/// Terms: PH-15-036
pub fn loss_ratio(loss_mass: Mass, total_water: Mass) -> f64 {
    if total_water.value() <= 0.0 {
        0.0
    } else {
        loss_mass.value() / total_water.value()
    }
}

/// Integrates water loss `dW/dt = -rate` from an initial total body water
/// with RK4.
///
/// `loss_rate` is in kg s^-1.
///
/// Terms: PH-15-036
pub fn water_after_loss(initial_water: Mass, loss_rate: f64, time: Time) -> Mass {
    let steps = 200usize;
    let dt = time.value() / steps as f64;
    let mut w = initial_water.value();
    for _ in 0..steps {
        let k1 = -loss_rate;
        let k2 = -loss_rate;
        let k3 = -loss_rate;
        let k4 = -loss_rate;
        w += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    Mass::new(w.max(0.0))
}

/// Plasma volume after dehydration: a loss of plasma water proportional to
/// the body-water loss fraction (the simple T1 assumption in the card).
///
/// `plasma_fraction_per_loss` is dimensionless (e.g. 2.5 means each unit of
/// body-water loss reduces plasma volume by 2.5 times that fraction).
///
/// Terms: PH-15-036
pub fn plasma_volume_after(
    initial_plasma: Volume,
    ratio: f64,
    plasma_fraction_per_loss: f64,
) -> Volume {
    Volume::new(initial_plasma.value() * (1.0 - plasma_fraction_per_loss * ratio).max(0.05))
}

/// Skin turgor factor (1 = normally hydrated, 0 = severely tented/dehydrated)
/// used to drive the appearance model.
///
/// Terms: PH-15-036
pub fn skin_turgor(ratio: f64) -> f64 {
    (1.0 - 2.0 * ratio).clamp(0.0, 1.0)
}
