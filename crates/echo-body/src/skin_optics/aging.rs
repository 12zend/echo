//! Age-related tissue changes (PH-15-051): exponential elasticity decline,
//! hair melanin loss, arterial compliance and the T2 tissue mass-balance
//! model.
//!
//! Terms: PH-15-051

use echo_core::units::{Pressure, Time};

/// Normalised elastic modulus decline:
/// `E_f(a) / E_f(0) = exp(-scale * a / tau_E)`.
///
/// `tau_e` is a [`Time`] and `age` is a [`Time`] in years converted to
/// seconds by the caller (or directly as a ratio).
///
/// Terms: PH-15-051
pub fn elasticity_factor(age: Time, tau_e: Time, scale: f64) -> f64 {
    let t = age.value();
    let tau = tau_e.value();
    if tau <= 0.0 {
        return 0.0;
    }
    (-scale * t / tau).exp()
}

/// Normalised hair melanin amount at age: `M(a) = exp(-scale * a / tau_gray)`.
///
/// Terms: PH-15-051
pub fn hair_melanin_factor(age: Time, tau_gray: Time, scale: f64) -> f64 {
    let t = age.value();
    let tau = tau_gray.value();
    if tau <= 0.0 {
        return 0.0;
    }
    (-scale * t / tau).exp()
}

/// Arterial compliance factor declining as `1 / (1 + scale * a / tau)`.
///
/// Terms: PH-15-051
pub fn arterial_compliance_factor(age: Time, tau: Time, scale: f64) -> f64 {
    let t = age.value();
    let tau = tau.value();
    if tau <= 0.0 {
        return 1.0;
    }
    1.0 / (1.0 + scale * t / tau)
}

/// Elastic modulus in Pa at an age given the young value.
///
/// Terms: PH-15-051
pub fn elasticity_at_age(young_modulus: Pressure, age: Time, tau_e: Time, scale: f64) -> Pressure {
    Pressure::new(young_modulus.value() * elasticity_factor(age, tau_e, scale))
}

/// Integrates the T2 tissue mass balance `dM/dt = generation - degradation M`
/// from `initial_mass` with RK4.
///
/// `generation` in kg s^-1, `degradation` in s^-1.
///
/// Terms: PH-15-051
pub fn tissue_mass_after(initial_mass: f64, generation: f64, degradation: f64, time: Time) -> f64 {
    let steps = 200usize;
    let dt = time.value() / steps as f64;
    let mut m = initial_mass;
    let rhs = |m: f64| generation - degradation * m;
    for _ in 0..steps {
        let k1 = rhs(m);
        let k2 = rhs(m + 0.5 * dt * k1);
        let k3 = rhs(m + 0.5 * dt * k2);
        let k4 = rhs(m + dt * k3);
        m += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    m
}
