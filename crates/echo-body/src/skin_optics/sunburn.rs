//! Sunburn and pigmentation (PH-15-038): erythema dose, UVI conversion, MED
//! threshold and melanin production.
//!
//! Terms: PH-15-038

use echo_core::units::Time;

/// Erythema-weighted irradiance from the UV index:
/// `E_ery = UVI * 0.025 W m^-2` (WHO/WMO definition; exact edition not
/// opened: 未照合).
///
/// Terms: PH-15-038
pub fn erythemal_irradiance(uv_index: f64) -> f64 {
    uv_index * 0.025
}

/// Accumulated erythema dose `H(t) = integral E_ery dt` with RK4.
///
/// `irradiance` in W m^-2; returns J m^-2.
///
/// Terms: PH-15-038
pub fn erythema_dose(irradiance: f64, time: Time) -> f64 {
    let steps = 100usize;
    let dt = time.value() / steps as f64;
    let mut h = 0.0_f64;
    for _ in 0..steps {
        h += dt * irradiance;
    }
    h
}

/// Time to reach the minimal erythema dose (MED), found by bisection on the
/// numerically integrated dose `H(t)`.
///
/// `threshold` in J m^-2, `irradiance` in W m^-2; returns a [`Time`].
///
/// Terms: PH-15-038
pub fn time_to_threshold(threshold: f64, irradiance: f64) -> Time {
    if irradiance <= 0.0 || threshold <= 0.0 {
        return Time::new(0.0);
    }
    let mut lo = 0.0_f64;
    let mut hi = threshold / irradiance * 2.0 + 1.0;
    while erythema_dose(irradiance, Time::new(hi)) < threshold && hi < 1.0e12 {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if erythema_dose(irradiance, Time::new(mid)) < threshold {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Time::new(0.5 * (lo + hi))
}

/// Erythema excess above the threshold: zero below MED, linear excess above.
///
/// Terms: PH-15-038
pub fn erythema_level(dose: f64, threshold: f64) -> f64 {
    if threshold <= 0.0 {
        0.0
    } else {
        (dose / threshold - 1.0).max(0.0)
    }
}

/// Melanin amount after UV exposure, integrating
/// `dM/dt = k_mel E - k_d M` with RK4.
///
/// `k_mel` is in m^2 J^-1 (equivalently s^-1 per W m^-2), `k_d` in s^-1.
///
/// Terms: PH-15-038
pub fn melanin_after(initial: f64, irradiance: f64, k_mel: f64, k_d: f64, time: Time) -> f64 {
    let steps = 100usize;
    let dt = time.value() / steps as f64;
    let mut m = initial;
    let rhs = |m: f64| k_mel * irradiance - k_d * m;
    for _ in 0..steps {
        let k1 = rhs(m);
        let k2 = rhs(m + 0.5 * dt * k1);
        let k3 = rhs(m + 0.5 * dt * k2);
        let k4 = rhs(m + dt * k3);
        m += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    m.max(0.0)
}
