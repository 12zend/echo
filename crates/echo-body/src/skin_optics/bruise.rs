//! Bruise resorption (PH-15-034): Beer-Lambert transmission, exponential
//! clearance and the haemoglobin degradation stages.
//!
//! Terms: PH-15-034

use echo_core::units::{InverseLength, Length, Time, Volume};

/// Beer-Lambert transmittance computed by numerically integrating
/// `dI/dz = -mu_a I` through a layer of thickness `thickness`.
///
/// Terms: PH-15-034
pub fn transmittance_numeric(absorption: InverseLength, thickness: Length) -> f64 {
    let mu = absorption.value();
    let d = thickness.value();
    let steps = 200usize;
    let dz = d / steps as f64;
    let mut intensity = 1.0_f64;
    for _ in 0..steps {
        let k1 = -mu * intensity;
        let k2 = -mu * (intensity + 0.5 * dz * k1);
        let k3 = -mu * (intensity + 0.5 * dz * k2);
        let k4 = -mu * (intensity + dz * k3);
        intensity += dz / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    intensity.max(0.0)
}

/// Residual blood volume after first-order resorption `dV/dt = -k V`,
/// integrated with RK4.
///
/// `rate` is in s^-1.
///
/// Terms: PH-15-034
pub fn residual_volume(initial: Volume, rate: f64, time: Time) -> Volume {
    let (v0, t) = (initial.value(), time.value());
    let steps = 200usize;
    let dt = t / steps as f64;
    let mut v = v0;
    for _ in 0..steps {
        let k1 = -rate * v;
        let k2 = -rate * (v + 0.5 * dt * k1);
        let k3 = -rate * (v + 0.5 * dt * k2);
        let k4 = -rate * (v + dt * k3);
        v += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    Volume::new(v.max(0.0))
}

/// Stage fractions `[oxy, deoxy, biliverdin, bilirubin]` from the sequential
/// conversion chain, integrated with RK4.
///
/// Rates are `(k_oxy_to_deoxy, k_deoxy_to_bili, k_bili_to_bilirubin)` in s^-1.
/// The chain conserves the total pigment fraction (column sums zero).
///
/// Terms: PH-15-034
pub fn stage_fractions(initial: [f64; 4], rates: [f64; 3], time: Time) -> [f64; 4] {
    let steps = 400usize;
    let dt = time.value() / steps as f64;
    let mut p = initial;
    let rhs = |p: &[f64; 4]| -> [f64; 4] {
        let f1 = rates[0] * p[0];
        let f2 = rates[1] * p[1];
        let f3 = rates[2] * p[2];
        [-f1, f1 - f2, f2 - f3, f3]
    };
    for _ in 0..steps {
        let k1 = rhs(&p);
        let p2 = [
            p[0] + 0.5 * dt * k1[0],
            p[1] + 0.5 * dt * k1[1],
            p[2] + 0.5 * dt * k1[2],
            p[3] + 0.5 * dt * k1[3],
        ];
        let k2 = rhs(&p2);
        let p3 = [
            p[0] + 0.5 * dt * k2[0],
            p[1] + 0.5 * dt * k2[1],
            p[2] + 0.5 * dt * k2[2],
            p[3] + 0.5 * dt * k2[3],
        ];
        let k3 = rhs(&p3);
        let p4 = [
            p[0] + dt * k3[0],
            p[1] + dt * k3[1],
            p[2] + dt * k3[2],
            p[3] + dt * k3[3],
        ];
        let k4 = rhs(&p4);
        for i in 0..4 {
            p[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    p
}
