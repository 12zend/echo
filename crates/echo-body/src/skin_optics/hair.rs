//! Hair and nail growth (PH-15-043): linear growth, three-state hair-cycle
//! Markov chain and cylindrical hair-volume geometry.
//!
//! Terms: PH-15-043

use echo_core::units::{Length, Time, Velocity, Volume};

/// Hair or nail length integrated with RK4 from `dL/dt = v`.
///
/// `growth_rate` in m s^-1.
///
/// Terms: PH-15-043
pub fn length_after(initial: Length, growth_rate: Velocity, time: Time) -> Length {
    let steps = 100usize;
    let dt = time.value() / steps as f64;
    let v = growth_rate.value();
    let mut l = initial.value();
    for _ in 0..steps {
        let k1 = v;
        let k2 = v;
        let k3 = v;
        let k4 = v;
        l += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    Length::new(l)
}

/// Three-state hair-cycle probabilities `[anagen, catagen, telogen]` at
/// `time`, integrated with RK4 from the initial row `[1, 0, 0]`.
///
/// Rates are `(anagen_to_catagen, catagen_to_telogen, telogen_to_anagen)` in
/// s^-1.
///
/// Terms: PH-15-043
pub fn cycle_probabilities(rates: [f64; 3], time: Time) -> [f64; 3] {
    let steps = 400usize;
    let dt = time.value() / steps as f64;
    let mut p = [1.0, 0.0, 0.0];
    let rhs = |p: &[f64; 3]| -> [f64; 3] {
        let f1 = rates[0] * p[0];
        let f2 = rates[1] * p[1];
        let f3 = rates[2] * p[2];
        [-f1 + f3, f1 - f2, f2 - f3]
    };
    for _ in 0..steps {
        let k1 = rhs(&p);
        let p2 = [
            p[0] + 0.5 * dt * k1[0],
            p[1] + 0.5 * dt * k1[1],
            p[2] + 0.5 * dt * k1[2],
        ];
        let k2 = rhs(&p2);
        let p3 = [
            p[0] + 0.5 * dt * k2[0],
            p[1] + 0.5 * dt * k2[1],
            p[2] + 0.5 * dt * k2[2],
        ];
        let k3 = rhs(&p3);
        let p4 = [p[0] + dt * k3[0], p[1] + dt * k3[1], p[2] + dt * k3[2]];
        let k4 = rhs(&p4);
        for i in 0..3 {
            p[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    p
}

/// Stationary hair-cycle probabilities from residence times:
/// `p_i = tau_i / (tau_a + tau_c + tau_t)`.
///
/// Terms: PH-15-043
pub fn cycle_stationary_from_residence(tau: [f64; 3]) -> [f64; 3] {
    let sum = tau[0] + tau[1] + tau[2];
    if sum <= 0.0 {
        [0.0; 3]
    } else {
        [tau[0] / sum, tau[1] / sum, tau[2] / sum]
    }
}

/// Volume added to a cylindrical hair or nail shaft of diameter `diameter`
/// and added length `added_length`, integrated numerically over the shaft.
///
/// Terms: PH-15-043
pub fn shaft_volume(added_length: Length, diameter: Length) -> Volume {
    let n = 64usize;
    let l = added_length.value();
    let d = diameter.value();
    let area = std::f64::consts::PI * d * d / 4.0;
    if l <= 0.0 || d <= 0.0 {
        return Volume::new(0.0);
    }
    let dl = l / n as f64;
    let mut v = 0.0;
    for _ in 0..n {
        v += area * dl;
    }
    Volume::new(v)
}
