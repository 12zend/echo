//! Tidal eddies: Lamb-Oseen diffusion of vorticity, circulation conservation and the
//! shear-driven Strouhal scaling (PH-10-024 T0/T1).
//!
//! Lamb-Oseen vortex vorticity `omega(r, t) = Gamma / (4 pi nu t) exp(-r^2 / (4 nu t))`
//! and tangential velocity `v_theta = Gamma / (2 pi r) (1 - exp(-r^2 / (4 nu t)))`
//! (Batchelor 1967; unverified against the text). The radial finite-volume solver
//! integrates `d omega/dt = nu (1/r) d/dr (r d omega/dr)`.
//!
//! Terms: PH-10-024

/// Lamb-Oseen tangential velocity at radius `r` and time `t`.
///
/// Terms: PH-10-024
pub fn lamb_oseen_velocity(circulation: f64, viscosity: f64, r: f64, t: f64) -> f64 {
    if r <= 0.0 || t <= 0.0 {
        return 0.0;
    }
    circulation / (2.0 * std::f64::consts::PI * r) * (1.0 - (-r * r / (4.0 * viscosity * t)).exp())
}

/// Lamb-Oseen vorticity at radius `r` and time `t`.
///
/// Terms: PH-10-024
pub fn lamb_oseen_vorticity(circulation: f64, viscosity: f64, r: f64, t: f64) -> f64 {
    circulation / (4.0 * std::f64::consts::PI * viscosity * t)
        * (-r * r / (4.0 * viscosity * t)).exp()
}

/// Strouhal vortex-shedding frequency `f = St U / D`.
///
/// Terms: PH-10-024
pub fn shedding_frequency(strouhal: f64, speed: f64, length: f64) -> f64 {
    strouhal * speed / length
}

/// Integrates radial vorticity diffusion on `nr` cells over `[0, r_max]` by explicit
/// finite volumes. Returns `(r_centres, omega)` at the final time.
///
/// Terms: PH-10-024
pub fn diffuse_vortex(
    circulation: f64,
    viscosity: f64,
    r_max: f64,
    nr: usize,
    dt: f64,
    steps: usize,
) -> (Vec<f64>, Vec<f64>) {
    let dr = r_max / nr as f64;
    let mut omega = vec![0.0; nr];
    // Initial point-like vorticity spread over the inner cell, total circulation Gamma.
    let area0 = std::f64::consts::PI * dr * dr;
    omega[0] = circulation / area0;
    for _ in 0..steps {
        let mut next = omega.clone();
        for i in 0..nr {
            let r = (i as f64 + 0.5) * dr;
            let r_lo = i as f64 * dr;
            let r_hi = (i as f64 + 1.0) * dr;
            let flux_lo = if i == 0 {
                0.0
            } else {
                r_lo * (omega[i] - omega[i - 1]) / dr
            };
            let flux_hi = if i + 1 < nr {
                r_hi * (omega[i + 1] - omega[i]) / dr
            } else {
                0.0
            };
            next[i] = omega[i] + viscosity * dt / (r * dr) * (flux_hi - flux_lo);
        }
        omega = next;
    }
    let r: Vec<f64> = (0..nr).map(|i| (i as f64 + 0.5) * dr).collect();
    (r, omega)
}

/// Circulation `sum omega dA` of an axisymmetric field on cell centres.
///
/// Terms: PH-10-024
pub fn circulation(r: &[f64], omega: &[f64], dr: f64) -> f64 {
    r.iter()
        .zip(omega)
        .map(|(&ri, &w)| 2.0 * std::f64::consts::PI * ri * w * dr)
        .sum()
}
