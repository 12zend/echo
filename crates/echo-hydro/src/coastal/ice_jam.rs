//! River ice jams: effective cross-section, Manning flow with an ice cover and a
//! one-dimensional floes transport with deposition (PH-10-032 T0/T1).
//!
//! `A_eff = A - A_ice`, `Q = (1/n) A_eff R_h^(2/3) S_0^(1/2)` (Chow 1959; unverified).
//! The ice-cover resistance and jam strength are empirical and passed in as arguments.
//!
//! Terms: PH-10-032

use echo_core::units::{Length, Velocity};

/// Effective flow area `A_eff = B (y - t_ice)` of a rectangular channel covered by ice.
///
/// Terms: PH-10-032
pub fn effective_area(width: Length<f64>, depth: Length<f64>, ice_thickness: Length<f64>) -> f64 {
    width.value() * (depth.value() - ice_thickness.value()).max(0.0)
}

/// Manning discharge in a rectangular ice-covered channel.
///
/// Wetted perimeter is `B + 2 y` (bed plus two side walls; ice underside adds `B` for
/// the ice-covered part), so `R_h = A_eff / (2 B + 2 y - ...)`; here we use the simple
/// wetted perimeter `2 y + B` of the open part for the effective section.
///
/// Terms: PH-10-032
pub fn manning_discharge_ice(
    width: Length<f64>,
    depth: Length<f64>,
    ice_thickness: Length<f64>,
    slope: f64,
    roughness: f64,
) -> f64 {
    let a = effective_area(width, depth, ice_thickness);
    if a <= 0.0 {
        return 0.0;
    }
    let perimeter = width.value() + 2.0 * depth.value();
    let r_h = a / perimeter;
    (1.0 / roughness) * a * r_h.powf(2.0 / 3.0) * slope.sqrt()
}

/// Solves the ice-jammed depth for a discharge `q` by bisection.
///
/// Terms: PH-10-032
pub fn depth_for_discharge(
    q: f64,
    width: Length<f64>,
    ice_thickness: Length<f64>,
    slope: f64,
    roughness: f64,
) -> Option<Length<f64>> {
    let mut lo = ice_thickness.value() + 1.0e-6;
    let mut hi = lo.max(1.0);
    let mut tries = 0;
    while manning_discharge_ice(width, Length::new(hi), ice_thickness, slope, roughness) < q {
        hi *= 2.0;
        tries += 1;
        if tries > 100 {
            return None;
        }
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if manning_discharge_ice(width, Length::new(mid), ice_thickness, slope, roughness) < q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(Length::new(0.5 * (lo + hi)))
}

/// One advection step for floes in a 1D channel; floes move with the local velocity
/// and deposit where the velocity is below `deposit_speed`. Returns
/// `(remaining, deposited)` mass fractions per cell.
///
/// Terms: PH-10-032
pub fn transport_step(
    floe_mass: &[f64],
    velocity: &[Velocity<f64>],
    dx: Length<f64>,
    dt: f64,
    deposit_speed: Velocity<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let n = floe_mass.len();
    let mut remaining = floe_mass.to_vec();
    let mut deposited = vec![0.0; n];
    let mut next = vec![0.0; n];
    for i in 0..n {
        if velocity[i].value().abs() < deposit_speed.value() {
            deposited[i] += remaining[i];
            remaining[i] = 0.0;
        }
        let cfl = velocity[i].value().abs() * dt / dx.value();
        let frac = cfl.min(0.9);
        let dest = if velocity[i].value() >= 0.0 {
            if i + 1 < n { i + 1 } else { i }
        } else if i > 0 {
            i - 1
        } else {
            i
        };
        if dest == i {
            next[i] += remaining[i];
        } else {
            next[dest] += remaining[i] * frac;
            next[i] += remaining[i] * (1.0 - frac);
        }
    }
    (next, deposited)
}
