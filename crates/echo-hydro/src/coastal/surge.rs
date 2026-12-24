//! Storm surge: the inverse-barometer effect and wind set-up (PH-10-010 T0).
//!
//! `eta_IB = -(p - p_ref) / (rho_0 g)` (Pugh 1987; unverified against the text) and
//! `eta_set = tau L / (rho_0 g h)` for uniform depth, uniform alongshore stress and no
//! bottom friction or return flow.
//!
//! Terms: PH-10-010

use echo_core::units::{Acceleration, Density, Length, Pressure};

/// Inverse-barometer sea-surface elevation `eta = -(p - p_ref) / (rho_0 g)`.
///
/// Terms: PH-10-010
pub fn inverse_barometer(
    pressure: Pressure<f64>,
    reference: Pressure<f64>,
    density: Density<f64>,
    gravity: Acceleration<f64>,
) -> Length<f64> {
    Length::new(-(pressure.value() - reference.value()) / (density.value() * gravity.value()))
}

/// Wind set-up `eta = tau L / (rho_0 g h)` for onshore stress `tau`.
///
/// Terms: PH-10-010
pub fn wind_setup(
    stress: Pressure<f64>,
    fetch: Length<f64>,
    density: Density<f64>,
    gravity: Acceleration<f64>,
    depth: Length<f64>,
) -> Length<f64> {
    Length::new(
        stress.value() * fetch.value() / (density.value() * gravity.value() * depth.value()),
    )
}

/// Combined static surge field on a grid: a Gaussian low-pressure centre plus a linear
/// wind set-up ramp towards the coast (`x = 0` is the coast, `x = length` is offshore).
///
/// Returns `(eta, p)` row-major `ny * nx` with `y` alongshore.
///
/// Terms: PH-10-010
#[allow(clippy::too_many_arguments)]
pub fn surge_grid(
    nx: usize,
    ny: usize,
    length: Length<f64>,
    width: Length<f64>,
    pressure_drop: Pressure<f64>,
    reference: Pressure<f64>,
    stress: Pressure<f64>,
    fetch: Length<f64>,
    depth: Length<f64>,
    density: Density<f64>,
    gravity: Acceleration<f64>,
) -> (Vec<Length<f64>>, Vec<Pressure<f64>>) {
    let mut eta = Vec::with_capacity(nx * ny);
    let mut p = Vec::with_capacity(nx * ny);
    let l = length.value();
    let w = width.value();
    for j in 0..ny {
        let y = (j as f64 + 0.5) / ny as f64 * w;
        for i in 0..nx {
            let x = (i as f64 + 0.5) / nx as f64 * l;
            let r2 = ((x - 0.5 * l) / (0.25 * l)).powi(2) + ((y - 0.5 * w) / (0.25 * w)).powi(2);
            let dp = pressure_drop.value() * (-0.5 * r2).exp();
            let pressure = Pressure::new(reference.value() - dp);
            let ib = inverse_barometer(pressure, reference, density, gravity).value();
            // Wind set-up grows towards the coast (x = 0).
            let set = wind_setup(stress, fetch, density, gravity, depth).value() * (1.0 - x / l);
            eta.push(Length::new(ib + set));
            p.push(pressure);
        }
    }
    (eta, p)
}
