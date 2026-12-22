//! Numerical integration of the hydrostatic equilibrium for an arbitrary atmosphere.
//!
//! For an atmosphere with temperature `T(Z)` and mean molar mass `M(Z)` under gravity `g(Z)`,
//! the hydrostatic equation (doc p.7, eq. 4-5) gives
//!
//! `d(ln P)/dZ = -g(Z) M(Z) / (R* T(Z))`.
//!
//! The integrator uses classical fourth-order Runge-Kutta on `ln P`. The right-hand side
//! depends on `Z` only, so the scheme reduces to Simpson's rule for the integral. The
//! integrand has a kink at each layer base of the standard, so integrate each layer on its
//! own when high accuracy is needed (the standard's own layers are such segments).
//!
//! Terms: PH-09-001

use echo_core::units::{Acceleration, Length, Pressure, Temperature};

use crate::altitude::GeometricAltitude;
use crate::us1976::{GasConstant, MolarMass};

/// Integrates the hydrostatic equation from `z_from` to `z_to` (metres above sea level)
/// and returns the pressure at `z_to`.
///
/// `gravity` gives `g(Z)` and `profile` gives `(T(Z), M(Z))`. `steps` is the number of
/// uniform intervals (at least 1). A larger count reduces the error, which is `O(h^4)`.
///
/// Terms: PH-09-001
pub fn integrate_hydrostatic<G, P>(
    gas_constant: GasConstant,
    surface: Pressure,
    z_from: GeometricAltitude,
    z_to: GeometricAltitude,
    steps: usize,
    gravity: G,
    profile: P,
) -> Pressure
where
    G: Fn(GeometricAltitude) -> Acceleration,
    P: Fn(GeometricAltitude) -> (Temperature, MolarMass),
{
    let r = gas_constant.value();
    let n = steps.max(1);
    let z0 = z_from.length().value();
    let z1 = z_to.length().value();
    let dz = (z1 - z0) / n as f64;

    // Right-hand side d(ln P)/dZ = -g M / (R* T), evaluated in SI at a geometric height in metres.
    let rate = |z: f64| -> f64 {
        let zz = GeometricAltitude::new(Length::new(z));
        let g = gravity(zz).value();
        let (t, m) = profile(zz);
        -g * m.value() / (r * t.value())
    };

    let mut ln_p = surface.value().ln();
    let mut z = z0;
    for _ in 0..n {
        let k1 = rate(z);
        let k2 = rate(z + 0.5 * dz);
        let k3 = rate(z + 0.5 * dz);
        let k4 = rate(z + dz);
        ln_p += dz / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        z += dz;
    }
    Pressure::new(ln_p.exp())
}
