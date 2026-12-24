//! Electrophoretic mobility of a charged sphere: Henry's function and its
//! Hückel (`κa → 0`) and Smoluchowski (`κa → ∞`) limits (PH-23-014).
//!
//! Sign convention (PH-23-014): `μ > 0` is motion in the direction of the
//! electric field; the sign of the zeta potential sets the sign of `μ`.
//!
//! Terms: PH-23-014

use echo_core::units::Velocity;

use super::{
    ColloidError, ColloidResult, DynamicViscosity, ElectricField, Mobility, VACUUM_PERMITTIVITY,
    Voltage, require_finite, require_positive,
};

/// Henry's function `f(κa)` interpolating from `1` (`κa → 0`) to `1.5`
/// (`κa → ∞`).
///
/// The closed form is Ohshima's expression
/// `f = 1 + 1 / (2 [1 + (2.5 / (κa (1 + 2 e^{−κa})))³])`,
/// Ohshima (1994) (source text not opened, unverified). The two limits
/// `f(0) = 1` and `f(∞) = 3/2` are exact. `κa` is dimensionless and must be
/// non-negative.
///
/// Terms: PH-23-014
pub fn henry_function(kappa_a: f64) -> ColloidResult<f64> {
    let x = require_finite(kappa_a, "kappa a")?;
    if x < 0.0 {
        return Err(ColloidError::OutOfRange {
            quantity: "kappa a",
            range: "kappa a >= 0",
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    let beta = 2.5 / (x * (1.0 + 2.0 * (-x).exp()));
    let f = 1.0 + 1.0 / (2.0 * (1.0 + beta * beta * beta));
    Ok(f)
}

/// Smoluchowski mobility `μ = ε ζ / η` (thin double layer limit `κa ≫ 1`).
///
/// Smoluchowski (1903); source text not checked (unverified).
///
/// Terms: PH-23-014
pub fn smoluchowski_mobility(
    relative_permittivity: f64,
    zeta_potential: Voltage,
    viscosity: DynamicViscosity,
) -> ColloidResult<Mobility> {
    let eps_r = require_positive(relative_permittivity, "relative permittivity")?;
    let zeta = require_finite(zeta_potential.value(), "zeta potential")?;
    let eta = require_positive(viscosity.value(), "viscosity")?;
    Ok(Mobility::new(eps_r * VACUUM_PERMITTIVITY * zeta / eta))
}

/// Hückel mobility `μ = 2 ε ζ / (3 η)` (thick double layer limit `κa ≪ 1`).
///
/// Hückel (1924); source text not checked (unverified).
///
/// Terms: PH-23-014
pub fn huckel_mobility(
    relative_permittivity: f64,
    zeta_potential: Voltage,
    viscosity: DynamicViscosity,
) -> ColloidResult<Mobility> {
    let eps_r = require_positive(relative_permittivity, "relative permittivity")?;
    let zeta = require_finite(zeta_potential.value(), "zeta potential")?;
    let eta = require_positive(viscosity.value(), "viscosity")?;
    Ok(Mobility::new(
        2.0 * eps_r * VACUUM_PERMITTIVITY * zeta / (3.0 * eta),
    ))
}

/// Henry mobility `μ = 2 ε ζ f(κa) / (3 η)` for a spherical particle.
///
/// Henry (1931); the numerical function `f(κa)` is [`henry_function`].
///
/// Terms: PH-23-014
pub fn henry_mobility(
    relative_permittivity: f64,
    zeta_potential: Voltage,
    viscosity: DynamicViscosity,
    kappa_a: f64,
) -> ColloidResult<Mobility> {
    let huckel = huckel_mobility(relative_permittivity, zeta_potential, viscosity)?;
    let f = henry_function(kappa_a)?;
    Ok(Mobility::new(huckel.value() * f))
}

/// Electrophoretic velocity `v = μ E`.
///
/// Terms: PH-23-014
pub fn electrophoretic_velocity(
    mobility: Mobility,
    electric_field: ElectricField,
) -> ColloidResult<Velocity> {
    let mu = require_finite(mobility.value(), "mobility")?;
    let e = require_finite(electric_field.value(), "electric field")?;
    Ok(Velocity::new(mu * e))
}
