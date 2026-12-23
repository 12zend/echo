//! Elastohydrodynamic lubrication (EHL): Barus viscosity, the dimensionless groups of the
//! point contact, and the Hamrock–Dowson minimum-film regression (card PH-25-004, T1).
//!
//! - Barus (1893), card eq. (1): `η(p) = η₀ exp(α p)`. The pressure–viscosity coefficient
//!   `α` (Pa⁻¹) is material data; this module has no default for it.
//! - Plane-strain modulus `E′ = 2E*` (Hamrock's definition, card section 2). It is not `E*`.
//! - Dimensionless groups (card eq. 4): `U = η₀ u/(E′ R_x)`, `G = α E′`,
//!   `W = F/(E′ R_x²)`.
//! - Minimum film (card eq. 5, Hamrock & Dowson, *Ball Bearing Lubrication*, 1981):
//!   `H_min = 3.63 U^0.68 G^0.49 W^(−0.073) (1 − e^(−0.68 k))`, `H_min = h_min/R_x`.
//!
//! Status of the regression: **unverified**. The coefficients were not checked against the
//! book text in this implementation. The card's own check (numerical solution) is not
//! implemented, so the regression is only checked for its dimensional form and for the
//! limits written in the card. Do not treat the numbers as validated.
//! The isothermal Reynolds equation with pressure-dependent viscosity (the full numerical
//! EHL solution) is not implemented.
//!
//! Terms: PH-25-004, PH-25-003, PH-25-002

use echo_core::units::{Dim, Dimensionless, Force, Length, Pressure, Quantity, Velocity};
use typenum::consts::{N1, P1, P2, Z0};

use crate::tribology::reynolds::DynamicViscosity;

/// Pressure–viscosity coefficient `α` (Pa⁻¹).
pub type PressureViscosityCoefficient<T = f64> = Quantity<Dim<P1, N1, P2, Z0, Z0, Z0, Z0>, T>;

/// Barus law: `η(p) = η₀ exp(α p)`. Terms: PH-25-004
pub fn barus_viscosity(
    eta0: DynamicViscosity,
    alpha: PressureViscosityCoefficient,
    pressure: Pressure,
) -> DynamicViscosity {
    DynamicViscosity::new(eta0.value() * (alpha.value() * pressure.value()).exp())
}

/// Plane-strain reduced modulus `E′ = 2E*`. Terms: PH-25-004, PH-25-002
pub fn plane_strain_modulus(reduced_modulus: Pressure) -> Pressure {
    Pressure::new(2.0 * reduced_modulus.value())
}

/// Dimensionless groups of the point-contact EHL problem.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EhlGroups {
    /// Speed parameter `U = η₀ u / (E′ R_x)`.
    pub speed: Dimensionless,
    /// Materials parameter `G = α E′`.
    pub material: Dimensionless,
    /// Load parameter `W = F / (E′ R_x²)`.
    pub load: Dimensionless,
}

/// Dimensionless groups from the physical inputs. Terms: PH-25-004
///
/// `mean_speed` is the mean surface speed `u = (u₁ + u₂)/2`, `radius_x` the reduced radius
/// in the rolling direction.
pub fn ehl_groups(
    eta0: DynamicViscosity,
    mean_speed: Velocity,
    alpha: PressureViscosityCoefficient,
    plane_strain: Pressure,
    radius_x: Length,
    load: Force,
) -> EhlGroups {
    let e = plane_strain.value();
    let r = radius_x.value();
    EhlGroups {
        speed: Dimensionless::new(eta0.value() * mean_speed.value() / (e * r)),
        material: Dimensionless::new(alpha.value() * e),
        load: Dimensionless::new(load.value() / (e * r * r)),
    }
}

/// Hamrock–Dowson minimum film thickness `h_min` (regression, unverified; see module doc).
///
/// `ellipticity` is `k`, the ratio of the contact semi-axis perpendicular to the rolling
/// direction to the one parallel to it (`k = 1` for a circular contact).
/// Terms: PH-25-004
pub fn hamrock_dowson_min_film(groups: EhlGroups, radius_x: Length, ellipticity: f64) -> Length {
    let u = groups.speed.value();
    let g = groups.material.value();
    let w = groups.load.value();
    let h =
        3.63 * u.powf(0.68) * g.powf(0.49) * w.powf(-0.073) * (1.0 - (-0.68 * ellipticity).exp());
    Length::new(h * radius_x.value())
}
