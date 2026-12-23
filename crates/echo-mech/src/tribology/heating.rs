//! Frictional heating of a sliding interface between two solids (card PH-25-009, T1).
//!
//! - Friction heat flux (eq. 1): `q = µ p v` (W m⁻²), `µ` the friction coefficient,
//!   `p` the contact pressure, `v` the slip speed.
//! - Partition of a constant heat flux between two half-spaces at a common interface
//!   (eq. 2a, both bodies heated in the one-dimensional regime `t ≪ L²/α`):
//!   the fraction into body 1 is `e₁/(e₁ + e₂)`, with the thermal effusivity
//!   `e = √(k ρ c)` (W s^(1/2) m⁻² K⁻¹).
//! - Interface temperature rise for the same case (constant-flux half-space solution,
//!   Carslaw & Jaeger, *Conduction of Heat in Solids*; the section and equation number
//!   are unverified): `ΔT(t) = 2 q √(t/π) / (e₁ + e₂)`.
//!   Both formulas follow from the same continuity of temperature at the interface.
//!   The closed forms are taken from the card; the tests check them against an
//!   independent finite-volume simulation, not against the book text.
//!
//! Limits: the one-dimensional half-space regime only (`√(α t)` small compared with the
//! body sizes). The flash temperature of a moving contact (eq. 2b, 2c, PH-25-006) and the
//! surface roughness are not included.
//!
//! Terms: PH-25-009

use echo_core::units::{Dim, Dimensionless, Pressure, Quantity, Temperature, Time, Velocity};
use typenum::consts::{N1, N2, N3, P1, Z0};

/// Surface heat flux `q` (W m⁻²).
pub type HeatFlux<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Thermal conductivity `k` (W m⁻¹ K⁻¹).
pub type ThermalConductivity<T = f64> = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Volumetric heat capacity `ρc` (J m⁻³ K⁻¹).
pub type VolumetricHeatCapacity<T = f64> = Quantity<Dim<N1, P1, N2, Z0, N1, Z0, Z0>, T>;

/// Solid material for the heating model. Values come from material data (`data/materials/`)
/// with sources; this type does not carry defaults. Terms: PH-25-009
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Solid {
    /// Thermal conductivity `k`.
    pub conductivity: ThermalConductivity,
    /// Volumetric heat capacity `ρc`.
    pub volumetric_heat_capacity: VolumetricHeatCapacity,
}

impl Solid {
    /// Thermal effusivity `e = √(k ρc)` (W s^(1/2) m⁻² K⁻¹). Terms: PH-25-009
    pub fn effusivity(&self) -> f64 {
        (self.conductivity.value() * self.volumetric_heat_capacity.value()).sqrt()
    }

    /// Thermal diffusivity `α = k/(ρc)` (m² s⁻¹). Terms: PH-25-009
    pub fn diffusivity(&self) -> f64 {
        self.conductivity.value() / self.volumetric_heat_capacity.value()
    }
}

/// Friction heat flux `q = µ p v` (eq. 1). Terms: PH-25-009
pub fn friction_heat_flux(
    friction_coefficient: Dimensionless,
    pressure: Pressure,
    slip_speed: Velocity,
) -> HeatFlux {
    HeatFlux::new(friction_coefficient.value() * pressure.value() * slip_speed.value())
}

/// Fraction of a constant interface heat flux that enters body 1 (eq. 2a): `e₁/(e₁ + e₂)`.
/// Terms: PH-25-009
pub fn partition_into_first(body1: Solid, body2: Solid) -> Dimensionless {
    let e1 = body1.effusivity();
    let e2 = body2.effusivity();
    Dimensionless::new(e1 / (e1 + e2))
}

/// Interface temperature rise under a constant flux `q` after time `t` (half-space,
/// both bodies heated): `ΔT = 2 q √(t/π) / (e₁ + e₂)`. Terms: PH-25-009
pub fn interface_temperature_rise(
    flux: HeatFlux,
    time: Time,
    body1: Solid,
    body2: Solid,
) -> Temperature {
    let e_sum = body1.effusivity() + body2.effusivity();
    let dt = 2.0 * flux.value() * (time.value() / std::f64::consts::PI).sqrt() / e_sum;
    Temperature::new(dt)
}
