//! Hall effect and the single-carrier Drude model in a magnetic field.
//!
//! Single-carrier Drude results (Ashcroft & Mermin, *Solid State Physics*, 1976;
//! table numbers unverified):
//! `R_H = 1/(n q)`, `V_H = R_H I B / t` (thickness `t` parallel to `B`).
//! The conductivity tensor with `B` along `z`, `beta = omega_c tau = q B tau / m`:
//! `sigma_xx = sigma_0/(1+beta^2)`, `sigma_xy = sigma_0 beta/(1+beta^2)`,
//! `sigma_0 = n q^2 tau / m`. Inverting gives `rho_xx = 1/sigma_0` independent of
//! `B` (zero magnetoresistance in the single-carrier model) and `rho_yx = R_H B`.
//!
//! Terms: PH-07-039

use echo_core::units::{ElectricCharge, ElectricCurrent, Length, Mass, Time};

use crate::plasma::NumberDensity;

use super::positive;
use super::{
    ElectricalConductivity, ElectricalResistivity, HallCoefficient, MagneticFluxDensity,
    MagnetismError, Voltage,
};

/// Hall coefficient `R_H = 1/(n q)`, m^3 C^-1.
///
/// Negative for electrons (`q < 0`), positive for holes.
///
/// Terms: PH-07-039
pub fn hall_coefficient(
    n: NumberDensity,
    q: ElectricCharge,
) -> Result<HallCoefficient, MagnetismError> {
    if !positive(n.value()) || !n.value().is_finite() {
        return Err(MagnetismError::InvalidParameter("n"));
    }
    if q.value() == 0.0 || !q.value().is_finite() {
        return Err(MagnetismError::InvalidParameter("q"));
    }
    Ok(HallCoefficient::new(1.0 / (n.value() * q.value())))
}

/// Hall voltage magnitude `|R_H| I B / t`, V.
///
/// `thickness` is the sample dimension parallel to `B`; `field` is the flux density
/// perpendicular to the current. The absolute value is returned because the sign
/// convention of the voltage direction is set by the right-handed `I x B` frame.
///
/// Terms: PH-07-039
pub fn hall_voltage(
    current: ElectricCurrent,
    field: MagneticFluxDensity,
    thickness: Length,
    n: NumberDensity,
    q: ElectricCharge,
) -> Result<Voltage, MagnetismError> {
    if !positive(thickness.value()) || !thickness.value().is_finite() {
        return Err(MagnetismError::InvalidParameter("thickness"));
    }
    let rh = hall_coefficient(n, q)?.value().abs();
    Ok(Voltage::new(
        rh * current.value().abs() * field.value().abs() / thickness.value(),
    ))
}

/// Drude single-carrier conductor.
///
/// Terms: PH-07-039
#[derive(Debug, Clone, Copy)]
pub struct DrudeModel {
    n: NumberDensity,
    q: ElectricCharge,
    tau: Time,
    mass: Mass,
}

impl DrudeModel {
    /// Validates `n > 0`, `q != 0`, `tau > 0`, `mass > 0`.
    ///
    /// Terms: PH-07-039
    pub fn new(
        n: NumberDensity,
        q: ElectricCharge,
        tau: Time,
        mass: Mass,
    ) -> Result<Self, MagnetismError> {
        if !positive(n.value()) || !positive(tau.value()) || !positive(mass.value()) {
            return Err(MagnetismError::InvalidParameter("n, tau or mass"));
        }
        if q.value() == 0.0 {
            return Err(MagnetismError::InvalidParameter("q"));
        }
        Ok(Self { n, q, tau, mass })
    }

    /// Zero-field conductivity `sigma_0 = n q^2 tau / m`, S m^-1.
    ///
    /// Terms: PH-07-039
    pub fn zero_field_conductivity(&self) -> ElectricalConductivity {
        ElectricalConductivity::new(
            self.n.value() * self.q.value() * self.q.value() * self.tau.value() / self.mass.value(),
        )
    }

    fn beta(&self, field: MagneticFluxDensity) -> f64 {
        self.q.value() * field.value() * self.tau.value() / self.mass.value()
    }

    /// Conductivity tensor `J = sigma E` in the `(x, y)` plane with `B` along `z`,
    /// S m^-1. Returned as `[[sigma_xx, sigma_xy], [sigma_yx, sigma_yy]]`.
    ///
    /// Terms: PH-07-039
    pub fn conductivity_tensor(
        &self,
        field: MagneticFluxDensity,
    ) -> [[ElectricalConductivity; 2]; 2] {
        let s0 = self.zero_field_conductivity().value();
        let beta = self.beta(field);
        let d = 1.0 + beta * beta;
        let xx = ElectricalConductivity::new(s0 / d);
        let xy = ElectricalConductivity::new(s0 * beta / d);
        let yx = ElectricalConductivity::new(-s0 * beta / d);
        [[xx, xy], [yx, xx]]
    }

    /// Resistivity tensor `E = rho J` in the `(x, y)` plane with `B` along `z`,
    /// ohm m. Returned as `[[rho_xx, rho_xy], [rho_yx, rho_yy]]`.
    ///
    /// Terms: PH-07-039
    pub fn resistivity_tensor(
        &self,
        field: MagneticFluxDensity,
    ) -> [[ElectricalResistivity; 2]; 2] {
        let s0 = self.zero_field_conductivity().value();
        let beta = self.beta(field);
        let rho = 1.0 / s0;
        let xx = ElectricalResistivity::new(rho);
        let off = ElectricalResistivity::new(-beta * rho);
        // Inverse of [[A, B], [-B, A]] is [[A, -B], [B, A]] / (A^2 + B^2).
        [[xx, off], [ElectricalResistivity::new(-off.value()), xx]]
    }
}
