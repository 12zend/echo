//! Self-discharge: a first-order parasitic loss with an Arrhenius rate (PH-24-011 T0/T1).
//!
//! `dq/dt = −k(T) q`, with `k(T) = k_ref exp[−(E_a/R)(1/T − 1/T_ref)]` (card equation (26)).
//! The parasitic current is `I_sd = k q` (a loss with no external current). It is
//! reversible loss of charge and is distinct from irreversible ageing (PH-24-006).
//!
//! Terms: PH-24-011

use echo_core::units::{ElectricCharge, ElectricCurrent, Frequency, Temperature, Time};

use super::constants::GAS_CONSTANT;
use super::units::MolarEnergy;
use super::{ElectrochemError, ElectrochemResult};

/// First-order self-discharge with an Arrhenius temperature dependence.
///
/// Terms: PH-24-011
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelfDischarge {
    k_ref: f64,
    t_ref: f64,
    e_a: f64,
}

impl SelfDischarge {
    /// Creates the model from the self-discharge time constant `τ_sd` at the reference
    /// temperature and the activation energy `E_a` (J mol⁻¹). `E_a` may be zero.
    ///
    /// Terms: PH-24-011
    pub fn new(tau_ref: Time, t_ref: Temperature, e_a: MolarEnergy) -> ElectrochemResult<Self> {
        if !(tau_ref.value() > 0.0 && tau_ref.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput("time constant must be > 0"));
        }
        if !(t_ref.value() > 0.0 && t_ref.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput(
                "reference temperature must be > 0 K",
            ));
        }
        if !e_a.value().is_finite() {
            return Err(ElectrochemError::InvalidInput(
                "activation energy must be finite",
            ));
        }
        Ok(Self {
            k_ref: 1.0 / tau_ref.value(),
            t_ref: t_ref.value(),
            e_a: e_a.value(),
        })
    }

    /// Rate constant `k(T)` at temperature `T`.
    ///
    /// Terms: PH-24-011
    #[must_use]
    pub fn rate(&self, t: Temperature) -> Frequency {
        let arrhenius = -(self.e_a / GAS_CONSTANT.value()) * (1.0 / t.value() - 1.0 / self.t_ref);
        Frequency::new(self.k_ref * arrhenius.exp())
    }

    /// Remaining charge after `duration` at constant temperature, `q₀ exp(−k t)`.
    ///
    /// Terms: PH-24-011
    #[must_use]
    pub fn charge_after(
        &self,
        q0: ElectricCharge,
        t: Temperature,
        duration: Time,
    ) -> ElectricCharge {
        let k = self.rate(t).value();
        ElectricCharge::new(q0.value() * (-k * duration.value()).exp())
    }

    /// Parasitic current `I_sd = k q` for the remaining charge `q` at temperature `T`.
    ///
    /// Terms: PH-24-011
    #[must_use]
    pub fn parasitic_current(&self, q: ElectricCharge, t: Temperature) -> ElectricCurrent {
        ElectricCurrent::new(self.rate(t).value() * q.value())
    }

    /// One explicit Euler step of `dq/dt = −k q` at constant temperature, for checking the
    /// analytic exponential against a numerical integrator.
    ///
    /// Terms: PH-24-011
    #[must_use]
    pub fn euler_step(&self, q: ElectricCharge, t: Temperature, dt: Time) -> ElectricCharge {
        let k = self.rate(t).value();
        ElectricCharge::new(q.value() * (1.0 - k * dt.value()))
    }
}
