//! First-order Arrhenius reactions for protein denaturation, browning and charring.
//!
//! The reaction degree `X` (0 to 1, dimensionless) obeys `dX/dt = k(T) (1 - X)` with
//! `k(T) = A exp(-Ea / (R T))`. Within a step at constant temperature the solution is exact:
//! `1 - X(t + dt) = (1 - X(t)) exp(-k dt)`. A temperature that changes during a step is
//! handled by evaluating `k` at the step midpoint, which gives a second-order global error.
//!
//! Material values are arguments. Denaturation uses the onset `T_m`, Maillard browning the
//! onset `T_mb` (the caller must gate it on a dry surface), caramelization the melting point,
//! and charring the threshold `T_char`. The two-stage (Lumry-Eyring, Hodge) models are not
//! implemented here.
//!
//! Terms: PH-27-001, PH-27-004, PH-27-005, PH-27-007

use echo_core::units::{Dim, Dimensionless, Frequency, Quantity, Temperature, Time};
use typenum::consts::{N1, N2, P1, P2, Z0};

use super::{CookingError, GAS_CONSTANT, positive};

/// Molar activation energy, J mol^-1 (energy per amount of substance).
///
/// Terms: PH-27-004
pub type MolarEnergy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, N1, Z0>, T>;

/// Arrhenius rate law `k(T) = A exp(-Ea / (R T))`.
///
/// Terms: PH-27-004
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Arrhenius {
    pre_exponential_per_s: f64,
    activation_j_per_mol: f64,
}

impl Arrhenius {
    /// Builds a rate law from the pre-exponential factor `A` and the activation energy `Ea`.
    ///
    /// `A` must be positive. `Ea` must be finite and non-negative.
    ///
    /// Terms: PH-27-004
    pub fn new(
        pre_exponential: Frequency,
        activation_energy: MolarEnergy,
    ) -> Result<Self, CookingError> {
        let a = positive("pre_exponential", pre_exponential.value())?;
        let ea = activation_energy.value();
        if !(ea.is_finite() && ea >= 0.0) {
            return Err(CookingError::InvalidParameter {
                name: "activation_energy",
                value: ea,
            });
        }
        Ok(Self {
            pre_exponential_per_s: a,
            activation_j_per_mol: ea,
        })
    }

    /// Rate constant at temperature `T`.
    ///
    /// Terms: PH-27-004
    #[must_use]
    pub fn rate(&self, temperature: Temperature) -> Frequency {
        let t = temperature.value();
        Frequency::new(
            self.pre_exponential_per_s * (-self.activation_j_per_mol / (GAS_CONSTANT * t)).exp(),
        )
    }
}

/// A first-order thermal reaction with an optional onset temperature.
///
/// Below the onset the rate is zero. The onset is the material datum that the caller supplies
/// (`T_m`, `T_mb`, the melting point or `T_char`, depending on the process).
///
/// Terms: PH-27-001, PH-27-004, PH-27-005, PH-27-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FirstOrderReaction {
    kinetics: Arrhenius,
    onset: Option<Temperature>,
}

impl FirstOrderReaction {
    /// Creates a reaction. `onset = None` means the reaction is allowed at any temperature.
    ///
    /// Terms: PH-27-001, PH-27-004, PH-27-005, PH-27-007
    #[must_use]
    pub fn new(kinetics: Arrhenius, onset: Option<Temperature>) -> Self {
        Self { kinetics, onset }
    }

    /// Rate constant `k(T)`, zero below the onset.
    ///
    /// Terms: PH-27-001
    #[must_use]
    pub fn rate(&self, temperature: Temperature) -> Frequency {
        match self.onset {
            Some(t_on) if temperature.value() < t_on.value() => Frequency::new(0.0),
            _ => self.kinetics.rate(temperature),
        }
    }

    /// Advances the degree `X` over `dt` at constant temperature (exact for that step).
    ///
    /// Terms: PH-27-001, PH-27-004
    pub fn advance(
        &self,
        degree: Dimensionless,
        temperature: Temperature,
        dt: Time,
    ) -> Result<Dimensionless, CookingError> {
        let x = check_degree(degree.value())?;
        let dt_s = check_time(dt.value())?;
        let k = self.rate(temperature).value();
        Ok(Dimensionless::new(1.0 - (1.0 - x) * (-k * dt_s).exp()))
    }

    /// Integrates the degree over `duration` in `steps` equal steps, with the temperature
    /// given as a function of time.
    ///
    /// Each step is exact for a constant `k` equal to the midpoint value.
    ///
    /// Terms: PH-27-001, PH-27-004, PH-27-005, PH-27-007
    pub fn integrate<F>(
        &self,
        degree0: Dimensionless,
        duration: Time,
        steps: usize,
        mut temperature_at: F,
    ) -> Result<Dimensionless, CookingError>
    where
        F: FnMut(Time) -> Temperature,
    {
        let mut x = check_degree(degree0.value())?;
        let total = check_time(duration.value())?;
        if steps == 0 {
            return Err(CookingError::InvalidParameter {
                name: "steps",
                value: 0.0,
            });
        }
        let dt = total / steps as f64;
        for n in 0..steps {
            let t_mid = (n as f64 + 0.5) * dt;
            let k = self.rate(temperature_at(Time::new(t_mid))).value();
            x = 1.0 - (1.0 - x) * (-k * dt).exp();
        }
        Ok(Dimensionless::new(x))
    }
}

fn check_degree(x: f64) -> Result<f64, CookingError> {
    if x.is_finite() && (0.0..=1.0).contains(&x) {
        Ok(x)
    } else {
        Err(CookingError::InvalidParameter {
            name: "degree",
            value: x,
        })
    }
}

fn check_time(t: f64) -> Result<f64, CookingError> {
    if t.is_finite() && t >= 0.0 {
        Ok(t)
    } else {
        Err(CookingError::InvalidParameter {
            name: "time",
            value: t,
        })
    }
}
