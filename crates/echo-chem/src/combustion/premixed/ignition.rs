//! Constant-volume ignition delay of a one-step exothermic reaction (zero-dimensional).
//!
//! Model (fuel consumption neglected until the rise is reached, adiabatic, constant volume):
//!
//! ```text
//! dT/dt = ΔT_ad · A · exp(−T_a / T)
//! ```
//!
//! `A` is the pre-exponential rate (1/s), `T_a = E_a / R` the activation temperature (K), and
//! `ΔT_ad` the adiabatic temperature rise at full conversion (K). The ignition delay is the time
//! for the temperature to rise by a chosen amount `rise` above the initial temperature `T₀`.
//!
//! Semenov (thermal explosion) asymptote for `T_a ≫ T₀`, where the rise is confined to the
//! layer `T − T₀ ~ T₀²/T_a`:
//!
//! ```text
//! τ ≈ (T₀² / T_a) · exp(T_a / T₀) / (ΔT_ad · A)
//! ```
//!
//! With `ε = T₀ / T_a`, the exact quadrature of `∫ dT / k(T)` has the asymptotic series
//! `τ = τ_Semenov (1 + 2ε + 6ε² + 24ε³ + …)` (coefficients `(k+1)!`, from the expansion of the
//! exponential integral). The tests check the first three terms against the quadrature.
//!
//! Terms: PH-12-030

use echo_core::units::{Dim, Frequency, Quantity, Temperature, Time};
use typenum::consts::{N1, P1, Z0};

use super::PremixedError;

/// True when `v` is strictly greater than zero (false for NaN).
fn is_positive(v: f64) -> bool {
    matches!(v.partial_cmp(&0.0), Some(core::cmp::Ordering::Greater))
}

/// Rate of temperature change, K s⁻¹.
///
/// Terms: PH-12-030
pub type TemperatureRate<T = f64> = Quantity<Dim<Z0, Z0, N1, Z0, P1, Z0, Z0>, T>;

/// Constant-volume adiabatic heating by a one-step Arrhenius reaction.
///
/// Terms: PH-12-030
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantVolumeHeating {
    prefactor: Frequency,
    activation_temperature: Temperature,
    adiabatic_rise: Temperature,
}

impl ConstantVolumeHeating {
    /// Creates the model. All three inputs must be finite and positive.
    ///
    /// Terms: PH-12-030
    pub fn new(
        prefactor: Frequency,
        activation_temperature: Temperature,
        adiabatic_rise: Temperature,
    ) -> Result<Self, PremixedError> {
        let ok = |v: f64| v.is_finite() && v > 0.0;
        if !ok(prefactor.value()) {
            return Err(PremixedError::InvalidParameter(
                "prefactor must be positive",
            ));
        }
        if !ok(activation_temperature.value()) {
            return Err(PremixedError::InvalidParameter(
                "activation temperature must be positive",
            ));
        }
        if !ok(adiabatic_rise.value()) {
            return Err(PremixedError::InvalidParameter(
                "adiabatic rise must be positive",
            ));
        }
        Ok(Self {
            prefactor,
            activation_temperature,
            adiabatic_rise,
        })
    }

    /// Rate of temperature change `dT/dt = ΔT_ad A exp(−T_a / T)`.
    ///
    /// Terms: PH-12-030
    pub fn rate(&self, temperature: Temperature) -> TemperatureRate {
        let arrhenius = (-self.activation_temperature.value() / temperature.value()).exp();
        Quantity::new(self.adiabatic_rise.value() * self.prefactor.value() * arrhenius)
    }

    /// Semenov asymptote of the time to the thermal explosion from `t0`.
    ///
    /// Derivation: `τ = ∫_{T₀}^{T₀+rise} dT / k(T)` with `k = dT/dt`. For `T_a ≫ T₀` the integrand
    /// decays from `1/k(T₀)` with the length `T₀²/T_a`, so `τ ≈ (T₀²/T_a) / k(T₀)`.
    ///
    /// Terms: PH-12-030
    pub fn semenov_delay(&self, t0: Temperature) -> Time {
        let ta = self.activation_temperature.value();
        let t0v = t0.value();
        let delay = t0v * t0v / (ta * self.adiabatic_rise.value() * self.prefactor.value())
            * (ta / t0v).exp();
        Quantity::new(delay)
    }

    /// Time from `t0` to `t0 + rise`, by composite Simpson quadrature of `∫ dT / k(T)`.
    ///
    /// `intervals` must be even and at least 2. Returns `None` for an invalid interval count or a
    /// non-positive rise.
    ///
    /// Terms: PH-12-030
    pub fn delay_by_quadrature(
        &self,
        t0: Temperature,
        rise: Temperature,
        intervals: usize,
    ) -> Option<Time> {
        if intervals < 2 || intervals % 2 == 1 || !is_positive(rise.value()) {
            return None;
        }
        let a = t0.value();
        let h = rise.value() / intervals as f64;
        let inv = |t: f64| 1.0 / self.rate(Quantity::new(t)).value();
        let mut sum = inv(a) + inv(a + rise.value());
        for i in 1..intervals {
            let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
            sum += weight * inv(a + i as f64 * h);
        }
        Some(Quantity::new(sum * h / 3.0))
    }

    /// Time from `t0` to `t0 + rise` by integrating `dT/dt = k(T)` in time with RK4 steps
    /// chosen so that each step covers the fraction `eps` of the remaining rise.
    ///
    /// This is an independent method from [`Self::delay_by_quadrature`] (no change of variable).
    ///
    /// Terms: PH-12-030
    pub fn delay_by_time_march(
        &self,
        t0: Temperature,
        rise: Temperature,
        eps: f64,
    ) -> Option<Time> {
        if !(is_positive(eps) && eps < 1.0) || !is_positive(rise.value()) {
            return None;
        }
        let target = t0.value() + rise.value();
        let mut temp = t0.value();
        let mut time = 0.0_f64;
        let k = |t: f64| self.rate(Quantity::new(t)).value();
        // Stop when the rest of the rise is below 1e-10 of the requested rise: below that the
        // increment is lost to rounding in T, and the rest is added as a final Euler piece.
        let floor = 1e-10 * rise.value();
        loop {
            let remaining = target - temp;
            if remaining <= floor {
                time += remaining / k(temp);
                return Some(Quantity::new(time));
            }
            let dt = eps * remaining / k(temp);
            let k1 = k(temp);
            let k2 = k(temp + 0.5 * dt * k1);
            let k3 = k(temp + 0.5 * dt * k2);
            let k4 = k(temp + dt * k3);
            let step = dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
            if step >= remaining {
                // Crossing inside this step: linear interpolation of the time.
                time += dt * (remaining / step);
                return Some(Quantity::new(time));
            }
            temp += step;
            time += dt;
        }
    }
}
