//! Calorically perfect ideal-gas model and isentropic state relations.
//!
//! Terms: PH-05-012, PH-05-014, PH-05-015, PH-05-016

use echo_core::units::{Density, Dimensionless, Pressure, Temperature, Velocity};

use super::{
    CompressibleError, SpecificEnergy, SpecificEntropy, SpecificGasConstant, require_positive,
};

/// Ideal gas with constant ratio of specific heats and specific gas constant.
///
/// `p = rho R_s T`, `e = c_v T = p / ((gamma - 1) rho)`, `a = sqrt(gamma R_s T)`.
/// The material constants are passed by the caller; no built-in air defaults are
/// applied. (Air at room temperature, gamma = 1.4 and R_s = 287.05 J kg^-1 K^-1,
/// is quoted from the phenomenon cards; the source editions are unverified.)
///
/// Terms: PH-05-012, PH-05-014, PH-05-015, PH-05-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdealGas {
    pub(crate) gamma: f64,
    pub(crate) rs: f64,
}

impl IdealGas {
    /// Creates an ideal gas from its ratio of specific heats and gas constant.
    ///
    /// Requires `gamma > 1` and `R_s > 0`.
    ///
    /// Terms: PH-05-012
    pub fn new(
        gamma: Dimensionless,
        gas_constant: SpecificGasConstant,
    ) -> Result<Self, CompressibleError> {
        let g = gamma.value();
        if !g.is_finite() || g <= 1.0 {
            return Err(CompressibleError::InvalidInput {
                quantity: "gamma",
                reason: "ratio of specific heats must be finite and > 1",
            });
        }
        let rs = require_positive(gas_constant.value(), "specific gas constant")?;
        Ok(Self { gamma: g, rs })
    }

    /// Ratio of specific heats, gamma.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn gamma(&self) -> Dimensionless {
        Dimensionless::new(self.gamma)
    }

    /// Specific gas constant `R_s`, J kg^-1 K^-1.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn specific_gas_constant(&self) -> SpecificGasConstant {
        SpecificGasConstant::new(self.rs)
    }

    /// Specific heat at constant volume `c_v = R_s / (gamma - 1)`.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn specific_heat_cv(&self) -> SpecificGasConstant {
        SpecificGasConstant::new(self.rs / (self.gamma - 1.0))
    }

    /// Specific heat at constant pressure `c_p = gamma R_s / (gamma - 1)`.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn specific_heat_cp(&self) -> SpecificGasConstant {
        SpecificGasConstant::new(self.gamma * self.rs / (self.gamma - 1.0))
    }

    /// Pressure from density and temperature, `p = rho R_s T`.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn pressure(&self, density: Density, temperature: Temperature) -> Pressure {
        Pressure::new(density.value() * self.rs * temperature.value())
    }

    /// Temperature from density and pressure, `T = p / (rho R_s)`.
    ///
    /// Terms: PH-05-012
    pub fn temperature(
        &self,
        density: Density,
        pressure: Pressure,
    ) -> Result<Temperature, CompressibleError> {
        let rho = require_positive(density.value(), "density")?;
        let p = require_positive(pressure.value(), "pressure")?;
        Ok(Temperature::new(p / (rho * self.rs)))
    }

    /// Sound speed from density and pressure, `a = sqrt(gamma p / rho)`.
    ///
    /// Terms: PH-05-012, PH-05-014
    pub fn sound_speed(
        &self,
        density: Density,
        pressure: Pressure,
    ) -> Result<Velocity, CompressibleError> {
        let rho = require_positive(density.value(), "density")?;
        let p = require_positive(pressure.value(), "pressure")?;
        Ok(Velocity::new((self.gamma * p / rho).sqrt()))
    }

    /// Sound speed from temperature, `a = sqrt(gamma R_s T)`.
    ///
    /// Terms: PH-05-012, PH-05-014
    pub fn sound_speed_from_temperature(
        &self,
        temperature: Temperature,
    ) -> Result<Velocity, CompressibleError> {
        let t = require_positive(temperature.value(), "temperature")?;
        Ok(Velocity::new((self.gamma * self.rs * t).sqrt()))
    }

    /// Mach number from speed and sound speed.
    ///
    /// Terms: PH-05-014
    pub fn mach_number(
        &self,
        velocity: Velocity,
        sound_speed: Velocity,
    ) -> Result<Dimensionless, CompressibleError> {
        let a = require_positive(sound_speed.value(), "sound speed")?;
        Ok(Dimensionless::new(velocity.value() / a))
    }

    /// Specific internal energy `e = c_v T = p / ((gamma - 1) rho)`.
    ///
    /// Terms: PH-05-012
    pub fn specific_internal_energy(
        &self,
        density: Density,
        pressure: Pressure,
    ) -> Result<SpecificEnergy, CompressibleError> {
        let rho = require_positive(density.value(), "density")?;
        let p = require_positive(pressure.value(), "pressure")?;
        Ok(SpecificEnergy::new(p / ((self.gamma - 1.0) * rho)))
    }

    /// Specific enthalpy `h = e + p/rho = gamma p / ((gamma - 1) rho)`.
    ///
    /// Terms: PH-05-012
    pub fn specific_enthalpy(
        &self,
        density: Density,
        pressure: Pressure,
    ) -> Result<SpecificEnergy, CompressibleError> {
        let rho = require_positive(density.value(), "density")?;
        let p = require_positive(pressure.value(), "pressure")?;
        Ok(SpecificEnergy::new(
            self.gamma * p / ((self.gamma - 1.0) * rho),
        ))
    }

    /// Specific entropy `s = c_v ln(p / rho^gamma)` (integration constant fixed
    /// to zero at p = 1 Pa, rho = 1 kg m^-3; only differences are meaningful).
    ///
    /// Terms: PH-05-012, PH-05-015
    pub fn specific_entropy(
        &self,
        density: Density,
        pressure: Pressure,
    ) -> Result<SpecificEntropy, CompressibleError> {
        let rho = require_positive(density.value(), "density")?;
        let p = require_positive(pressure.value(), "pressure")?;
        let cv = self.rs / (self.gamma - 1.0);
        Ok(SpecificEntropy::new(cv * (p.ln() - self.gamma * rho.ln())))
    }

    /// Entropy change from state 1 to state 2:
    /// `Delta s = c_v ln[(p2/p1) / (rho2/rho1)^gamma]`.
    ///
    /// Terms: PH-05-015
    pub fn entropy_increase(
        &self,
        density_1: Density,
        pressure_1: Pressure,
        density_2: Density,
        pressure_2: Pressure,
    ) -> Result<SpecificEntropy, CompressibleError> {
        let rho1 = require_positive(density_1.value(), "upstream density")?;
        let p1 = require_positive(pressure_1.value(), "upstream pressure")?;
        let rho2 = require_positive(density_2.value(), "downstream density")?;
        let p2 = require_positive(pressure_2.value(), "downstream pressure")?;
        let cv = self.rs / (self.gamma - 1.0);
        let ratio = (p2 / p1) / (rho2 / rho1).powf(self.gamma);
        Ok(SpecificEntropy::new(cv * ratio.ln()))
    }

    /// Stagnation-to-static temperature ratio `T0/T = 1 + (gamma-1)/2 M^2`.
    ///
    /// Terms: PH-05-012, PH-05-014
    pub fn temperature_stagnation_ratio(
        &self,
        mach: Dimensionless,
    ) -> Result<Dimensionless, CompressibleError> {
        let m = mach.value();
        if !m.is_finite() || m < 0.0 {
            return Err(CompressibleError::InvalidInput {
                quantity: "Mach number",
                reason: "must be finite and >= 0",
            });
        }
        Ok(Dimensionless::new(1.0 + 0.5 * (self.gamma - 1.0) * m * m))
    }

    /// Stagnation-to-static pressure ratio
    /// `p0/p = (1 + (gamma-1)/2 M^2)^(gamma/(gamma-1))`.
    ///
    /// Terms: PH-05-012, PH-05-014
    pub fn pressure_stagnation_ratio(
        &self,
        mach: Dimensionless,
    ) -> Result<Dimensionless, CompressibleError> {
        let tr = self.temperature_stagnation_ratio(mach)?.value();
        Ok(Dimensionless::new(tr.powf(self.gamma / (self.gamma - 1.0))))
    }

    /// Stagnation-to-static density ratio
    /// `rho0/rho = (1 + (gamma-1)/2 M^2)^(1/(gamma-1))`.
    ///
    /// Terms: PH-05-012, PH-05-014
    pub fn density_stagnation_ratio(
        &self,
        mach: Dimensionless,
    ) -> Result<Dimensionless, CompressibleError> {
        let tr = self.temperature_stagnation_ratio(mach)?.value();
        Ok(Dimensionless::new(tr.powf(1.0 / (self.gamma - 1.0))))
    }

    /// Isentropic pressure ratio between two Mach numbers:
    /// `p2/p1 = [(1 + (gamma-1)/2 M1^2)/(1 + (gamma-1)/2 M2^2)]^(gamma/(gamma-1))`.
    ///
    /// Terms: PH-05-012, PH-05-016
    pub fn isentropic_pressure_ratio(
        &self,
        mach_1: Dimensionless,
        mach_2: Dimensionless,
    ) -> Result<Dimensionless, CompressibleError> {
        let t1 = self.temperature_stagnation_ratio(mach_1)?.value();
        let t2 = self.temperature_stagnation_ratio(mach_2)?.value();
        Ok(Dimensionless::new(
            (t1 / t2).powf(self.gamma / (self.gamma - 1.0)),
        ))
    }

    /// Isentropic temperature ratio between two Mach numbers.
    ///
    /// Terms: PH-05-012, PH-05-016
    pub fn isentropic_temperature_ratio(
        &self,
        mach_1: Dimensionless,
        mach_2: Dimensionless,
    ) -> Result<Dimensionless, CompressibleError> {
        let t1 = self.temperature_stagnation_ratio(mach_1)?.value();
        let t2 = self.temperature_stagnation_ratio(mach_2)?.value();
        Ok(Dimensionless::new(t1 / t2))
    }

    /// Isentropic density ratio between two Mach numbers.
    ///
    /// Terms: PH-05-012, PH-05-016
    pub fn isentropic_density_ratio(
        &self,
        mach_1: Dimensionless,
        mach_2: Dimensionless,
    ) -> Result<Dimensionless, CompressibleError> {
        let t1 = self.temperature_stagnation_ratio(mach_1)?.value();
        let t2 = self.temperature_stagnation_ratio(mach_2)?.value();
        Ok(Dimensionless::new((t1 / t2).powf(1.0 / (self.gamma - 1.0))))
    }

    /// Static temperature from stagnation temperature and Mach number (isentropic).
    ///
    /// Terms: PH-05-012, PH-05-016
    pub fn static_temperature(
        &self,
        stagnation_temperature: Temperature,
        mach: Dimensionless,
    ) -> Result<Temperature, CompressibleError> {
        let t0 = require_positive(stagnation_temperature.value(), "stagnation temperature")?;
        let ratio = self.temperature_stagnation_ratio(mach)?.value();
        Ok(Temperature::new(t0 / ratio))
    }

    /// Static pressure from stagnation pressure and Mach number (isentropic).
    ///
    /// Terms: PH-05-012, PH-05-016
    pub fn static_pressure(
        &self,
        stagnation_pressure: Pressure,
        mach: Dimensionless,
    ) -> Result<Pressure, CompressibleError> {
        let p0 = require_positive(stagnation_pressure.value(), "stagnation pressure")?;
        let ratio = self.pressure_stagnation_ratio(mach)?.value();
        Ok(Pressure::new(p0 / ratio))
    }

    // ---- Internal f64 kernels ----

    #[inline]
    pub(crate) fn sound_speed_raw(&self, density: f64, pressure: f64) -> f64 {
        (self.gamma * pressure / density).sqrt()
    }

    #[inline]
    pub(crate) fn total_energy_density_1d(&self, rho: f64, u: f64, p: f64) -> f64 {
        p / (self.gamma - 1.0) + 0.5 * rho * u * u
    }

    #[inline]
    pub(crate) fn total_energy_density_2d(&self, rho: f64, u: f64, v: f64, p: f64) -> f64 {
        p / (self.gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    }

    #[inline]
    pub(crate) fn pressure_from_conserved_1d(&self, q: &[f64; 3]) -> f64 {
        let kinetic = 0.5 * q[1] * q[1] / q[0];
        (self.gamma - 1.0) * (q[2] - kinetic)
    }

    #[inline]
    pub(crate) fn pressure_from_conserved_2d(&self, q: &[f64; 4]) -> f64 {
        let kinetic = 0.5 * (q[1] * q[1] + q[2] * q[2]) / q[0];
        (self.gamma - 1.0) * (q[3] - kinetic)
    }

    #[inline]
    pub(crate) fn primitive_from_conserved_1d(&self, q: &[f64; 3]) -> Option<[f64; 3]> {
        if q[0] <= 0.0 || !q[0].is_finite() {
            return None;
        }
        let rho = q[0];
        let u = q[1] / rho;
        let p = self.pressure_from_conserved_1d(q);
        if p <= 0.0 || !p.is_finite() {
            return None;
        }
        Some([rho, u, p])
    }

    #[inline]
    pub(crate) fn primitive_from_conserved_2d(&self, q: &[f64; 4]) -> Option<[f64; 4]> {
        if q[0] <= 0.0 || !q[0].is_finite() {
            return None;
        }
        let rho = q[0];
        let u = q[1] / rho;
        let v = q[2] / rho;
        let p = self.pressure_from_conserved_2d(q);
        if p <= 0.0 || !p.is_finite() {
            return None;
        }
        Some([rho, u, v, p])
    }
}
