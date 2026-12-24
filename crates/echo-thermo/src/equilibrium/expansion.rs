//! Quasi-harmonic lattice modes, thermal expansion and contraction, and negative thermal expansion.
//!
//! The free energy of a solid is written as a static elastic term plus independent Einstein
//! oscillators whose frequencies soften with volume through the mode Grüneisen parameters
//! `gamma_i`:
//!
//! ```text
//! F(V, T) = 1/2 B V0 (V/V0 - 1)^2 + sum_i R [theta_i(V)/2 + T ln(1 - exp(-theta_i(V)/T))]
//! theta_i(V) = theta_i0 (V/V0)^(-gamma_i)
//! alpha_V(T) = 1 / (B V) sum_i gamma_i C_i(T)
//! ```
//!
//! A mode with negative `gamma_i` (rigid-unit modes of ZrW2O8) contributes negative thermal
//! expansion (Mary et al. 1996, Science 272, 90; Dove & Fang 2003, Rep. Prog. Phys. 66, 1077;
//! page-level values unverified).
//!
//! Terms: PH-06-006, PH-06-007, PH-06-055

use echo_core::units::{Dimensionless, Pressure, Temperature};

use super::{EquilibriumError, ExpansionCoefficient, MolarVolume, finite, positive};
use crate::kinetic::GAS_CONSTANT;

/// One Einstein oscillator with frequency temperature `theta` (K) and mode Grüneisen parameter.
///
/// Terms: PH-06-055
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EinsteinMode {
    /// `hbar omega / k_B` at the reference volume, in kelvin.
    pub theta_k: f64,
    /// Mode Grüneisen parameter `-d ln omega / d ln V` (dimensionless; negative for rigid-unit modes).
    pub gamma: f64,
}

/// A quasi-harmonic solid with a quadratic static compression energy and Einstein modes.
///
/// Terms: PH-06-006, PH-06-007, PH-06-055
#[derive(Debug, Clone, PartialEq)]
pub struct QuasiHarmonicSolid {
    /// Reference molar volume, m^3 mol^-1.
    pub molar_volume: f64,
    /// Bulk modulus at the reference state, Pa.
    pub bulk_modulus: f64,
    /// Vibrational modes and their Grüneisen parameters.
    pub modes: Vec<EinsteinMode>,
}

/// Steel: `alpha_L ≈ 1.2e-5 K^-1` at room temperature (CRC Handbook, edition unverified).
/// Three degenerate acoustic branches (`theta = 400 K`, `gamma = 1.9`) with `B = 160 GPa`
/// and `V_m = 7.1e-6 m^3/mol` reproduce the room-temperature linear coefficient.
///
/// Terms: PH-06-006, PH-06-007
pub fn steel() -> QuasiHarmonicSolid {
    QuasiHarmonicSolid {
        molar_volume: 7.1e-6,
        bulk_modulus: 160.0e9,
        modes: vec![
            EinsteinMode {
                theta_k: 400.0,
                gamma: 1.98,
            },
            EinsteinMode {
                theta_k: 400.0,
                gamma: 1.98,
            },
            EinsteinMode {
                theta_k: 400.0,
                gamma: 1.98,
            },
        ],
    }
}

/// ZrW2O8: negative thermal expansion, `alpha_L ≈ -9e-6 K^-1` near room temperature
/// (Mary et al. 1996, Science 272, 90; constants unverified). A single negative-`gamma`
/// rigid-unit mode (`theta = 150 K`, `gamma = -12.5`) dominates two positive stiff modes
/// (`theta = 500 K`, `gamma = 1.0`), with `B = 30 GPa` and `V_m = 1.10e-4 m^3/mol`.
///
/// Terms: PH-06-055
pub fn zrw2o8() -> QuasiHarmonicSolid {
    QuasiHarmonicSolid {
        molar_volume: 1.10e-4,
        bulk_modulus: 30.0e9,
        modes: vec![
            EinsteinMode {
                theta_k: 150.0,
                gamma: -12.5,
            },
            EinsteinMode {
                theta_k: 500.0,
                gamma: 1.0,
            },
            EinsteinMode {
                theta_k: 500.0,
                gamma: 1.0,
            },
        ],
    }
}

impl QuasiHarmonicSolid {
    /// Builds a solid from typed reference quantities.
    ///
    /// Terms: PH-06-006
    pub fn new(
        molar_volume: MolarVolume,
        bulk_modulus: Pressure,
        modes: Vec<EinsteinMode>,
    ) -> Result<Self, EquilibriumError> {
        positive(molar_volume.value(), "molar volume")?;
        positive(bulk_modulus.value(), "bulk modulus")?;
        for mode in &modes {
            positive(mode.theta_k, "mode temperature")?;
            finite(mode.gamma, "mode Grununeisen parameter")?;
        }
        Ok(Self {
            molar_volume: molar_volume.value(),
            bulk_modulus: bulk_modulus.value(),
            modes,
        })
    }

    /// Reference molar volume as a typed quantity.
    ///
    /// Terms: PH-06-006
    pub fn molar_volume_quantity(&self) -> MolarVolume {
        MolarVolume::new(self.molar_volume)
    }

    /// Reference bulk modulus as a typed quantity.
    ///
    /// Terms: PH-06-006
    pub fn bulk_modulus_quantity(&self) -> Pressure {
        Pressure::new(self.bulk_modulus)
    }

    /// Free energy per mole at volume `volume` (m^3/mol) and temperature `t`, J/mol.
    ///
    /// Terms: PH-06-006, PH-06-055
    pub fn molar_free_energy(&self, volume: f64, t: Temperature) -> Result<f64, EquilibriumError> {
        let temp = positive(t.value(), "temperature")?;
        let vol = positive(volume, "molar volume")?;
        let eta = vol / self.molar_volume;
        let static_energy = 0.5 * self.bulk_modulus * self.molar_volume * (eta - 1.0).powi(2);
        let mut modes = 0.0;
        for mode in &self.modes {
            let theta = mode.theta_k * eta.powf(-mode.gamma);
            let x = theta / temp;
            let ln_term = if x > 700.0 {
                0.0
            } else {
                (1.0 - (-x).exp()).ln()
            };
            modes += GAS_CONSTANT * (0.5 * theta + temp * ln_term);
        }
        Ok(static_energy + modes)
    }

    /// Volume that minimizes the free energy at temperature `t`, in m^3/mol.
    ///
    /// The stationary condition is solved by bisection on `V/V0` in `[0.5, 1.5]`.
    ///
    /// Terms: PH-06-006, PH-06-007, PH-06-055
    pub fn equilibrium_volume(&self, t: Temperature) -> Result<f64, EquilibriumError> {
        let temp = positive(t.value(), "temperature")?;
        let derivative = |eta: f64| -> f64 {
            let mut d = self.bulk_modulus * self.molar_volume * (eta - 1.0);
            for mode in &self.modes {
                let theta = mode.theta_k * eta.powf(-mode.gamma);
                let x = theta / temp;
                let occupation = if x > 700.0 { 0.0 } else { 1.0 / x.exp_m1() };
                // d/d eta of R(0.5 + occupation) wrt eta with dtheta/deta = -gamma theta / eta.
                d -= GAS_CONSTANT * mode.gamma * theta / eta * (0.5 + occupation);
            }
            d
        };
        let (mut lo, mut hi) = (0.5_f64, 1.5_f64);
        let fl = derivative(lo);
        let fh = derivative(hi);
        if !(fl <= 0.0 && fh >= 0.0) {
            return Err(EquilibriumError::NoBracket {
                quantity: "quasi-harmonic equilibrium volume",
            });
        }
        for _ in 0..120 {
            let mid = 0.5 * (lo + hi);
            if derivative(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(0.5 * (lo + hi) * self.molar_volume)
    }

    /// Second derivative of the molar free energy with respect to volume, J m^-6 mol^-1.
    ///
    /// Includes the curvature of the mode free energy, so the isothermal bulk modulus is
    /// `B_T = V F_VV`, not just the static reference value.
    fn free_energy_second_derivative(&self, volume: f64, temp: f64) -> f64 {
        let eta = volume / self.molar_volume;
        let mut value = self.bulk_modulus / self.molar_volume;
        for mode in &self.modes {
            let theta = mode.theta_k * eta.powf(-mode.gamma);
            let x = theta / temp;
            let occupation_deriv = if x > 700.0 {
                0.0
            } else {
                let y = (-x).exp();
                x * y / ((1.0 - y) * (1.0 - y))
            };
            let occupation = if x > 700.0 { 0.0 } else { 1.0 / x.exp_m1() };
            let g = 0.5 + occupation;
            let curvature = mode.gamma * GAS_CONSTANT * theta / (volume * volume)
                * ((mode.gamma + 1.0) * g - mode.gamma * occupation_deriv);
            value += curvature;
        }
        value
    }

    /// Volumetric thermal expansion coefficient from the Grüneisen relation, K^-1.
    ///
    /// `alpha_V = sum_i gamma_i C_i / (B_T V)` with the isothermal bulk modulus
    /// `B_T = V F_VV` and the heat capacity of each mode
    /// `C_i = R x^2 exp(x) / (exp(x) - 1)^2`, `x = theta_i / T`.
    ///
    /// Terms: PH-06-006, PH-06-007, PH-06-055
    pub fn volumetric_expansion(
        &self,
        t: Temperature,
    ) -> Result<ExpansionCoefficient, EquilibriumError> {
        let temp = positive(t.value(), "temperature")?;
        let volume = self.equilibrium_volume(t)?;
        let eta = volume / self.molar_volume;
        let mut sum = 0.0;
        for mode in &self.modes {
            let theta = mode.theta_k * eta.powf(-mode.gamma);
            let c = mode_heat_capacity(theta, temp);
            sum += mode.gamma * c;
        }
        let f_vv = self.free_energy_second_derivative(volume, temp);
        Ok(ExpansionCoefficient::new(sum / (volume * volume * f_vv)))
    }

    /// Linear thermal expansion coefficient of an isotropic solid, `alpha_V / 3`, K^-1.
    ///
    /// Terms: PH-06-006, PH-06-007, PH-06-055
    pub fn linear_expansion(
        &self,
        t: Temperature,
    ) -> Result<ExpansionCoefficient, EquilibriumError> {
        let v = self.volumetric_expansion(t)?.value();
        Ok(ExpansionCoefficient::new(v / 3.0))
    }

    /// Linear strain `L(T)/L(T_ref) - 1` from the quasi-harmonic equilibrium volumes.
    ///
    /// Terms: PH-06-006, PH-06-007, PH-06-055
    pub fn linear_strain(
        &self,
        reference: Temperature,
        t: Temperature,
    ) -> Result<Dimensionless, EquilibriumError> {
        let v0 = self.equilibrium_volume(reference)?;
        let v1 = self.equilibrium_volume(t)?;
        Ok(Dimensionless::new((v1 / v0).cbrt() - 1.0))
    }
}

/// Heat capacity of one Einstein mode at temperature `temp` (K), J mol^-1 K^-1.
///
/// Terms: PH-06-006, PH-06-055
pub fn mode_heat_capacity(theta_k: f64, temp: f64) -> f64 {
    let x = theta_k / temp;
    if x > 700.0 {
        return 0.0;
    }
    let em = (-x).exp();
    let denom = (1.0 - em) * (1.0 - em);
    GAS_CONSTANT * x * x * em / denom
}
