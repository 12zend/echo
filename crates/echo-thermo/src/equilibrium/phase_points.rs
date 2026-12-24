//! Critical point of the van der Waals fluid and the triple point of water with
//! Clausius–Clapeyron phase boundaries.
//!
//! van der Waals equation (van der Waals 1873, book edition unverified):
//!
//! ```text
//! p = R T / (v - b) - a / v^2
//! T_c = 8 a / (27 R b),   p_c = a / (27 b^2),   v_c = 3 b
//! ```
//!
//! The critical point is found numerically as the maximum of the curve `T(v)` on which
//! `dp/dv = 0`; coexistence densities come from a Maxwell equal-area construction.
//! Mean-field exponents are fitted from the numerical coexistence curve and from the
//! isothermal compressibility.
//!
//! The triple point of water uses `T_tp = 273.16 K`, `p_tp = 611.657 Pa` (IAPWS),
//! specific latent heats of vaporisation and fusion, and the Clapeyron relation
//! `dp/dT = L / (T Delta v)`. Sublimation and vaporisation curves integrate the
//! Clausius–Clapeyron equation with an ideal vapour and constant latent heat.
//!
//! Terms: PH-06-021, PH-06-022

use echo_core::units::{Pressure, Temperature};

use super::{EquilibriumError, MolarVolume, finite, positive};
use crate::kinetic::GAS_CONSTANT;

/// van der Waals fluid parameters.
///
/// Terms: PH-06-021
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VanDerWaals {
    /// Cohesion parameter `a`, Pa m^6 mol^-2.
    pub a: f64,
    /// Excluded molar volume `b`, m^3 mol^-1.
    pub b: f64,
    /// Molar gas constant, J mol^-1 K^-1.
    pub gas_constant: f64,
}

/// Result of the numerical critical-point search.
///
/// Terms: PH-06-021
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CriticalPoint {
    /// Critical temperature, K.
    pub temperature: Temperature,
    /// Critical pressure, Pa.
    pub pressure: Pressure,
    /// Critical molar volume, m^3 mol^-1.
    pub molar_volume: MolarVolume,
}

/// Liquid–vapour coexistence state at a subcritical temperature.
///
/// Terms: PH-06-021
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coexistence {
    /// Saturated liquid molar volume, m^3 mol^-1.
    pub liquid: MolarVolume,
    /// Saturated vapour molar volume, m^3 mol^-1.
    pub vapour: MolarVolume,
    /// Saturation pressure, Pa.
    pub pressure: Pressure,
}

/// Mean-field critical exponents fitted from the van der Waals coexistence curve.
///
/// Terms: PH-06-021
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CriticalExponents {
    /// Order-parameter exponent `beta` (`rho_l - rho_g ~ (1 - T/T_c)^beta`).
    pub beta: f64,
    /// Susceptibility exponent `gamma` (`kappa_T(T_c) ~ (T/T_c - 1)^(-gamma)`).
    pub gamma: f64,
}

impl VanDerWaals {
    /// Water parameters from a textbook table: `a = 0.5537 Pa m^6 mol^-2`,
    /// `b = 3.049e-5 m^3 mol^-1` (values unverified; they reproduce the IAPWS critical point).
    ///
    /// Terms: PH-06-021
    pub fn water() -> Self {
        Self {
            a: 0.5537,
            b: 3.049e-5,
            gas_constant: GAS_CONSTANT,
        }
    }

    fn check(&self) -> Result<(), EquilibriumError> {
        positive(self.a, "van der Waals a")?;
        positive(self.b, "van der Waals b")?;
        positive(self.gas_constant, "gas constant")?;
        Ok(())
    }

    /// Pressure of the van der Waals fluid, Pa.
    ///
    /// Terms: PH-06-021
    pub fn pressure(
        &self,
        molar_volume: MolarVolume,
        temperature: Temperature,
    ) -> Result<Pressure, EquilibriumError> {
        self.check()?;
        let v = positive(molar_volume.value(), "molar volume")?;
        let t = positive(temperature.value(), "temperature")?;
        if v <= self.b {
            return Err(EquilibriumError::OutOfRange {
                quantity: "van der Waals molar volume",
                bound: "v > b",
            });
        }
        Ok(Pressure::new(
            self.gas_constant * t / (v - self.b) - self.a / (v * v),
        ))
    }

    /// Temperature curve on which `dp/dv = 0`: `T(v) = 2 a (v - b)^2 / (R v^3)`.
    fn spinodal_temperature(&self, v: f64) -> f64 {
        if v <= self.b {
            return 0.0;
        }
        2.0 * self.a * (v - self.b) * (v - self.b) / (self.gas_constant * v * v * v)
    }

    /// Critical point found numerically as the maximum of `T(v)` along `dp/dv = 0`.
    ///
    /// Terms: PH-06-021
    pub fn critical_point(&self) -> Result<CriticalPoint, EquilibriumError> {
        self.check()?;
        // Golden-section maximisation of T(v) on (b, 10 b).
        let gr = (5.0_f64.sqrt() - 1.0) / 2.0;
        let mut lo = self.b * 1.01;
        let mut hi = self.b * 10.0;
        let mut c = hi - gr * (hi - lo);
        let mut d = lo + gr * (hi - lo);
        for _ in 0..120 {
            if self.spinodal_temperature(c) < self.spinodal_temperature(d) {
                lo = c;
                c = d;
                d = lo + gr * (hi - lo);
            } else {
                hi = d;
                d = c;
                c = hi - gr * (hi - lo);
            }
        }
        let vc = 0.5 * (lo + hi);
        let tc = self.spinodal_temperature(vc);
        let pc = self.pressure(MolarVolume::new(vc), Temperature::new(tc))?;
        Ok(CriticalPoint {
            temperature: Temperature::new(tc),
            pressure: pc,
            molar_volume: MolarVolume::new(vc),
        })
    }

    fn bisect(
        mut lo: f64,
        mut hi: f64,
        f: impl Fn(f64) -> f64,
        quantity: &'static str,
    ) -> Result<f64, EquilibriumError> {
        let mut flo = f(lo);
        let fhi = f(hi);
        if !(flo.is_finite() && fhi.is_finite()) || flo * fhi > 0.0 {
            return Err(EquilibriumError::NoBracket { quantity });
        }
        for _ in 0..120 {
            let mid = 0.5 * (lo + hi);
            let fm = f(mid);
            if flo * fm <= 0.0 {
                hi = mid;
            } else {
                lo = mid;
                flo = fm;
            }
        }
        Ok(0.5 * (lo + hi))
    }

    /// Saturation pressure and coexisting volumes by Maxwell's equal-area construction.
    ///
    /// The returned values satisfy equal pressure and equal Helmholtz–Gibbs area
    /// `integral (p(v) - p_sat) dv = 0` between the two volumes.
    ///
    /// Terms: PH-06-021
    pub fn coexistence(&self, temperature: Temperature) -> Result<Coexistence, EquilibriumError> {
        self.check()?;
        let t = positive(temperature.value(), "temperature")?;
        let critical = self.critical_point()?;
        if t >= critical.temperature.value() {
            return Err(EquilibriumError::OutOfRange {
                quantity: "van der Waals coexistence temperature",
                bound: "T < T_c",
            });
        }
        let b = self.b;
        let tc_curve = |v: f64| self.spinodal_temperature(v) - t;
        let v_ls = Self::bisect(b * 1.000_001, 3.0 * b, tc_curve, "liquid spinodal")?;
        let v_gs = Self::bisect(3.0 * b, 1000.0 * b, tc_curve, "vapour spinodal")?;
        let p = |v: f64| self.gas_constant * t / (v - b) - self.a / (v * v);
        // v_ls is the local minimum (liquid spinodal) and v_gs the local maximum.
        let p_min = p(v_ls);
        let p_max = p(v_gs);
        if p_max <= p_min {
            return Err(EquilibriumError::NoBracket {
                quantity: "van der Waals spinodal pressures",
            });
        }
        let p_lower = p_min.max(p_max * 1e-9);
        let roots = |p_sat: f64| -> Result<(f64, f64), EquilibriumError> {
            let vl = Self::bisect(b * 1.000_001, v_ls, |v| p(v) - p_sat, "liquid root")?;
            let mut hi = v_gs.max(4.0 * self.gas_constant * t / p_sat);
            for _ in 0..80 {
                if p(hi) - p_sat < 0.0 {
                    break;
                }
                hi *= 2.0;
            }
            let vg = Self::bisect(v_gs, hi, |v| p(v) - p_sat, "vapour root")?;
            Ok((vl, vg))
        };
        let area = |p_sat: f64| -> Result<f64, EquilibriumError> {
            let (vl, vg) = roots(p_sat)?;
            let primitive = |v: f64| self.gas_constant * t * (v - b).ln() + self.a / v;
            Ok(primitive(vg) - primitive(vl) - p_sat * (vg - vl))
        };
        // Bracket the area root by scanning the pressure interval.
        const SCAN: usize = 48;
        let mut bracket = None;
        let mut prev_p = p_lower;
        let mut prev_a = area(prev_p)?;
        for i in 0..SCAN {
            let frac = (i + 1) as f64 / SCAN as f64;
            let p_here = p_lower + (p_max * (1.0 - 1e-9) - p_lower) * frac;
            let a_here = area(p_here)?;
            if prev_a * a_here <= 0.0 {
                bracket = Some((prev_p, p_here, prev_a, a_here));
                break;
            }
            prev_p = p_here;
            prev_a = a_here;
        }
        let (mut plo, mut phi, mut flo, _) = match bracket {
            Some(b) => b,
            None => {
                return Err(EquilibriumError::NoBracket {
                    quantity: "Maxwell equal-area pressure",
                });
            }
        };
        for _ in 0..120 {
            let pm = 0.5 * (plo + phi);
            let fm = area(pm)?;
            if flo * fm <= 0.0 {
                phi = pm;
            } else {
                plo = pm;
                flo = fm;
            }
        }
        let p_sat = 0.5 * (plo + phi);
        let (vl, vg) = roots(p_sat)?;
        Ok(Coexistence {
            liquid: MolarVolume::new(vl),
            vapour: MolarVolume::new(vg),
            pressure: Pressure::new(p_sat),
        })
    }

    /// Fits `beta` and `gamma` from numerical coexistence data.
    ///
    /// Terms: PH-06-021
    pub fn critical_exponents(&self) -> Result<CriticalExponents, EquilibriumError> {
        let critical = self.critical_point()?;
        let tc = critical.temperature.value();
        let mut x_beta = Vec::new();
        let mut y_beta = Vec::new();
        for tau in [0.01, 0.015, 0.02, 0.03] {
            let state = self.coexistence(Temperature::new(tc * (1.0 - tau)))?;
            let density_l: f64 = 1.0 / state.liquid.value();
            let density_g: f64 = 1.0 / state.vapour.value();
            x_beta.push(tau.ln());
            y_beta.push((density_l - density_g).ln());
        }
        let beta = least_squares_slope(&x_beta, &y_beta)?;
        let mut x_gamma = Vec::new();
        let mut y_gamma = Vec::new();
        let vc = critical.molar_volume.value();
        let h = vc * 1e-5;
        for tau in [0.005, 0.01, 0.02, 0.04, 0.08] {
            let t = tc * (1.0 + tau);
            let dpdv = (self
                .pressure(MolarVolume::new(vc + h), Temperature::new(t))?
                .value()
                - self
                    .pressure(MolarVolume::new(vc - h), Temperature::new(t))?
                    .value())
                / (2.0 * h);
            let kappa: f64 = -1.0 / (vc * dpdv);
            x_gamma.push(tau.ln());
            y_gamma.push(kappa.ln());
        }
        let gamma_signed = least_squares_slope(&x_gamma, &y_gamma)?;
        Ok(CriticalExponents {
            beta,
            gamma: gamma_signed.abs(),
        })
    }
}

fn least_squares_slope(x: &[f64], y: &[f64]) -> Result<f64, EquilibriumError> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(EquilibriumError::Invalid {
            quantity: "least-squares data",
        });
    }
    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (xi, yi) in x.iter().zip(y) {
        num += (xi - mean_x) * (yi - mean_y);
        den += (xi - mean_x) * (xi - mean_x);
    }
    finite(num / den, "least-squares slope")
}

/// Triple point of water and the Clausius–Clapeyron data of its three phases.
///
/// Terms: PH-06-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterTriplePoint {
    /// Triple-point temperature, K.
    pub temperature: Temperature,
    /// Triple-point pressure, Pa.
    pub pressure: Pressure,
    /// Specific latent heat of vaporisation, J kg^-1.
    pub latent_vaporization: f64,
    /// Specific latent heat of fusion, J kg^-1.
    pub latent_fusion: f64,
    /// Specific volume of liquid water at the triple point, m^3 kg^-1.
    pub volume_liquid: f64,
    /// Specific volume of ice Ih at the triple point, m^3 kg^-1.
    pub volume_solid: f64,
    /// Specific gas constant of water vapour, J kg^-1 K^-1.
    pub gas_constant_specific: f64,
}

impl WaterTriplePoint {
    /// Water at the IAPWS triple point: `T = 273.16 K`, `p = 611.657 Pa`,
    /// `L_v = 2500.9 kJ/kg`, `L_f = 333.55 kJ/kg`, densities 999.8 and 916.7 kg/m^3
    /// (IAPWS and textbook values, unverified). Scales multiply the reference temperature
    /// and pressure for counterfactual runs.
    ///
    /// Terms: PH-06-022
    pub fn water(temperature_scale: f64, pressure_scale: f64) -> Result<Self, EquilibriumError> {
        let ts = positive(temperature_scale, "triple-point temperature scale")?;
        let ps = positive(pressure_scale, "triple-point pressure scale")?;
        Ok(Self {
            temperature: Temperature::new(273.16 * ts),
            pressure: Pressure::new(611.657 * ps),
            latent_vaporization: 2.500_9e6,
            latent_fusion: 333.55e3,
            volume_liquid: 1.0e-3,
            volume_solid: 1.090_8e-3,
            gas_constant_specific: GAS_CONSTANT / 0.018_015_28,
        })
    }

    /// Specific latent heat of sublimation, J kg^-1 (`L_s = L_v + L_f`).
    ///
    /// Terms: PH-06-022
    pub fn latent_sublimation(&self) -> f64 {
        self.latent_vaporization + self.latent_fusion
    }

    /// Specific volume of saturated vapour at the triple point (ideal gas), m^3 kg^-1.
    ///
    /// Terms: PH-06-022
    pub fn volume_vapour(&self) -> f64 {
        self.gas_constant_specific * self.temperature.value() / self.pressure.value()
    }

    /// Sublimation pressure, Pa, from the integrated Clausius–Clapeyron equation
    /// `p = p_tp exp(-L_s / R_s (1/T - 1/T_tp))`. Valid near the triple point
    /// (`0.5 T_tp <= T <= 1.1 T_tp`).
    ///
    /// Terms: PH-06-022
    pub fn sublimation_pressure(&self, t: Temperature) -> Result<Pressure, EquilibriumError> {
        self.clapeyron_exp(t, self.latent_sublimation())
    }

    /// Vaporisation pressure, Pa, from the integrated Clausius–Clapeyron equation
    /// with constant `L_v`.
    ///
    /// Terms: PH-06-022
    pub fn vaporization_pressure(&self, t: Temperature) -> Result<Pressure, EquilibriumError> {
        self.clapeyron_exp(t, self.latent_vaporization)
    }

    fn clapeyron_exp(&self, t: Temperature, latent: f64) -> Result<Pressure, EquilibriumError> {
        let tt = self.temperature.value();
        let t_k = positive(t.value(), "temperature")?;
        if !(0.5 * tt..=1.1 * tt).contains(&t_k) {
            return Err(EquilibriumError::OutOfRange {
                quantity: "Clausius-Clapeyron temperature",
                bound: "0.5 T_tp <= T <= 1.1 T_tp",
            });
        }
        let exponent = -latent / self.gas_constant_specific * (1.0 / t_k - 1.0 / tt);
        Ok(Pressure::new(self.pressure.value() * exponent.exp()))
    }

    /// Melting pressure, Pa, from the linear Clapeyron integration near the triple point.
    ///
    /// Terms: PH-06-022
    pub fn melting_pressure(&self, t: Temperature) -> Result<Pressure, EquilibriumError> {
        let tt = self.temperature.value();
        let t_k = positive(t.value(), "temperature")?;
        if !(0.9 * tt..=1.1 * tt).contains(&t_k) {
            return Err(EquilibriumError::OutOfRange {
                quantity: "melting pressure temperature",
                bound: "0.9 T_tp <= T <= 1.1 T_tp",
            });
        }
        let slope = self.slopes_at_triple()?.2;
        Ok(Pressure::new(self.pressure.value() + slope * (t_k - tt)))
    }

    /// Clausius–Clapeyron slopes at the triple point `(vaporization, sublimation, fusion)`,
    /// Pa K^-1.
    ///
    /// Terms: PH-06-022
    pub fn slopes_at_triple(&self) -> Result<(f64, f64, f64), EquilibriumError> {
        let t = self.temperature.value();
        let v_vapour = self.volume_vapour();
        let dv_vap = v_vapour - self.volume_liquid;
        let dv_sub = v_vapour - self.volume_solid;
        let dv_fus = self.volume_liquid - self.volume_solid;
        let vap = finite(
            self.latent_vaporization / (t * dv_vap),
            "vaporization slope",
        )?;
        let sub = finite(
            self.latent_sublimation() / (t * dv_sub),
            "sublimation slope",
        )?;
        let fus = finite(self.latent_fusion / (t * dv_fus), "fusion slope")?;
        Ok((vap, sub, fus))
    }

    /// Gibbs phase rule degrees of freedom `F = C - P + 2` for a single component.
    ///
    /// Terms: PH-06-022
    pub fn phase_rule_freedom(components: i32, phases: i32) -> Result<i32, EquilibriumError> {
        if components < 1 || phases < 1 {
            return Err(EquilibriumError::OutOfRange {
                quantity: "phase-rule counts",
                bound: "components >= 1 and phases >= 1",
            });
        }
        Ok(components - phases + 2)
    }
}
