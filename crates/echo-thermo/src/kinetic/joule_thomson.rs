//! Joule-Thomson effect for a van der Waals gas (PH-06-042).
//!
//! The van der Waals equation of state for one mole is
//!
//! ```text
//! p = R T / (V_m - b) - a / V_m^2
//! ```
//!
//! (van der Waals 1873). The molar internal energy with constant `C_v` is
//! `U_m = C_v T - a / V_m`, and the molar enthalpy is `H_m = U_m + p V_m`.
//! The Joule-Thomson coefficient is
//!
//! ```text
//! mu_JT = (1 / C_p) [ T (dV_m/dT)_p - V_m ].
//! ```
//!
//! In the low-density limit this reduces to `mu_JT = (2a/(RT) - b) / C_p`, and
//! the inversion temperature is `T_inv = 2a/(Rb)` (Atkins, *Physical Chemistry*;
//! edition unverified here). This module implements both the low-density closed
//! form and the exact vdW evaluation from the equation of state.
//!
//! Terms: PH-06-042

use echo_core::units::{Pressure, Temperature};

use super::{
    GAS_CONSTANT, JouleThomsonCoefficient, KineticError, MolarCohesion, MolarEnergy,
    MolarHeatCapacity, MolarVolume, positive,
};

/// Validates a molar heat capacity `C_p > R` (so that `C_v = C_p - R > 0`).
fn check_cp(cp: MolarHeatCapacity) -> Result<f64, KineticError> {
    let cpv = positive(cp.value(), "C_p")?;
    if cpv <= GAS_CONSTANT {
        return Err(KineticError::OutOfRange {
            quantity: "C_p",
            bound: "C_p > R",
        });
    }
    Ok(cpv)
}

/// van der Waals parameters for one mole.
///
/// Terms: PH-06-042
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VanDerWaals {
    /// Cohesion parameter `a`, Pa m^6 mol^-2.
    pub a: MolarCohesion,
    /// Excluded volume parameter `b`, m^3 mol^-1.
    pub b: MolarVolume,
}

impl VanDerWaals {
    /// Creates a van der Waals parameter set.
    ///
    /// `a` may be zero (ideal-gas limit) but must be finite and non-negative;
    /// `b` must be finite and strictly positive.
    ///
    /// Terms: PH-06-042
    pub fn new(a: MolarCohesion, b: MolarVolume) -> Result<Self, KineticError> {
        let av = a.value();
        if !(av.is_finite() && av >= 0.0) {
            return Err(KineticError::OutOfRange {
                quantity: "vdW parameter a",
                bound: "finite and >= 0",
            });
        }
        positive(b.value(), "vdW parameter b")?;
        Ok(Self { a, b })
    }

    /// Pressure from the van der Waals equation, `p = RT/(V-b) - a/V^2`.
    ///
    /// Terms: PH-06-042
    pub fn pressure(
        &self,
        temperature: Temperature,
        molar_volume: MolarVolume,
    ) -> Result<Pressure, KineticError> {
        let t = positive(temperature.value(), "temperature")?;
        let vm = molar_volume.value();
        let b = self.b.value();
        if !(vm.is_finite() && vm > b) {
            return Err(KineticError::OutOfRange {
                quantity: "molar volume",
                bound: "V_m > b",
            });
        }
        let a = self.a.value();
        Ok(Pressure::new(GAS_CONSTANT * t / (vm - b) - a / (vm * vm)))
    }

    /// Gas-root molar volume at temperature `temperature` and pressure `pressure`.
    ///
    /// Solves the vdW cubic for its largest root (`V_m > b`) by Newton iteration
    /// started from the ideal-gas volume plus `b`.
    ///
    /// Terms: PH-06-042
    pub fn molar_volume(
        &self,
        temperature: Temperature,
        pressure: Pressure,
    ) -> Result<MolarVolume, KineticError> {
        let t = positive(temperature.value(), "temperature")?;
        let p = positive(pressure.value(), "pressure")?;
        let a = self.a.value();
        let b = self.b.value();
        let rt = GAS_CONSTANT * t;
        let mut vm = rt / p + b;
        if !vm.is_finite() || vm <= b {
            vm = b * 1.1;
        }
        for _ in 0..200 {
            let vm_b = vm - b;
            if vm_b <= 0.0 || !vm_b.is_finite() {
                return Err(KineticError::NoConvergence {
                    quantity: "vdW molar volume",
                });
            }
            let f = rt / vm_b - a / (vm * vm) - p;
            let df = -rt / (vm_b * vm_b) + 2.0 * a / (vm * vm * vm);
            if df == 0.0 || !df.is_finite() {
                return Err(KineticError::NoConvergence {
                    quantity: "vdW molar volume",
                });
            }
            let step = f / df;
            let next = vm - step;
            if !next.is_finite() || next <= b {
                // Damp towards the ideal-gas volume if Newton leaves the domain.
                vm = 0.5 * (vm + (rt / p + b));
            } else {
                vm = next;
            }
            if step.abs() <= 1e-14 * vm.abs() {
                break;
            }
        }
        let residual = (rt / (vm - b) - a / (vm * vm) - p).abs();
        if residual > 1e-9 * p.max(1.0) {
            return Err(KineticError::NoConvergence {
                quantity: "vdW molar volume",
            });
        }
        Ok(MolarVolume::new(vm))
    }

    /// Molar enthalpy `H_m = (C_p - R) T - a/V_m + p V_m`.
    ///
    /// The zero of enthalpy is arbitrary; only differences are physical.
    ///
    /// Terms: PH-06-042
    pub fn molar_enthalpy(
        &self,
        temperature: Temperature,
        pressure: Pressure,
        cp: MolarHeatCapacity,
    ) -> Result<MolarEnergy, KineticError> {
        let t = positive(temperature.value(), "temperature")?;
        let cv = cp.value() - GAS_CONSTANT;
        if !cv.is_finite() || cv <= 0.0 {
            return Err(KineticError::OutOfRange {
                quantity: "C_p",
                bound: "C_p > R",
            });
        }
        let vm = self.molar_volume(temperature, pressure)?.value();
        let p = pressure.value();
        let a = self.a.value();
        Ok(MolarEnergy::new(cv * t - a / vm + p * vm))
    }

    /// Low-density Joule-Thomson coefficient `mu_JT = (2a/(RT) - b)/C_p`.
    ///
    /// Terms: PH-06-042
    pub fn joule_thomson_low_density(
        &self,
        temperature: Temperature,
        cp: MolarHeatCapacity,
    ) -> Result<JouleThomsonCoefficient, KineticError> {
        let t = positive(temperature.value(), "temperature")?;
        let cpv = check_cp(cp)?;
        let a = self.a.value();
        let b = self.b.value();
        Ok(JouleThomsonCoefficient::new(
            (2.0 * a / (GAS_CONSTANT * t) - b) / cpv,
        ))
    }

    /// Exact van der Waals Joule-Thomson coefficient from the equation of state:
    ///
    /// `mu_JT = (1/C_p)[T (dV_m/dT)_p - V_m]`.
    ///
    /// The implicit derivative is
    /// `(dV_m/dT)_p = [R/(V_m-b)] / [R T/(V_m-b)^2 - 2a/V_m^3]`.
    /// The argument `cp` is the ideal-gas (low-density) molar heat capacity; the
    /// van der Waals model with constant `C_v = C_p - R` has a state-dependent
    /// `C_p = C_v + T (dp/dT)_V (dV/dT)_p`, which is used here so that the
    /// coefficient is the exact derivative of [`Self::molar_enthalpy`] with
    /// respect to pressure.
    ///
    /// Terms: PH-06-042
    pub fn joule_thomson(
        &self,
        temperature: Temperature,
        pressure: Pressure,
        cp: MolarHeatCapacity,
    ) -> Result<JouleThomsonCoefficient, KineticError> {
        let t = positive(temperature.value(), "temperature")?;
        let cpv = check_cp(cp)?;
        let cv = cpv - GAS_CONSTANT;
        let vm = self.molar_volume(temperature, pressure)?.value();
        let a = self.a.value();
        let b = self.b.value();
        let vm_b = vm - b;
        let denom = GAS_CONSTANT * t / (vm_b * vm_b) - 2.0 * a / (vm * vm * vm);
        if denom <= 0.0 || !denom.is_finite() {
            return Err(KineticError::OutOfRange {
                quantity: "vdW state",
                bound: "thermodynamically stable gas branch",
            });
        }
        let dp_dt_v = GAS_CONSTANT / vm_b;
        let dvd_t = dp_dt_v / denom;
        let cp_state = cv + t * dp_dt_v * dvd_t;
        Ok(JouleThomsonCoefficient::new((t * dvd_t - vm) / cp_state))
    }

    /// Low-density inversion temperature `T_inv = 2a/(Rb)`.
    ///
    /// Terms: PH-06-042
    pub fn inversion_temperature_low_density(&self) -> Result<Temperature, KineticError> {
        let a = self.a.value();
        let b = positive(self.b.value(), "vdW parameter b")?;
        if a == 0.0 {
            return Ok(Temperature::new(0.0));
        }
        Ok(Temperature::new(2.0 * a / (GAS_CONSTANT * b)))
    }

    /// Upper inversion temperature at finite pressure, found from `mu_JT(T, p) = 0`.
    ///
    /// The zero is independent of `C_p`, so an arbitrary positive value is used
    /// internally. Returns [`KineticError::OutOfRange`] if no upper inversion
    /// temperature exists at this pressure (above the maximum inversion pressure).
    ///
    /// Terms: PH-06-042
    pub fn upper_inversion_temperature(
        &self,
        pressure: Pressure,
    ) -> Result<Temperature, KineticError> {
        let p = positive(pressure.value(), "pressure")?;
        let p_typed = Pressure::new(p);
        let t0 = self.inversion_temperature_low_density()?.value();
        if t0 <= 0.0 {
            return Ok(Temperature::new(0.0));
        }
        let cp = MolarHeatCapacity::new(2.5 * GAS_CONSTANT);
        let mu = |t: f64| -> Result<f64, KineticError> {
            self.joule_thomson(Temperature::new(t), p_typed, cp)
                .map(|q| q.value())
        };
        // Bracket the upper root: positive below, negative above.
        let mut lo = 0.5 * t0;
        let mut hi = 1.5 * t0;
        let f_lo = mu(lo)?;
        let f_hi = mu(hi)?;
        if f_lo <= 0.0 || f_hi >= 0.0 {
            return Err(KineticError::OutOfRange {
                quantity: "inversion temperature",
                bound: "no upper root at this pressure",
            });
        }
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            let fm = mu(mid)?;
            if fm > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
            if (hi - lo) <= 1e-12 * mid.max(1.0) {
                break;
            }
        }
        Ok(Temperature::new(0.5 * (lo + hi)))
    }

    /// Outlet temperature of an isenthalpic throttling from `(t1, p1)` to `p2`.
    ///
    /// Solves `H_m(T2, p2) = H_m(T1, p1)` on the gas branch for `C_p > R`.
    /// The flow is assumed steady, adiabatic and with negligible kinetic energy
    /// change (the standard Joule-Thomson assumptions).
    ///
    /// Terms: PH-06-042
    pub fn isenthalpic_outlet_temperature(
        &self,
        t1: Temperature,
        p1: Pressure,
        p2: Pressure,
        cp: MolarHeatCapacity,
    ) -> Result<Temperature, KineticError> {
        let t1v = positive(t1.value(), "inlet temperature")?;
        let p1v = positive(p1.value(), "inlet pressure")?;
        let p2v = positive(p2.value(), "outlet pressure")?;
        let cpv = positive(cp.value(), "C_p")?;
        if cpv <= GAS_CONSTANT {
            return Err(KineticError::OutOfRange {
                quantity: "C_p",
                bound: "C_p > R",
            });
        }
        if (p1v - p2v).abs() == 0.0 {
            return Ok(Temperature::new(t1v));
        }
        let h_target = self.molar_enthalpy(t1, Pressure::new(p1v), cp)?.value();
        let p2_typed = Pressure::new(p2v);
        let h_of_t = |t: f64| -> Result<f64, KineticError> {
            self.molar_enthalpy(Temperature::new(t), p2_typed, cp)
                .map(|q| q.value())
        };
        let mu_est = self.joule_thomson_low_density(t1, cp)?.value();
        let guess = (t1v + mu_est * (p2v - p1v)).max(1.0);
        let hg = h_of_t(guess)?;
        let (mut lo, mut hi) = if hg < h_target {
            // Need a higher temperature.
            let mut a = guess;
            let mut step = (0.05 * guess).max(1.0);
            let mut b = a + step;
            let mut hb = h_of_t(b)?;
            let mut iter = 0;
            while hb < h_target {
                a = b;
                step *= 2.0;
                b = a + step;
                hb = h_of_t(b)?;
                iter += 1;
                if iter > 80 {
                    return Err(KineticError::NoConvergence {
                        quantity: "isenthalpic outlet temperature",
                    });
                }
            }
            (a, b)
        } else {
            // Need a lower temperature.
            let mut b = guess;
            let mut step = (0.05 * guess).max(1.0);
            let mut a = (b - step).max(0.5);
            let mut ha = h_of_t(a)?;
            let mut iter = 0;
            while ha > h_target {
                b = a;
                step *= 2.0;
                a = (b - step).max(0.5);
                ha = h_of_t(a)?;
                iter += 1;
                if iter > 80 || (a <= 0.5 && ha > h_target) {
                    return Err(KineticError::NoConvergence {
                        quantity: "isenthalpic outlet temperature",
                    });
                }
            }
            (a, b)
        };
        for _ in 0..150 {
            let mid = 0.5 * (lo + hi);
            let hm = h_of_t(mid)?;
            if hm < h_target {
                lo = mid;
            } else {
                hi = mid;
            }
            if (hi - lo) <= 1e-12 * mid.max(1.0) {
                break;
            }
        }
        Ok(Temperature::new(0.5 * (lo + hi)))
    }

    /// Molar entropy of the vdW gas up to an additive constant:
    /// `S_m = C_v ln(T) + R ln(V_m - b)`.
    ///
    /// Terms: PH-06-042
    pub fn molar_entropy(
        &self,
        temperature: Temperature,
        molar_volume: MolarVolume,
        cv: MolarHeatCapacity,
    ) -> Result<MolarHeatCapacity, KineticError> {
        let t = positive(temperature.value(), "temperature")?;
        let cvv = positive(cv.value(), "C_v")?;
        let vm = molar_volume.value();
        let b = self.b.value();
        if !(vm.is_finite() && vm > b) {
            return Err(KineticError::OutOfRange {
                quantity: "molar volume",
                bound: "V_m > b",
            });
        }
        Ok(MolarHeatCapacity::new(
            cvv * t.ln() + GAS_CONSTANT * (vm - b).ln(),
        ))
    }
}
