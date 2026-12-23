//! Generalized Newtonian constitutive laws and 1-D pressure-driven flows.
//!
//! Constitutive laws follow `cards/s05/PH-05-072.md` .. `PH-05-076.md`:
//! - power law: `tau = K gamma_dot^n` (Ostwald–de Waele),
//! - Carreau: `eta = eta_inf + (eta_0 - eta_inf) [1 + (lambda gamma_dot)^2]^((n-1)/2)`,
//! - Herschel–Bulkley: `tau = tau_y + K gamma_dot^n` above yield and `gamma_dot = 0`
//!   below, with an optional Papanastasiou regularization
//!   `tau = tau_y (1 - exp(-m gamma_dot)) + K gamma_dot^n`.
//!
//! Analytic pipe formulas:
//! - power law: `Q = pi n/(3n+1) (G/(2K))^(1/n) R^((3n+1)/n)`,
//! - Bingham (Buckingham–Reiner): `Q = pi G R^4/(8 eta_p) [1 - (4/3)(tau_y/tau_w) + (1/3)(tau_y/tau_w)^4]`,
//!   with `tau_w = G R / 2` and no flow when `tau_w <= tau_y`.
//!
//! Sources: the cards quote Bird, Armstrong & Hassager (1987) and Bird, Dai &
//! Yarusso (1983); those books were not opened on this branch, so the
//! bibliographic details and constants are marked unverified. The formulas
//! themselves are derived in the doc comments from the momentum balance.
//!
//! Terms: PH-05-072, PH-05-073, PH-05-074, PH-05-076

use echo_core::units::{Dimensionless, Length, Time};

use super::{
    Consistency, DynamicViscosity, PressureGradient, RheologyError, ShearRate, ShearStress,
    require_finite, require_non_negative, require_positive,
};

/// Volumetric flow rate, L^3 T^-1 (m^3 s^-1).
///
/// Terms: PH-05-072
pub type FlowRate<T = f64> = echo_core::units::Quantity<
    echo_core::units::Dim<
        typenum::consts::P3,
        typenum::consts::Z0,
        typenum::consts::N1,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
    >,
    T,
>;

/// Flow rate per unit width, L^2 T^-1 (m^2 s^-1).
///
/// Terms: PH-05-072, PH-05-085
pub type FlowRatePerWidth<T = f64> = echo_core::units::Quantity<
    echo_core::units::Dim<
        typenum::consts::P2,
        typenum::consts::Z0,
        typenum::consts::N1,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
    >,
    T,
>;

/// Power-law fluid `tau = K gamma_dot^n` (Ostwald–de Waele).
///
/// For `n < 1` the fluid is shear thinning; for `n > 1` shear thickening;
/// `n = 1` is Newtonian with viscosity `K`.
///
/// Terms: PH-05-072, PH-05-073, PH-05-074
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerLaw {
    /// Consistency index `K` in `Pa s^n`.
    pub consistency: Consistency,
    /// Flow behaviour index `n` (dimensionless, strictly positive).
    pub exponent: f64,
}

impl PowerLaw {
    /// Validates `K > 0` and `n > 0`.
    ///
    /// Terms: PH-05-072
    pub fn new(consistency: Consistency, exponent: f64) -> Result<Self, RheologyError> {
        let k = require_positive(consistency.value(), "power-law consistency")?;
        let n = require_positive(exponent, "power-law exponent")?;
        Ok(Self {
            consistency: Consistency::new(k),
            exponent: n,
        })
    }

    /// Shear stress for a non-negative shear rate.
    ///
    /// At `gamma_dot = 0` the stress is `0` for all `n > 0`.
    ///
    /// Terms: PH-05-072
    pub fn shear_stress(&self, shear_rate: ShearRate) -> Result<ShearStress, RheologyError> {
        let gd = require_non_negative(shear_rate.value(), "shear rate")?;
        let stress = if gd == 0.0 {
            0.0
        } else {
            self.consistency.value() * gd.powf(self.exponent)
        };
        Ok(ShearStress::new(stress))
    }

    /// Apparent viscosity `eta = K gamma_dot^(n-1)`.
    ///
    /// At `gamma_dot = 0`: Newtonian (`n = 1`) gives `K`; shear thickening
    /// (`n > 1`) gives `0`; shear thinning (`n < 1`) is singular and returns
    /// [`RheologyError::OutOfRange`].
    ///
    /// Terms: PH-05-073, PH-05-074
    pub fn apparent_viscosity(
        &self,
        shear_rate: ShearRate,
    ) -> Result<DynamicViscosity, RheologyError> {
        let gd = require_non_negative(shear_rate.value(), "shear rate")?;
        let k = self.consistency.value();
        let n = self.exponent;
        if gd == 0.0 {
            if (n - 1.0).abs() <= 1e-14 {
                Ok(DynamicViscosity::new(k))
            } else if n > 1.0 {
                Ok(DynamicViscosity::new(0.0))
            } else {
                Err(RheologyError::OutOfRange {
                    quantity: "power-law apparent viscosity at zero shear",
                    range: "gamma_dot > 0 for n < 1",
                })
            }
        } else {
            Ok(DynamicViscosity::new(k * gd.powf(n - 1.0)))
        }
    }
}

/// Carreau fluid.
///
/// `eta(gamma_dot) = eta_inf + (eta_0 - eta_inf) [1 + (lambda gamma_dot)^2]^((n-1)/2)`.
///
/// With `n < 1` and `eta_0 > eta_inf` this is shear thinning. For `n > 1` the
/// same expression increases with shear rate only when `eta_0 < eta_inf`; the
/// formula is used as written in `PH-05-072` §2.
///
/// Terms: PH-05-072, PH-05-073, PH-05-074
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Carreau {
    /// Zero-shear viscosity `eta_0`.
    pub eta_zero: DynamicViscosity,
    /// Infinite-shear viscosity `eta_inf`.
    pub eta_inf: DynamicViscosity,
    /// Relaxation time `lambda`.
    pub relaxation_time: Time,
    /// Exponent `n`.
    pub exponent: f64,
}

impl Carreau {
    /// Validates non-negative viscosities and time, positive exponent.
    ///
    /// Terms: PH-05-072
    pub fn new(
        eta_zero: DynamicViscosity,
        eta_inf: DynamicViscosity,
        relaxation_time: Time,
        exponent: f64,
    ) -> Result<Self, RheologyError> {
        require_non_negative(eta_zero.value(), "eta_0")?;
        require_non_negative(eta_inf.value(), "eta_inf")?;
        require_non_negative(relaxation_time.value(), "relaxation time")?;
        require_positive(exponent, "Carreau exponent")?;
        Ok(Self {
            eta_zero,
            eta_inf,
            relaxation_time,
            exponent,
        })
    }

    /// Apparent viscosity at `shear_rate`.
    ///
    /// Terms: PH-05-072
    pub fn viscosity(&self, shear_rate: ShearRate) -> Result<DynamicViscosity, RheologyError> {
        let gd = require_non_negative(shear_rate.value(), "shear rate")?;
        let lambda_gd = self.relaxation_time.value() * gd;
        let factor = (1.0 + lambda_gd * lambda_gd).powf(0.5 * (self.exponent - 1.0));
        let eta = self.eta_inf.value() + (self.eta_zero.value() - self.eta_inf.value()) * factor;
        Ok(DynamicViscosity::new(eta))
    }

    /// Shear stress `tau = eta(gamma_dot) gamma_dot`.
    ///
    /// Terms: PH-05-072
    pub fn shear_stress(&self, shear_rate: ShearRate) -> Result<ShearStress, RheologyError> {
        let gd = require_non_negative(shear_rate.value(), "shear rate")?;
        let eta = self.viscosity(shear_rate)?.value();
        Ok(ShearStress::new(eta * gd))
    }

    /// Shear rate that produces a given stress magnitude, by bisection.
    ///
    /// Valid when `tau(gamma_dot)` is monotonically increasing.
    ///
    /// Terms: PH-05-072
    pub fn shear_rate_for_stress(
        &self,
        stress_magnitude: ShearStress,
    ) -> Result<ShearRate, RheologyError> {
        let target = require_non_negative(stress_magnitude.value(), "stress magnitude")?;
        if target == 0.0 {
            return Ok(ShearRate::new(0.0));
        }
        let eta_hi = self.eta_zero.value().max(self.eta_inf.value()).max(1e-300);
        let eta_lo = self.eta_zero.value().min(self.eta_inf.value()).max(1e-300);
        let f = |gd: f64| {
            self.shear_stress(ShearRate::new(gd))
                .map(|s| s.value() - target)
        };
        let mut lo = target / eta_hi * 0.5;
        if f(lo)? >= 0.0 {
            lo = 0.0;
        }
        let mut hi = target / eta_lo * 2.0 + 1.0;
        for _ in 0..200 {
            if f(hi)? >= 0.0 {
                break;
            }
            hi *= 2.0;
            if hi > 1e30 {
                return Err(RheologyError::OutOfRange {
                    quantity: "Carreau inversion",
                    range: "finite shear rate",
                });
            }
        }
        let mut flo = f(lo)?;
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            let fm = f(mid)?;
            if fm.abs() <= 1e-14 * target.max(1.0) || (hi - lo) <= 1e-14 * mid.max(1.0) {
                return Ok(ShearRate::new(mid));
            }
            if fm.signum() == flo.signum() {
                lo = mid;
                flo = fm;
            } else {
                hi = mid;
            }
        }
        Err(RheologyError::NotConverged {
            procedure: "Carreau stress inversion",
        })
    }
}

/// Herschel–Bulkley fluid `tau = tau_y + K gamma_dot^n` above yield, rigid below.
///
/// The exact rigid branch returns `gamma_dot = 0` for `|tau| <= tau_y`. For
/// numerical flow solvers the stress is also available in the Papanastasiou
/// regularized form `tau = tau_y (1 - exp(-m gamma_dot)) + K gamma_dot^n`;
/// increasing `m` (a time in seconds) converges to the exact law.
///
/// Terms: PH-05-076
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HerschelBulkley {
    /// Yield stress `tau_y`.
    pub yield_stress: ShearStress,
    /// Consistency `K` in `Pa s^n`.
    pub consistency: Consistency,
    /// Exponent `n > 0` (`n = 1` is Bingham).
    pub exponent: f64,
}

impl HerschelBulkley {
    /// Validates `tau_y >= 0`, `K > 0`, `n > 0`.
    ///
    /// Terms: PH-05-076
    pub fn new(
        yield_stress: ShearStress,
        consistency: Consistency,
        exponent: f64,
    ) -> Result<Self, RheologyError> {
        require_non_negative(yield_stress.value(), "yield stress")?;
        require_positive(consistency.value(), "consistency")?;
        require_positive(exponent, "Herschel-Bulkley exponent")?;
        Ok(Self {
            yield_stress,
            consistency,
            exponent,
        })
    }

    /// Exact flow curve at `shear_rate >= 0`.
    ///
    /// At `gamma_dot = 0` returns `tau_y` (the boundary of the yield surface).
    ///
    /// Terms: PH-05-076
    pub fn shear_stress(&self, shear_rate: ShearRate) -> Result<ShearStress, RheologyError> {
        let gd = require_non_negative(shear_rate.value(), "shear rate")?;
        let tau = self.yield_stress.value()
            + if gd == 0.0 {
                0.0
            } else {
                self.consistency.value() * gd.powf(self.exponent)
            };
        Ok(ShearStress::new(tau))
    }

    /// Papanastasiou regularized stress at `shear_rate >= 0`.
    ///
    /// `tau = tau_y (1 - exp(-m gamma_dot)) + K gamma_dot^n`; `regularization_time`
    /// is `m` in seconds and must be non-negative. `m = 0` removes the yield
    /// stress from the regularized curve (pure power law).
    ///
    /// Terms: PH-05-076
    pub fn regularized_stress(
        &self,
        shear_rate: ShearRate,
        regularization_time: Time,
    ) -> Result<ShearStress, RheologyError> {
        let gd = require_non_negative(shear_rate.value(), "shear rate")?;
        let m = require_non_negative(regularization_time.value(), "regularization time")?;
        let tau_y = self.yield_stress.value();
        let tau = tau_y * (1.0 - (-m * gd).exp())
            + if gd == 0.0 {
                0.0
            } else {
                self.consistency.value() * gd.powf(self.exponent)
            };
        Ok(ShearStress::new(tau))
    }

    /// Exact inverse flow curve: shear rate magnitude for a stress magnitude.
    ///
    /// Returns `0` for `|tau| <= tau_y` (rigid branch).
    ///
    /// Terms: PH-05-076
    pub fn shear_rate_for_stress(
        &self,
        stress_magnitude: ShearStress,
    ) -> Result<ShearRate, RheologyError> {
        let tau = require_non_negative(stress_magnitude.value(), "stress magnitude")?;
        let excess = tau - self.yield_stress.value();
        if excess <= 0.0 {
            return Ok(ShearRate::new(0.0));
        }
        let gd = (excess / self.consistency.value()).powf(1.0 / self.exponent);
        Ok(ShearRate::new(gd))
    }

    /// Shear rate magnitude at a given stress for the regularized curve.
    ///
    /// Monotone in `gamma_dot`, solved by bisection.
    ///
    /// Terms: PH-05-076
    pub fn regularized_shear_rate(
        &self,
        stress_magnitude: ShearStress,
        regularization_time: Time,
    ) -> Result<ShearRate, RheologyError> {
        let tau = require_non_negative(stress_magnitude.value(), "stress magnitude")?;
        let m = require_non_negative(regularization_time.value(), "regularization time")?;
        if tau == 0.0 {
            return Ok(ShearRate::new(0.0));
        }
        let k = self.consistency.value();
        let n = self.exponent;
        let f = |gd: f64| {
            let stress = self
                .regularized_stress(ShearRate::new(gd), Time::new(m))
                .map(|s| s.value())
                .unwrap_or(f64::INFINITY);
            stress - tau
        };
        let slope_zero =
            self.yield_stress.value() * m + if (n - 1.0).abs() <= 1e-14 { k } else { 0.0 };
        let mut hi = if slope_zero > 0.0 {
            tau / slope_zero * 2.0 + 1e-12
        } else {
            1.0
        };
        for _ in 0..200 {
            if f(hi).is_finite() && f(hi) >= 0.0 {
                break;
            }
            hi *= 2.0;
            if hi > 1e30 {
                return Err(RheologyError::OutOfRange {
                    quantity: "regularized Herschel-Bulkley inversion",
                    range: "finite shear rate",
                });
            }
        }
        let mut lo = 0.0;
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            let fm = f(mid);
            if fm.abs() <= 1e-13 * tau.max(1.0) || (hi - lo) <= 1e-14 * mid.max(1.0) {
                return Ok(ShearRate::new(mid));
            }
            if fm >= 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Err(RheologyError::NotConverged {
            procedure: "regularized Herschel-Bulkley inversion",
        })
    }
}

/// Bingham fluid: Herschel–Bulkley with exponent 1 and consistency = plastic viscosity.
///
/// Terms: PH-05-076
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bingham {
    /// Yield stress `tau_y`.
    pub yield_stress: ShearStress,
    /// Plastic viscosity `eta_p`.
    pub plastic_viscosity: DynamicViscosity,
}

impl Bingham {
    /// Validates `tau_y >= 0` and `eta_p > 0`.
    ///
    /// Terms: PH-05-076
    pub fn new(
        yield_stress: ShearStress,
        plastic_viscosity: DynamicViscosity,
    ) -> Result<Self, RheologyError> {
        require_non_negative(yield_stress.value(), "yield stress")?;
        require_positive(plastic_viscosity.value(), "plastic viscosity")?;
        Ok(Self {
            yield_stress,
            plastic_viscosity,
        })
    }

    /// Converts to the equivalent Herschel–Bulkley model (`n = 1`).
    ///
    /// Terms: PH-05-076
    pub fn as_herschel_bulkley(&self) -> HerschelBulkley {
        HerschelBulkley {
            yield_stress: self.yield_stress,
            consistency: Consistency::new(self.plastic_viscosity.value()),
            exponent: 1.0,
        }
    }

    /// Exact flow curve `tau = tau_y + eta_p gamma_dot` for `gamma_dot >= 0`.
    ///
    /// Terms: PH-05-076
    pub fn shear_stress(&self, shear_rate: ShearRate) -> Result<ShearStress, RheologyError> {
        self.as_herschel_bulkley().shear_stress(shear_rate)
    }

    /// Exact inverse flow curve; returns `0` below the yield stress.
    ///
    /// Terms: PH-05-076
    pub fn shear_rate_for_stress(
        &self,
        stress_magnitude: ShearStress,
    ) -> Result<ShearRate, RheologyError> {
        self.as_herschel_bulkley()
            .shear_rate_for_stress(stress_magnitude)
    }

    /// Regularized stress `tau = tau_y (1 - exp(-m gamma_dot)) + eta_p gamma_dot`.
    ///
    /// Terms: PH-05-076
    pub fn regularized_stress(
        &self,
        shear_rate: ShearRate,
        regularization_time: Time,
    ) -> Result<ShearStress, RheologyError> {
        self.as_herschel_bulkley()
            .regularized_stress(shear_rate, regularization_time)
    }

    /// Regularized inverse flow curve.
    ///
    /// Terms: PH-05-076
    pub fn regularized_shear_rate(
        &self,
        stress_magnitude: ShearStress,
        regularization_time: Time,
    ) -> Result<ShearRate, RheologyError> {
        self.as_herschel_bulkley()
            .regularized_shear_rate(stress_magnitude, regularization_time)
    }
}

/// A generalized Newtonian law accepted by the numerical pipe solver.
///
/// Terms: PH-05-072, PH-05-073, PH-05-074, PH-05-076
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FlowLaw {
    /// Power law.
    PowerLaw(PowerLaw),
    /// Carreau.
    Carreau(Carreau),
    /// Herschel–Bulkley with optional Papanastasiou regularization time `m`.
    HerschelBulkley {
        /// Constitutive parameters.
        model: HerschelBulkley,
        /// Regularization time `m` in seconds; `None` uses the exact rigid branch.
        regularization: Option<Time>,
    },
}

impl FlowLaw {
    /// Shear rate magnitude for a stress magnitude.
    ///
    /// Terms: PH-05-072, PH-05-076
    pub fn shear_rate_for_stress(
        &self,
        stress_magnitude: ShearStress,
    ) -> Result<ShearRate, RheologyError> {
        match self {
            Self::PowerLaw(law) => {
                let tau = require_non_negative(stress_magnitude.value(), "stress magnitude")?;
                if tau == 0.0 {
                    return Ok(ShearRate::new(0.0));
                }
                Ok(ShearRate::new(
                    (tau / law.consistency.value()).powf(1.0 / law.exponent),
                ))
            }
            Self::Carreau(law) => law.shear_rate_for_stress(stress_magnitude),
            Self::HerschelBulkley {
                model,
                regularization,
            } => match regularization {
                Some(m) => model.regularized_shear_rate(stress_magnitude, *m),
                None => model.shear_rate_for_stress(stress_magnitude),
            },
        }
    }
}

/// Wall shear stress magnitude `tau_w = G R / 2` in a pipe of radius `R`.
///
/// Terms: PH-05-072, PH-05-076
pub fn wall_shear_stress(
    pressure_gradient: PressureGradient,
    radius: Length,
) -> Result<ShearStress, RheologyError> {
    let g = require_non_negative(pressure_gradient.value(), "pressure gradient magnitude")?;
    let r = require_positive(radius.value(), "pipe radius")?;
    Ok(ShearStress::new(0.5 * g * r))
}

/// Plug radius `r_p = 2 tau_y / G` of a yield-stress fluid in a pipe.
///
/// For `G <= 0` or a wall stress at or below the yield stress the entire pipe
/// is unyielded and the plug radius is capped at `R`.
///
/// Terms: PH-05-076
pub fn plug_radius(
    yield_stress: ShearStress,
    pressure_gradient: PressureGradient,
    radius: Length,
) -> Result<Length, RheologyError> {
    let tau_y = require_non_negative(yield_stress.value(), "yield stress")?;
    let g = require_non_negative(pressure_gradient.value(), "pressure gradient magnitude")?;
    let r = require_positive(radius.value(), "pipe radius")?;
    if g == 0.0 || tau_y >= 0.5 * g * r {
        return Ok(Length::new(r));
    }
    Ok(Length::new((2.0 * tau_y / g).min(r)))
}

/// Analytic Poiseuille flow rate of a power-law fluid in a circular pipe.
///
/// `Q = pi n/(3n+1) (G/(2K))^(1/n) R^((3n+1)/n)` for `G >= 0`.
///
/// Terms: PH-05-072, PH-05-073, PH-05-074
pub fn pipe_flow_power_law(
    law: &PowerLaw,
    pressure_gradient: PressureGradient,
    radius: Length,
) -> Result<FlowRate, RheologyError> {
    let g = require_non_negative(pressure_gradient.value(), "pressure gradient magnitude")?;
    let r = require_positive(radius.value(), "pipe radius")?;
    if g == 0.0 {
        return Ok(FlowRate::new(0.0));
    }
    let k = law.consistency.value();
    let n = law.exponent;
    let q = std::f64::consts::PI * n / (3.0 * n + 1.0)
        * (g / (2.0 * k)).powf(1.0 / n)
        * r.powf((3.0 * n + 1.0) / n);
    Ok(FlowRate::new(q))
}

/// Analytic Buckingham–Reiner flow rate of a Bingham fluid in a circular pipe.
///
/// With wall stress `tau_w = G R / 2`:
/// `Q = pi G R^4/(8 eta_p) [1 - (4/3)(tau_y/tau_w) + (1/3)(tau_y/tau_w)^4]`
/// for `tau_w > tau_y`, and `Q = 0` otherwise.
///
/// Terms: PH-05-076
pub fn pipe_flow_bingham(
    bingham: &Bingham,
    pressure_gradient: PressureGradient,
    radius: Length,
) -> Result<FlowRate, RheologyError> {
    let g = require_non_negative(pressure_gradient.value(), "pressure gradient magnitude")?;
    let r = require_positive(radius.value(), "pipe radius")?;
    if g == 0.0 {
        return Ok(FlowRate::new(0.0));
    }
    let tau_y = bingham.yield_stress.value();
    let tau_w = 0.5 * g * r;
    if tau_w <= tau_y {
        return Ok(FlowRate::new(0.0));
    }
    let eta_p = bingham.plastic_viscosity.value();
    let ratio = tau_y / tau_w;
    let bracket = 1.0 - 4.0 / 3.0 * ratio + ratio.powi(4) / 3.0;
    let q = std::f64::consts::PI * g * r.powi(4) / (8.0 * eta_p) * bracket;
    Ok(FlowRate::new(q))
}

/// Numerical 1-D radial solution of laminar pipe flow for any [`FlowLaw`].
///
/// The momentum balance gives `tau(r) = G r / 2`; the shear rate is obtained
/// from the inverse constitutive law and the velocity by integrating
/// `u(r) = integral_r^R gamma_dot(s) ds` (no slip at `r = R`). The flow rate
/// `Q = 2 pi integral_0^R u(r) r dr` uses composite trapezoidal quadrature on
/// `cells` equal radial intervals. The exact law is used unless a
/// regularization time is present on the law.
///
/// # Errors
///
/// Returns [`RheologyError::InvalidInput`] for a non-positive radius or cell
/// count below 2, or a negative gradient, and propagates inversion errors.
///
/// Terms: PH-05-072, PH-05-076
pub fn pipe_flow_numeric(
    law: &FlowLaw,
    pressure_gradient: PressureGradient,
    radius: Length,
    cells: usize,
) -> Result<FlowRate, RheologyError> {
    let g = require_non_negative(pressure_gradient.value(), "pressure gradient magnitude")?;
    let r = require_positive(radius.value(), "pipe radius")?;
    if cells < 2 {
        return Err(RheologyError::InvalidInput {
            quantity: "cells",
            reason: "must be at least 2",
        });
    }
    if g == 0.0 {
        return Ok(FlowRate::new(0.0));
    }
    let dr = r / cells as f64;
    let mut gamma = Vec::with_capacity(cells + 1);
    for j in 0..=cells {
        let rj = j as f64 * dr;
        let tau = 0.5 * g * rj;
        gamma.push(law.shear_rate_for_stress(ShearStress::new(tau))?.value());
    }
    let mut u = vec![0.0_f64; cells + 1];
    for j in (0..cells).rev() {
        u[j] = u[j + 1] + 0.5 * (gamma[j] + gamma[j + 1]) * dr;
    }
    let mut integral = 0.0;
    for (j, &uj) in u.iter().enumerate() {
        let rj = j as f64 * dr;
        let weight = if j == 0 || j == cells { 0.5 } else { 1.0 };
        integral += weight * uj * rj * dr;
    }
    Ok(FlowRate::new(2.0 * std::f64::consts::PI * integral))
}

/// Numerical pipe flow rate for exact Herschel–Bulkley (rigid plug).
///
/// Terms: PH-05-076
pub fn pipe_flow_herschel_bulkley(
    law: &HerschelBulkley,
    pressure_gradient: PressureGradient,
    radius: Length,
    cells: usize,
) -> Result<FlowRate, RheologyError> {
    pipe_flow_numeric(
        &FlowLaw::HerschelBulkley {
            model: *law,
            regularization: None,
        },
        pressure_gradient,
        radius,
        cells,
    )
}

/// Numerical pipe flow rate of a regularized Bingham fluid.
///
/// As `regularization_time` (`m`) grows, the result converges to the exact
/// Buckingham–Reiner rate.
///
/// Terms: PH-05-076
pub fn pipe_flow_regularized_bingham(
    bingham: &Bingham,
    regularization_time: Time,
    pressure_gradient: PressureGradient,
    radius: Length,
    cells: usize,
) -> Result<FlowRate, RheologyError> {
    require_non_negative(regularization_time.value(), "regularization time")?;
    pipe_flow_numeric(
        &FlowLaw::HerschelBulkley {
            model: bingham.as_herschel_bulkley(),
            regularization: Some(regularization_time),
        },
        pressure_gradient,
        radius,
        cells,
    )
}

/// Analytic flow rate per unit width of a power-law fluid between parallel plates.
///
/// Plates separated by `gap = 2 h`, pressure gradient `G`:
/// `q = 2 n/(2n+1) (G/K)^(1/n) (gap/2)^((2n+1)/n)`.
///
/// Terms: PH-05-072
pub fn plane_flow_power_law(
    law: &PowerLaw,
    pressure_gradient: PressureGradient,
    gap: Length,
) -> Result<FlowRatePerWidth, RheologyError> {
    let g = require_non_negative(pressure_gradient.value(), "pressure gradient magnitude")?;
    let h_gap = require_positive(gap.value(), "plate gap")?;
    if g == 0.0 {
        return Ok(FlowRatePerWidth::new(0.0));
    }
    let n = law.exponent;
    let k = law.consistency.value();
    let half = 0.5 * h_gap;
    let q = 2.0 * n / (2.0 * n + 1.0) * (g / k).powf(1.0 / n) * half.powf((2.0 * n + 1.0) / n);
    Ok(FlowRatePerWidth::new(q))
}

/// Analytic flow rate per unit width of a Bingham fluid between parallel plates.
///
/// Plates separated by `gap = 2 h`, wall stress `tau_w = G h`, plug half-thickness
/// `y_p = tau_y / G`. For `tau_w > tau_y`:
/// `q = 2 G h^3/(3 eta_p) [1 - (3/2)(tau_y/tau_w) + (1/2)(tau_y/tau_w)^3]`,
/// and `q = 0` otherwise.
///
/// Terms: PH-05-076
pub fn plane_flow_bingham(
    bingham: &Bingham,
    pressure_gradient: PressureGradient,
    gap: Length,
) -> Result<FlowRatePerWidth, RheologyError> {
    let g = require_non_negative(pressure_gradient.value(), "pressure gradient magnitude")?;
    let h_gap = require_positive(gap.value(), "plate gap")?;
    if g == 0.0 {
        return Ok(FlowRatePerWidth::new(0.0));
    }
    let h = 0.5 * h_gap;
    let tau_w = g * h;
    let tau_y = bingham.yield_stress.value();
    if tau_w <= tau_y {
        return Ok(FlowRatePerWidth::new(0.0));
    }
    let eta = bingham.plastic_viscosity.value();
    let ratio = tau_y / tau_w;
    let q = 2.0 * g * h.powi(3) / (3.0 * eta) * (1.0 - 1.5 * ratio + 0.5 * ratio.powi(3));
    Ok(FlowRatePerWidth::new(q))
}

/// Analytic flow rate per unit width of a power-law film on an inclined plane.
///
/// Thickness `h`, inclination `theta` from horizontal, gravitational acceleration
/// `g`: `q = n/(2n+1) (rho g sin(theta) / K)^(1/n) h^((2n+1)/n)`.
///
/// Terms: PH-05-072, PH-05-085
pub fn inclined_film_power_law(
    law: &PowerLaw,
    density: echo_core::units::Density,
    gravity: echo_core::units::Acceleration,
    inclination: Dimensionless,
    thickness: Length,
) -> Result<FlowRatePerWidth, RheologyError> {
    let rho = require_positive(density.value(), "density")?;
    let g = require_non_negative(gravity.value(), "gravity")?;
    let theta = require_finite(inclination.value(), "inclination")?;
    let h = require_positive(thickness.value(), "film thickness")?;
    let driving = rho * g * theta.sin();
    if driving <= 0.0 {
        return Ok(FlowRatePerWidth::new(0.0));
    }
    let n = law.exponent;
    let k = law.consistency.value();
    let q = n / (2.0 * n + 1.0) * (driving / k).powf(1.0 / n) * h.powf((2.0 * n + 1.0) / n);
    Ok(FlowRatePerWidth::new(q))
}
