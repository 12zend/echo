//! Temperature-dependent viscosity of a silicate melt (Vogel–Fulcher–Tammann form).
//!
//! `log10 μ = A + B / (T − C)`, with μ in Pa s and T in K. The coefficients `A` (log10 of Pa s),
//! `B` (K) and `C` (K) are inputs: the caller takes them from a composition model. This module
//! contains no default coefficients. The form is the one given for basaltic to rhyolitic melts by
//! Giordano, Russell & Dingwell (2008, EPSL 271); that paper's table was not opened for this
//! implementation, so no coefficient is cited as verified.
//!
//! Terms: PH-13-011

use echo_core::units::{Quantity, Temperature};

use super::{DynamicViscosity, VolcanicError};

/// Vogel–Fulcher–Tammann viscosity law.
///
/// Terms: PH-13-011
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vft {
    log10_a: f64,
    b_kelvin: f64,
    c: Temperature,
}

impl Vft {
    /// Creates the law from `A` (log10 of Pa s), `B` (K, ≥ 0) and `C` (K).
    ///
    /// # Errors
    /// Returns an error if a coefficient is not finite or `B` is negative.
    ///
    /// Terms: PH-13-011
    pub fn new(log10_a: f64, b_kelvin: f64, c: Temperature) -> Result<Self, VolcanicError> {
        if !log10_a.is_finite() || !b_kelvin.is_finite() || !c.value().is_finite() {
            return Err(VolcanicError("VFT coefficients must be finite".into()));
        }
        if b_kelvin < 0.0 {
            return Err(VolcanicError(
                "VFT coefficient B must be non-negative".into(),
            ));
        }
        Ok(Self {
            log10_a,
            b_kelvin,
            c,
        })
    }

    /// Dynamic viscosity at temperature `t`.
    ///
    /// # Errors
    /// Returns an error if `t` is not above the Vogel temperature `C`; the law has no meaning there.
    ///
    /// Terms: PH-13-011
    pub fn viscosity(&self, t: Temperature) -> Result<DynamicViscosity, VolcanicError> {
        let t = t.value();
        let c = self.c.value();
        if t.is_nan() || t <= c {
            return Err(VolcanicError(format!(
                "temperature {t} K is not above C = {c} K"
            )));
        }
        Ok(Quantity::new(
            10f64.powf(self.log10_a + self.b_kelvin / (t - c)),
        ))
    }
}
