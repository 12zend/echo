//! Infiltration into a soil at a constant saturated hydraulic conductivity: the
//! Green-Ampt sharp-front model (implicit form, solved by bracketed bisection) and
//! Philip's two-term model.
//!
//! Green-Ampt (Green & Ampt, 1911): with cumulative infiltration `F` (m), saturated
//! conductivity `K` (m s^-1), and `G = psi_f * dtheta` (m, suction head times
//! moisture deficit), the implicit relation is
//! `F - G ln(1 + F / G) = K t`, and the infiltration rate is `f = K (1 + G / F)`.
//! Edition unverified.
//!
//! Philip (1957): `F = S sqrt(t) + K t`, with sorptivity `S` (m s^-1/2).
//!
//! Terms: PH-10-031

use echo_core::units::{Length, Time, Velocity};

use super::RiverError;

/// Sorptivity `S` of Philip's model, units m s^-1/2.
///
/// Terms: PH-10-031
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Sorptivity(f64);

impl Sorptivity {
    /// Creates a sorptivity from a value in m s^-1/2.
    ///
    /// Terms: PH-10-031
    #[inline]
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    /// Returns the value in m s^-1/2.
    ///
    /// Terms: PH-10-031
    #[inline]
    pub fn value(self) -> f64 {
        self.0
    }
}

/// Green-Ampt sharp-front infiltration.
///
/// Terms: PH-10-031
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GreenAmpt {
    k_sat: f64,
    /// `G = psi_f * dtheta`, in metres.
    g: f64,
}

impl GreenAmpt {
    /// Creates the model from the saturated conductivity `K > 0`, the wetting-front
    /// suction head `psi_f >= 0` and the moisture deficit `dtheta > 0` (m^3 m^-3).
    ///
    /// Terms: PH-10-031
    pub fn new(
        k_sat: Velocity<f64>,
        suction_head: Length<f64>,
        moisture_deficit: f64,
    ) -> Result<Self, RiverError> {
        let k = k_sat.value();
        let psi = suction_head.value();
        if ![k, psi, moisture_deficit].iter().all(|v| v.is_finite())
            || k <= 0.0
            || psi <= 0.0
            || moisture_deficit <= 0.0
        {
            return Err(RiverError::OutOfRange);
        }
        Ok(Self {
            k_sat: k,
            g: psi * moisture_deficit,
        })
    }

    /// Solves `F - G ln(1 + F/G) = K t` for the cumulative infiltration `F`.
    ///
    /// The left side is strictly increasing in `F`, so bisection on a bracket that is
    /// found by doubling is exact to round-off.
    ///
    /// Terms: PH-10-031
    pub fn cumulative_infiltration(&self, t: Time<f64>) -> Result<Length<f64>, RiverError> {
        let tv = t.value();
        if !tv.is_finite() || tv < 0.0 {
            return Err(RiverError::OutOfRange);
        }
        let target = self.k_sat * tv;
        if target == 0.0 {
            return Ok(Length::new(0.0));
        }
        let residual = |f: f64| f - self.g * (1.0 + f / self.g).ln() - target;
        let mut lo = 0.0_f64;
        let mut hi = target.max(self.g);
        while residual(hi) < 0.0 {
            hi *= 2.0;
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if residual(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo <= 1e-15 * hi {
                break;
            }
        }
        Ok(Length::new(0.5 * (lo + hi)))
    }

    /// Infiltration rate `f = K (1 + G / F)` at cumulative infiltration `F`, units m s^-1.
    ///
    /// Terms: PH-10-031
    pub fn infiltration_rate(&self, cumulative: Length<f64>) -> Result<Velocity<f64>, RiverError> {
        let f = cumulative.value();
        if !f.is_finite() || f <= 0.0 {
            return Err(RiverError::OutOfRange);
        }
        Ok(Velocity::new(self.k_sat * (1.0 + self.g / f)))
    }

    /// The saturated conductivity `K`.
    ///
    /// Terms: PH-10-031
    pub fn k_sat(&self) -> Velocity<f64> {
        Velocity::new(self.k_sat)
    }
}

/// Philip's two-term cumulative infiltration `F = S sqrt(t) + K t`.
///
/// Terms: PH-10-031
pub fn philip_cumulative(
    sorptivity: Sorptivity,
    k_sat: Velocity<f64>,
    t: Time<f64>,
) -> Result<Length<f64>, RiverError> {
    let s = sorptivity.value();
    let k = k_sat.value();
    let tv = t.value();
    if ![s, k, tv].iter().all(|v| v.is_finite()) || s < 0.0 || k < 0.0 || tv < 0.0 {
        return Err(RiverError::OutOfRange);
    }
    Ok(Length::new(s * tv.sqrt() + k * tv))
}
