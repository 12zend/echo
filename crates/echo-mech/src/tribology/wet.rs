//! Lubricated and wet sliding: the Hersey number, the film-thickness ratio, the regime
//! classification, a tabulated Stribeck curve, and the capillary force of a liquid bridge
//! (card PH-25-012).
//!
//! - `Hs = η v / p` (m): Hersey number, the abscissa of the Stribeck curve.
//! - `λ = h_min / √(R_q1² + R_q2²)`: film-thickness ratio. The regime limits 1 and 3 are
//!   the card's working values; their literature source is unverified.
//! - `F_cap = 4π R γ cos θ` (N): capillary force of a small liquid bridge between a sphere
//!   and a plane with equal wetting angles (card eq. 3). It adds to the normal load.
//!
//! Terms: PH-25-012, PH-25-003

use echo_core::units::{Dimensionless, Force, Length, Pressure, Velocity};

use crate::tribology::reynolds::DynamicViscosity;

/// Lubrication regime from the film-thickness ratio `λ`. Terms: PH-25-012
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Regime {
    /// `λ < 1`: boundary lubrication.
    Boundary,
    /// `1 ≤ λ ≤ 3`: mixed lubrication.
    Mixed,
    /// `λ > 3`: full-film lubrication.
    FullFilm,
}

/// Hersey number `Hs = η v / p` (m). Terms: PH-25-012
pub fn hersey_number(
    viscosity: DynamicViscosity,
    slip_speed: Velocity,
    mean_pressure: Pressure,
) -> Length {
    Length::new(viscosity.value() * slip_speed.value() / mean_pressure.value())
}

/// Film-thickness ratio `λ = h_min / √(R_q1² + R_q2²)`. Terms: PH-25-012
pub fn film_thickness_ratio(min_film: Length, rq1: Length, rq2: Length) -> Dimensionless {
    let combined = (rq1.value() * rq1.value() + rq2.value() * rq2.value()).sqrt();
    Dimensionless::new(min_film.value() / combined)
}

/// Regime from `λ` with the card's working limits 1 and 3 (unverified literature source).
/// Terms: PH-25-012
pub fn regime(lambda: Dimensionless) -> Regime {
    let l = lambda.value();
    if l < 1.0 {
        Regime::Boundary
    } else if l <= 3.0 {
        Regime::Mixed
    } else {
        Regime::FullFilm
    }
}

/// Capillary force of a liquid bridge between a sphere of radius `R` and a plane,
/// `F_cap = 4π R γ cos θ`. Terms: PH-25-012
///
/// `surface_tension` is `γ` (N m⁻¹) and `wetting_angle_deg` is the contact angle in degrees.
pub fn capillary_bridge_force(
    radius: Length,
    surface_tension: f64,
    wetting_angle_deg: f64,
) -> Force {
    let theta = wetting_angle_deg.to_radians();
    Force::new(4.0 * std::f64::consts::PI * radius.value() * surface_tension * theta.cos())
}

/// Friction coefficient tabulated against the Hersey number, with linear interpolation in
/// `log₁₀ Hs`. The table values come from measurement data and are not defaults here.
/// Terms: PH-25-012
#[derive(Debug, Clone, PartialEq)]
pub struct StribeckCurve {
    /// `(Hersey number (m), friction coefficient)` pairs, strictly increasing in `Hs`.
    points: Vec<(f64, f64)>,
}

/// Errors when building a Stribeck table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StribeckError {
    /// Fewer than two points, a non-positive Hersey number, or `Hs` not increasing.
    InvalidTable,
}

impl StribeckCurve {
    /// Build a curve from `(Hs, µ)` pairs. Terms: PH-25-012
    pub fn new(points: Vec<(Length, Dimensionless)>) -> Result<Self, StribeckError> {
        let pts: Vec<(f64, f64)> = points
            .into_iter()
            .map(|(h, m)| (h.value(), m.value()))
            .collect();
        if pts.len() < 2 || pts.iter().any(|(h, _)| !h.is_finite() || *h <= 0.0) {
            return Err(StribeckError::InvalidTable);
        }
        if pts.windows(2).any(|w| w[1].0 <= w[0].0) {
            return Err(StribeckError::InvalidTable);
        }
        Ok(Self { points: pts })
    }

    /// Friction coefficient at Hersey number `hs`, clamped to the table ends.
    pub fn friction(&self, hs: Length) -> Dimensionless {
        let h = hs
            .value()
            .max(self.points[0].0)
            .min(self.points.last().unwrap().0);
        let x = h.log10();
        for w in self.points.windows(2) {
            let (h0, m0) = w[0];
            let (h1, m1) = w[1];
            if h >= h0 && h <= h1 {
                let x0 = h0.log10();
                let x1 = h1.log10();
                let t = (x - x0) / (x1 - x0);
                return Dimensionless::new(m0 + t * (m1 - m0));
            }
        }
        Dimensionless::new(self.points.last().unwrap().1)
    }
}
