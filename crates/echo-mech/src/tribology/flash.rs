//! Temperature of a moving heat source on a half-space (card PH-25-009, T2 / Jaeger).
//!
//! Steady state in the frame of the contact. A point source of power `Q` on the surface of a
//! half-space moving at speed `v` in `+x` gives (Jaeger 1942, Carslaw & Jaeger):
//!
//! `T(x, y) = Q/(2πk R) · exp(−v (R + x) / (2α))`, `R = √(x² + y²)`,
//!
//! where `(x, y)` is measured from the source. The temperature is higher behind the source.
//! A surface flux `q(x', y')` is the superposition of these point sources. The implemented
//! sources are a uniform disc (radius `a`) and a uniform band `|x'| ≤ a`, infinite in `y`
//! and truncated at `|y'| ≤ Y` (the Green's function decays as `exp(−v|y|/(2α))`).
//!
//! Limits used by the tests:
//! - `v → 0`: the disc centre tends to `q a / k` (stationary uniform disc, exact).
//! - `v → ∞` (fast): the surface temperature grows as `v^(−1/2)`. For a band, the centre
//!   approaches the one-dimensional conduction result `2 q √(α a/(π v)) / k`, obtained from
//!   the time convolution `T(t) = (√α/(k√π)) ∫ q(s)/√(t−s) ds` (the derivative of the
//!   step response `2q√(αt/π)/k`) with a flux passage of duration `a/v` before the centre.
//!
//! Not included: the flash temperature of asperities, the second body's own motion, and the
//! Pe-dependent correction of the contact area (PH-25-006 eq. 1, 1′ are separate cards).
//!
//! Terms: PH-25-009

use echo_core::units::{Dim, Dimensionless, Length, Quantity, Temperature, Velocity};
use typenum::consts::{N1, P2, Z0};

use crate::tribology::heating::{HeatFlux, ThermalConductivity};

/// Thermal diffusivity `α = k/(ρc)` (m² s⁻¹).
pub type ThermalDiffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// A surface heat flux moving with the body at `speed`, in a material with conductivity
/// `k` and diffusivity `α`. Terms: PH-25-009
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingSource {
    /// Surface heat flux `q` inside the source region (W m⁻²).
    pub flux: HeatFlux,
    /// Thermal conductivity `k`.
    pub conductivity: ThermalConductivity,
    /// Thermal diffusivity `α`.
    pub diffusivity: ThermalDiffusivity,
    /// Speed `v` of the body relative to the source, in `+x`.
    pub speed: Velocity,
}

/// Temperature rise at `(x, y)` from a uniform disc of radius `radius`, centred at the origin.
/// Polar midpoint quadrature. Terms: PH-25-009
pub fn moving_disc_temperature(
    src: &MovingSource,
    radius: Length,
    x: Length,
    y: Length,
    radial_panels: usize,
    angular_panels: usize,
) -> Temperature {
    let q = src.flux.value();
    let a = radius.value();
    let k = src.conductivity.value();
    let alpha = src.diffusivity.value();
    let v = src.speed.value();
    let (xo, yo) = (x.value(), y.value());
    let dr = a / radial_panels as f64;
    let dphi = 2.0 * std::f64::consts::PI / angular_panels as f64;
    let mut sum = 0.0;
    for i in 0..radial_panels {
        let rp = (i as f64 + 0.5) * dr;
        for j in 0..angular_panels {
            let phi = (j as f64 + 0.5) * dphi;
            let dx = xo - rp * phi.cos();
            let dy = yo - rp * phi.sin();
            let r = (dx * dx + dy * dy).sqrt();
            let g = (-v * (r + dx) / (2.0 * alpha)).exp() / (2.0 * std::f64::consts::PI * k * r);
            sum += g * rp * dr * dphi;
        }
    }
    Temperature::new(q * sum)
}

/// Temperature rise at `(x, y)` from a uniform band `|x'| ≤ half_width`, infinite in `y` and
/// truncated at `|y'| ≤ y_cut`. Midpoint quadrature. Terms: PH-25-009
pub fn moving_band_temperature(
    src: &MovingSource,
    half_width: Length,
    x: Length,
    y: Length,
    y_cut: Length,
    x_panels: usize,
    y_panels: usize,
) -> Temperature {
    let q = src.flux.value();
    let a = half_width.value();
    let k = src.conductivity.value();
    let alpha = src.diffusivity.value();
    let v = src.speed.value();
    let (xo, yo) = (x.value(), y.value());
    let yc = y_cut.value();
    let dx = 2.0 * a / x_panels as f64;
    let dy = 2.0 * yc / y_panels as f64;
    let mut sum = 0.0;
    for i in 0..x_panels {
        let xs = -a + (i as f64 + 0.5) * dx;
        for j in 0..y_panels {
            let ys = -yc + (j as f64 + 0.5) * dy;
            let ddx = xo - xs;
            let ddy = yo - ys;
            let r = (ddx * ddx + ddy * ddy).sqrt();
            let g = (-v * (r + ddx) / (2.0 * alpha)).exp() / (2.0 * std::f64::consts::PI * k * r);
            sum += g * dx * dy;
        }
    }
    Temperature::new(q * sum)
}

/// One-dimensional fast-limit centre temperature of a band of half-width `a` passing at `v`:
/// `2 q √(α a /(π v)) / k`. Terms: PH-25-009
pub fn fast_band_centre_temperature(src: &MovingSource, half_width: Length) -> Temperature {
    let tau = half_width.value() / src.speed.value();
    let dt = 2.0 * src.flux.value() * (src.diffusivity.value() * tau / std::f64::consts::PI).sqrt()
        / src.conductivity.value();
    Temperature::new(dt)
}

/// Slow-limit (Peclet ≪ 1) partition of a constant interface flux into body 1, `k₁/(k₁+k₂)`
/// (card eq. 2b, the same assumption as PH-25-006 eq. 1). Terms: PH-25-009
pub fn partition_slow_into_first(
    k1: ThermalConductivity,
    k2: ThermalConductivity,
) -> Dimensionless {
    Dimensionless::new(k1.value() / (k1.value() + k2.value()))
}

/// Peclet number `Pe = v a / α` for a source of length `a`. Terms: PH-25-009
pub fn peclet_number(
    speed: Velocity,
    length: Length,
    diffusivity: ThermalDiffusivity,
) -> Dimensionless {
    Dimensionless::new(speed.value() * length.value() / diffusivity.value())
}
