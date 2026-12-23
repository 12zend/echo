//! Supersonic flight: Mach cone, normal-shock relations and weak-shock N-wave
//! evolution.
//!
//! T0 Mach cone: `μ = arcsin(1 / M)` for `M = V / c > 1` (Lighthill, *Waves in
//! Fluids*, 1978; edition not checked here — unverified).
//!
//! T1 weak-shock N-wave: in planar geometry the inviscid Burgers equation
//! `∂u/∂t + ∂(u²/2)/∂x = 0` has the self-similar N-wave
//!
//! ```text
//! u = x / t  for |x| < x_s(t),    x_s = sqrt(2 A t),
//! ```
//!
//! where `A = ∫_{u>0} u dx` is the conserved positive-lobe area. Hence the
//! width grows as `t^{1/2}` and the peak amplitude decays as `t^{−1/2}`.
//! Whitham (1952) gives the more general F-function form (edition not checked
//! here — unverified); the Burgers asymptotics tested here are the planar
//! weak-shock limit.
//!
//! Terms: PH-17-026

use std::fmt;

use echo_core::units::{Dim, Quantity};
use echo_core::units::{Dimensionless, Length, Time, Velocity};
use typenum::consts::{N1, P2, Z0};

/// `∫ u dx` for a velocity waveform: m² s⁻¹.
///
/// Terms: PH-17-026
pub type VelocityLength = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, f64>;

/// Errors from the sonic-boom module.
///
/// Terms: PH-17-026
#[derive(Debug, Clone, PartialEq)]
pub enum BoomError {
    /// The Mach number must be strictly greater than one.
    MachNotSupersonic,
    /// A non-finite or non-physical input.
    InvalidState,
    /// Grid spacing or time step is not positive/finite.
    InvalidGrid,
    /// The ratio of specific heats must exceed one.
    InvalidGamma,
}

impl fmt::Display for BoomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MachNotSupersonic => f.write_str("Mach number is not supersonic"),
            Self::InvalidState => f.write_str("invalid sonic-boom state"),
            Self::InvalidGrid => f.write_str("invalid grid spacing or time step"),
            Self::InvalidGamma => f.write_str("ratio of specific heats must exceed one"),
        }
    }
}

impl std::error::Error for BoomError {}

/// Mach-cone half-angle `μ = arcsin(1 / M)` measured from the flight direction.
///
/// Terms: PH-17-026
pub fn mach_angle(mach: Dimensionless) -> Result<Dimensionless, BoomError> {
    let m = mach.value();
    if !m.is_finite() {
        return Err(BoomError::InvalidState);
    }
    if m <= 1.0 {
        return Err(BoomError::MachNotSupersonic);
    }
    Ok(Dimensionless::new((1.0 / m).asin()))
}

/// Radius of the Mach cone behind the flight path at axial distance `behind`
/// from the apex: `r = behind · tan μ`.
///
/// Terms: PH-17-026
pub fn mach_cone_radius(behind: Length, mach: Dimensionless) -> Result<Length, BoomError> {
    let mu = mach_angle(mach)?.value();
    if behind.value() < 0.0 || !behind.value().is_finite() {
        return Err(BoomError::InvalidState);
    }
    Ok(Length::new(behind.value() * mu.tan()))
}

/// Downstream normal-shock state relative to the upstream state.
///
/// Terms: PH-17-026
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalShock {
    /// Static pressure ratio `p₂ / p₁`.
    pub pressure_ratio: f64,
    /// Static density ratio `ρ₂ / ρ₁`.
    pub density_ratio: f64,
    /// Static temperature ratio `T₂ / T₁`.
    pub temperature_ratio: f64,
    /// Downstream Mach number `M₂`.
    pub downstream_mach: f64,
}

/// Ideal-gas normal-shock jump relations for upstream Mach number `M > 1`.
///
/// Terms: PH-17-026
pub fn normal_shock_relations(
    mach: Dimensionless,
    gamma: Dimensionless,
) -> Result<NormalShock, BoomError> {
    let m = mach.value();
    let g = gamma.value();
    if !m.is_finite() || m <= 1.0 {
        return Err(BoomError::MachNotSupersonic);
    }
    if !g.is_finite() || g <= 1.0 {
        return Err(BoomError::InvalidGamma);
    }
    let m2 = m * m;
    let pressure_ratio = 1.0 + 2.0 * g / (g + 1.0) * (m2 - 1.0);
    let density_ratio = (g + 1.0) * m2 / (2.0 + (g - 1.0) * m2);
    let temperature_ratio = pressure_ratio / density_ratio;
    let downstream_mach_sq = (1.0 + 0.5 * (g - 1.0) * m2) / (g * m2 - 0.5 * (g - 1.0));
    if downstream_mach_sq <= 0.0 || !downstream_mach_sq.is_finite() {
        return Err(BoomError::InvalidState);
    }
    Ok(NormalShock {
        pressure_ratio,
        density_ratio,
        temperature_ratio,
        downstream_mach: downstream_mach_sq.sqrt(),
    })
}

fn godunov_flux(ul: f64, ur: f64) -> f64 {
    if ul <= ur {
        if ul < 0.0 && ur > 0.0 {
            0.0
        } else {
            let fl = 0.5 * ul * ul;
            let fr = 0.5 * ur * ur;
            fl.min(fr)
        }
    } else {
        let fl = 0.5 * ul * ul;
        let fr = 0.5 * ur * ur;
        fl.max(fr)
    }
}

/// One explicit conservative step of the planar inviscid Burgers equation
/// `∂u/∂t + ∂(u²/2)/∂x = 0` using the exact Godunov (upwind) flux.
///
/// `u` holds cell averages of the velocity perturbation; the domain boundaries
/// are driven with zero perturbation at the interfaces. The caller is expected
/// to respect the CFL condition `dt · max|u| / dx ≤ 1`.
///
/// Terms: PH-17-026
pub fn burgers_godunov_step(u: &mut [f64], dx: Length, dt: Time) -> Result<(), BoomError> {
    let h = dx.value();
    let d = dt.value();
    if !h.is_finite() || h <= 0.0 || !d.is_finite() || d <= 0.0 {
        return Err(BoomError::InvalidGrid);
    }
    if u.len() < 2 {
        return Ok(());
    }
    let n = u.len();
    let mut flux = Vec::with_capacity(n + 1);
    // Left boundary: zero ghost state.
    flux.push(godunov_flux(0.0, u[0]));
    for i in 0..n - 1 {
        flux.push(godunov_flux(u[i], u[i + 1]));
    }
    // Right boundary: zero ghost state.
    flux.push(godunov_flux(u[n - 1], 0.0));
    let lambda = d / h;
    for i in 0..n {
        u[i] -= lambda * (flux[i + 1] - flux[i]);
    }
    Ok(())
}

/// Self-similar planar N-wave width `x_s = sqrt(2 A t)` for conserved positive
/// lobe area `A` and time `t`.
///
/// Terms: PH-17-026
pub fn n_wave_self_similar_width(
    positive_area: VelocityLength,
    time: Time,
) -> Result<Length, BoomError> {
    let a = positive_area.value();
    let t = time.value();
    if !a.is_finite() || a <= 0.0 || !t.is_finite() || t <= 0.0 {
        return Err(BoomError::InvalidState);
    }
    Ok(Length::new((2.0 * a * t).sqrt()))
}

/// Self-similar planar N-wave peak perturbation velocity `u_s = sqrt(2 A / t)`.
///
/// Terms: PH-17-026
pub fn n_wave_self_similar_amplitude(
    positive_area: VelocityLength,
    time: Time,
) -> Result<Velocity, BoomError> {
    let a = positive_area.value();
    let t = time.value();
    if !a.is_finite() || a <= 0.0 || !t.is_finite() || t <= 0.0 {
        return Err(BoomError::InvalidState);
    }
    Ok(Velocity::new((2.0 * a / t).sqrt()))
}
