//! Underwater sound speed and the SOFAR channel (Munk profile).
//!
//! Munk (1974), *Sound channel in an exponentially stratified ocean, with
//! application to SOFAR*, J. Acoust. Soc. Am. 55, 220–226 (edition not opened
//! in this session; the standard coefficients are marked unverified):
//!
//! ```text
//! c(z) = c_a [ 1 + ε (ζ − 1 + e^(−ζ)) ],   ζ = 2 (z − z_a) / B
//! ```
//!
//! with depth `z` positive downward, axis depth `z_a`, axis sound speed `c_a`,
//! scale depth `B` and dimensionless coefficient `ε`.
//!
//! Ray invariant: `cos θ / c(z) = const` (θ measured from the horizontal,
//! positive downward). A ray turns where `θ = 0`, i.e.
//! `c(z_t) = c_a / cos θ_a`.
//!
//! Terms: PH-17-030

use std::fmt;

use echo_core::units::{Dimensionless, Length, Velocity};

use super::refraction::Slowness;

/// Munk SOFAR profile parameters.
///
/// Terms: PH-17-030
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MunkProfile {
    /// Sound speed at the channel axis `c_a` (m s⁻¹).
    pub axis_sound_speed: Velocity,
    /// Depth of the channel axis `z_a` (m, positive downward).
    pub axis_depth: Length,
    /// Scale depth `B` (m).
    pub scale_depth: Length,
    /// Dimensionless coefficient `ε`.
    pub epsilon: Dimensionless,
}

impl MunkProfile {
    /// Standard Munk coefficients from the card (c_a = 1500 m s⁻¹,
    /// z_a = B = 1300 m, ε = 0.00737). Source values were not re-opened; treat
    /// them as the card's values.
    ///
    /// Terms: PH-17-030
    pub const fn standard() -> Self {
        Self {
            axis_sound_speed: Velocity::new(1500.0),
            axis_depth: Length::new(1300.0),
            scale_depth: Length::new(1300.0),
            epsilon: Dimensionless::new(0.00737),
        }
    }

    fn zeta(&self, depth: Length) -> f64 {
        2.0 * (depth.value() - self.axis_depth.value()) / self.scale_depth.value()
    }

    /// `c(z)` in m s⁻¹.
    ///
    /// Terms: PH-17-030
    pub fn sound_speed(&self, depth: Length) -> Velocity {
        let zeta = self.zeta(depth);
        let shape = zeta - 1.0 + (-zeta).exp();
        Velocity::new(self.axis_sound_speed.value() * (1.0 + self.epsilon.value() * shape))
    }

    /// `dc/dz` in s⁻¹.
    ///
    /// Terms: PH-17-030
    pub fn gradient(&self, depth: Length) -> f64 {
        let zeta = self.zeta(depth);
        let ca = self.axis_sound_speed.value();
        let eps = self.epsilon.value();
        let b = self.scale_depth.value();
        ca * eps * (1.0 - (-zeta).exp()) * (2.0 / b)
    }

    /// `d²c/dz²` at the channel axis, in `m⁻¹ s⁻¹` (used for the paraxial
    /// focusing period). At `ζ = 0`, `d²c/dz² = 4 c_a ε / B²`.
    ///
    /// Terms: PH-17-030
    pub fn axis_second_derivative(&self) -> f64 {
        4.0 * self.axis_sound_speed.value() * self.epsilon.value()
            / self.scale_depth.value().powi(2)
    }
}

/// A point on an underwater ray.
///
/// Terms: PH-17-030
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnderwaterRayState {
    /// Horizontal range (m).
    pub range: Length,
    /// Depth, positive downward (m).
    pub depth: Length,
    /// Angle from the horizontal, positive downward (rad).
    pub angle: Dimensionless,
}

/// Errors from the underwater propagation module.
///
/// Terms: PH-17-030
#[derive(Debug, Clone, PartialEq)]
pub enum UnderwaterError {
    /// Angle outside `(−π/2, π/2)` or zero (no turning depth).
    InvalidAngle,
    /// The requested sound speed has no turning depth in the profile.
    NoTurningDepth,
    /// Non-positive or non-finite sound speed.
    InvalidProfile,
    /// The integration step must be positive.
    InvalidStep,
}

impl fmt::Display for UnderwaterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAngle => f.write_str("invalid ray angle"),
            Self::NoTurningDepth => f.write_str("no turning depth for this sound speed"),
            Self::InvalidProfile => f.write_str("invalid sound-speed profile"),
            Self::InvalidStep => f.write_str("non-positive integration step"),
        }
    }
}

impl std::error::Error for UnderwaterError {}

/// Horizontal ray invariant `cos θ / c`.
///
/// Terms: PH-17-030
pub fn horizontal_invariant(angle: Dimensionless, sound_speed: Velocity) -> Slowness {
    Slowness::new(angle.value().cos() / sound_speed.value())
}

/// Turning sound speed `c_t = c_a / cos θ_a` for a ray leaving the axis at
/// angle `θ_a` from the horizontal.
///
/// Terms: PH-17-030
pub fn turning_sound_speed(
    axis_sound_speed: Velocity,
    axis_angle: Dimensionless,
) -> Result<Velocity, UnderwaterError> {
    let c = axis_angle.value().cos();
    if !c.is_finite() || c <= 0.0 || axis_angle.value().abs() >= std::f64::consts::FRAC_PI_2 {
        return Err(UnderwaterError::InvalidAngle);
    }
    Ok(Velocity::new(axis_sound_speed.value() / c))
}

/// Shallow and deep turning depths `(z_upper, z_lower)` of a Munk ray with
/// invariant `c_t = c_a / cos θ_a`.
///
/// Terms: PH-17-030
pub fn turning_depths(
    profile: &MunkProfile,
    axis_speed: Velocity,
    axis_angle: Dimensionless,
) -> Result<(Length, Length), UnderwaterError> {
    let ct = turning_sound_speed(axis_speed, axis_angle)?.value();
    let ca = profile.sound_speed(profile.axis_depth).value();
    if ct <= ca + 1.0e-12 {
        return Err(UnderwaterError::NoTurningDepth);
    }
    let f = |z: f64| profile.sound_speed(Length::new(z)).value() - ct;
    // Upper root lies between the surface (z = 0) and the axis.
    let z_axis = profile.axis_depth.value();
    let f0 = f(0.0);
    if f0 <= 0.0 {
        // The ray reaches the surface before turning; report the surface as the
        // upper depth only when the surface sound speed equals or exceeds ct.
        return Err(UnderwaterError::NoTurningDepth);
    }
    let upper = bisect(&f, 0.0, z_axis);
    // Lower root: integrator depth increases downward from the axis until f > 0.
    let mut hi = z_axis + 100.0;
    for _ in 0..1000 {
        if f(hi) > 0.0 {
            break;
        }
        hi = z_axis + 1.5 * (hi - z_axis);
    }
    if f(hi) <= 0.0 {
        return Err(UnderwaterError::NoTurningDepth);
    }
    let lower = bisect(&f, z_axis, hi);
    Ok((Length::new(upper), Length::new(lower)))
}

fn bisect(f: &dyn Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let mut flo = f(lo);
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if (fm <= 0.0) == (flo <= 0.0) {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn derivative(
    profile: &MunkProfile,
    state: UnderwaterRayState,
) -> Result<[f64; 3], UnderwaterError> {
    let c = profile.sound_speed(state.depth).value();
    let g = profile.gradient(state.depth);
    if !c.is_finite() || !g.is_finite() || !state.angle.value().is_finite() {
        return Err(UnderwaterError::InvalidProfile);
    }
    if c <= 0.0 {
        return Err(UnderwaterError::InvalidProfile);
    }
    let theta = state.angle.value();
    Ok([theta.cos(), theta.sin(), -(g / c) * theta.cos()])
}

/// Traces an underwater ray with fourth-order Runge–Kutta in arc length.
///
/// `start` is at horizontal range 0; `max_steps` fixes the returned length
/// (`max_steps + 1` states including the start).
///
/// Terms: PH-17-030
pub fn trace_munk_ray(
    profile: &MunkProfile,
    start_depth: Length,
    initial_angle: Dimensionless,
    step: Length,
    max_steps: usize,
) -> Result<Vec<UnderwaterRayState>, UnderwaterError> {
    let h = step.value();
    if !h.is_finite() || h <= 0.0 {
        return Err(UnderwaterError::InvalidStep);
    }
    let mut s = UnderwaterRayState {
        range: Length::new(0.0),
        depth: start_depth,
        angle: initial_angle,
    };
    let mut states = Vec::with_capacity(max_steps + 1);
    states.push(s);
    for _ in 0..max_steps {
        let k1 = derivative(profile, s)?;
        let s2 = UnderwaterRayState {
            range: Length::new(s.range.value() + 0.5 * h * k1[0]),
            depth: Length::new(s.depth.value() + 0.5 * h * k1[1]),
            angle: Dimensionless::new(s.angle.value() + 0.5 * h * k1[2]),
        };
        let k2 = derivative(profile, s2)?;
        let s3 = UnderwaterRayState {
            range: Length::new(s.range.value() + 0.5 * h * k2[0]),
            depth: Length::new(s.depth.value() + 0.5 * h * k2[1]),
            angle: Dimensionless::new(s.angle.value() + 0.5 * h * k2[2]),
        };
        let k3 = derivative(profile, s3)?;
        let s4 = UnderwaterRayState {
            range: Length::new(s.range.value() + h * k3[0]),
            depth: Length::new(s.depth.value() + h * k3[1]),
            angle: Dimensionless::new(s.angle.value() + h * k3[2]),
        };
        let k4 = derivative(profile, s4)?;
        s = UnderwaterRayState {
            range: Length::new(
                s.range.value() + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
            ),
            depth: Length::new(
                s.depth.value() + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
            ),
            angle: Dimensionless::new(
                s.angle.value() + h / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
            ),
        };
        states.push(s);
    }
    Ok(states)
}

/// Distance between successive axis crossings (focus spacing) of paraxial
/// rays in a sound channel with sound speed `c(z) = c_a + ½ c'' (z − z_a)²`.
///
/// The paraxial ray equation is `δ'' + (c''/c_a) δ = 0`, with angular
/// frequency `ω = sqrt(c''/c_a)`; successive foci on the axis are separated by
/// `π/ω = (π/2) B / sqrt(ε)` for the Munk profile.
///
/// Terms: PH-17-030
pub fn paraxial_focus_spacing(profile: &MunkProfile) -> Result<Length, UnderwaterError> {
    let ca = profile.axis_sound_speed.value();
    let c2 = profile.axis_second_derivative();
    if ca <= 0.0 || c2 <= 0.0 {
        return Err(UnderwaterError::InvalidProfile);
    }
    let omega = (c2 / ca).sqrt();
    Ok(Length::new(std::f64::consts::PI / omega))
}

/// Full paraxial ray period `2π/ω` (two focus spacings).
///
/// Terms: PH-17-030
pub fn paraxial_ray_period(profile: &MunkProfile) -> Result<Length, UnderwaterError> {
    let half = paraxial_focus_spacing(profile)?;
    Ok(Length::new(2.0 * half.value()))
}
