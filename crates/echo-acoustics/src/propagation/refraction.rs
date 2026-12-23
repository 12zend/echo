//! Geometric-acoustics refraction in a stratified atmosphere.
//!
//! In a layered medium whose sound speed depends only on height `z`, the ray
//! equation `d/ds (n dr/ds) = ∇n` with `n = c_ref / c(z)` gives the Snell
//! invariant
//!
//! ```text
//! p = cos(α) / c(z) = const
//! ```
//!
//! where `α` is the angle from the horizontal. The ray tangent obeys
//!
//! ```text
//! dx/ds = cos α,   dz/ds = sin α,   dα/ds = −(dc/dz) cos α / c(z).
//! ```
//!
//! For a constant gradient `g = dc/dz` the curvature is constant,
//! `dα/ds = −g p`, so each ray is a circular arc of radius
//! `R = c / (|g| cos α)`.
//!
//! Wind is included at the effective-sound-speed level of PH-17-008 T2,
//! `c_eff = c + U·n`; for rays along a horizontal direction this is
//! `c_eff(z) = c(z) + U_x(z) cos(ψ)` where `ψ` is the heading relative to the
//! wind.
//!
//! Terms: PH-17-008, PH-17-029

use std::fmt;

use echo_core::units::{Dim, Frequency, Length, Quantity, Velocity};
use typenum::consts::{N1, P1, Z0};

/// Slowness `s m⁻¹` (`L⁻¹ T`), e.g. the Snell invariant `cos α / c`.
///
/// Terms: PH-17-008
pub type Slowness = Quantity<Dim<N1, Z0, P1, Z0, Z0, Z0, Z0>, f64>;
/// `dc/dz` in `s⁻¹`; its dimension is inverse time.
///
/// Terms: PH-17-008
pub type SoundSpeedGradient = Frequency;

/// A one-dimensional sound-speed profile `c(z)`.
///
/// Terms: PH-17-008
pub trait SoundSpeedProfile {
    /// Sound speed at height `z` (m).
    ///
    /// Terms: PH-17-008
    fn sound_speed(&self, height: Length) -> Velocity;
    /// Vertical gradient `dc/dz` at height `z` (s⁻¹).
    ///
    /// Terms: PH-17-008
    fn gradient(&self, height: Length) -> SoundSpeedGradient;
}

/// Constant-gradient sound speed `c(z) = c₀ + g z`.
///
/// Terms: PH-17-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearGradient {
    /// Sound speed at `z = 0` (m s⁻¹).
    pub sound_speed_at_zero: Velocity,
    /// `dc/dz` (s⁻¹, stored as a [`Frequency`]).
    pub gradient: SoundSpeedGradient,
}

impl SoundSpeedProfile for LinearGradient {
    fn sound_speed(&self, height: Length) -> Velocity {
        Velocity::new(self.sound_speed_at_zero.value() + self.gradient.value() * height.value())
    }

    fn gradient(&self, _height: Length) -> SoundSpeedGradient {
        self.gradient
    }
}

/// Linear wind profile `U(z) = U₀ + (dU/dz) z` along one horizontal direction.
///
/// Terms: PH-17-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindProfile {
    /// Wind speed at `z = 0` (m s⁻¹).
    pub wind_at_zero: Velocity,
    /// `dU/dz` (s⁻¹).
    pub gradient: Frequency,
}

/// Effective sound speed `c_eff(z) = c(z) + U(z) cos(ψ)`.
///
/// `direction_cosine` is `+1` for propagation downwind, `−1` upwind, and an
/// intermediate cosine for oblique headings.
///
/// Terms: PH-17-008
#[derive(Clone, Copy)]
pub struct EffectiveSoundSpeed<'a> {
    /// Still-air temperature profile.
    pub base: &'a dyn SoundSpeedProfile,
    /// Horizontal wind profile.
    pub wind: WindProfile,
    /// Cosine of the angle between the propagation heading and the wind.
    pub direction_cosine: f64,
}

impl EffectiveSoundSpeed<'_> {
    fn wind_at(&self, height: Length) -> f64 {
        self.wind.wind_at_zero.value() + self.wind.gradient.value() * height.value()
    }
}

impl SoundSpeedProfile for EffectiveSoundSpeed<'_> {
    fn sound_speed(&self, height: Length) -> Velocity {
        Velocity::new(
            self.base.sound_speed(height).value() + self.wind_at(height) * self.direction_cosine,
        )
    }

    fn gradient(&self, height: Length) -> SoundSpeedGradient {
        Frequency::new(
            self.base.gradient(height).value() + self.wind.gradient.value() * self.direction_cosine,
        )
    }
}

/// A point on a ray.
///
/// Terms: PH-17-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayState {
    /// Horizontal position (m).
    pub x: Length,
    /// Height (m).
    pub height: Length,
    /// Angle from the horizontal, positive upward (rad).
    pub angle: echo_core::units::Dimensionless,
}

/// Errors from the refraction module.
///
/// Terms: PH-17-008
#[derive(Debug, Clone, PartialEq)]
pub enum RayError {
    /// The sound speed became non-positive inside the traced region.
    NonPositiveSoundSpeed,
    /// A non-finite value was encountered.
    NonFinite,
    /// The integration step must be positive.
    InvalidStep,
    /// No refracted ray exists (for example total internal reflection).
    NoRealRay,
    /// A gradient or angle makes the formula singular.
    Degenerate,
}

impl fmt::Display for RayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositiveSoundSpeed => f.write_str("sound speed is not positive"),
            Self::NonFinite => f.write_str("non-finite ray state"),
            Self::InvalidStep => f.write_str("non-positive integration step"),
            Self::NoRealRay => f.write_str("no real refracted ray"),
            Self::Degenerate => f.write_str("degenerate ray geometry"),
        }
    }
}

impl std::error::Error for RayError {}

/// Snell invariant `cos α / c` for a ray making angle `angle` from the
/// horizontal in a layer of speed `speed`.
///
/// Terms: PH-17-008
pub fn snell_invariant(angle: echo_core::units::Dimensionless, speed: Velocity) -> Slowness {
    Slowness::new(angle.value().cos() / speed.value())
}

/// Refraction angle measured from the normal: `sin θ₂ = sin θ₁ c₂ / c₁`.
///
/// Returns [`RayError::NoRealRay`] when `|sin θ₂| > 1`.
///
/// Terms: PH-17-008
pub fn snell_refraction_angle(
    incidence_from_normal: echo_core::units::Dimensionless,
    speed1: Velocity,
    speed2: Velocity,
) -> Result<echo_core::units::Dimensionless, RayError> {
    let s = incidence_from_normal.value().sin() * speed2.value() / speed1.value();
    if s.abs() > 1.0 || !s.is_finite() {
        return Err(RayError::NoRealRay);
    }
    Ok(echo_core::units::Dimensionless::new(s.asin()))
}

/// Radius of curvature `R = c / (|g| cos α)` of a ray in a linear gradient.
///
/// Terms: PH-17-008
pub fn curvature_radius(
    sound_speed: Velocity,
    gradient: SoundSpeedGradient,
    angle_from_horizontal: echo_core::units::Dimensionless,
) -> Result<Length, RayError> {
    let g = gradient.value();
    let ca = angle_from_horizontal.value().cos();
    if g == 0.0
        || ca.abs() < 1.0e-12
        || !g.is_finite()
        || !ca.is_finite()
        || sound_speed.value() <= 0.0
    {
        return Err(RayError::Degenerate);
    }
    Ok(Length::new(sound_speed.value() / (g.abs() * ca)))
}

fn derivative(profile: &dyn SoundSpeedProfile, state: RayState) -> Result<[f64; 3], RayError> {
    let c = profile.sound_speed(state.height).value();
    let g = profile.gradient(state.height).value();
    if !c.is_finite() || !g.is_finite() || !state.angle.value().is_finite() {
        return Err(RayError::NonFinite);
    }
    if c <= 0.0 {
        return Err(RayError::NonPositiveSoundSpeed);
    }
    let a = state.angle.value();
    Ok([a.cos(), a.sin(), -(g / c) * a.cos()])
}

/// Traces a ray for `max_steps` fourth-order Runge–Kutta steps of arc length
/// `step`, returning the starting point followed by the successive states.
///
/// Terms: PH-17-008
pub fn trace_ray(
    profile: &dyn SoundSpeedProfile,
    start: RayState,
    step: Length,
    max_steps: usize,
) -> Result<Vec<RayState>, RayError> {
    let h = step.value();
    if !h.is_finite() || h <= 0.0 {
        return Err(RayError::InvalidStep);
    }
    let mut states = Vec::with_capacity(max_steps + 1);
    let mut s = start;
    states.push(s);
    for _ in 0..max_steps {
        let k1 = derivative(profile, s)?;
        let s2 = RayState {
            x: Length::new(s.x.value() + 0.5 * h * k1[0]),
            height: Length::new(s.height.value() + 0.5 * h * k1[1]),
            angle: echo_core::units::Dimensionless::new(s.angle.value() + 0.5 * h * k1[2]),
        };
        let k2 = derivative(profile, s2)?;
        let s3 = RayState {
            x: Length::new(s.x.value() + 0.5 * h * k2[0]),
            height: Length::new(s.height.value() + 0.5 * h * k2[1]),
            angle: echo_core::units::Dimensionless::new(s.angle.value() + 0.5 * h * k2[2]),
        };
        let k3 = derivative(profile, s3)?;
        let s4 = RayState {
            x: Length::new(s.x.value() + h * k3[0]),
            height: Length::new(s.height.value() + h * k3[1]),
            angle: echo_core::units::Dimensionless::new(s.angle.value() + h * k3[2]),
        };
        let k4 = derivative(profile, s4)?;
        s = RayState {
            x: Length::new(s.x.value() + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])),
            height: Length::new(
                s.height.value() + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
            ),
            angle: echo_core::units::Dimensionless::new(
                s.angle.value() + h / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
            ),
        };
        states.push(s);
    }
    Ok(states)
}

/// Horizontal distance along the ground to the edge of the geometric shadow for
/// a point source at `source_height` above a reflecting ground, when the
/// atmosphere has an upward-refracting linear gradient `g = dc/dz < 0`.
///
/// The limiting ray grazes the ground. Its circle of radius
/// `R = c/|g|` (at horizontal launch) has the tangent condition
/// `z_s = (c₀/|g|)(sec β − 1)`, giving the shadow-boundary distance
/// `x_s = (c₀/|g|) sqrt((1 + |g| z_s / c₀)² − 1)`.
///
/// Returns [`RayError::NoRealRay`] when `gradient >= 0` (no upward refraction).
///
/// Terms: PH-17-029
pub fn shadow_boundary_distance(
    source_height: Length,
    sound_speed_at_ground: Velocity,
    gradient: SoundSpeedGradient,
) -> Result<Length, RayError> {
    let g = gradient.value();
    let c0 = sound_speed_at_ground.value();
    let zs = source_height.value();
    if c0 <= 0.0 || zs < 0.0 {
        return Err(RayError::Degenerate);
    }
    if g >= 0.0 {
        return Err(RayError::NoRealRay);
    }
    let ag = g.abs();
    let sec_minus_one = ag * zs / c0;
    let x = c0 / ag * ((1.0 + sec_minus_one).powi(2) - 1.0).sqrt();
    Ok(Length::new(x))
}
