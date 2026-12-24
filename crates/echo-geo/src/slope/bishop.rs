//! Simplified Bishop method for a circular slip surface (card PH-13-016, tier T2 of the slope).
//!
//! The slip surface is a circle with centre `(x_c, y_c)` and radius `R`, and the lower arc is
//! the slip base. The ground is a plane `y = a − tan β · x`. The sliding mass is cut into vertical
//! slices of equal width `b`. For slice `i` with midpoint `x_i`:
//!
//! - `sin α_i = (x_c − x_i) / R` (positive where gravity drives the slice),
//! - the weight `W_i = γ h_i b` with `h_i` the height between the ground and the arc,
//! - the pore thrust `u_i b` with `u_i = r_u γ h_i`.
//!
//! The factor of safety is the fixed point of the simplified Bishop equation
//!
//! `FS = Σ [c' b + (W − u b) tan φ'] / m_α  /  Σ W sin α`, with `m_α = cos α + sin α tan φ' / FS`.
//!
//! Source: Bishop, A. W. (1955), "The use of the slip circle in the stability analysis of slopes",
//! Géotechnique 5(1). Unverified: the text was not opened for this implementation.
//!
//! The geometry must have the slices lie within the arc and below the ground. Otherwise an error is
//! returned.
//!
//! Terms: PH-13-016

use echo_core::units::{Dimensionless, Length, Pressure};

use super::{SlopeError, UnitWeight, check_non_negative, check_positive};

/// Circular slip surface.
///
/// Terms: PH-13-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CircularSlip {
    /// Horizontal position of the centre.
    pub center_x: Length,
    /// Vertical position of the centre.
    pub center_y: Length,
    /// Radius of the slip circle.
    pub radius: Length,
}

/// Plane ground surface `y = intercept − gradient · x`, with `gradient = tan β`.
///
/// Terms: PH-13-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaneGround {
    /// Height of the ground at `x = 0`.
    pub intercept: Length,
    /// Downslope gradient `tan β` (dimensionless, `β > 0` for a descent in `+x`).
    pub gradient: f64,
}

/// Soil strength of the slip surface, with the pore pressure as a ratio.
///
/// Terms: PH-13-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlipStrength {
    /// Effective cohesion `c'` (Pa).
    pub cohesion: Pressure,
    /// Effective friction angle `φ'` (rad).
    pub friction_angle: f64,
    /// Unit weight `γ` of the soil (N m⁻³).
    pub unit_weight: UnitWeight,
    /// Pore pressure ratio `r_u = u / (γ h)` (dimensionless, in `[0, 1]`).
    pub pore_ratio: f64,
}

/// Iteration limit and tolerance of the fixed point of the Bishop equation.
const MAX_ITERATIONS: usize = 500;
const TOLERANCE: f64 = 1e-13;

/// Factor of safety of the circular slip `circle` in `ground`, cutting the window
/// `[x_start, x_end]` into `slices` slices.
///
/// # Errors
///
/// Returns [`SlopeError`] when the slice count is zero, the window is empty, a slice lies outside
/// the circle or above the ground, the driving moment is not positive, or the iteration does not
/// converge.
///
/// Terms: PH-13-016
pub fn factor_of_safety(
    circle: &CircularSlip,
    ground: &PlaneGround,
    strength: &SlipStrength,
    x_start: Length,
    x_end: Length,
    slices: usize,
) -> Result<Dimensionless, SlopeError> {
    if slices == 0 {
        return Err(SlopeError("slice count must be at least one".into()));
    }
    let (xs, xe) = (x_start.value(), x_end.value());
    if !(xe > xs && xs.is_finite() && xe.is_finite()) {
        return Err(SlopeError("the window must be finite and non-empty".into()));
    }
    let r = circle.radius.value();
    check_positive("radius", r)?;
    check_non_negative("cohesion", strength.cohesion.value())?;
    check_positive("unit weight", strength.unit_weight.value())?;
    if !(0.0..=1.0).contains(&strength.pore_ratio) {
        return Err(SlopeError("pore pressure ratio must be in [0, 1]".into()));
    }
    let (xc, yc) = (circle.center_x.value(), circle.center_y.value());
    let gamma = strength.unit_weight.value();
    let c = strength.cohesion.value();
    let tan_phi = strength.friction_angle.tan();
    let width = (xe - xs) / slices as f64;

    // Per slice: (weight, sin α, cos α, pore thrust, width).
    let mut sl = Vec::with_capacity(slices);
    for i in 0..slices {
        let x = xs + (i as f64 + 0.5) * width;
        let dx = x - xc;
        if dx.abs() >= r {
            return Err(SlopeError(format!(
                "slice at x = {x} lies outside the circle"
            )));
        }
        let base = yc - (r * r - dx * dx).sqrt();
        let top = ground.intercept.value() - ground.gradient * x;
        let height = top - base;
        if height <= 0.0 {
            return Err(SlopeError(format!(
                "slice at x = {x} lies above the ground"
            )));
        }
        let sin_a = -dx / r;
        let cos_a = (1.0 - sin_a * sin_a).sqrt();
        let weight = gamma * height * width;
        let pore = strength.pore_ratio * gamma * height * width;
        sl.push((weight, sin_a, cos_a, pore));
    }
    let driving: f64 = sl.iter().map(|&(w, s, _, _)| w * s).sum();
    if driving <= 0.0 {
        return Err(SlopeError("the driving moment is not positive".into()));
    }

    let mut fs = 1.0_f64;
    for _ in 0..MAX_ITERATIONS {
        let mut resisting = 0.0;
        for &(w, s, co, pore) in &sl {
            let m_alpha = co + s * tan_phi / fs;
            resisting += (c * width + (w - pore) * tan_phi) / m_alpha;
        }
        let next = resisting / driving;
        if (next - fs).abs() <= TOLERANCE * next.abs().max(1.0) {
            return Ok(Dimensionless::new(next));
        }
        fs = next;
    }
    Err(SlopeError("the Bishop iteration did not converge".into()))
}
