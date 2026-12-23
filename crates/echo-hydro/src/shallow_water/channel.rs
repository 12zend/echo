//! Open-channel relations: Manning uniform flow, critical depth, gradually varied flow,
//! and hydraulic-jump (Bélanger) relations.
//!
//! Manning's SI formula is `V = (1/n) R_h^(2/3) S^(1/2)` (Chow, *Open-Channel
//! Hydraulics*, 1959; the edition/table has not been checked here, so the literature
//! attribution is unverified). For a wide rectangular channel `R_h ≈ y`.
//!
//! Hydraulic-jump conjugate depth: `y2 / y1 = (sqrt(1 + 8 Fr1^2) - 1) / 2`, and the
//! energy loss is `(y2 - y1)^3 / (4 y1 y2)` (Chow, 1959; unverified against the text).
//!
//! Terms: PH-05-067, PH-05-068

use echo_core::units::{Acceleration, Area, Length, Velocity};

use super::{ManningRoughness, ShallowWaterError, UnitDischarge};

/// Froude number `Fr = V / sqrt(g y)` of a rectangular section.
///
/// Returns an error for non-positive depth or gravity.
///
/// Terms: PH-05-067, PH-05-068
pub fn froude_number(
    velocity: Velocity<f64>,
    depth: Length<f64>,
    gravity: Acceleration<f64>,
) -> Result<f64, ShallowWaterError> {
    let y = depth.value();
    let g = gravity.value();
    if !y.is_finite() || y <= 0.0 || !g.is_finite() || g <= 0.0 {
        return Err(ShallowWaterError::OutOfRange);
    }
    Ok(velocity.value().abs() / (g * y).sqrt())
}

/// Critical depth `y_c = (q^2 / g)^(1/3)` for a rectangular channel of unit discharge
/// `q`.
///
/// Terms: PH-05-068
pub fn critical_depth(
    unit_discharge: UnitDischarge<f64>,
    gravity: Acceleration<f64>,
) -> Result<Length<f64>, ShallowWaterError> {
    let q = unit_discharge.value();
    let g = gravity.value();
    if !q.is_finite() || q < 0.0 || !g.is_finite() || g <= 0.0 {
        return Err(ShallowWaterError::OutOfRange);
    }
    Ok(Length::new((q * q / g).cbrt()))
}

/// Manning velocity in a wide rectangular channel (`R_h ≈ y`).
///
/// `slope` is the dimensionless bed slope `S > 0`.
///
/// Terms: PH-05-068
pub fn manning_velocity_wide(
    depth: Length<f64>,
    slope: f64,
    roughness: ManningRoughness,
) -> Result<Velocity<f64>, ShallowWaterError> {
    let y = depth.value();
    let n = roughness.value();
    if !y.is_finite()
        || y <= 0.0
        || !slope.is_finite()
        || slope <= 0.0
        || !n.is_finite()
        || n <= 0.0
    {
        return Err(ShallowWaterError::OutOfRange);
    }
    let v = (1.0 / n) * y.powf(2.0 / 3.0) * slope.sqrt();
    Ok(Velocity::new(v))
}

/// Manning velocity in a rectangular channel of finite width (hydraulic radius
/// `R_h = B y / (B + 2 y)`).
///
/// Terms: PH-05-068
pub fn manning_velocity_rectangular(
    depth: Length<f64>,
    width: Length<f64>,
    slope: f64,
    roughness: ManningRoughness,
) -> Result<Velocity<f64>, ShallowWaterError> {
    let y = depth.value();
    let b = width.value();
    let n = roughness.value();
    if !y.is_finite()
        || y <= 0.0
        || !b.is_finite()
        || b <= 0.0
        || !slope.is_finite()
        || slope <= 0.0
        || !n.is_finite()
        || n <= 0.0
    {
        return Err(ShallowWaterError::OutOfRange);
    }
    let r_h = b * y / (b + 2.0 * y);
    Ok(Velocity::new(
        (1.0 / n) * r_h.powf(2.0 / 3.0) * slope.sqrt(),
    ))
}

/// Normal depth of a wide rectangular channel for a given unit discharge:
/// `q = (1/n) y^(5/3) S^(1/2)`.
///
/// Terms: PH-05-068
pub fn normal_depth_wide(
    unit_discharge: UnitDischarge<f64>,
    slope: f64,
    roughness: ManningRoughness,
) -> Result<Length<f64>, ShallowWaterError> {
    let q = unit_discharge.value();
    let n = roughness.value();
    if !q.is_finite() || q < 0.0 || !slope.is_finite() || slope <= 0.0 || !n.is_finite() || n <= 0.0
    {
        return Err(ShallowWaterError::OutOfRange);
    }
    if q == 0.0 {
        return Ok(Length::new(0.0));
    }
    let y = (q * n / slope.sqrt()).powf(3.0 / 5.0);
    Ok(Length::new(y))
}

/// Normal depth of a rectangular channel of width `B` for unit discharge `q`:
/// `q = (1/n) y R_h^(2/3) S^(1/2)`, `R_h = B y / (B + 2 y)`.
///
/// Solved by bisection on the monotone right-hand side.
///
/// Terms: PH-05-068
pub fn normal_depth_rectangular(
    unit_discharge: UnitDischarge<f64>,
    width: Length<f64>,
    slope: f64,
    roughness: ManningRoughness,
) -> Result<Length<f64>, ShallowWaterError> {
    let q = unit_discharge.value();
    let b = width.value();
    let n = roughness.value();
    if !q.is_finite()
        || q < 0.0
        || !b.is_finite()
        || b <= 0.0
        || !slope.is_finite()
        || slope <= 0.0
        || !n.is_finite()
        || n <= 0.0
    {
        return Err(ShallowWaterError::OutOfRange);
    }
    if q == 0.0 {
        return Ok(Length::new(0.0));
    }
    let s_sqrt = slope.sqrt();
    let q_of = |y: f64| -> f64 {
        let r = b * y / (b + 2.0 * y);
        y * (1.0 / n) * r.powf(2.0 / 3.0) * s_sqrt
    };
    let mut lo = 0.0;
    let mut hi = (q * n / s_sqrt).powf(3.0 / 5.0).max(1.0e-6);
    while q_of(hi) < q {
        hi *= 2.0;
        if hi > 1.0e12 {
            return Err(ShallowWaterError::NoConvergence);
        }
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if q_of(mid) < q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(Length::new(0.5 * (lo + hi)))
}

/// Specific energy `E = y + q^2 / (2 g y^2)` of a rectangular channel (per unit
/// width), units m.
///
/// Terms: PH-05-067, PH-05-068
pub fn specific_energy(
    depth: Length<f64>,
    unit_discharge: UnitDischarge<f64>,
    gravity: Acceleration<f64>,
) -> Result<Length<f64>, ShallowWaterError> {
    let y = depth.value();
    let q = unit_discharge.value();
    let g = gravity.value();
    if !y.is_finite() || y <= 0.0 || !q.is_finite() || !g.is_finite() || g <= 0.0 {
        return Err(ShallowWaterError::OutOfRange);
    }
    Ok(Length::new(y + q * q / (2.0 * g * y * y)))
}

/// Momentum function `M = q^2 / (g y) + y^2 / 2` (units m^2) whose equality across a
/// hydraulic jump gives the conjugate-depth relation.
///
/// Terms: PH-05-067
pub fn momentum_function(
    depth: Length<f64>,
    unit_discharge: UnitDischarge<f64>,
    gravity: Acceleration<f64>,
) -> Result<Area<f64>, ShallowWaterError> {
    let y = depth.value();
    let q = unit_discharge.value();
    let g = gravity.value();
    if !y.is_finite() || y <= 0.0 || !q.is_finite() || !g.is_finite() || g <= 0.0 {
        return Err(ShallowWaterError::OutOfRange);
    }
    Ok(Area::new(q * q / (g * y) + 0.5 * y * y))
}

/// Bélanger conjugate depth downstream of a hydraulic jump:
/// `y2 = y1 (sqrt(1 + 8 Fr1^2) - 1) / 2`.
///
/// Requires `Fr1 >= 1`; subcritical upstream flow has no jump (returns `OutOfRange`).
/// At `Fr1 = 1` it returns `y1`.
///
/// Terms: PH-05-067
pub fn conjugate_depth(
    upstream_depth: Length<f64>,
    upstream_froude: f64,
) -> Result<Length<f64>, ShallowWaterError> {
    let y1 = upstream_depth.value();
    if !y1.is_finite() || y1 <= 0.0 || !upstream_froude.is_finite() || upstream_froude < 1.0 {
        return Err(ShallowWaterError::OutOfRange);
    }
    let ratio = 0.5 * ((1.0 + 8.0 * upstream_froude * upstream_froude).sqrt() - 1.0);
    Ok(Length::new(y1 * ratio))
}

/// Specific-energy loss across a jump, `Delta E = (y2 - y1)^3 / (4 y1 y2)` (Chow,
/// 1959; unverified against the text).
///
/// Terms: PH-05-067
pub fn hydraulic_jump_energy_loss(
    upstream_depth: Length<f64>,
    downstream_depth: Length<f64>,
) -> Result<Length<f64>, ShallowWaterError> {
    let y1 = upstream_depth.value();
    let y2 = downstream_depth.value();
    if !y1.is_finite() || y1 <= 0.0 || !y2.is_finite() || y2 <= 0.0 {
        return Err(ShallowWaterError::OutOfRange);
    }
    let d = y2 - y1;
    Ok(Length::new(d * d * d / (4.0 * y1 * y2)))
}

/// Complete hydraulic-jump state from an upstream depth and velocity.
///
/// Terms: PH-05-067
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydraulicJump {
    /// Upstream depth `y1`.
    pub upstream_depth: Length<f64>,
    /// Downstream (conjugate) depth `y2`.
    pub downstream_depth: Length<f64>,
    /// Upstream velocity `V1`.
    pub upstream_velocity: Velocity<f64>,
    /// Downstream velocity `V2 = q / y2`.
    pub downstream_velocity: Velocity<f64>,
    /// Upstream Froude number `Fr1`.
    pub upstream_froude: f64,
    /// Downstream Froude number `Fr2`.
    pub downstream_froude: f64,
    /// Energy loss `E1 - E2`.
    pub energy_loss: Length<f64>,
}

/// Computes the conjugate state and energy loss of a hydraulic jump from upstream
/// depth and velocity. Requires supercritical upstream flow (`Fr1 >= 1`).
///
/// Terms: PH-05-067
pub fn hydraulic_jump(
    upstream_depth: Length<f64>,
    upstream_velocity: Velocity<f64>,
    gravity: Acceleration<f64>,
) -> Result<HydraulicJump, ShallowWaterError> {
    let y1 = upstream_depth.value();
    let u1 = upstream_velocity.value();
    let fr1 = froude_number(upstream_velocity, upstream_depth, gravity)?;
    if fr1 < 1.0 || !u1.is_finite() {
        return Err(ShallowWaterError::OutOfRange);
    }
    let y2 = conjugate_depth(upstream_depth, fr1)?;
    let q = y1 * u1;
    let u2 = Velocity::new(q / y2.value());
    let fr2 = froude_number(u2, y2, gravity)?;
    let loss = hydraulic_jump_energy_loss(upstream_depth, y2)?;
    Ok(HydraulicJump {
        upstream_depth,
        downstream_depth: y2,
        upstream_velocity,
        downstream_velocity: u2,
        upstream_froude: fr1,
        downstream_froude: fr2,
        energy_loss: loss,
    })
}

/// Slope of the water-surface profile `dy/dx = (S0 - Sf) / (1 - Fr^2)` for a wide
/// rectangular channel with Manning friction.
///
/// `S_f = n^2 q^2 / y^(10/3)` and `Fr^2 = q^2 / (g y^3)`. Returns `OutOfRange` at
/// the critical point `Fr = 1` (the denominator vanishes).
///
/// Terms: PH-05-068
pub fn gvf_slope_wide(
    depth: Length<f64>,
    unit_discharge: UnitDischarge<f64>,
    gravity: Acceleration<f64>,
    bed_slope: f64,
    roughness: ManningRoughness,
) -> Result<f64, ShallowWaterError> {
    let y = depth.value();
    let q = unit_discharge.value();
    let g = gravity.value();
    let n = roughness.value();
    if !y.is_finite()
        || y <= 0.0
        || !q.is_finite()
        || !g.is_finite()
        || g <= 0.0
        || !bed_slope.is_finite()
        || bed_slope < 0.0
        || !n.is_finite()
        || n <= 0.0
    {
        return Err(ShallowWaterError::OutOfRange);
    }
    let sf = n * n * q * q / y.powf(10.0 / 3.0);
    let fr2 = q * q / (g * y * y * y);
    let denom = 1.0 - fr2;
    if denom.abs() < 1.0e-14 {
        return Err(ShallowWaterError::OutOfRange);
    }
    Ok((bed_slope - sf) / denom)
}

/// Integrates the wide-channel gradually-varied-flow profile from `depth0` at
/// `x = 0` to `x = delta_x` with `steps` classical RK4 steps.
///
/// Returns the depth at `x = delta_x`.
///
/// Terms: PH-05-068
#[allow(clippy::too_many_arguments)]
pub fn gvf_profile_wide_rk4(
    depth0: Length<f64>,
    unit_discharge: UnitDischarge<f64>,
    gravity: Acceleration<f64>,
    bed_slope: f64,
    roughness: ManningRoughness,
    delta_x: Length<f64>,
    steps: usize,
) -> Result<Length<f64>, ShallowWaterError> {
    if steps == 0 || !delta_x.value().is_finite() {
        return Err(ShallowWaterError::InvalidGrid);
    }
    let h = delta_x.value() / steps as f64;
    let mut y = depth0.value();
    let slope = |yy: f64| -> Result<f64, ShallowWaterError> {
        gvf_slope_wide(
            Length::new(yy),
            unit_discharge,
            gravity,
            bed_slope,
            roughness,
        )
    };
    for _ in 0..steps {
        let k1 = slope(y)?;
        let k2 = slope(y + 0.5 * h * k1)?;
        let k3 = slope(y + 0.5 * h * k2)?;
        let k4 = slope(y + h * k3)?;
        y += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        if !y.is_finite() || y <= 0.0 {
            return Err(ShallowWaterError::OutOfRange);
        }
    }
    Ok(Length::new(y))
}
