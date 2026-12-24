//! The catenary: analytic solution of a uniform inextensible rope under gravity,
//! its arc length and tension, and a numerically relaxed discrete chain.
//!
//! For a rope with constant horizontal tension `H` at its lowest point, the curve
//! above the directrix is `y(x) = a cosh(x / a)` with `a = H / (λ g)`. The curve
//! through two supports is obtained by shifting `x` and `y`.
//!
//! Terms: PH-03-042, PH-03-043

use echo_core::units::{Acceleration, Force, Length, Time};

use super::{KinematicsError, LineDensity, ensure_finite, ensure_positive};

/// Catenary parameter `a = H / (λ g)` in m.
///
/// # Errors
///
/// Rejects a non-positive horizontal force, line density or gravity.
///
/// Terms: PH-03-042, PH-03-043
pub fn catenary_parameter(
    horizontal_tension: Force,
    line_density: LineDensity,
    gravity: Acceleration,
) -> Result<Length, KinematicsError> {
    ensure_positive(horizontal_tension.value(), "horizontal_tension")?;
    ensure_positive(line_density.value(), "line_density")?;
    ensure_positive(gravity.value(), "gravity")?;
    Ok(Length::new(
        horizontal_tension.value() / (line_density.value() * gravity.value()),
    ))
}

/// Height of the catenary above its directrix, `y(x) = a cosh(x / a)`, in m.
///
/// # Errors
///
/// Rejects a non-positive or non-finite `a` and a non-finite `x`.
///
/// Terms: PH-03-043
pub fn catenary_height(parameter: Length, x: Length) -> Result<Length, KinematicsError> {
    ensure_positive(parameter.value(), "parameter")?;
    ensure_finite(x.value(), "x")?;
    let a = parameter.value();
    Ok(Length::new(a * (x.value() / a).cosh()))
}

/// Arc length from the lowest point to `x`, `s(x) = a sinh(x / a)`, in m.
///
/// # Errors
///
/// Rejects a non-positive or non-finite `a` and a non-finite `x`.
///
/// Terms: PH-03-043
pub fn catenary_arc_length(parameter: Length, x: Length) -> Result<Length, KinematicsError> {
    ensure_positive(parameter.value(), "parameter")?;
    ensure_finite(x.value(), "x")?;
    let a = parameter.value();
    Ok(Length::new(a * (x.value() / a).sinh()))
}

/// Tension magnitude at `x`, `T(x) = λ g y(x)` with `y` above the directrix, in N.
///
/// # Errors
///
/// Rejects non-positive parameters or non-finite `x`.
///
/// Terms: PH-03-042, PH-03-043
pub fn catenary_tension(
    parameter: Length,
    x: Length,
    line_density: LineDensity,
    gravity: Acceleration,
) -> Result<Force, KinematicsError> {
    ensure_positive(parameter.value(), "parameter")?;
    ensure_positive(line_density.value(), "line_density")?;
    ensure_positive(gravity.value(), "gravity")?;
    ensure_finite(x.value(), "x")?;
    let a = parameter.value();
    let y = a * (x.value() / a).cosh();
    Ok(Force::new(line_density.value() * gravity.value() * y))
}

/// Analytic catenary through two supports with a given parameter `a`.
///
/// The curve is `y(x) = a cosh((x − x₀) / a) + y₀`; `x₀` and `y₀` are found so
/// that the curve passes through both supports.
///
/// Terms: PH-03-043
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatenaryCurve {
    /// Parameter `a = H / (λ g)` in m.
    pub parameter: Length,
    /// Horizontal shift of the lowest point in m.
    pub x_shift: Length,
    /// Vertical offset of the directrix in m.
    pub y_offset: Length,
}

impl CatenaryCurve {
    /// Fits the catenary of parameter `a` through `end_a` and `end_b`.
    ///
    /// # Errors
    ///
    /// Rejects a non-positive or non-finite `a`, non-finite supports, coincident
    /// horizontal coordinates and a failed bracket search.
    ///
    /// Terms: PH-03-043
    pub fn through_supports(
        parameter: Length,
        end_a: [Length; 2],
        end_b: [Length; 2],
    ) -> Result<Self, KinematicsError> {
        ensure_positive(parameter.value(), "parameter")?;
        for v in [
            end_a[0].value(),
            end_a[1].value(),
            end_b[0].value(),
            end_b[1].value(),
        ] {
            ensure_finite(v, "support")?;
        }
        let a = parameter.value();
        let x1 = end_a[0].value();
        let x2 = end_b[0].value();
        let y1 = end_a[1].value();
        let y2 = end_b[1].value();
        if x2 <= x1 {
            return Err(KinematicsError::OutOfRange { name: "supports" });
        }
        let f = |xs: f64| a * ((x2 - xs) / a).cosh() - a * ((x1 - xs) / a).cosh() - (y2 - y1);
        let mut lo = x1 - 10.0 * a;
        let mut hi = x2 + 10.0 * a;
        let mut flo = f(lo);
        let mut fhi = f(hi);
        let mut bracket_tries = 0;
        while flo * fhi > 0.0 && bracket_tries < 32 {
            lo -= 10.0 * a;
            hi += 10.0 * a;
            flo = f(lo);
            fhi = f(hi);
            bracket_tries += 1;
        }
        if flo * fhi > 0.0 {
            return Err(KinematicsError::NotConverged {
                name: "catenary_support_fit",
            });
        }
        let mut xm = 0.5 * (lo + hi);
        let mut converged = false;
        for _ in 0..120 {
            let fm = f(xm);
            if fm.abs() < 1e-14 * (a + y1.abs() + y2.abs()).max(1.0) {
                converged = true;
                break;
            }
            if flo * fm <= 0.0 {
                hi = xm;
                fhi = fm;
            } else {
                lo = xm;
                flo = fm;
            }
            xm = 0.5 * (lo + hi);
            if (hi - lo).abs() <= 1e-14 * (a.abs() + xm.abs()).max(1.0) {
                converged = true;
                break;
            }
        }
        let _ = fhi;
        if !converged {
            return Err(KinematicsError::NotConverged {
                name: "catenary_support_fit",
            });
        }
        let y_offset = y1 - a * ((x1 - xm) / a).cosh();
        Ok(Self {
            parameter,
            x_shift: Length::new(xm),
            y_offset: Length::new(y_offset),
        })
    }

    /// Height `y(x)` of the curve in m.
    ///
    /// Terms: PH-03-043
    pub fn height(&self, x: Length) -> Length {
        let a = self.parameter.value();
        let arg = (x.value() - self.x_shift.value()) / a;
        Length::new(a * arg.cosh() + self.y_offset.value())
    }

    /// Arc length of the curve between `x1` and `x2` in m.
    ///
    /// Terms: PH-03-043
    pub fn arc_length(&self, x1: Length, x2: Length) -> Length {
        let a = self.parameter.value();
        let s1 = a * ((x1.value() - self.x_shift.value()) / a).sinh();
        let s2 = a * ((x2.value() - self.x_shift.value()) / a).sinh();
        Length::new(s2 - s1)
    }

    /// Tension magnitude at `x`: `λ g a cosh((x − x_shift) / a)`, in N.
    ///
    /// Terms: PH-03-042, PH-03-043
    pub fn tension_at(&self, x: Length, line_density: LineDensity, gravity: Acceleration) -> Force {
        let a = self.parameter.value();
        let arg = (x.value() - self.x_shift.value()) / a;
        Force::new(line_density.value() * gravity.value() * a * arg.cosh())
    }
}

/// Configuration of a discrete chain relaxed to static equilibrium.
///
/// Terms: PH-03-043
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChainConfig {
    /// First fixed support `[x, y]` in m.
    pub end_a: [Length; 2],
    /// Second fixed support `[x, y]` in m.
    pub end_b: [Length; 2],
    /// Number of straight string segments (at least 2).
    pub segments: usize,
    /// Total rope length in m (at least the chord between the supports).
    pub total_length: Length,
    /// Line density in kg m⁻¹ (sets vertex masses and tension scale).
    pub line_density: LineDensity,
    /// Gravitational acceleration magnitude in m s⁻² (downward).
    pub gravity: Acceleration,
    /// Velocity damping fraction per step in `[0, 1)`.
    pub damping: f64,
    /// Time step in s.
    pub dt: Time,
    /// Number of relaxation steps.
    pub steps: usize,
    /// Gauss-Seidel projection passes per step.
    pub projection_passes: usize,
}

/// Relaxes a discrete rope of fixed total length between two supports under
/// gravity and returns the vertices `[x, y]` from `end_a` to `end_b`.
///
/// This is a second, numerical solution of the equilibrium problem of an
/// inextensible uniform rope. It does not use the catenary formula.
///
/// # Errors
///
/// Rejects non-finite inputs, non-positive gravity, length or step, fewer than two
/// segments, a total length shorter than the chord, and damping outside `[0, 1)`.
///
/// Terms: PH-03-042, PH-03-043
pub fn relax_chain(config: &ChainConfig) -> Result<Vec<[Length; 2]>, KinematicsError> {
    ensure_positive(config.total_length.value(), "total_length")?;
    ensure_positive(config.line_density.value(), "line_density")?;
    ensure_positive(config.gravity.value(), "gravity")?;
    ensure_positive(config.dt.value(), "dt")?;
    ensure_finite(config.damping, "damping")?;
    if config.segments < 2 {
        return Err(KinematicsError::OutOfRange { name: "segments" });
    }
    if !(0.0..1.0).contains(&config.damping) {
        return Err(KinematicsError::OutOfRange { name: "damping" });
    }
    if config.projection_passes == 0 || config.steps == 0 {
        return Err(KinematicsError::OutOfRange { name: "iterations" });
    }
    let x1 = config.end_a[0].value();
    let y1 = config.end_a[1].value();
    let x2 = config.end_b[0].value();
    let y2 = config.end_b[1].value();
    for v in [x1, y1, x2, y2] {
        ensure_finite(v, "support")?;
    }
    let chord = ((x2 - x1).powi(2) + (y2 - y1).powi(2)).sqrt();
    if config.total_length.value() < chord * (1.0 - 1e-12) {
        return Err(KinematicsError::OutOfRange {
            name: "total_length",
        });
    }
    let n = config.segments;
    let rest = config.total_length.value() / n as f64;
    let excess = (config.total_length.value() - chord).max(0.0);
    let sag_guess = if chord > 0.0 {
        (3.0 * chord * excess / 8.0).sqrt()
    } else {
        0.0
    };

    let mut points = vec![[0.0_f64; 2]; n + 1];
    for (i, p) in points.iter_mut().enumerate() {
        let s = i as f64 / n as f64;
        let bx = x1 + (x2 - x1) * s;
        let by = y1 + (y2 - y1) * s;
        *p = [bx, by - 4.0 * sag_guess * s * (1.0 - s)];
    }
    points[0] = [x1, y1];
    points[n] = [x2, y2];
    let mut velocities = vec![[0.0_f64; 2]; n + 1];
    let h = config.dt.value();
    let g = config.gravity.value();
    let damping_factor = 1.0 - config.damping;

    for _ in 0..config.steps {
        let previous = points.clone();
        for i in 1..n {
            velocities[i][1] -= g * h;
            velocities[i][0] *= damping_factor;
            velocities[i][1] *= damping_factor;
            points[i][0] += velocities[i][0] * h;
            points[i][1] += velocities[i][1] * h;
        }
        for _ in 0..config.projection_passes {
            for i in 0..n {
                let dx = points[i + 1][0] - points[i][0];
                let dy = points[i + 1][1] - points[i][1];
                let len = (dx * dx + dy * dy).sqrt();
                if len <= 0.0 {
                    continue;
                }
                let correction = (len - rest) / len;
                let w0 = if i == 0 { 0.0 } else { 1.0 };
                let w1 = if i + 1 == n { 0.0 } else { 1.0 };
                let sum = w0 + w1;
                if sum == 0.0 {
                    continue;
                }
                let c0 = correction * w0 / sum;
                let c1 = correction * w1 / sum;
                points[i][0] += dx * c0;
                points[i][1] += dy * c0;
                points[i + 1][0] -= dx * c1;
                points[i + 1][1] -= dy * c1;
            }
        }
        for i in 1..n {
            velocities[i][0] = (points[i][0] - previous[i][0]) / h;
            velocities[i][1] = (points[i][1] - previous[i][1]) / h;
        }
    }
    Ok(points
        .into_iter()
        .map(|p| [Length::new(p[0]), Length::new(p[1])])
        .collect())
}
