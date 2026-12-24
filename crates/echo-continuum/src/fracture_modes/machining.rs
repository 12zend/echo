//! Puncture of thin sheets and orthogonal cutting (`PH-04-052`, `PH-04-053`).
//!
//! Puncture is limited to the household / workshop range of the card: a rigid
//! intruder of given cross-section opens a hole of the same area in a thin
//! sheet; no ballistic or armour formulas are implemented.
//!
//! Terms: PH-04-052 PH-04-053

use echo_core::units::{Area, Dimensionless, Force, Length, Pressure};

use super::{FractureError, Result};

/// Signed area of a simple polygon in the plane; vertices are `[x, y]` in metres.
/// The absolute area is returned as a typed [`Area`].
///
/// Terms: PH-04-052
pub fn polygon_area(vertices: &[[f64; 2]]) -> Result<Area> {
    if vertices.len() < 3 {
        return Err(FractureError::InvalidParameter(
            "a polygon needs at least three vertices",
        ));
    }
    let mut sum = 0.0_f64;
    for (i, a) in vertices.iter().enumerate() {
        let b = vertices[(i + 1) % vertices.len()];
        if !(a[0].is_finite() && a[1].is_finite() && b[0].is_finite() && b[1].is_finite()) {
            return Err(FractureError::InvalidParameter(
                "polygon vertices must be finite",
            ));
        }
        sum += a[0] * b[1] - b[0] * a[1];
    }
    Ok(Area::new(0.5 * sum.abs()))
}

fn point_in_polygon(p: [f64; 2], polygon: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = polygon.len();
    for i in 0..n {
        let a = polygon[i];
        let b = polygon[(i + 1) % n];
        let crosses = (a[1] > p[1]) != (b[1] > p[1]);
        if crosses {
            let x_at = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x_at {
                inside = !inside;
            }
        }
    }
    inside
}

fn distance_point_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 0.0 {
        return ((p[0] - a[0]).powi(2) + (p[1] - a[1]).powi(2)).sqrt();
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    let cx = a[0] + t * dx;
    let cy = a[1] + t * dy;
    ((p[0] - cx).powi(2) + (p[1] - cy).powi(2)).sqrt()
}

fn distance_to_polygon(p: [f64; 2], polygon: &[[f64; 2]]) -> f64 {
    let n = polygon.len();
    let mut best = f64::INFINITY;
    for i in 0..n {
        let d = distance_point_segment(p, polygon[i], polygon[(i + 1) % n]);
        if d < best {
            best = d;
        }
    }
    best
}

/// Result of rasterising a punctured sheet on a square grid.
///
/// Terms: PH-04-052
#[derive(Debug, Clone, PartialEq)]
pub struct PunctureField {
    /// Grid side length.
    pub grid: usize,
    /// Cell width (m).
    pub cell_size_m: f64,
    /// State per cell in row order: 0 = hole, 0.5 = torn edge, 1 = intact.
    pub state: Vec<f64>,
    /// Area of cells whose centres lie inside the intruder cross-section.
    pub hole_area: Area,
    /// Area of the damaged / torn edge band around the hole.
    pub damaged_area: Area,
}

/// Rasterises the puncture of a thin sheet by a rigid intruder whose
/// cross-section is `polygon` (metres, in a sheet square of side `extent`).
///
/// A cell is a hole when its centre lies inside the intruder (T1 geometry:
/// hole area equals intruder cross-section area as the grid is refined). The
/// surrounding torn band has width `process_zone / toughness_scale`
/// (phenomenological edge damage: a tougher sheet tears less at the edge).
///
/// Terms: PH-04-052
pub fn rasterize_puncture(
    polygon: &[[f64; 2]],
    extent: Length,
    grid: usize,
    process_zone: Length,
    toughness_scale: Dimensionless,
) -> Result<PunctureField> {
    let extent = extent.value();
    let zone = process_zone.value();
    let scale = toughness_scale.value();
    if polygon.len() < 3 {
        return Err(FractureError::InvalidParameter(
            "intruder polygon needs at least three vertices",
        ));
    }
    if grid == 0 || extent <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "grid and extent must be positive",
        ));
    }
    if zone < 0.0 || !zone.is_finite() {
        return Err(FractureError::InvalidParameter(
            "process zone must be finite and non-negative",
        ));
    }
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(FractureError::InvalidParameter(
            "toughness scale must be positive",
        ));
    }
    let width = zone / scale;
    let cell = extent / grid as f64;
    let origin = -0.5 * extent;
    let mut state = vec![1.0_f64; grid * grid];
    let mut hole_cells = 0usize;
    let mut damaged_cells = 0usize;
    for row in 0..grid {
        for col in 0..grid {
            let p = [
                origin + (col as f64 + 0.5) * cell,
                origin + (row as f64 + 0.5) * cell,
            ];
            let idx = row * grid + col;
            if point_in_polygon(p, polygon) {
                state[idx] = 0.0;
                hole_cells += 1;
            } else if width > 0.0 && distance_to_polygon(p, polygon) <= width {
                state[idx] = 0.5;
                damaged_cells += 1;
            }
        }
    }
    let cell_area = cell * cell;
    Ok(PunctureField {
        grid,
        cell_size_m: cell,
        state,
        hole_area: Area::new(hole_cells as f64 * cell_area),
        damaged_area: Area::new(damaged_cells as f64 * cell_area),
    })
}

/// Friction angle `β = arctan μ` from the rake-face friction coefficient `μ`.
///
/// Terms: PH-04-053
pub fn friction_angle(friction_coefficient: Dimensionless) -> Result<Dimensionless> {
    let mu = friction_coefficient.value();
    if mu < 0.0 || !mu.is_finite() {
        return Err(FractureError::InvalidParameter(
            "friction coefficient must be finite and non-negative",
        ));
    }
    Ok(Dimensionless::new(mu.atan()))
}

/// Merchant's shear-plane angle: `φ = π/4 + (α − β) / 2` (radians).
///
/// `rake_angle` and `friction_angle_rad` are α and β in radians.
///
/// Terms: PH-04-053
pub fn merchant_shear_angle(
    rake_angle: Dimensionless,
    friction_angle_rad: Dimensionless,
) -> Result<Dimensionless> {
    let phi = std::f64::consts::FRAC_PI_4 + 0.5 * (rake_angle.value() - friction_angle_rad.value());
    if !(phi > 0.0 && phi < std::f64::consts::FRAC_PI_2) {
        return Err(FractureError::OutOfRange(
            "Merchant shear angle lies outside (0, pi/2)",
        ));
    }
    Ok(Dimensionless::new(phi))
}

/// Chip thickness ratio `r_c = t_o / t_c = sin φ / cos(φ − α)`.
///
/// Terms: PH-04-053
pub fn chip_thickness_ratio(
    shear_angle: Dimensionless,
    rake_angle: Dimensionless,
) -> Result<Dimensionless> {
    let phi = shear_angle.value();
    let alpha = rake_angle.value();
    let denom = (phi - alpha).cos();
    let num = phi.sin();
    if denom <= 0.0 || num <= 0.0 {
        return Err(FractureError::OutOfRange(
            "chip thickness ratio is not positive for these angles",
        ));
    }
    Ok(Dimensionless::new(num / denom))
}

/// Shear strain on the shear plane `γ = cot φ + tan(φ − α)`.
///
/// Terms: PH-04-053
pub fn shear_strain(
    shear_angle: Dimensionless,
    rake_angle: Dimensionless,
) -> Result<Dimensionless> {
    let phi = shear_angle.value();
    let alpha = rake_angle.value();
    let tan_phi = phi.tan();
    let cos_term = (phi - alpha).cos();
    if tan_phi.abs() <= 1.0e-12 || cos_term.abs() <= 1.0e-12 {
        return Err(FractureError::OutOfRange(
            "shear strain is singular for these angles",
        ));
    }
    Ok(Dimensionless::new(1.0 / tan_phi + (phi - alpha).tan()))
}

/// Merchant orthogonal cutting force (N):
/// `F_c = τ_s w t_o / sin φ · cos(β − α) / cos(φ + β − α)`.
///
/// `shear_strength` is `τ_s` (Pa), `width` is the cutting width `w` (m),
/// `uncut_thickness` is `t_o` (m).
///
/// Terms: PH-04-053
pub fn cutting_force(
    shear_strength: Pressure,
    width: Length,
    uncut_thickness: Length,
    shear_angle: Dimensionless,
    rake_angle: Dimensionless,
    friction_angle_rad: Dimensionless,
) -> Result<Force> {
    let tau = shear_strength.value();
    let w = width.value();
    let t = uncut_thickness.value();
    let phi = shear_angle.value();
    let alpha = rake_angle.value();
    let beta = friction_angle_rad.value();
    if !(tau > 0.0 && w > 0.0 && t > 0.0) {
        return Err(FractureError::InvalidParameter(
            "shear strength, width and uncut thickness must be positive",
        ));
    }
    let sin_phi = phi.sin();
    let cos_sum = (phi + beta - alpha).cos();
    if sin_phi <= 0.0 || cos_sum <= 0.0 {
        return Err(FractureError::OutOfRange(
            "cutting force formula is singular or compressive for these angles",
        ));
    }
    let force = tau * w * t / sin_phi * (beta - alpha).cos() / cos_sum;
    if !force.is_finite() {
        return Err(FractureError::OutOfRange("cutting force is not finite"));
    }
    Ok(Force::new(force))
}
