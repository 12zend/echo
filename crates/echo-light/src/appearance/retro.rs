//! Retroreflection: a trihedral corner-cube reflector traced geometrically, a ball-lens
//! (glass bead) focus check and a meridional ray trace of an internally mirrored bead, and
//! the normalized angular lobe used by the appearance lab.
//!
//! Sources: corner-cube reversal is elementary reflection geometry; the ball-lens effective
//! focal length is `f = n R / (2 (n − 1))` (standard ball-lens relation, 未照合 for a printed
//! source). The n = 2 case focuses at the back surface of the sphere.
//!
//! Terms: PH-08-082

use echo_core::math::Vec3;

use super::{AppearanceError, finite_positive};

/// Result of tracing a ray through a corner cube.
///
/// Terms: PH-08-082
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CornerCubeExit {
    /// Outgoing unit direction.
    pub direction: Vec3<f64>,
    /// Number of mirror reflections (3 for a full three-face return).
    pub bounces: usize,
}

/// Traces a ray through the corner cube whose three mirror planes are `x = 0`, `y = 0`,
/// `z = 0` and whose triangular aperture is `x + y + z = size` in the positive octant.
///
/// `start` must lie on the aperture (`x + y + z = size`, all coordinates `>= 0`) and `dir`
/// must point into the cube (`dir.x + dir.y + dir.z < 0`). Each hit on a mirror plane flips
/// that direction component; a hit on the aperture exits.
///
/// Terms: PH-08-082
pub fn trace_corner_cube(
    start: Vec3<f64>,
    dir: Vec3<f64>,
    size: f64,
) -> Result<CornerCubeExit, AppearanceError> {
    finite_positive("corner cube size", size)?;
    let sum0 = start.x + start.y + start.z;
    if (sum0 - size).abs() > 1e-9 * size.max(1.0)
        || start.x < -1e-12
        || start.y < -1e-12
        || start.z < -1e-12
    {
        return Err(AppearanceError::new(
            "start point is not on the corner-cube aperture",
        ));
    }
    if dir.norm() <= 0.0 || !dir.x.is_finite() || !dir.y.is_finite() || !dir.z.is_finite() {
        return Err(AppearanceError::new(
            "direction must be finite and non-zero",
        ));
    }
    let mut d = dir.normalized();
    if d.x + d.y + d.z >= 0.0 {
        return Err(AppearanceError::new(
            "ray does not point into the corner cube",
        ));
    }
    let mut p = start;
    for bounces in 0..12 {
        let mut best_t = f64::INFINITY;
        let mut hit: Option<usize> = None;
        let comps_p = [p.x, p.y, p.z];
        let comps_d = [d.x, d.y, d.z];
        for (axis, (dp, dd)) in comps_p.into_iter().zip(comps_d).enumerate() {
            if dd < 0.0 {
                let t = -dp / dd;
                if t > 1e-12 && t < best_t {
                    best_t = t;
                    hit = Some(axis);
                }
            }
        }
        let sum_d = d.x + d.y + d.z;
        if sum_d > 0.0 {
            let t = (size - (p.x + p.y + p.z)) / sum_d;
            if t > 1e-12 && t < best_t {
                best_t = t;
                hit = Some(3);
            }
        }
        let Some(which) = hit else {
            return Err(AppearanceError::new("corner-cube ray was lost"));
        };
        p = Vec3::new(p.x + d.x * best_t, p.y + d.y * best_t, p.z + d.z * best_t);
        match which {
            0 => {
                p.x = 0.0;
                d.x = -d.x;
            }
            1 => {
                p.y = 0.0;
                d.y = -d.y;
            }
            2 => {
                p.z = 0.0;
                d.z = -d.z;
            }
            _ => {
                return Ok(CornerCubeExit {
                    direction: d.normalized(),
                    bounces,
                });
            }
        }
    }
    Err(AppearanceError::new(
        "corner-cube ray exceeded bounce limit",
    ))
}

/// Internal 2D vector for the meridional ball-lens traces.
#[derive(Clone, Copy, Debug, PartialEq)]
struct V2 {
    x: f64,
    y: f64,
}

impl V2 {
    fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
    fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y
    }
    fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s)
    }
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }
    fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }
    fn normalized(self) -> Self {
        self.scale(1.0 / self.norm())
    }
}

/// Refracts unit direction `d` at an interface into a medium of index `n2` from `n1`; `normal`
/// is the unit normal pointing from medium 1 into medium 2 (`d · normal > 0`). Returns `None`
/// on total internal reflection.
fn refract2(d: V2, n1: f64, n2: f64, normal: V2) -> Option<V2> {
    let cos_i = d.dot(normal).clamp(-1.0, 1.0);
    let eta = n1 / n2;
    let sin_t2 = eta * eta * (1.0 - cos_i * cos_i).max(0.0);
    if sin_t2 > 1.0 {
        return None;
    }
    let cos_t = (1.0 - sin_t2).sqrt();
    Some(
        d.scale(eta)
            .add(normal.scale(cos_t - eta * cos_i))
            .normalized(),
    )
}

/// Reflects unit direction `d` about the plane with unit `normal`: `d - 2 (d · n) n`.
fn reflect2(d: V2, normal: V2) -> V2 {
    d.sub(normal.scale(2.0 * d.dot(normal))).normalized()
}

/// Distance along ray `p + t d` to the next crossing of the circle of radius `r` centred at
/// the origin, strictly positive and not at `p` (`t > eps`). Returns `None` if no crossing.
fn circle_exit(p: V2, d: V2, r: f64) -> Option<f64> {
    let b = p.dot(d);
    let c = p.dot(p) - r * r;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let square = disc.sqrt();
    let t1 = -b - square;
    let t2 = -b + square;
    let eps = 1e-9 * r;
    let mut candidates = [t1, t2];
    candidates.sort_by(|a, b| a.total_cmp(b));
    candidates.into_iter().find(|&t| t > eps)
}

/// Effective focal distance from the centre of a ball lens of radius `radius` and refractive
/// index `index` for parallel light: `f = n R / (2 (n − 1))`.
///
/// Terms: PH-08-082
pub fn ball_lens_focal_distance(index: f64, radius: f64) -> Result<f64, AppearanceError> {
    finite_positive("radius", radius)?;
    if !(index.is_finite() && index > 1.0) {
        return Err(AppearanceError::new(format!(
            "ball-lens index must be > 1, got {index}"
        )));
    }
    Ok(index * radius / (2.0 * (index - 1.0)))
}

/// Traces a ray parallel to the x axis at height `impact` (|impact| < radius) through a
/// lossless sphere of radius `radius` and index `index` (no mirror), returning the x
/// coordinate where the outgoing ray crosses the optical axis (y = 0). For small `impact`
/// this approaches the ball-lens focal distance [`ball_lens_focal_distance`].
///
/// Terms: PH-08-082
pub fn ball_lens_focus_x(index: f64, radius: f64, impact: f64) -> Result<f64, AppearanceError> {
    finite_positive("radius", radius)?;
    ball_lens_focal_distance(index, radius)?;
    if !(impact.is_finite() && impact.abs() < radius) {
        return Err(AppearanceError::new(
            "impact must be finite and inside the sphere",
        ));
    }
    let origin = V2::new(-2.0 * radius, impact);
    let dir = V2::new(1.0, 0.0);
    let t_entry = circle_exit(origin, dir, radius)
        .ok_or_else(|| AppearanceError::new("ball-lens ray missed the sphere"))?;
    let p1 = origin.add(dir.scale(t_entry));
    let outward1 = p1.normalized();
    let inward1 = outward1.scale(-1.0);
    let d1 = refract2(dir, 1.0, index, inward1)
        .ok_or_else(|| AppearanceError::new("unexpected total internal reflection at entry"))?;
    let t2 = circle_exit(p1, d1, radius)
        .ok_or_else(|| AppearanceError::new("ball-lens ray did not reach the far side"))?;
    let p2 = p1.add(d1.scale(t2));
    let outward2 = p2.normalized();
    let d2 = refract2(d1, index, 1.0, outward2)
        .ok_or_else(|| AppearanceError::new("unexpected total internal reflection at exit"))?;
    if d2.y.abs() < 1e-15 {
        return Err(AppearanceError::new("outgoing ray is parallel to the axis"));
    }
    let t_axis = -p2.y / d2.y;
    Ok(p2.x + t_axis * d2.x)
}

/// Fraction of meridional rays (uniformly spaced impact parameters from `low` to `high`
/// times the radius) that, after refraction into a sphere with a specular mirror coating on
/// the rear hemisphere (`x > 0`) and refraction out, leave within `angle_tolerance` radians
/// of the reversed incident direction. Uses geometric optics (no Fresnel loss).
///
/// Terms: PH-08-082
pub fn bead_retro_return_fraction(
    index: f64,
    radius: f64,
    low_impact_fraction: f64,
    high_impact_fraction: f64,
    rays: usize,
    angle_tolerance: f64,
) -> Result<f64, AppearanceError> {
    finite_positive("radius", radius)?;
    finite_positive("angle tolerance", angle_tolerance)?;
    if !(index.is_finite() && index > 1.0) {
        return Err(AppearanceError::new("bead index must be > 1"));
    }
    if rays == 0
        || !(0.0..=1.0).contains(&low_impact_fraction)
        || !(0.0..=1.0).contains(&high_impact_fraction)
        || high_impact_fraction <= low_impact_fraction
    {
        return Err(AppearanceError::new("invalid impact range or ray count"));
    }
    let cos_tol = angle_tolerance.cos();
    let mut returns = 0usize;
    for k in 0..rays {
        let frac = low_impact_fraction
            + (high_impact_fraction - low_impact_fraction) * k as f64 / rays as f64;
        let impact = frac * radius;
        match trace_bead(index, radius, impact) {
            Ok(d_out) if -d_out.x >= cos_tol => returns += 1,
            _ => {}
        }
    }
    Ok(returns as f64 / rays as f64)
}

fn trace_bead(index: f64, radius: f64, impact: f64) -> Result<V2, AppearanceError> {
    let origin = V2::new(-2.0 * radius, impact);
    let dir = V2::new(1.0, 0.0);
    let t_entry = circle_exit(origin, dir, radius)
        .ok_or_else(|| AppearanceError::new("bead ray missed the sphere"))?;
    let p1 = origin.add(dir.scale(t_entry));
    let outward1 = p1.normalized();
    let mut d = refract2(dir, 1.0, index, outward1.scale(-1.0))
        .ok_or_else(|| AppearanceError::new("bead entry total internal reflection"))?;
    let mut p = p1;
    for _ in 0..24 {
        let t = circle_exit(p, d, radius)
            .ok_or_else(|| AppearanceError::new("bead ray did not hit the surface again"))?;
        let q = p.add(d.scale(t));
        let normal = q.normalized();
        if q.x >= 0.0 {
            // Rear hemisphere mirror: reflect back into the bead.
            d = reflect2(d, normal);
            p = q;
        } else {
            // Front hemisphere: try to refract out.
            match refract2(d, index, 1.0, normal) {
                Some(out) => return Ok(out),
                None => {
                    // Total internal reflection: stay inside and continue.
                    d = reflect2(d, normal);
                    p = q;
                }
            }
        }
    }
    Err(AppearanceError::new("bead ray exceeded bounce limit"))
}

/// Normalized angular lobe of a retroreflective surface in sr^-1: a von Mises-Fisher
/// distribution `p(α) = κ exp(κ (cos α − 1)) / (2π (1 − e^{−2κ}))` with `κ = 1 / width²`,
/// where `α` is the angle from the return direction and `width` is the angular width in
/// radians. It integrates to 1 over the sphere and has the large-κ Gaussian limit
/// `exp(−α² / (2 width²)) / (2π width²)`.
///
/// Terms: PH-08-082
pub fn retro_lobe(angle: f64, width: f64) -> Result<f64, AppearanceError> {
    finite_positive("lobe width", width)?;
    let kappa = 1.0 / (width * width);
    let denominator = -(-2.0 * kappa).exp_m1();
    Ok(kappa / (2.0 * std::f64::consts::PI) * (kappa * (angle.cos() - 1.0)).exp() / denominator)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corner_cube_full_return() {
        let size = 1.0;
        let start = Vec3::new(size / 3.0, size / 3.0, size / 3.0);
        let dir = Vec3::new(-0.4, -0.5, -0.7).normalized();
        let exit = trace_corner_cube(start, dir, size).unwrap();
        assert_eq!(exit.bounces, 3);
        assert!((exit.direction + dir).norm() < 1e-12);
    }

    #[test]
    fn ball_lens_paraxial_focus() {
        let r = 1.0;
        let n = 1.5;
        let x = ball_lens_focus_x(n, r, 1e-4 * r).unwrap();
        let f = ball_lens_focal_distance(n, r).unwrap();
        assert!((x - f).abs() / f < 1e-4, "x={x}, f={f}");
    }
}
