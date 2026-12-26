//! Analytic curved surfaces for bodies of revolution: a finite cylinder side, an annulus
//! (a disc when the inner radius is zero) and a torus segment cut by meridian angles.
//!
//! Units: all lengths are in metres. Every shape is two-sided like the others in this module:
//! `Hit::normal` is the outward normal of the surface and `Hit::front_face` tells which side the
//! ray arrives from. [`Orientation`] chooses which way the normal of a curved surface points.
//!
//! Torus intersection. With `x = p - c` (centre `c`, axis `a`, major radius `R`, minor radius
//! `r`), the torus `(|x_perp| - R)^2 + (x·a)^2 = r^2` squares to the quartic
//! `(|x|^2 + R^2 - r^2)^2 = 4 R^2 |x_perp|^2`. Along the ray this is a monic quartic in `t`
//! whose coefficients are written in closed form in [`Torus::intersect`]. Its real roots are
//! isolated by recursive bisection: the roots of the derivative cut the line into intervals on
//! which the quartic is monotone, so each interval holds at most one root. These roots are only
//! candidates. The quartic loses accuracy for rays nearly tangent to the tube, so each candidate
//! is refined on the well-conditioned tube function `sqrt((rho - R)^2 + z^2) - r`, by sampling a
//! small window and bisecting each sign change. The hit point and normal are then recomputed
//! from the geometric definition, not from the polynomial. A ray tangent to the tube within
//! rounding may report no hit, which leaves the parity of the crossing count unchanged.
//!
//! Terms: PH-08-002

use echo_core::math::Vec3;

use super::ray::{Hit, Ray};

/// Tolerance in metres on the boundaries of a finite surface.
///
/// Surfaces that share an edge (the wall and the rim of a cup, say) must each accept a point
/// on that edge. Rounding could otherwise drop it from both, which loses a crossing and breaks
/// the parity of a closed solid. With this margin both faces report the same crossing, with the
/// same `front_face`. A consumer that counts crossings must merge such coincident roots, and
/// the cup tests do. The value is a numerical margin, far below any physical length.
pub(crate) const SEAM_TOL: f64 = 0.0;

/// Which way the normal of a curved surface points, relative to its primitive.
///
/// For a cylinder, `Outward` is away from the axis and `Inward` is toward it. For a torus,
/// `Outward` is away from the centre of the tube and `Inward` is toward it. A glass wall
/// is `Outward` on its outer side and `Inward` on its inner side, so that the normal always
/// points out of the glass.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    /// The normal points away from the axis or the tube centre.
    Outward,
    /// The normal points toward the axis or the tube centre.
    Inward,
}

impl Orientation {
    fn sign(self) -> f64 {
        match self {
            Orientation::Outward => 1.0,
            Orientation::Inward => -1.0,
        }
    }
}

/// Side of a finite circular cylinder: the lateral surface `0 <= z <= height`, no caps.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cylinder {
    /// Centre of the bottom circle, in metres.
    pub base: Vec3<f64>,
    /// Unit axis pointing from the base toward the top (dimensionless).
    pub axis: Vec3<f64>,
    /// Radius in metres (`> 0`).
    pub radius: f64,
    /// Height along `axis` in metres (`> 0`).
    pub height: f64,
    /// Direction of the normal relative to the axis.
    pub orientation: Orientation,
}

impl Cylinder {
    /// Creates a cylinder side. `axis` is normalized.
    ///
    /// Terms: PH-08-002
    pub fn new(
        base: Vec3<f64>,
        axis: Vec3<f64>,
        radius: f64,
        height: f64,
        orientation: Orientation,
    ) -> Self {
        Self {
            base,
            axis: axis.normalized(),
            radius,
            height,
            orientation,
        }
    }

    /// Nearest hit in `[ray.t_min, ray.t_max]` with `0 <= z <= height`, or `None`.
    ///
    /// The quadratic is solved in the plane perpendicular to the axis, from the perpendicular
    /// miss distance, as in [`super::Sphere::intersect`]. This avoids the cancellation of the
    /// textbook discriminant when the origin is far from the axis. A ray parallel to the axis
    /// never hits the side.
    ///
    /// Terms: PH-08-002
    #[inline]
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        let o = ray.origin - self.base;
        let op = o - self.axis * o.dot(self.axis);
        let dp = ray.dir - self.axis * ray.dir.dot(self.axis);
        let k2 = dp.norm_sq();
        if k2 == 0.0 {
            return None;
        }
        let s_star = -op.dot(dp) / k2;
        let miss = op + dp * s_star;
        let h2 = self.radius * self.radius - miss.norm_sq();
        if h2 < 0.0 {
            return None;
        }
        let half = (h2 / k2).sqrt();
        for t in [s_star - half, s_star + half] {
            if t < ray.t_min || t > ray.t_max {
                continue;
            }
            let point = ray.at(t);
            let z = (point - self.base).dot(self.axis);
            if z < -SEAM_TOL || z > self.height + SEAM_TOL {
                continue;
            }
            let radial = point - self.base - self.axis * z;
            let normal = radial.normalized() * self.orientation.sign();
            return Some(Hit::new(t, point, normal, ray.dir));
        }
        None
    }
}

/// Flat annulus between two concentric circles in a plane, or a disc when `inner_radius = 0`.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Annulus {
    /// Centre of the circles, in metres.
    pub center: Vec3<f64>,
    /// Unit normal of the plane (dimensionless). The surface normal is this vector.
    pub normal: Vec3<f64>,
    /// Inner radius in metres (`>= 0`).
    pub inner_radius: f64,
    /// Outer radius in metres (`> inner_radius`).
    pub outer_radius: f64,
}

impl Annulus {
    /// Creates an annulus. `normal` is normalized.
    ///
    /// Terms: PH-08-002
    pub fn new(center: Vec3<f64>, normal: Vec3<f64>, inner_radius: f64, outer_radius: f64) -> Self {
        Self {
            center,
            normal: normal.normalized(),
            inner_radius,
            outer_radius,
        }
    }

    /// Nearest hit in `[ray.t_min, ray.t_max]` inside the radii, or `None` (also when parallel).
    ///
    /// Terms: PH-08-002
    #[inline]
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        let denom = ray.dir.dot(self.normal);
        if denom == 0.0 {
            return None;
        }
        let t = (self.center - ray.origin).dot(self.normal) / denom;
        if t < ray.t_min || t > ray.t_max {
            return None;
        }
        let point = ray.at(t);
        let rel = point - self.center;
        let rho = (rel - self.normal * rel.dot(self.normal)).norm();
        if rho < self.inner_radius - SEAM_TOL || rho > self.outer_radius + SEAM_TOL {
            return None;
        }
        Some(Hit::new(t, point, self.normal, ray.dir))
    }
}

/// A torus segment: the points with meridian angle `phi` in `[phi_min, phi_max]`.
///
/// Parameterization: `p(theta, phi) = c + (R + r cos phi) u(theta) + r sin phi a`, where `u`
/// is the unit radial vector in the plane normal to `a`. `phi = 0` is the outer equator and
/// `phi = pi/2` is the point on the axis side of the tube. Angles are in `[0, 2 pi)`.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Torus {
    /// Centre of the torus, in metres.
    pub center: Vec3<f64>,
    /// Unit axis of symmetry (dimensionless).
    pub axis: Vec3<f64>,
    /// Major radius `R` in metres, the distance from the axis to the tube centre (`> r`).
    pub major_radius: f64,
    /// Minor radius `r` in metres, the radius of the tube (`> 0`).
    pub minor_radius: f64,
    /// Smallest meridian angle kept, in radians in `[0, 2 pi)`.
    pub phi_min: f64,
    /// Largest meridian angle kept, in radians, `>= phi_min`.
    pub phi_max: f64,
    /// Direction of the normal relative to the tube centre.
    pub orientation: Orientation,
}

impl Torus {
    /// Creates a torus segment. `axis` is normalized.
    ///
    /// Terms: PH-08-002
    pub fn new(
        center: Vec3<f64>,
        axis: Vec3<f64>,
        major_radius: f64,
        minor_radius: f64,
        meridian_range: (f64, f64),
        orientation: Orientation,
    ) -> Self {
        Self {
            center,
            axis: axis.normalized(),
            major_radius,
            minor_radius,
            phi_min: meridian_range.0,
            phi_max: meridian_range.1,
            orientation,
        }
    }

    /// Nearest hit in `[ray.t_min, ray.t_max]` with meridian angle in range, or `None`.
    ///
    /// Terms: PH-08-002
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        let (r_major, r_minor) = (self.major_radius, self.minor_radius);
        let o = ray.origin - self.center;
        let d = ray.dir;
        let beta = o.dot(d);
        // Bounding-sphere early reject padded by the refinement window so grazing quartic roots
        // are never clipped before `refine_roots` locates the exact surface crossing.
        let window = 1e-3 * (r_major + r_minor);
        let r_bound = (r_major + r_minor) + window + 1e-6;
        let perp = o - d * beta;
        let h2 = r_bound * r_bound - perp.norm_sq();
        if h2 < 0.0 {
            return None;
        }
        let h = h2.sqrt();
        if -beta + h < ray.t_min || -beta - h > ray.t_max {
            return None;
        }
        let t_lo = (-beta - h - window).max(ray.t_min - window);
        let t_hi = (-beta + h + window).min(ray.t_max + window);
        let op = o - self.axis * o.dot(self.axis);
        let dp = d - self.axis * d.dot(self.axis);
        // |x(t)|^2 + R^2 - r^2 = alpha + 2 beta t + t^2 with unit d.
        let alpha = o.norm_sq() + r_major * r_major - r_minor * r_minor;
        // |x_perp(t)|^2 = p0 + 2 q1 t + k2 t^2.
        let p0 = op.norm_sq();
        let q1 = op.dot(dp);
        let k2 = dp.norm_sq();
        let four_r2 = 4.0 * r_major * r_major;
        // Ascending coefficients of (t^2 + 2 beta t + alpha)^2 - 4 R^2 (p0 + 2 q1 t + k2 t^2).
        let coeffs = [
            alpha * alpha - four_r2 * p0,
            4.0 * alpha * beta - 2.0 * four_r2 * q1,
            4.0 * beta * beta + 2.0 * alpha - four_r2 * k2,
            4.0 * beta,
            1.0,
        ];
        let mut last: Option<f64> = None;
        let guesses = real_roots(&coeffs, t_lo, t_hi);
        for &guess in guesses.as_slice() {
            let refined = self.refine_roots(ray, guess);
            for &t in refined.as_slice() {
                if t < ray.t_min || t > ray.t_max {
                    continue;
                }
                // Overlapping windows can refine to one surface point; keep one.
                if last.is_some_and(|l| (t - l).abs() <= 1e-12 * (1.0 + t.abs())) {
                    continue;
                }
                last = Some(t);
                if let Some(hit) = self.admit(ray, t) {
                    return Some(hit);
                }
            }
        }
        None
    }

    /// The hit at ray parameter `t` if its meridian angle is in range, with its normal.
    fn admit(&self, ray: &Ray, t: f64) -> Option<Hit> {
        let r_major = self.major_radius;
        let r_minor = self.minor_radius;
        let point = ray.at(t);
        let rel = point - self.center;
        let z = rel.dot(self.axis);
        let radial = rel - self.axis * z;
        let rho = radial.norm();
        if rho <= 0.0 {
            return None;
        }
        let mut phi = z.atan2(rho - r_major);
        if phi < 0.0 {
            phi += std::f64::consts::TAU;
        }
        // Accept the angle on either side of its wrap-around, within the seam tolerance.
        let tol = SEAM_TOL / r_minor;
        let inside = |a: f64| a >= self.phi_min - tol && a <= self.phi_max + tol;
        if !(inside(phi) || inside(phi - std::f64::consts::TAU)) {
            return None;
        }
        // The tube centre is at R along the radial direction.
        let tube_centre = self.center + radial * (r_major / rho);
        let normal = (point - tube_centre).normalized() * self.orientation.sign();
        Some(Hit::new(t, point, normal, ray.dir))
    }

    /// Signed distance-like implicit function `sqrt((rho - R)^2 + z^2) - r` at `p`.
    ///
    /// It is zero on the tube and has slope of order one along a ray, so it locates a root
    /// to machine precision where the quartic coefficients do not.
    fn tube_function(&self, p: Vec3<f64>) -> f64 {
        let rel = p - self.center;
        let z = rel.dot(self.axis);
        let rho = (rel - self.axis * z).norm();
        ((rho - self.major_radius).powi(2) + z * z).sqrt() - self.minor_radius
    }

    /// Refines a quartic root candidate `guess` to the sign changes of
    /// [`Torus::tube_function`] in a window around it.
    ///
    /// The quartic coefficients lose accuracy when the ray is nearly tangent to the tube. The
    /// error then reaches about `1e-6` of the torus size, so the window is `1e-3` of the size,
    /// sampled on 128 points and bisected on each sign change. A candidate with no sign change
    /// is a tangent or a spurious root, and yields nothing.
    fn refine_roots(&self, ray: &Ray, guess: f64) -> Roots {
        const SAMPLES: usize = 128;
        let window = 1e-3 * (self.major_radius + self.minor_radius);
        let g = |t: f64| self.tube_function(ray.at(t));
        let lo = guess - window;
        let step = 2.0 * window / SAMPLES as f64;
        let mut roots = Roots::new();
        let mut a = lo;
        let mut ga = g(a);
        for k in 1..=SAMPLES {
            let b = lo + step * k as f64;
            let gb = g(b);
            if (ga < 0.0) != (gb < 0.0) {
                let (mut x, mut y, mut gx) = (a, b, ga);
                for _ in 0..200 {
                    let m = 0.5 * (x + y);
                    if m <= x || m >= y {
                        break;
                    }
                    let gm = g(m);
                    if gm == 0.0 {
                        x = m;
                        y = m;
                        break;
                    }
                    if (gm < 0.0) == (gx < 0.0) {
                        x = m;
                        gx = gm;
                    } else {
                        y = m;
                    }
                }
                roots.push(0.5 * (x + y));
            }
            a = b;
            ga = gb;
        }
        roots
    }
}

/// Fixed-capacity stack buffer for small root sets (degree <= 4).
#[derive(Clone, Copy)]
struct Roots {
    data: [f64; 16],
    len: usize,
}

impl Roots {
    #[inline]
    fn new() -> Self {
        Self {
            data: [0.0; 16],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, v: f64) {
        if self.len < self.data.len() {
            self.data[self.len] = v;
            self.len += 1;
        }
    }

    #[inline]
    fn last(&self) -> Option<f64> {
        (self.len > 0).then(|| self.data[self.len - 1])
    }

    #[inline]
    fn as_slice(&self) -> &[f64] {
        &self.data[..self.len]
    }
}

/// Real roots of `sum_i c[i] t^i` in `[lo, hi]`, in ascending order.
///
/// Recursive isolation: the roots of the derivative split `[lo, hi]` into intervals where the
/// polynomial is monotone, so each contains at most one root. A sign change on such an interval
/// is bisected. The interval is first clipped to the Cauchy bound, which holds for every root.
fn real_roots(c: &[f64], lo: f64, hi: f64) -> Roots {
    let mut out = Roots::new();
    let mut n = c.len();
    while n > 0 && c[n - 1] == 0.0 {
        n -= 1;
    }
    if n <= 1 {
        return out;
    }
    let c = &c[..n];
    let lead = c[n - 1];
    let bound = 1.0
        + c[..n - 1]
            .iter()
            .fold(0.0_f64, |m, &x| m.max((x / lead).abs()));
    let lo = lo.max(-bound);
    let hi = hi.min(bound);
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return out;
    }
    if n == 2 {
        let t = -c[0] / c[1];
        if lo <= t && t <= hi {
            out.push(t);
        }
        return out;
    }
    if n == 3 {
        let a = c[2];
        let b = c[1];
        let cc = c[0];
        let disc = b * b - 4.0 * a * cc;
        if disc < 0.0 {
            return out;
        }
        let s = disc.sqrt();
        // Citardauq / cancellation-free quadratic roots.
        let q = -0.5 * (b + if b >= 0.0 { s } else { -s });
        let mut r0 = if a != 0.0 { q / a } else { f64::NAN };
        let mut r1 = if q != 0.0 { cc / q } else { 0.0 };
        if r0 > r1 {
            core::mem::swap(&mut r0, &mut r1);
        }
        if lo <= r0 && r0 <= hi {
            out.push(r0);
        }
        if r1 != r0 && lo <= r1 && r1 <= hi {
            out.push(r1);
        }
        return out;
    }
    let mut deriv_buf = [0.0f64; 5];
    for i in 1..n {
        deriv_buf[i - 1] = i as f64 * c[i];
    }
    let d_roots = real_roots(&deriv_buf[..n - 1], lo, hi);
    let mut points = [0.0f64; 8];
    let mut np = 0usize;
    points[np] = lo;
    np += 1;
    for &dr in d_roots.as_slice() {
        points[np] = dr;
        np += 1;
    }
    points[np] = hi;
    np += 1;

    let push = |t: f64, roots: &mut Roots| {
        if roots.last().is_none_or(|last| last != t) && lo <= t && t <= hi {
            roots.push(t);
        }
    };
    for w in points[..np].windows(2) {
        let (a, b) = (w[0], w[1]);
        let (fa, fb) = (eval(c, a), eval(c, b));
        if fa == 0.0 {
            push(a, &mut out);
        } else if (fa < 0.0) != (fb < 0.0) && fb != 0.0 {
            push(bisect(c, a, b, fa), &mut out);
        }
    }
    if eval(c, hi) == 0.0 {
        push(hi, &mut out);
    }
    out
}

/// Bisection on `[a, b]` where `eval(a)` has the sign `fa` and `eval(b)` the opposite one.
fn bisect(c: &[f64], mut a: f64, mut b: f64, mut fa: f64) -> f64 {
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if m <= a || m >= b {
            break;
        }
        let fm = eval(c, m);
        if fm == 0.0 {
            return m;
        }
        if (fm < 0.0) == (fa < 0.0) {
            a = m;
            fa = fm;
        } else {
            b = m;
        }
    }
    0.5 * (a + b)
}

/// Horner evaluation of `sum_i c[i] t^i`.
fn eval(c: &[f64], t: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &x| acc * t + x)
}
