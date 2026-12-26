//! Regions in which light does not travel straight: the surroundings of a black hole, and air
//! whose index varies (mirages, heat haze above a fire or a road).
//!
//! The path tracer walks through a region in short straight pieces and tests every piece against
//! the scene.
//!
//! Gravity uses the shape of the Schwarzschild null geodesics in the usual radial coordinate:
//! `u'' + u = 3 r_s u² / 2` for `u = 1/r`. The motion `d²x/dλ² = −(3/2) r_s h² x / r⁵` with
//! `h = |x × ẋ|` has exactly this orbit. The field ends at the radius of the region; the rest of the
//! deflection (about `2 r_s / b` outside) is left out.
//!
//! An index field bends by the ray equation `d(n t)/ds = ∇n`.
//!
//! Terms: PH-18-006, PH-08-025, PH-08-046

use std::sync::Arc;

use echo_core::math::Vec3;

use super::field::ToLocal;
use super::volume::{box_span, solve};
use crate::geometry::Ray;
use crate::volume::heterogeneous::{Aabb, Lattice};

/// Region with curved rays.
///
/// Terms: PH-18-006, PH-08-025
#[derive(Debug, Clone, PartialEq)]
pub enum Bender {
    /// Non-rotating black hole.
    BlackHole {
        /// Centre, m.
        center: Vec3<f64>,
        /// Schwarzschild radius, m.
        radius: f64,
        /// Radius of the region, m.
        extent: f64,
    },
    /// Air with the index `n(x)` on a lattice.
    Index {
        /// World to lattice.
        to_local: ToLocal,
        /// `n − 1`.
        field: Arc<Lattice>,
    },
}

/// Next straight piece of a ray.
pub(crate) enum Piece {
    /// Straight without end.
    Free,
    /// Straight for the distance `.0`, then on from the ray `.1`. `.2`: the direction may change much.
    Turn(f64, Ray, bool),
    /// Straight for the distance `.0`, then lost behind the horizon.
    Lost(f64),
}

impl Bender {
    /// Distances at which a ray enters and leaves the region.
    fn span(&self, ray: &Ray) -> Option<(f64, f64)> {
        match self {
            Self::BlackHole { center, extent, .. } => {
                let o = ray.origin - *center;
                let b = o.dot(ray.dir);
                let q = b * b - (o.dot(o) - extent * extent);
                if q <= 0.0 {
                    return None;
                }
                let (t0, t1) = (-b - q.sqrt(), -b + q.sqrt());
                (t1 > 0.0).then_some((t0.max(0.0), t1))
            }
            Self::Index { to_local, field } => {
                let b: Aabb = field.bounds();
                let (o, d) = (to_local.point(ray.origin), to_local.vector(ray.dir));
                box_span(&b, o, d, f64::INFINITY)
            }
        }
    }

    /// Strong regions stop shadow rays: the straight line is no light path there.
    fn is_strong(&self) -> bool {
        matches!(self, Self::BlackHole { .. })
    }

    fn step(&self, ray: &Ray, left: f64) -> Piece {
        match self {
            Self::BlackHole { center, radius, .. } => {
                let x = ray.origin - *center;
                let r = x.norm();
                if r <= *radius * 1.0001 {
                    return Piece::Lost(0.0);
                }
                // Fine near the hole; the midpoint rule is of second order.
                let h = (0.03 * r).min(left.max(1e-6 * r));
                let l = x.cross(ray.dir);
                let k = -1.5 * radius * l.dot(l);
                let pull = |x: Vec3<f64>| {
                    let r2 = x.dot(x);
                    x * (k / (r2 * r2 * r2.sqrt()))
                };
                // The parameter is the arc length at the start of each piece: the orbit depends on
                // `h/|v|` only, which is constant within a piece and restated for the next.
                let mid_v = ray.dir + pull(x) * (0.5 * h);
                let mid_x = x + ray.dir * (0.5 * h);
                let v = ray.dir + pull(mid_x) * h;
                let end = x + mid_v * h;
                let d = end - x;
                let len = d.norm();
                if end.norm() <= *radius {
                    return Piece::Lost(len);
                }
                Piece::Turn(len, Ray::new(*center + end, v), true)
            }
            Self::Index { to_local, field } => {
                let cell = field.spacing();
                let bounds = field.bounds();
                let value = |q: Vec3<f64>| {
                    // The index goes on evenly beyond the box.
                    let c = |x: f64, a: f64, b: f64| x.clamp(a, b);
                    field.trilinear(Vec3::new(
                        c(q.x, bounds.min.x, bounds.max.x),
                        c(q.y, bounds.min.y, bounds.max.y),
                        c(q.z, bounds.min.z, bounds.max.z),
                    ))
                };
                let gradient = |p: Vec3<f64>| {
                    let q = to_local.point(p);
                    let e = cell * 0.5;
                    let g = |a: Vec3<f64>| (value(q + a * e) - value(q - a * e)) / (2.0 * e);
                    let g = Vec3::new(
                        g(Vec3::new(1.0, 0.0, 0.0)),
                        g(Vec3::new(0.0, 1.0, 0.0)),
                        g(Vec3::new(0.0, 0.0, 1.0)),
                    );
                    // Gradients pull back with the transpose of the linear map.
                    let e = [
                        Vec3::new(1.0, 0.0, 0.0),
                        Vec3::new(0.0, 1.0, 0.0),
                        Vec3::new(0.0, 0.0, 1.0),
                    ]
                    .map(|e| to_local.vector(e).dot(g));
                    (Vec3::new(e[0], e[1], e[2]), 1.0 + value(q))
                };
                // Half a cell along the ray, and half a cell of drift by the bend.
                let along = to_local.vector(ray.dir).norm();
                let (g, _) = gradient(ray.origin);
                let drift = to_local.vector(g - ray.dir * g.dot(ray.dir)).norm();
                let h = (0.5 * cell / along).min((cell / drift.max(1e-300)).sqrt());
                let h = h.min(left.max(1e-6 * h));
                let end = ray.origin + ray.dir * h;
                let (g, n) = gradient(ray.origin + ray.dir * (0.5 * h));
                let g = g - ray.dir * g.dot(ray.dir);
                Piece::Turn(h, Ray::new(end, ray.dir + g * (h / n)), false)
            }
        }
    }
}

/// Next piece of `ray` through the regions.
pub(crate) fn piece(benders: &[Bender], ray: &Ray) -> Piece {
    let nearest = benders
        .iter()
        .filter_map(|b| b.span(ray).map(|s| (b, s)))
        .min_by(|a, b| a.1.0.total_cmp(&b.1.0));
    let Some((bender, (t0, t1))) = nearest else {
        return Piece::Free;
    };
    if t0 > 0.0 {
        // To the edge, and a little inside so that the next piece starts there.
        let t = t0 + (t1 - t0) * 1e-9 + t0 * 1e-12;
        return Piece::Turn(t, Ray::new(ray.at(t), ray.dir), false);
    }
    bender.step(ray, t1)
}

/// Whether a straight shadow ray of length `limit` meets a region that stops it.
pub(crate) fn blocks(benders: &[Bender], ray: &Ray, limit: f64) -> bool {
    benders
        .iter()
        .filter(|b| b.is_strong())
        .any(|b| b.span(ray).is_some_and(|(t0, _)| t0 < limit))
}

impl Bender {
    /// Moves the region: `map` takes the world to the present frame of the region.
    ///
    /// Terms: PH-08-002
    pub fn placed(self, map: &ToLocal) -> Self {
        match self {
            Self::BlackHole {
                center,
                radius,
                extent,
            } => {
                let s = 1.0 / map.linear.determinant().abs().cbrt();
                Self::BlackHole {
                    center: solve(map, center).unwrap_or(center),
                    radius: radius * s,
                    extent: extent * s,
                }
            }
            Self::Index { to_local, field } => Self::Index {
                to_local: to_local.after(map),
                field,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deflection(b: f64) -> Option<f64> {
        let hole = [Bender::BlackHole {
            center: Vec3::zero(),
            radius: 1.0,
            extent: 4000.0,
        }];
        let start = Vec3::new(1.0, 0.0, 0.0);
        let mut ray = Ray::new(Vec3::new(-3900.0, b, 0.0), start);
        for _ in 0..200_000 {
            match piece(&hole, &ray) {
                Piece::Free => return Some((-ray.dir.y).atan2(ray.dir.x)),
                Piece::Turn(_, next, _) => ray = next,
                Piece::Lost(_) => return None,
            }
        }
        None
    }

    #[test]
    fn far_rays_follow_the_post_newtonian_series_and_near_ones_are_caught() {
        // δ = 2 r_s/b + (15π/16)(r_s/b)² + … (Weinberg, *Gravitation and Cosmology*; M = r_s/2).
        for b in [60.0, 120.0] {
            let e: f64 = 1.0 / b;
            let series =
                2.0 * e + 15.0 * std::f64::consts::PI / 16.0 * e * e + 16.0 / 3.0 * e * e * e;
            let d = deflection(b).unwrap();
            assert!((d / series - 1.0).abs() < 4e-3, "b {b}: {d} vs {series}");
        }
        // Critical impact parameter 3√3/2 r_s = 2.598 r_s.
        assert!(deflection(2.56).is_none());
        assert!(deflection(2.64).is_some());
    }

    #[test]
    fn a_layered_index_keeps_n_sin_theta() {
        let n = 41;
        let h = 0.05;
        let mut values = Vec::new();
        for k in 0..n {
            for _ in 0..n * n {
                values.push(0.02 * k as f64 / (n - 1) as f64);
            }
        }
        let field = Lattice::new(
            Vec3::new(-1.0, -1.0, 0.0),
            echo_core::units::Length::new(h),
            [n, n, n],
            values,
        )
        .unwrap();
        let air = [Bender::Index {
            to_local: ToLocal::identity(),
            field: Arc::new(field),
        }];
        let start = Vec3::new(0.6, 0.0, 0.8);
        let mut ray = Ray::new(Vec3::new(-0.7, 0.0, 1e-6), start);
        let mut last = (ray.dir.x, 0.0);
        while let Piece::Turn(_, next, _) = piece(&air, &ray) {
            ray = next;
            if ray.origin.z < 1.9 && ray.origin.x < 0.95 {
                last = (ray.dir.x, ray.origin.z);
            }
        }
        let index = 1.0 + 0.02 * last.1 / 2.0;
        assert!((index * last.0 - 0.6).abs() < 2e-4, "{last:?}");
    }
}
