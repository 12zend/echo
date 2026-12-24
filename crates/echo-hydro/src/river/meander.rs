//! Meander geometry and channel migration.
//!
//! A centerline is a polyline with fixed endpoints. Its curvature is the change of
//! segment heading per unit arc length. The sine-generated curve (Langbein & Leopold,
//! 1966, *Geological Survey Professional Paper* 422-B; unverified edition) has heading
//! `theta(s) = theta_0 sin(2 pi s / lambda)`, so its curvature is
//! `kappa(s) = theta_0 (2 pi / lambda) cos(2 pi s / lambda)`.
//!
//! Migration: the centerline moves along its right-hand normal with speed
//! `v_n = E U h kappa`, where `E` is a dimensionless bank-erodibility coefficient
//! passed in by the caller, `U` the mean velocity and `h` the depth. Positive `kappa`
//! is a left turn, so the right-hand normal points to the outer bank. This form is a
//! placeholder that keeps the curvature-driven sign and linear scaling. The linear
//! theory of Ikeda, Parker & Sawai (1981), J. Fluid Mech. 112, gives the coefficient
//! and the dependence on `U` and `h`. Neither was checked against the paper, so the
//! form is marked unverified.
//!
//! Neck cut-off: two non-adjacent centerline points closer than a threshold join, and
//! the loop between them is removed. The centerline length decreases.
//!
//! Terms: PH-10-028

use echo_core::units::{Dim, Length, Quantity, Time, Velocity};
use typenum::{N1, Z0};

use super::RiverError;

/// Curvature `kappa`, units m^-1 (positive for a left turn).
///
/// Terms: PH-10-028
pub type Curvature<T = f64> = Quantity<Dim<N1, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// A point of the centerline in the horizontal plane.
///
/// Terms: PH-10-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point2 {
    /// Coordinate along the valley, m.
    pub x: Length<f64>,
    /// Coordinate across the valley, m.
    pub y: Length<f64>,
}

/// A centerline polyline with at least three points.
///
/// Terms: PH-10-028
#[derive(Debug, Clone, PartialEq)]
pub struct Centerline {
    points: Vec<Point2>,
}

/// Result of a neck cut-off.
///
/// Terms: PH-10-028
#[derive(Debug, Clone, PartialEq)]
pub struct CutOff {
    /// The centerline after the loop is removed.
    pub centerline: Centerline,
    /// Reduction of the centerline length: the arc of the loop minus the chord that
    /// replaces it.
    pub removed_length: Length<f64>,
}

impl Centerline {
    /// Creates a centerline from its points. Needs at least three points.
    ///
    /// Terms: PH-10-028
    pub fn new(points: Vec<Point2>) -> Result<Self, RiverError> {
        if points.len() < 3 {
            return Err(RiverError::TooFewPoints);
        }
        Ok(Self { points })
    }

    /// The points in order.
    ///
    /// Terms: PH-10-028
    pub fn points(&self) -> &[Point2] {
        &self.points
    }

    /// Total arc length of the polyline.
    ///
    /// Terms: PH-10-028
    pub fn length(&self) -> Length<f64> {
        Length::new(
            self.points
                .windows(2)
                .map(|w| segment_length(w[0], w[1]))
                .sum(),
        )
    }

    /// Curvature at each interior point, from the change of segment heading over the
    /// mean of the two adjacent segment lengths. The result has `len - 2` entries, for
    /// points `1 .. len - 1`.
    ///
    /// Terms: PH-10-028
    pub fn curvatures(&self) -> Vec<Curvature<f64>> {
        let n = self.points.len();
        let heading: Vec<f64> = self
            .points
            .windows(2)
            .map(|w| (w[1].y.value() - w[0].y.value()).atan2(w[1].x.value() - w[0].x.value()))
            .collect();
        let len: Vec<f64> = self
            .points
            .windows(2)
            .map(|w| segment_length(w[0], w[1]))
            .collect();
        (1..n - 1)
            .map(|i| {
                let mut dphi = heading[i] - heading[i - 1];
                // Wrap into (-pi, pi] so that a heading jump across the branch cut
                // does not look like a sharp turn.
                while dphi > std::f64::consts::PI {
                    dphi -= 2.0 * std::f64::consts::PI;
                }
                while dphi <= -std::f64::consts::PI {
                    dphi += 2.0 * std::f64::consts::PI;
                }
                Curvature::new(dphi / (0.5 * (len[i - 1] + len[i])))
            })
            .collect()
    }

    /// Moves each interior point along its right-hand normal by `speed * dt`, with the
    /// speeds given per interior point, and keeps the endpoints fixed. Returns the new
    /// centerline. The normal at point `i` comes from the chord `p[i+1] - p[i-1]`.
    ///
    /// Terms: PH-10-028
    pub fn migrate(&self, speeds: &[Velocity<f64>], dt: Time<f64>) -> Result<Self, RiverError> {
        let n = self.points.len();
        let dt = dt.value();
        if speeds.len() != n - 2 || !dt.is_finite() || dt < 0.0 {
            return Err(RiverError::OutOfRange);
        }
        let mut out = self.points.clone();
        for i in 1..n - 1 {
            let tx = self.points[i + 1].x.value() - self.points[i - 1].x.value();
            let ty = self.points[i + 1].y.value() - self.points[i - 1].y.value();
            let norm = (tx * tx + ty * ty).sqrt();
            if norm == 0.0 {
                return Err(RiverError::OutOfRange);
            }
            // Right-hand normal of the tangent (tx, ty) is (ty, -tx).
            let (nx, ny) = (ty / norm, -tx / norm);
            let d = speeds[i - 1].value() * dt;
            out[i] = Point2 {
                x: Length::new(self.points[i].x.value() + d * nx),
                y: Length::new(self.points[i].y.value() + d * ny),
            };
        }
        Ok(Self { points: out })
    }

    /// Cuts off the loop at the closest pair of non-adjacent points that lie within
    /// `threshold` of each other. The first pair found at the minimum distance is used.
    /// Returns `None` when no such pair exists.
    ///
    /// Terms: PH-10-028
    pub fn neck_cutoff(&self, threshold: Length<f64>) -> Option<CutOff> {
        let thr = threshold.value();
        let n = self.points.len();
        let mut best: Option<(usize, usize, f64)> = None;
        for i in 0..n {
            for j in (i + 2)..n {
                let d = segment_length(self.points[i], self.points[j]);
                if d < thr && best.is_none_or(|(_, _, bd)| d < bd) {
                    best = Some((i, j, d));
                }
            }
        }
        let (i, j, _) = best?;
        let removed: f64 = self.points[i..=j]
            .windows(2)
            .map(|w| segment_length(w[0], w[1]))
            .sum();
        let chord = segment_length(self.points[i], self.points[j]);
        let mut pts: Vec<Point2> = self.points[..=i].to_vec();
        pts.extend_from_slice(&self.points[j..]);
        // Removed loop = arc from i to j, replaced by the chord from i to j, which is
        // already the segment between the kept points.
        Some(CutOff {
            centerline: Self { points: pts },
            removed_length: Length::new(removed - chord),
        })
    }
}

/// Sine-generated centerline (Langbein & Leopold, 1966) with heading
/// `theta(s) = theta_0 sin(2 pi s / lambda)`, sampled at `points` equal arc-length
/// steps over `periods` wavelengths. Each segment uses the heading at its midpoint.
///
/// Terms: PH-10-028
pub fn sine_generated(
    amplitude_rad: f64,
    wavelength: Length<f64>,
    periods: f64,
    points: usize,
) -> Result<Centerline, RiverError> {
    let lam = wavelength.value();
    if !(lam > 0.0 && periods > 0.0 && amplitude_rad.is_finite()) || points < 2 {
        return Err(RiverError::OutOfRange);
    }
    let total = periods * lam;
    let ds = total / points as f64;
    let mut out = Vec::with_capacity(points + 1);
    let (mut x, mut y) = (0.0_f64, 0.0_f64);
    out.push(Point2 {
        x: Length::new(x),
        y: Length::new(y),
    });
    for k in 0..points {
        let s_mid = (k as f64 + 0.5) * ds;
        let theta = amplitude_rad * (2.0 * std::f64::consts::PI * s_mid / lam).sin();
        x += ds * theta.cos();
        y += ds * theta.sin();
        out.push(Point2 {
            x: Length::new(x),
            y: Length::new(y),
        });
    }
    Centerline::new(out)
}

/// Migration speed `v_n = E U h kappa` (see the module note on the unverified form).
///
/// Terms: PH-10-028
pub fn migration_speed(
    erodibility: f64,
    mean_velocity: Velocity<f64>,
    depth: Length<f64>,
    curvature: Curvature<f64>,
) -> Result<Velocity<f64>, RiverError> {
    let vals = [
        erodibility,
        mean_velocity.value(),
        depth.value(),
        curvature.value(),
    ];
    if !vals.iter().all(|v| v.is_finite()) || erodibility < 0.0 || depth.value() <= 0.0 {
        return Err(RiverError::OutOfRange);
    }
    Ok(Velocity::new(
        erodibility * mean_velocity.value() * depth.value() * curvature.value(),
    ))
}

fn segment_length(a: Point2, b: Point2) -> f64 {
    let dx = b.x.value() - a.x.value();
    let dy = b.y.value() - a.y.value();
    (dx * dx + dy * dy).sqrt()
}
