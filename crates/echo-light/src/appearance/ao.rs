//! Ambient occlusion: the cosine-weighted hemispherical visibility fraction
//! `AO(p) = (1/π) ∫_Ω V(p, ω) cos θ dω` (Zhukov et al. 1998; 未照合 for the printed form).
//! It is a diagnostic quantity only (card PH-08-088), not a substitute for global illumination.
//!
//! Terms: PH-08-088

use echo_core::math::Vec3;

use crate::geometry::cosine_hemisphere;

use super::AppearanceError;

/// Cosine-weighted hemispherical visibility at `point` around `normal`, by deterministic
/// midpoint quadrature over the cosine-weighted hemisphere. The hemisphere is sampled on a
/// uniform grid of `radial_samples × azimuth_samples` points in `(u1, u2)` of
/// [`cosine_hemisphere`] (so the expectation of an arbitrary visibility function is the
/// cosine-weighted integral). `occluded(point, direction)` returns true when the ray from
/// `point` in `direction` is blocked by scene geometry.
///
/// The result lies in `[0, 1]`: 1 is an open hemisphere, 0 a fully closed one.
///
/// Terms: PH-08-088
pub fn ambient_occlusion(
    point: Vec3<f64>,
    normal: Vec3<f64>,
    radial_samples: usize,
    azimuth_samples: usize,
    occluded: impl Fn(Vec3<f64>, Vec3<f64>) -> bool,
) -> Result<f64, AppearanceError> {
    if normal.norm() <= 0.0
        || !normal.x.is_finite()
        || !normal.y.is_finite()
        || !normal.z.is_finite()
    {
        return Err(AppearanceError::new(
            "ambient-occlusion normal must be finite and non-zero",
        ));
    }
    if radial_samples == 0 || azimuth_samples == 0 {
        return Err(AppearanceError::new(
            "ambient-occlusion sample counts must be positive",
        ));
    }
    let n = normal.normalized();
    let mut visible = 0usize;
    let total = radial_samples * azimuth_samples;
    for i in 0..radial_samples {
        let u1 = (i as f64 + 0.5) / radial_samples as f64;
        for j in 0..azimuth_samples {
            let u2 = (j as f64 + 0.5) / azimuth_samples as f64;
            let dir = cosine_hemisphere(n, u1, u2).dir;
            if !occluded(point, dir) {
                visible += 1;
            }
        }
    }
    Ok(visible as f64 / total as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Plane, Ray, Shape, Sphere};

    #[test]
    fn open_and_closed_hemispheres() {
        let p = Vec3::new(0.0, 0.0, 0.0);
        let n = Vec3::new(0.0, 0.0, 1.0);
        let open = ambient_occlusion(p, n, 8, 64, |_, _| false).unwrap();
        assert_eq!(open, 1.0);
        let sphere = Shape::Sphere(Sphere::new(p, 1.0));
        let closed = ambient_occlusion(p, n, 8, 64, |p, d| {
            sphere.intersect(&Ray::new(p, d)).is_some()
        })
        .unwrap();
        assert_eq!(closed, 0.0);
        // A perpendicular infinite wall at x = -0.5 blocks half of the hemisphere.
        let wall = Shape::Plane(Plane::new(
            Vec3::new(-0.5, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        ));
        let corner = ambient_occlusion(p, n, 8, 1024, |p, d| {
            wall.intersect(&Ray::new(p, d)).is_some()
        })
        .unwrap();
        assert!((corner - 0.5).abs() < 1e-3, "corner ao = {corner}");
    }
}
