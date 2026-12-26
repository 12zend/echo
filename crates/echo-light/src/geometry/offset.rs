//! Ray origin offset for avoiding self-intersection.
//!
//! A ray that leaves a surface starts at a computed hit point, which lies off the true surface by
//! the rounding error of the intersection. The origin is moved along the geometric normal by
//!
//! `δ = MIN_OFFSET + RELATIVE_OFFSET · max(|x|, |y|, |z|)`
//!
//! so that the new ray starts on its own side of the surface.
//!
//! - `RELATIVE_OFFSET = 64 ε` (`ε = 2⁻⁵²`) covers the rounding of coordinates, which grows with
//!   their magnitude (about 2 mm at 1 au).
//! - `MIN_OFFSET = 1 nm` covers the iterative intersections (the torus is accurate to
//!   7·10⁻¹¹ m, T-0069). It is far below the wavelength of light and the size of any part.
//!
//! The displacement is parallel to the normal at every position. The earlier version applied
//! the integer method of Wächter & Binder (Ray Tracing Gems, 2019, ch. 6) with its `f32` constants
//! to each component: 15 µm for components below 1/32 m and 256 ulp for the others, so the
//! origin moved sideways as well and by far more than `f64` needs (T-0070).
//!
//! The constants are numerical safety margins, not physical parameters.

use echo_core::math::Vec3;

/// Displacement at the coordinate origin, in metres.
const MIN_OFFSET: f64 = 1e-9;
/// Displacement per metre of the largest coordinate.
const RELATIVE_OFFSET: f64 = 64.0 * f64::EPSILON;

/// Offsets a ray origin `p` (metres) off the surface with geometric unit normal `n`.
///
/// `n` must be oriented toward the side the new ray leaves (`n · dir > 0` for the outgoing
/// ray). Passing the opposite normal moves the origin to the other side.
///
/// Terms: PH-08-002
#[inline]
pub fn offset_ray_origin(p: Vec3<f64>, n: Vec3<f64>) -> Vec3<f64> {
    let scale = p.x.abs().max(p.y.abs()).max(p.z.abs());
    p + n * (MIN_OFFSET + RELATIVE_OFFSET * scale)
}
