//! Robust ray origin offset for avoiding self-intersection.
//!
//! Implements the bit-manipulation method of Wächter & Binder, "A Fast and Robust Method
//! for Avoiding Self-Intersection", Ray Tracing Gems (2019), ch. 6. The original is written
//! for `f32`. Here it is applied to `f64` with the same structure:
//!
//! - Large coordinates (`|p| >= ORIGIN`) move by `INT_SCALE` units in the last place (ulp)
//!   of the coordinate, in the direction of the normal's sign. This displacement scales with
//!   the magnitude of the coordinate, so it stays representable at astronomical distances.
//! - Small coordinates (`|p| < ORIGIN`) move by an absolute `FLOAT_SCALE` metres, because ulp
//!   displacements vanish near zero.
//!
//! `INT_SCALE = 256` is the paper's value for `f32` (2^8 ulps). It is kept in ulps here, so
//! the relative displacement is 256 * 2^-52 (about 5.7e-14) of the coordinate, which is
//! roughly the same number of machine epsilons as the `f32` original.
//!
//! The numeric constants are not physical parameters. They are numerical safety margins
//! (AGENTS.md §1.2: no appearance-driven coefficients in physics modules) and are documented here.

use echo_core::math::Vec3;

/// Below this absolute coordinate (metres), the fixed displacement is used.
const ORIGIN: f64 = 1.0 / 32.0;
/// Fixed displacement in metres for coordinates with `|p| < ORIGIN`.
const FLOAT_SCALE: f64 = 1.0 / 65536.0;
/// Displacement in ulps of the coordinate for `|p| >= ORIGIN`.
const INT_SCALE: f64 = 256.0;

/// Offsets a ray origin `p` (metres) off the surface with geometric unit normal `n`.
///
/// `n` must be oriented toward the side the new ray leaves (`n · dir > 0` for the outgoing
/// ray). Passing the opposite normal moves the origin to the other side. The returned point
/// is displaced by about `256 ulp(p)` per component, plus the `FLOAT_SCALE` rule near zero.
///
/// Terms: PH-08-002
pub fn offset_ray_origin(p: Vec3<f64>, n: Vec3<f64>) -> Vec3<f64> {
    Vec3::new(
        offset_component(p.x, n.x),
        offset_component(p.y, n.y),
        offset_component(p.z, n.z),
    )
}

fn offset_component(p: f64, n: f64) -> f64 {
    if p.abs() < ORIGIN {
        return p + FLOAT_SCALE * n;
    }
    // `n` is a unit-vector component, so `step` is in [-256, 256] ulps.
    let step = (INT_SCALE * n) as i64;
    let step = if p < 0.0 { -step } else { step };
    f64::from_bits(p.to_bits().wrapping_add_signed(step))
}
