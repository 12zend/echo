//! Spherical atmosphere seen from outside: view geometry and upward radiance (T-0096).
//!
//! The observer may be above the top of the atmosphere. Its ray `x(s) = o − s p` (with `p` the
//! propagation direction of the light it receives) is followed as follows:
//!
//! - It misses the atmosphere: the radiance is zero ([`ViewPath::MissesAtmosphere`]).
//! - It reaches the ground inside the atmosphere: the path tracer adds the scattering and the
//!   ground reflection on that ray ([`ViewPath::Ground`]).
//! - It leaves through the top: the path tracer returns the radiance of the atmosphere alone
//!   ([`ViewPath::Escape`]).
//!
//! [`space_radiance`] returns the Stokes vector `(I, Q, U, V)` of the light that reaches the
//! observer, in the observer's meridian frame (the same convention as [`trace_sky`]). The
//! ground reflection is any [`GroundReflectance`]. The sun may be below the local horizon:
//! the upper atmosphere is still lit, and the terminator is where the sun-direction shadow of
//! the planet begins (see [`super::trace`]).
//!
//! Terms: PH-08-024

use echo_core::units::Length;

use super::frame::{Vec3f, dot, unit};
use super::shell::SphericalAtmosphere;
use super::trace::{
    GroundReflectance, Observer, SkyEstimate, SkySettings, SunBeam, trace_sky_with_ground,
};

/// Where the ray of an observer outside (or on) the top of the atmosphere ends.
///
/// Points are in metres from the planet centre.
///
/// Terms: PH-08-024
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ViewPath {
    /// The ray never enters the atmosphere. Its radiance is zero.
    MissesAtmosphere,
    /// The ray enters the atmosphere at `entry` and reaches the ground at `ground`.
    Ground {
        /// Entry point on the top sphere, or the observer itself if it is inside.
        entry: Vec3f,
        /// First ground point along the ray.
        ground: Vec3f,
    },
    /// The ray enters the atmosphere at `entry` and leaves through the top at `exit`.
    Escape {
        /// Entry point on the top sphere, or the observer itself if it is inside.
        entry: Vec3f,
        /// Exit point on the top sphere.
        exit: Vec3f,
    },
}

/// Classifies the ray of an observer at `position` that receives light propagating along
/// `propagation`. The ray is `position − s · propagation` for `s ≥ 0`.
///
/// `position` is measured from the planet centre. The direction need not be normalized.
///
/// Terms: PH-08-024
pub fn view_path(
    atmosphere: &SphericalAtmosphere,
    position: [Length; 3],
    propagation: Vec3f,
) -> ViewPath {
    let p = unit(propagation);
    let d = [-p[0], -p[1], -p[2]];
    let origin = position.map(|c| c.value());
    let Some((entry, _)) = atmosphere.entry_point(origin, d) else {
        return ViewPath::MissesAtmosphere;
    };
    let b = dot(entry, d);
    let radius = atmosphere.radius();
    // First contact with the planet sphere (the ground).
    let c_ground = dot(entry, entry) - radius * radius;
    let disc_ground = b * b - c_ground;
    if disc_ground >= 0.0 {
        let s = -b - disc_ground.sqrt();
        if s > 1e-3 {
            return ViewPath::Ground {
                entry,
                ground: add_scaled(entry, d, s),
            };
        }
    }
    // Leaving the top sphere: the larger root of the quadratic.
    let r_top = radius + atmosphere.top_altitude();
    let c_top = dot(entry, entry) - r_top * r_top;
    let s_exit = -b + (b * b - c_top).max(0.0).sqrt();
    ViewPath::Escape {
        entry,
        exit: add_scaled(entry, d, s_exit.max(0.0)),
    }
}

/// Upward radiance that an observer outside the atmosphere receives along `propagation`.
///
/// The Stokes vector is in the observer's meridian frame. A ray that misses the atmosphere
/// gives zero. `ground` may be any reflectance (for example a Lambertian one). The sun is given
/// by `sun` and may be below the local horizon of the observer's ground point.
///
/// Terms: PH-08-024, PH-08-106
pub fn space_radiance<G: GroundReflectance>(
    atmosphere: &SphericalAtmosphere,
    sun: &SunBeam,
    position: [Length; 3],
    propagation: Vec3f,
    settings: &SkySettings,
    ground: &G,
) -> SkyEstimate {
    let observer = Observer {
        position,
        propagation,
    };
    trace_sky_with_ground(atmosphere, sun, &observer, settings, ground)
}

fn add_scaled(p: Vec3f, d: Vec3f, s: f64) -> Vec3f {
    [p[0] + s * d[0], p[1] + s * d[1], p[2] + s * d[2]]
}
