//! The Sun at the same hour through a year: the composite photograph of the analemma.

use echo_core::units::{Length, Time};
use echo_cosmos::earth::EarthModel;
use echo_cosmos::planet::Site;
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::Primitive;

use super::{constants, planck_with, text};
use crate::gallery::{Light, View};
use crate::shapes::{V, v};
use crate::surfaces::matte;
use crate::{Cx, Parts, rgb};

/// Days from J2000.0 (2000-01-01 12:00 TT) to 2027-01-01 00:00 UT, and TT − UT1 then, s (about 69 s,
/// IERS Bulletin A of 2024; unverified for 2027).
const START_DAYS: f64 = 9861.5;
const DELTA_T: f64 = 69.0;

/// Direction of the scene (`+y` up, the camera looking south along `−z`) of the azimuth (from the
/// north towards the east) and the altitude, both in radians.
pub(super) fn sky_direction(azimuth: f64, altitude: f64) -> V {
    let (sa, ca) = azimuth.sin_cos();
    let (se, ce) = altitude.sin_cos();
    v(-ce * sa, se, ce * ca)
}

/// Azimuth and altitude of the Sun, radians, at the latitude `lat` and the longitude `lon` (degrees)
/// on the day `day` of 2027 at the clock time `hour` of the zone `zone` (hours east of Greenwich).
pub(super) fn sun_at(
    model: &EarthModel,
    lat: f64,
    lon: f64,
    zone: f64,
    day: f64,
    hour: f64,
) -> Result<(f64, f64), String> {
    let site = Site {
        longitude_east_rad: lon.to_radians(),
        geodetic_latitude_rad: lat.to_radians(),
        height: Length::new(0.0),
    };
    let ut_days = START_DAYS + day + (hour - zone) / 24.0;
    let t = Time::new(ut_days * 86_400.0 + DELTA_T);
    let s = model
        .sun_horizontal(&site, t, Time::new(DELTA_T))
        .map_err(text)?;
    Ok((s.azimuth_rad, s.altitude_rad))
}

/// The camera, near the ground of the meadow, looking south-east and up.
pub(super) const VIEW: View = View::new(
    [0.0, 1.5, 0.0],
    [-0.821, 1.5 + 0.407, -0.400],
    70.0,
    // The Sun of the frame of the foreground, taken at the equinox in March.
    Light::Day(35.0, 209.0),
);

/// The images of the Sun.
pub(super) fn seasons(cx: &Cx) -> Result<Parts, String> {
    let model = EarthModel::from_params(cx.params).map_err(text)?;
    let (lat, lon, zone) = (cx.get("latitude"), cx.get("longitude"), cx.get("zone"));
    let hour = cx.get("hour");
    let every = cx.get("every").max(1.0);
    let (h, c, k) = constants(cx)?;
    let t_sun = 5772.0;
    // Radius of the Sun's disc seen from the Earth.
    let radius = (cx.si("astro.sun.radius")? / cx.si("astro.au")?).asin();
    // Each frame of the Sun goes through a dark filter of the optical density 5, as for a solar
    // filter of a camera (the foreground frame is taken without it). The air in front of the Sun is
    // left out.
    let filter = 1e-5;
    let radiance = rgb::sampled(|l| filter * planck_with(h, c, k, l.value(), t_sun));
    let far = 1e5;
    let eye = v(VIEW.eye[0], VIEW.eye[1], VIEW.eye[2]);
    let last = cx.time.clamp(0.0, 365.0);
    let mut primitives = Vec::new();
    let mut day = 0.0;
    while day <= last + 1e-9 {
        let (az, alt) = sun_at(&model, lat, lon, zone, day, hour)?;
        if alt > 0.0 {
            let d = sky_direction(az, alt);
            primitives.push(Primitive::new(
                Shape::Sphere(Sphere::new(eye + d * far, far * radius.tan())),
                matte([0.0; 3]).with_emission_spectrum(radiance.clone()),
            ));
        }
        day += every;
    }
    Ok(primitives.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At noon of the local mean time on the 35th parallel the Sun stands 90° − 35° ± 23.44° high at
    /// the solstices, and the year's noons spread about ±4° in azimuth (the equation of time, up to
    /// some 16 minutes).
    ///
    /// Terms: PH-18-054
    #[test]
    fn noon_sun_climbs_and_sinks_with_the_tilt() {
        let model = EarthModel::new().unwrap();
        let alt = |day: f64| sun_at(&model, 35.0, 135.0, 9.0, day, 12.0).unwrap();
        let (_, june) = alt(171.0);
        let (_, december) = alt(354.0);
        assert!(
            (june.to_degrees() - 78.44).abs() < 0.3,
            "{}",
            june.to_degrees()
        );
        assert!((december.to_degrees() - 31.56).abs() < 0.3);
        let azimuths: Vec<f64> = (0..365)
            .step_by(3)
            .map(|d| alt(f64::from(d)).0.to_degrees())
            .collect();
        let (lo, hi) = azimuths
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        assert!(lo > 170.0 && hi < 190.0 && hi - lo > 4.0, "{lo} {hi}");
    }
}
