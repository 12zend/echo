//! Lens camera: sensor points traced backwards through a sequential spherical lens
//! into object space (`docs/02_light_transport_and_observer.md` §4.1, T-0035).
//!
//! Coordinates follow [`crate::lens`]: light travels in +z in the forward frame. The
//! object is at negative z. The sensor lies behind the last vertex at
//! `z = z_last + d`, where `d` is the sensor distance measured from the last vertex.
//!
//! Estimator. For uniform object-space radiance `L` (lossless, `n = 1` on both sides,
//! so radiance is invariant along each traced ray), the sensor irradiance is
//! `E = ∫ L cos θ_s dω`, integrated over the directions `dω` from the sensor point that
//! enter the lens. Every such direction crosses the vertex-side cap of the last surface
//! exactly once, so the integral is parametrised by cap points `q`:
//! `dω = cos θ_q dA_q / r²`, with `r = |q - p|`. Sampling `q` uniformly by area on the
//! cap (area `A`) gives the weight
//!
//! `w = cos θ_s · cos θ_q · A / r²`, and `E ≈ (1/N) Σ w_i L(ray_i)`.
//!
//! A ray that is blocked, or totally reflected inside the lens, has `w = 0`. The cap
//! contains every ray that can enter the lens, so the estimator stays unbiased for any
//! lens. The sampled set is the cap itself, not a plane, which avoids the sag error of
//! a plane-based sampling domain. The object-space ray comes from tracing the reversed
//! lens (surfaces in reverse order, radii negated), using the same [`Lens::trace`] as the
//! forward lens.
//!
//! Assumption: the sensor point sees the cap once (no second vertex-side root on the
//! same line). This holds for the sensor on the air side of the last surface, as in
//! typical lenses.
//!
//! Focus. Moving the whole lens changes the sensor distance `d`. [`paraxial_image_distance`]
//! gives `d` for an object at a finite distance from the paraxial trace, or the back
//! focal length for an object at infinity.
//!
//! Terms: PH-08-047, PH-08-049, PH-28-007

use core::fmt;

use echo_core::units::{Dimensionless, Length};

use crate::lens::{Lens, LensError, Medium, Ray, Surface, TraceOutcome};

/// Error for lens cameras.
///
/// Terms: PH-08-047
#[derive(Debug)]
pub enum LensCameraError {
    /// A parameter is out of its valid range.
    InvalidParameter(&'static str),
    /// A sensor coordinate lies outside the sensor.
    OutsideSensor,
    /// The lens could not be evaluated (glass dispersion out of range).
    Lens(LensError),
}

impl fmt::Display for LensCameraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(what) => write!(f, "invalid lens camera parameter: {what}"),
            Self::OutsideSensor => write!(f, "sensor coordinate outside the sensor"),
            Self::Lens(e) => write!(f, "lens error: {e}"),
        }
    }
}

impl std::error::Error for LensCameraError {}

impl From<LensError> for LensCameraError {
    fn from(e: LensError) -> Self {
        Self::Lens(e)
    }
}

/// One camera sample: the object-space ray that carries the radiance, and the weight
/// that converts that radiance into a sensor irradiance contribution.
///
/// `ray` is `None` when the sample is vignetted (`weight` is then zero). The ray origin
/// lies on the object-side surface, and its direction points from the sensor into the
/// scene (toward negative z).
///
/// Terms: PH-08-047, PH-28-007
#[derive(Clone, Copy, Debug)]
pub struct LensCameraSample {
    /// Object-space ray, or `None` if the sample is vignetted.
    pub ray: Option<Ray>,
    /// Dimensionless irradiance weight: `E ≈ mean(weight · L)`.
    pub weight: Dimensionless,
}

/// A sequential lens viewed from a sensor behind its last vertex.
///
/// Terms: PH-08-047
#[derive(Clone, Debug)]
pub struct LensCamera {
    lens: Lens,
    reversed: Lens,
    last_surface: Surface,
    last_vertex: Length,
    sensor_distance: Length,
    sensor_width: Length,
    sensor_height: Length,
}

/// Paraxial image distance from the last vertex for an object at distance `object_distance`
/// in front of the first vertex (`f64::INFINITY` for an object at infinity). The paraxial
/// trace starts from an on-axis object point, and the image is where the traced ray meets
/// the axis. The result is linear in the ray, so its scale does not matter.
///
/// Terms: PH-08-047
pub fn paraxial_image_distance(
    lens: &Lens,
    lambda: Length,
    object_distance: Length,
) -> Result<Length, LensCameraError> {
    let s = object_distance.value();
    if s.is_nan() || s <= 0.0 {
        return Err(LensCameraError::InvalidParameter(
            "object distance must be positive or infinite",
        ));
    }
    let n = lens.refractive_indices(lambda)?;
    let surfaces = lens.surfaces();
    let last = surfaces.len() - 1;
    // Starting ray: height y and reduced angle nu = n u. Collimated input at infinity,
    // otherwise the ray from the on-axis object point with u = 1 (the trace is linear).
    let (mut y, mut nu) = if s.is_infinite() {
        (1.0_f64, 0.0_f64)
    } else {
        (s, 1.0_f64)
    };
    for (i, surface) in surfaces.iter().enumerate() {
        let r = surface.radius.value();
        let power = if r == 0.0 { 0.0 } else { (n[i + 1] - n[i]) / r };
        nu -= y * power;
        if i < last {
            y += nu / n[i + 1] * surface.thickness.value();
        }
    }
    if nu == 0.0 {
        return Err(LensCameraError::InvalidParameter("image at infinity"));
    }
    Ok(Length::new(-y * n[last + 1] / nu))
}

impl LensCamera {
    /// Creates a camera with the sensor at `sensor_distance` behind the last vertex.
    ///
    /// Terms: PH-08-047
    pub fn new(
        lens: Lens,
        sensor_distance: Length,
        sensor_width: Length,
        sensor_height: Length,
    ) -> Result<Self, LensCameraError> {
        let d = sensor_distance.value();
        if !(d.is_finite() && d > 0.0) {
            return Err(LensCameraError::InvalidParameter(
                "sensor distance must be positive",
            ));
        }
        if !(sensor_width.value() > 0.0 && sensor_height.value() > 0.0) {
            return Err(LensCameraError::InvalidParameter(
                "sensor dimensions must be positive",
            ));
        }
        let reversed = reverse_lens(&lens)?;
        let surfaces = lens.surfaces();
        let n = surfaces.len();
        let last_vertex: f64 = surfaces
            .iter()
            .take(n.saturating_sub(1))
            .map(|s| s.thickness.value())
            .sum();
        let last_surface = surfaces[n - 1].clone();
        Ok(Self {
            lens,
            reversed,
            last_surface,
            last_vertex: Length::new(last_vertex),
            sensor_distance,
            sensor_width,
            sensor_height,
        })
    }

    /// Creates a camera focused on an object at `object_distance` (`f64::INFINITY` for infinity)
    /// at wavelength `lambda`. Focus is set by moving the whole lens, that is, by the sensor
    /// distance from the paraxial image.
    ///
    /// Terms: PH-08-047
    pub fn focused(
        lens: Lens,
        lambda: Length,
        object_distance: Length,
        sensor_width: Length,
        sensor_height: Length,
    ) -> Result<Self, LensCameraError> {
        let d = paraxial_image_distance(&lens, lambda, object_distance)?;
        Self::new(lens, d, sensor_width, sensor_height)
    }

    /// The forward lens.
    pub fn lens(&self) -> &Lens {
        &self.lens
    }

    /// Sensor distance measured from the last vertex.
    ///
    /// Terms: PH-08-047
    pub fn sensor_distance(&self) -> Length {
        self.sensor_distance
    }

    /// Sensor width and height.
    pub fn sensor_size(&self) -> (Length, Length) {
        (self.sensor_width, self.sensor_height)
    }

    /// Traces a camera ray from the sensor point `(sensor_x, sensor_y)` (origin at the sensor
    /// centre, in the sensor plane) through the lens sample `lens_uv` in `[0, 1)²`. The
    /// wavelength `lambda` sets the refractive indices.
    ///
    /// Terms: PH-08-047, PH-08-049, PH-28-007
    pub fn sample_ray(
        &self,
        sensor_x: Length,
        sensor_y: Length,
        lambda: Length,
        lens_uv: (f64, f64),
    ) -> Result<LensCameraSample, LensCameraError> {
        let (x, y) = (sensor_x.value(), sensor_y.value());
        if x.abs() > 0.5 * self.sensor_width.value() || y.abs() > 0.5 * self.sensor_height.value() {
            return Err(LensCameraError::OutsideSensor);
        }
        let z_last = self.last_vertex.value();
        let p = [x, y, z_last + self.sensor_distance.value()];
        let (q, normal, area) = cap_point(&self.last_surface, z_last, lens_uv);

        // Solid-angle measure from the sensor point, in the forward frame.
        let delta = sub(q, p);
        let r2 = dot(delta, delta);
        let dir = scale(delta, 1.0 / r2.sqrt());
        let cos_sensor = dir[2].abs();
        let cos_surface = dot(normal, dir).abs();
        let weight = cos_sensor * cos_surface * area / r2;

        // Reversed frame: z' = z_last - z, so the ray moves toward +z' and reaches the lens.
        let indices = self.reversed.refractive_indices(lambda)?;
        let origin = [Length::new(x), Length::new(y), Length::new(z_last - p[2])];
        let rev_dir = [dir[0], dir[1], -dir[2]];
        match self.reversed.trace(
            &Ray {
                origin,
                direction: rev_dir,
            },
            &indices,
        ) {
            TraceOutcome::Transmitted(out) => {
                let o = out.origin.map(|l| l.value());
                let d = out.direction;
                Ok(LensCameraSample {
                    ray: Some(Ray {
                        origin: [
                            Length::new(o[0]),
                            Length::new(o[1]),
                            Length::new(z_last - o[2]),
                        ],
                        direction: [d[0], d[1], -d[2]],
                    }),
                    weight: Dimensionless::new(weight),
                })
            }
            _ => Ok(LensCameraSample {
                ray: None,
                weight: Dimensionless::new(0.0),
            }),
        }
    }
}

/// The lens with its surfaces in reverse order (image side first). Radii are negated,
/// and each thickness and medium moves to the matching interface. Its refractive indices
/// are the forward indices in reverse order.
fn reverse_lens(lens: &Lens) -> Result<Lens, LensError> {
    let s = lens.surfaces();
    let n = s.len();
    let surfaces: Vec<Surface> = (0..n)
        .map(|k| {
            let j = n - 1 - k;
            let medium_after = if j == 0 {
                Medium::Air
            } else {
                s[j - 1].medium_after.clone()
            };
            let thickness = if k + 1 < n {
                s[j - 1].thickness
            } else {
                Length::new(0.0)
            };
            Surface {
                radius: Length::new(-s[j].radius.value()),
                thickness,
                medium_after,
                semi_aperture: s[j].semi_aperture,
            }
        })
        .collect();
    Lens::from_parts(
        format!("{}_reversed", lens.name()),
        surfaces,
        n - 1 - lens.aperture_stop(),
    )
}

/// Point on the vertex-side cap of `surface` (vertex at `z_last`), sampled uniformly by
/// area from `(u1, u2)`. Returns the point, a unit normal and the cap area.
///
/// For a sphere of radius `R` with centre at `z_last + R`, the cap is the set of points at
/// polar angle `θ ≤ asin(a / |R|)` from the vertex. Its area element is `|R|² dcos θ dφ`,
/// so `cos θ` is uniform on `[cos θ_max, 1]`. A plane uses the uniform disk.
fn cap_point(surface: &Surface, z_last: f64, lens_uv: (f64, f64)) -> ([f64; 3], [f64; 3], f64) {
    let (u1, u2) = lens_uv;
    let r = surface.radius.value();
    let a = surface.semi_aperture.value();
    let phi = core::f64::consts::TAU * u2;
    if r == 0.0 {
        let rho = a * u1.sqrt();
        let q = [rho * phi.cos(), rho * phi.sin(), z_last];
        return (q, [0.0, 0.0, 1.0], core::f64::consts::PI * a * a);
    }
    let big_r = r.abs();
    let cos_max = (1.0 - (a / big_r) * (a / big_r)).sqrt();
    let c = 1.0 - u1 * (1.0 - cos_max);
    let s = (1.0 - c * c).sqrt();
    // Unit radial vector from the centre. At c = 1 it points to the vertex.
    let unit = [s * phi.cos(), s * phi.sin(), -r.signum() * c];
    let centre_z = z_last + r;
    let q = [big_r * unit[0], big_r * unit[1], centre_z + big_r * unit[2]];
    let area = core::f64::consts::TAU * big_r * big_r * (1.0 - cos_max);
    (q, unit, area)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
