//! Thin-lens camera: camera equation, circle of confusion and thin-lens ray generation
//! (`docs/02_light_transport_and_observer.md` §4).
//!
//! Coordinates (camera frame, metres): the lens is the plane `z = 0` with its centre at
//! the origin, the optical axis is `+z` (towards the scene), and the sensor is the plane
//! `z = -v` behind the lens. Sensor positions are given as `(x, y)` lengths in the
//! sensor plane. Ray origins and directions are `f64` vectors in metres, following the
//! `_m` convention of `echo_core::frames`.
//!
//! Derivation of the camera equation (radiometric, not a fitted constant):
//! a Lambertian-free extended scene of uniform radiance `L` fills the field, so the
//! irradiance at a sensor point is the integral of the radiance over the solid angle
//! that the entrance aperture subtends from that point:
//!
//! `E = ∫ L cos θ_s dΩ`, with `dΩ = A_lens cos θ_l / r²` for each aperture element.
//!
//! For a circular aperture of radius `a` at distance `v` from the sensor point on axis,
//! `cos θ_s = cos θ_l = v / r` and `r² = v² + ρ²`, so
//! `E = L · 2π ∫₀ᵃ ρ v² / (v² + ρ²)² dρ = π L a² / (v² + a²)`.
//! With the aperture radius `a = f / (2N)` and the image distance `v = f (1 + m)` for an
//! object at the focus distance (thin-lens magnification `m = f / (s - f)`), the paraxial
//! limit `a ≪ v` gives `a² / v² = 1 / (4 N² (1 + m)²)`, hence
//!
//! `E = π L T / (4 N² (1 + m)²)` on axis, and `E = π L T cos⁴θ / (4 N² (1 + m)²)` off axis
//!
//! where `T` is the transmittance of the optical path and `θ` the field angle. The
//! relative error of the paraxial form with respect to the exact aperture integral is
//! `ε = a² / v²` (see the tests). The `cos⁴θ` law follows from `r = v / cos θ` for a
//! sensor point at field angle `θ`, with the aperture small compared with `r`.
//!
//! Terms: PH-28-001, PH-28-007, PH-08-048, PH-08-047

use core::f64::consts::PI;
use core::fmt;

use echo_core::math::Vec3;
use echo_core::units::{Length, Radiance, SpectralRadiance};

/// Irradiance (W m^-2) has the same dimension as radiance (the steradian is dimensionless).
///
/// Terms: PH-28-001
pub type Irradiance<T = f64> = Radiance<T>;

/// Error for invalid camera parameters or out-of-range sensor coordinates.
///
/// Terms: PH-28-001
#[derive(Debug, Clone, PartialEq)]
pub enum CameraError {
    /// A camera parameter is out of its valid range.
    InvalidParameter(&'static str),
    /// A sensor coordinate lies outside the sensor.
    OutsideSensor,
}

impl fmt::Display for CameraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(what) => write!(f, "invalid camera parameter: {what}"),
            Self::OutsideSensor => write!(f, "sensor coordinate outside the sensor"),
        }
    }
}

impl std::error::Error for CameraError {}

/// A thin-lens camera focused at a fixed object distance.
///
/// Terms: PH-28-001, PH-08-047
#[derive(Debug, Clone, Copy)]
pub struct ThinLensCamera {
    focal_length: Length,
    f_number: f64,
    focus_distance: Length,
    sensor_width: Length,
    sensor_height: Length,
}

/// A camera-space ray generated through the thin lens (origin on the lens, unit direction).
///
/// Terms: PH-08-048
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThinLensRay {
    /// Origin on the lens plane (metres, camera frame).
    pub origin: Vec3<f64>,
    /// Unit direction pointing into the scene.
    pub direction: Vec3<f64>,
}

/// Image distance `v = f s / (s - f)` of an object at distance `s` (requires `s > f`).
///
/// Terms: PH-08-047
#[inline]
pub fn image_distance(focal_length: Length, object_distance: Length) -> Length {
    let f = focal_length.value();
    let s = object_distance.value();
    debug_assert!(s > f, "thin-lens image distance requires s > f");
    Length::new(f * s / (s - f))
}

/// Uniform sample of the unit disk from two uniform numbers in `[0, 1)` (area-uniform).
///
/// Returns `(u, w)` with `u² + w² ≤ 1`.
///
/// Terms: PH-08-048
#[inline]
pub fn sample_unit_disk(u1: f64, u2: f64) -> (f64, f64) {
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let (s, c) = phi.sin_cos();
    (r * c, r * s)
}

/// Camera equation for a uniform radiance `L` and transmittance `T` (paraxial form):
/// `E = π L T cos⁴θ / (4 N² (1 + m)²)`. See the module documentation for the derivation.
///
/// Terms: PH-28-001, PH-28-007
#[inline]
pub fn camera_equation_irradiance(
    radiance: Radiance,
    transmittance: f64,
    f_number: f64,
    magnification: f64,
    field_angle: f64,
) -> Irradiance {
    Irradiance::new(
        radiance.value()
            * camera_equation_factor(transmittance, f_number, magnification, field_angle),
    )
}

/// Spectral form of [`camera_equation_irradiance`] (the same linear factor per wavelength).
///
/// Terms: PH-28-001, PH-28-007
#[inline]
pub fn camera_equation_spectral_irradiance(
    radiance: SpectralRadiance,
    transmittance: f64,
    f_number: f64,
    magnification: f64,
    field_angle: f64,
) -> SpectralRadiance {
    SpectralRadiance::new(
        radiance.value()
            * camera_equation_factor(transmittance, f_number, magnification, field_angle),
    )
}

/// Linear factor `π T cos⁴θ / (4 N² (1 + m)²)` of the paraxial camera equation.
///
/// Terms: PH-28-001, PH-28-007
#[inline]
pub fn camera_equation_factor(
    transmittance: f64,
    f_number: f64,
    magnification: f64,
    field_angle: f64,
) -> f64 {
    let c = field_angle.cos();
    let c2 = c * c;
    let one_m = 1.0 + magnification;
    PI * transmittance * (c2 * c2) / (4.0 * f_number * f_number * one_m * one_m)
}

impl ThinLensCamera {
    /// Creates a camera. Requires `0 < f < s_f`, `N > 0` and positive sensor dimensions.
    ///
    /// Terms: PH-28-001, PH-08-047
    pub fn new(
        focal_length: Length,
        f_number: f64,
        focus_distance: Length,
        sensor_width: Length,
        sensor_height: Length,
    ) -> Result<Self, CameraError> {
        let f = focal_length.value();
        let s = focus_distance.value();
        if !(f.is_finite() && f > 0.0) {
            return Err(CameraError::InvalidParameter(
                "focal length must be positive",
            ));
        }
        if !(f_number.is_finite() && f_number > 0.0) {
            return Err(CameraError::InvalidParameter("f-number must be positive"));
        }
        if !(s.is_finite() && s > f) {
            return Err(CameraError::InvalidParameter(
                "focus distance must exceed focal length",
            ));
        }
        if !(sensor_width.value() > 0.0 && sensor_height.value() > 0.0) {
            return Err(CameraError::InvalidParameter(
                "sensor dimensions must be positive",
            ));
        }
        Ok(Self {
            focal_length,
            f_number,
            focus_distance,
            sensor_width,
            sensor_height,
        })
    }

    /// Focal length `f`.
    ///
    /// Terms: PH-08-047
    pub fn focal_length(&self) -> Length {
        self.focal_length
    }

    /// Working f-number `N = f / D`.
    ///
    /// Terms: PH-28-001
    #[inline]
    pub fn f_number(&self) -> f64 {
        self.f_number
    }

    /// Focus distance `s_f` (object side).
    ///
    /// Terms: PH-08-047
    pub fn focus_distance(&self) -> Length {
        self.focus_distance
    }

    /// Sensor width and height.
    ///
    /// Terms: PH-28-001
    pub fn sensor_size(&self) -> (Length, Length) {
        (self.sensor_width, self.sensor_height)
    }

    /// Entrance pupil diameter `D = f / N`.
    ///
    /// Terms: PH-28-001
    pub fn aperture_diameter(&self) -> Length {
        Length::new(self.focal_length.value() / self.f_number)
    }

    /// Sensor distance behind the lens when focused: `v_f = f s_f / (s_f - f)`.
    ///
    /// Terms: PH-08-047
    #[inline]
    pub fn sensor_distance(&self) -> Length {
        image_distance(self.focal_length, self.focus_distance)
    }

    /// Magnification at the focus distance: `m = f / (s_f - f)`.
    ///
    /// Terms: PH-28-001
    #[inline]
    pub fn magnification(&self) -> f64 {
        let f = self.focal_length.value();
        f / (self.focus_distance.value() - f)
    }

    /// Image irradiance on the sensor for a scene radiance `L` and transmittance `T` at the
    /// given field angle, using the camera equation at the focus distance.
    ///
    /// Terms: PH-28-001, PH-28-007
    pub fn irradiance_on_sensor(
        &self,
        radiance: Radiance,
        transmittance: f64,
        field_angle: f64,
    ) -> Irradiance {
        camera_equation_irradiance(
            radiance,
            transmittance,
            self.f_number,
            self.magnification(),
            field_angle,
        )
    }

    /// Spectral form of [`ThinLensCamera::irradiance_on_sensor`].
    ///
    /// Terms: PH-28-001, PH-28-007
    pub fn spectral_irradiance_on_sensor(
        &self,
        radiance: SpectralRadiance,
        transmittance: f64,
        field_angle: f64,
    ) -> SpectralRadiance {
        camera_equation_spectral_irradiance(
            radiance,
            transmittance,
            self.f_number,
            self.magnification(),
            field_angle,
        )
    }

    /// Diameter of the blur circle on the sensor for a point at object distance `s`:
    /// `c = A |s - s_f| / s · f / (s_f - f)` with `A = f / N` (similar triangles on the
    /// marginal rays, exact for the thin lens).
    ///
    /// Terms: PH-08-048
    pub fn circle_of_confusion(&self, object_distance: Length) -> Length {
        let f = self.focal_length.value();
        let s_f = self.focus_distance.value();
        let s = object_distance.value();
        let a = f / self.f_number;
        Length::new(a * (s - s_f).abs() / s * f / (s_f - f))
    }

    /// Generates a camera ray through the lens for a sensor point `(x, y)` and a lens sample
    /// `(u, w)` in the unit disk (see [`sample_unit_disk`]). The ray is aimed at the point in
    /// focus that the sensor point images through the lens centre.
    ///
    /// Terms: PH-08-047, PH-08-048
    #[inline]
    pub fn generate_ray(
        &self,
        sensor_x: Length,
        sensor_y: Length,
        lens_uv: (f64, f64),
    ) -> Result<ThinLensRay, CameraError> {
        let (x, y) = (sensor_x.value(), sensor_y.value());
        let v = self.sensor_distance().value();
        let s_f = self.focus_distance.value();
        if x.abs() > 0.5 * self.sensor_width.value() || y.abs() > 0.5 * self.sensor_height.value() {
            return Err(CameraError::OutsideSensor);
        }
        // Sensor point, and the in-focus point reached along the centre ray through the lens
        // centre (the origin): p_f = p_s · (-s_f / v) lies on z = s_f.
        let p_s = Vec3::new(x, y, -v);
        let p_f = p_s * (-s_f / v);
        let a = 0.5 * self.aperture_diameter().value();
        let origin = Vec3::new(lens_uv.0 * a, lens_uv.1 * a, 0.0);
        let direction = (p_f - origin).normalized();
        Ok(ThinLensRay { origin, direction })
    }

    /// Intersection with the sensor plane of the thin-lens image of an object-space point
    /// `q = (X, Y, s)` (camera frame, `s > f`), for a lens sample `(u, w)` in the unit disk.
    ///
    /// The image point is `I = -(v/s)(X, Y) , -v`. The ray through the lens sample `o` and `I`
    /// meets the sensor plane `z = -v_f` at parameter `t = v_f / v` from `o`.
    ///
    /// Terms: PH-08-047, PH-08-048
    pub fn sensor_hit(&self, object_point: Vec3<f64>, lens_uv: (f64, f64)) -> (Length, Length) {
        let s = object_point.z;
        let v = image_distance(self.focal_length, Length::new(s)).value();
        let v_f = self.sensor_distance().value();
        let a = 0.5 * self.aperture_diameter().value();
        let o = (lens_uv.0 * a, lens_uv.1 * a);
        let i = (-object_point.x * v / s, -object_point.y * v / s);
        let t = v_f / v;
        (
            Length::new(o.0 + t * (i.0 - o.0)),
            Length::new(o.1 + t * (i.1 - o.1)),
        )
    }
}
