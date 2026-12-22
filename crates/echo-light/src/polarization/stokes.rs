//! Stokes vectors and the orthonormal frame they are expressed in.
//!
//! Convention used throughout `echo-light::polarization` (dimensionless, `f64`):
//!
//! - `S0 = I`, `S1 = I_ref - I_ref⊥`, `S2 = I_45 - I_135`, `S3 = I_RCP - I_LCP`.
//! - The frame is right-handed: `reference` is the S1 axis, `second_axis = propagation × reference`
//!   is the S2 axis, and `propagation` is the direction of travel.
//! - Viewed by the receiver (looking into the beam), a positive S3 is right-handed
//!   circular polarization. This is the Goldstein ("Polarized Light") convention, fixed by
//!   ADR-0005 §1 with the time factor `exp(−iωt)` and `S3 = 2 Im(E1 E2*)`.
//! - The polarization azimuth is `ψ = ½·atan2(S2, S1)` measured from `reference` toward `second_axis`.
//!
//! Terms: PH-08-033

use echo_core::math::Vec3;

use super::mueller::frame_rotation;

/// Orthonormal frame for a Stokes vector: propagation direction and the S1 reference axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    propagation: Vec3<f64>,
    reference: Vec3<f64>,
}

impl Frame {
    /// Builds a frame from a propagation direction and a reference direction.
    ///
    /// `propagation` is normalized. `reference` is projected onto the plane perpendicular to
    /// `propagation` and normalized, so any non-degenerate reference direction is accepted.
    ///
    /// # Panics
    /// Panics if either vector is zero or if `reference` is parallel to `propagation`.
    ///
    /// Terms: PH-08-033
    pub fn new(propagation: Vec3<f64>, reference: Vec3<f64>) -> Self {
        assert!(
            propagation.norm() > 0.0,
            "propagation direction must be non-zero"
        );
        let p = propagation.normalized();
        let r = reference - p * reference.dot(p);
        assert!(
            r.norm() > 1e-12,
            "reference must not be parallel to propagation"
        );
        Self {
            propagation: p,
            reference: r.normalized(),
        }
    }

    /// Unit direction of propagation.
    pub fn propagation(&self) -> Vec3<f64> {
        self.propagation
    }

    /// Unit S1 reference axis, perpendicular to `propagation`.
    pub fn reference(&self) -> Vec3<f64> {
        self.reference
    }

    /// Unit S2 axis, `propagation × reference`.
    pub fn second_axis(&self) -> Vec3<f64> {
        self.propagation.cross(self.reference)
    }

    /// Frame rotated by `angle_rad` about `propagation` (right-hand rule).
    ///
    /// The Stokes components of a fixed light state change accordingly; see [`Stokes::rotate_frame`].
    pub fn rotate(&self, angle_rad: f64) -> Self {
        let (s, c) = angle_rad.sin_cos();
        Self {
            propagation: self.propagation,
            reference: self.reference * c + self.second_axis() * s,
        }
    }
}

/// Stokes vector `[S0, S1, S2, S3]` together with the frame it is expressed in.
///
/// Terms: PH-08-033, PH-08-036, PH-08-037
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stokes {
    /// Components `[S0, S1, S2, S3]` in `frame`.
    pub s: [f64; 4],
    /// Frame the components are expressed in.
    pub frame: Frame,
}

impl Stokes {
    /// Creates a Stokes vector from its components and frame.
    pub fn new(s: [f64; 4], frame: Frame) -> Self {
        Self { s, frame }
    }

    /// Unpolarized light of the given intensity `s0`.
    pub fn unpolarized(s0: f64, frame: Frame) -> Self {
        Self::new([s0, 0.0, 0.0, 0.0], frame)
    }

    /// Re-expresses the same light in the frame rotated by `angle_rad` about the propagation axis.
    ///
    /// The components transform with the frame-rotation Mueller matrix, which rotates
    /// `(S1, S2)` by `2·angle_rad`.
    pub fn rotate_frame(&self, angle_rad: f64) -> Self {
        Self {
            s: frame_rotation(angle_rad).apply_components(&self.s),
            frame: self.frame.rotate(angle_rad),
        }
    }

    /// Intensity `S0`.
    pub fn intensity(&self) -> f64 {
        self.s[0]
    }

    /// Degree of polarization `DOP = sqrt(S1²+S2²+S3²) / S0` (0 when `S0 == 0`).
    ///
    /// Terms: PH-08-033
    pub fn degree_of_polarization(&self) -> f64 {
        let [s0, s1, s2, s3] = self.s;
        if s0 <= 0.0 {
            return 0.0;
        }
        (s1 * s1 + s2 * s2 + s3 * s3).sqrt() / s0
    }

    /// Degree of linear polarization `sqrt(S1²+S2²) / S0` (0 when `S0 == 0`).
    ///
    /// Terms: PH-08-033
    pub fn degree_of_linear_polarization(&self) -> f64 {
        let [s0, s1, s2, _] = self.s;
        if s0 <= 0.0 {
            return 0.0;
        }
        (s1 * s1 + s2 * s2).sqrt() / s0
    }

    /// Ellipticity angle `χ = ½·asin(S3 / P)` with `P = sqrt(S1²+S2²+S3²)`, in `[-π/4, π/4]`.
    ///
    /// Zero for linear polarization and unpolarized light. `χ = ±π/4` for circular polarization
    /// (`+` right-handed in the convention of the module docs).
    ///
    /// Terms: PH-08-036, PH-08-037
    pub fn ellipticity_angle(&self) -> f64 {
        let [_, s1, s2, s3] = self.s;
        let p = (s1 * s1 + s2 * s2 + s3 * s3).sqrt();
        if p == 0.0 {
            return 0.0;
        }
        0.5 * (s3 / p).clamp(-1.0, 1.0).asin()
    }

    /// Azimuth `ψ = ½·atan2(S2, S1)` of the polarization ellipse major axis, in `(-π/2, π/2]`,
    /// measured from the frame's reference axis toward its second axis.
    ///
    /// Terms: PH-08-037
    pub fn azimuth(&self) -> f64 {
        0.5 * self.s[2].atan2(self.s[1])
    }
}
