//! Whispering-gallery rays and the circular rigid-wall eigenmodes.
//!
//! T0: a ray inside a circular wall of radius `R` reflects specularly with
//! constant incidence angle `φ` from the normal. The chord length is
//! `L = 2 R cos φ` and the central angle between reflection points is
//! `θ = π − 2 φ`; a closed orbit needs `2π/θ` to be an integer. Each reflection
//! multiplies the ray energy by `(1 − α)`, where `α` is the wall energy
//! absorption coefficient.
//!
//! T2: rigid-wall (Neumann) modes of a circular cross-section have pressure
//! `p ∝ J_m(k r) cos(m θ)` with `J'_m(k R) = 0`; the lowest eigenvalue of order
//! `m` is `k R = j'_{m,1}`. For large `m`,
//! `j'_{m,1} ≈ m + 0.8086 m^{1/3}` (McMahon-type asymptotic; Abramowitz &
//! Stegun §9.5, edition not checked here — unverified).
//!
//! Terms: PH-17-031

use std::fmt;

use echo_core::units::{Dimensionless, Length};

/// Errors from the gallery module.
///
/// Terms: PH-17-031
#[derive(Debug, Clone, PartialEq)]
pub enum GalleryError {
    /// Radius must be positive and finite.
    InvalidRadius,
    /// Incidence angle must lie strictly between 0 and π/2 from the normal.
    InvalidAngle,
    /// The orbit does not close after the requested number of reflections.
    OrbitNotClosed,
    /// The Bessel function evaluation failed (order/argument out of range).
    BesselOutOfRange,
}

impl fmt::Display for GalleryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRadius => f.write_str("invalid wall radius"),
            Self::InvalidAngle => f.write_str("invalid incidence angle"),
            Self::OrbitNotClosed => f.write_str("orbit does not close"),
            Self::BesselOutOfRange => f.write_str("Bessel evaluation out of range"),
        }
    }
}

impl std::error::Error for GalleryError {}

/// A ray orbit inside a circular wall.
///
/// Terms: PH-17-031
#[derive(Debug, Clone, PartialEq)]
pub struct GalleryOrbit {
    /// Chord length between successive reflections (m).
    pub chord: Length,
    /// Central angle between successive reflections (rad).
    pub central_angle: Dimensionless,
    /// Reflection vertices `(x, z)` in metres, including the starting point.
    pub vertices: Vec<[Length; 2]>,
    /// Total path length over the traced reflections (m).
    pub path_length: Length,
}

/// Chord length `L = 2 R cos φ` for incidence angle `φ` from the normal.
///
/// Terms: PH-17-031
pub fn chord_length(
    radius: Length,
    incidence_from_normal: Dimensionless,
) -> Result<Length, GalleryError> {
    let r = radius.value();
    let phi = incidence_from_normal.value();
    if !r.is_finite() || r <= 0.0 {
        return Err(GalleryError::InvalidRadius);
    }
    if !phi.is_finite() || phi <= 0.0 || phi >= std::f64::consts::FRAC_PI_2 {
        return Err(GalleryError::InvalidAngle);
    }
    Ok(Length::new(2.0 * r * phi.cos()))
}

/// Traces `reflections` specular reflections of a ray inside a circular wall.
///
/// The ray starts at `(R, 0)` and travels inward at angle `φ` from the inward
/// normal. Returns the vertices (`reflections + 1` points including start) and
/// the exact specular-reflection path. Also returns the orbit geometry.
///
/// Terms: PH-17-031
pub fn trace_circular_ray(
    radius: Length,
    incidence_from_normal: Dimensionless,
    reflections: usize,
) -> Result<GalleryOrbit, GalleryError> {
    let r = radius.value();
    let phi = incidence_from_normal.value();
    if !r.is_finite() || r <= 0.0 {
        return Err(GalleryError::InvalidRadius);
    }
    if !phi.is_finite() || phi <= 0.0 || phi >= std::f64::consts::FRAC_PI_2 {
        return Err(GalleryError::InvalidAngle);
    }
    let mut px = r;
    let mut pz = 0.0;
    // Inward at (R, 0) is (-1, 0); rotate by +φ toward +z.
    let mut tx = -phi.cos();
    let mut tz = phi.sin();
    let mut vertices = Vec::with_capacity(reflections + 1);
    vertices.push([Length::new(px), Length::new(pz)]);
    let mut path_length = 0.0;
    let chord = 2.0 * r * phi.cos();
    for _ in 0..reflections {
        // Chord to the next wall intersection: s = -2 (p · t) since |p| = R.
        let dot = px * tx + pz * tz;
        let s = -2.0 * dot;
        if !(s > 0.0 && s.is_finite()) {
            return Err(GalleryError::InvalidAngle);
        }
        path_length += s;
        px += s * tx;
        pz += s * tz;
        vertices.push([Length::new(px), Length::new(pz)]);
        // Specular reflection across the outward normal n = p / R.
        let nx = px / r;
        let nz = pz / r;
        let tdotn = tx * nx + tz * nz;
        tx -= 2.0 * tdotn * nx;
        tz -= 2.0 * tdotn * nz;
    }
    let theta = std::f64::consts::PI - 2.0 * phi;
    Ok(GalleryOrbit {
        chord: Length::new(chord),
        central_angle: Dimensionless::new(theta),
        vertices,
        path_length: Length::new(path_length),
    })
}

/// Ray intensity after `reflections` reflections with wall energy absorption
/// `α`: `I = I₀ (1 − α)^n`.
///
/// Terms: PH-17-031
pub fn intensity_after_reflections(
    initial_intensity: f64,
    alpha: Dimensionless,
    reflections: usize,
) -> Result<f64, GalleryError> {
    let a = alpha.value();
    if !a.is_finite() || !(0.0..=1.0).contains(&a) {
        return Err(GalleryError::InvalidAngle);
    }
    Ok(initial_intensity * (1.0 - a).powi(reflections as i32))
}

/// Bessel function of the first kind `J_m(x)` by its power series.
///
/// Terms: PH-17-031
pub fn bessel_j(m: usize, x: f64) -> Result<f64, GalleryError> {
    if !x.is_finite() || x < 0.0 || m > 80 {
        return Err(GalleryError::BesselOutOfRange);
    }
    if x == 0.0 {
        return Ok(if m == 0 { 1.0 } else { 0.0 });
    }
    let half = 0.5 * x;
    // term_0 = (x/2)^m / m!
    let mut term = 1.0;
    for k in 1..=m {
        term *= half / k as f64;
    }
    let mut sum = term;
    let y = half * half;
    for k in 1..=400 {
        term *= -y / ((k as f64) * (k + m) as f64);
        sum += term;
        if term.abs() <= 1.0e-17 * sum.abs().max(1.0e-300) {
            break;
        }
    }
    Ok(sum)
}

/// Derivative `J'_m(x) = (m/x) J_m(x) − J_{m+1}(x)`.
///
/// Terms: PH-17-031
pub fn bessel_j_derivative(m: usize, x: f64) -> Result<f64, GalleryError> {
    if x <= 0.0 || !x.is_finite() {
        return Err(GalleryError::BesselOutOfRange);
    }
    let jm = bessel_j(m, x)?;
    let jm1 = bessel_j(m + 1, x)?;
    Ok((m as f64 / x) * jm - jm1)
}

/// Smallest positive zero `j'_{m,1}` of `J'_m(x)` (rigid circular wall).
///
/// Terms: PH-17-031
pub fn neumann_eigenvalue(m: usize) -> Result<f64, GalleryError> {
    if m > 40 {
        return Err(GalleryError::BesselOutOfRange);
    }
    let upper = if m == 0 {
        4.5
    } else {
        m as f64 + 3.0 * (m as f64).powf(1.0 / 3.0) + 3.0
    };
    let step = 0.02;
    let mut prev_x = 0.02_f64;
    let mut prev_y = bessel_j_derivative(m, prev_x)?;
    let steps = (upper / step).ceil() as usize;
    for i in 1..=steps {
        let x = 0.02 + i as f64 * step;
        let y = bessel_j_derivative(m, x)?;
        if prev_y == 0.0 || (prev_y > 0.0) != (y > 0.0) {
            let mut lo = prev_x;
            let mut hi = x;
            let mut flo = prev_y;
            for _ in 0..100 {
                let mid = 0.5 * (lo + hi);
                let fm = bessel_j_derivative(m, mid)?;
                if (fm > 0.0) == (flo > 0.0) {
                    lo = mid;
                    flo = fm;
                } else {
                    hi = mid;
                }
            }
            return Ok(0.5 * (lo + hi));
        }
        prev_x = x;
        prev_y = y;
    }
    Err(GalleryError::BesselOutOfRange)
}

/// McMahon-type approximation `j'_{m,1} ≈ m + 0.8086 m^{1/3}` for large order.
///
/// Terms: PH-17-031
pub fn mcmahon_neuman_eigenvalue(m: usize) -> f64 {
    let mf = m as f64;
    mf + 0.8086 * mf.powf(1.0 / 3.0)
}

/// Ray-optics grazing wavenumber `kR = m` for angular momentum
/// `m = k R sin φ` in the grazing limit `φ → π/2`.
///
/// Terms: PH-17-031
pub fn ray_grazing_wavenumber(order: usize) -> f64 {
    order as f64
}
