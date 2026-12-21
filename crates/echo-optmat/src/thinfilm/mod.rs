//! Multilayer thin-film reflection and transmission by the characteristic
//! (transfer) matrix method (Abelès / Macleod).
//!
//! Terms: PH-08-052, PH-08-031
//!
//! # Conventions
//!
//! - Complex refractive index `N = n - i k` with `k >= 0` for absorbing media
//!   (Macleod, *Thin-Film Optical Filters*). Time dependence `exp(-i omega t)`.
//! - Layer phase thickness `delta = 2 pi N d cos(theta) / lambda`.
//! - Tilted admittances: `eta_s = N cos(theta)`, `eta_p = N / cos(theta)`.
//! - Characteristic matrix of a layer `[[cos d, i sin d / eta], [i eta sin d, cos d]]`;
//!   the stack matrix is the ordered product from the incident side.
//! - The branch of `cos(theta_j)` in each medium is the one with
//!   `Im(N_j cos(theta_j)) <= 0`, which selects the decaying solution in
//!   evanescent (total-internal-reflection) cases.
//! - Reflectance `R = |r|^2`, transmittance `T = Re(eta_s) / Re(eta_0) |t|^2`,
//!   absorptance `A = 1 - R - T`. Because `R` and `T` are energy ratios they
//!   do not depend on the overall sign convention chosen for `r` and `t`.
//!
//! Reference: M. Born and E. Wolf, *Principles of Optics*, 7th ed., sec. 1.6;
//! H. A. Macleod, *Thin-Film Optical Filters*, 4th ed., ch. 2.

use echo_core::units::Length;

/// Complex number type shared with the rest of echo (`echo_core::math::complex::Complex64`).
/// Kept under the name `Complex` so that the thin-film API is unchanged.
pub use echo_core::math::complex::Complex64 as Complex;

/// Polarization of the incident light relative to the plane of incidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Polarization {
    /// Electric field perpendicular to the plane of incidence (TE).
    S,
    /// Electric field parallel to the plane of incidence (TM).
    P,
}

/// One homogeneous layer of a thin-film stack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layer {
    /// Complex refractive index `N = n - i k` (dimensionless).
    pub index: Complex,
    /// Physical thickness.
    pub thickness: Length,
}

/// A planar stack: incident medium, layers ordered from the incident side,
/// and a semi-infinite substrate.
#[derive(Debug, Clone, PartialEq)]
pub struct Stack {
    /// Complex index of the incident medium.
    pub incident: Complex,
    /// Layers, first element nearest the incident medium.
    pub layers: Vec<Layer>,
    /// Complex index of the substrate.
    pub substrate: Complex,
}

/// Energy-based result of one evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Response {
    /// Reflectance `R` (fraction of incident power reflected).
    pub reflectance: f64,
    /// Transmittance `T` (fraction of incident power transmitted into the substrate).
    pub transmittance: f64,
    /// Absorptance `A = 1 - R - T`.
    pub absorptance: f64,
}

/// Errors for invalid inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinFilmError {
    /// The wavelength is not a finite positive number.
    InvalidWavelength,
    /// A layer thickness is not a finite non-negative number.
    InvalidThickness,
    /// The incident angle is not finite.
    InvalidAngle,
}

type Matrix = [[Complex; 2]; 2];

const IDENTITY: Matrix = [[Complex::ONE, Complex::ZERO], [Complex::ZERO, Complex::ONE]];

fn matmul(a: Matrix, b: Matrix) -> Matrix {
    let mut out = [[Complex::ZERO; 2]; 2];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    out
}

/// `cos(theta_j)` in a medium of index `index`, given the Snell invariant
/// `N_0 sin(theta_0)`, on the branch with `Im(N_j cos(theta_j)) <= 0`.
fn branch_cos(index: Complex, invariant: Complex) -> Complex {
    let ratio = invariant / index;
    let candidate = (Complex::ONE - ratio * ratio).sqrt();
    if (index * candidate).im <= 0.0 {
        candidate
    } else {
        -candidate
    }
}

/// Tilted admittance of a medium for the given polarization.
fn admittance(index: Complex, cos_theta: Complex, polarization: Polarization) -> Complex {
    match polarization {
        Polarization::S => index * cos_theta,
        Polarization::P => index / cos_theta,
    }
}

/// Reflectance, transmittance and absorptance of `stack` at incident angle
/// `angle` (radians, measured from the normal) and vacuum wavelength `wavelength`.
///
/// Terms: PH-08-052, PH-08-031
pub fn response(
    stack: &Stack,
    angle: f64,
    wavelength: Length,
    polarization: Polarization,
) -> Result<Response, ThinFilmError> {
    let lambda = wavelength.value();
    if !(lambda.is_finite() && lambda > 0.0) {
        return Err(ThinFilmError::InvalidWavelength);
    }
    if !angle.is_finite() {
        return Err(ThinFilmError::InvalidAngle);
    }

    // Snell invariant N_0 sin(theta_0), shared by every medium.
    let invariant = stack.incident * Complex::real(angle.sin());

    let eta_0 = admittance(
        stack.incident,
        branch_cos(stack.incident, invariant),
        polarization,
    );
    let eta_s = admittance(
        stack.substrate,
        branch_cos(stack.substrate, invariant),
        polarization,
    );

    let mut m = IDENTITY;
    for layer in &stack.layers {
        let d = layer.thickness.value();
        if !(d.is_finite() && d >= 0.0) {
            return Err(ThinFilmError::InvalidThickness);
        }
        let cos_j = branch_cos(layer.index, invariant);
        let eta_j = admittance(layer.index, cos_j, polarization);
        let delta = layer.index * cos_j * Complex::real(2.0 * std::f64::consts::PI * d / lambda);
        let cos_d = delta.cos();
        let sin_d = delta.sin();
        // i * x for a complex x is (-x.im, x.re).
        let i_sin_over_eta = Complex::new(-sin_d.im, sin_d.re) / eta_j;
        let i_eta_sin = {
            let x = eta_j * sin_d;
            Complex::new(-x.im, x.re)
        };
        let char_matrix = [[cos_d, i_sin_over_eta], [i_eta_sin, cos_d]];
        m = matmul(m, char_matrix);
    }

    // [B, C]^T = M [1, eta_s]^T
    let b = m[0][0] + m[0][1] * eta_s;
    let c = m[1][0] + m[1][1] * eta_s;
    let denom = eta_0 * b + c;
    let r = (eta_0 * b - c) / denom;
    let t = (Complex::real(2.0) * eta_0) / denom;

    let reflectance = r.norm_sqr();
    let transmittance = (eta_s.re.max(0.0) / eta_0.re) * t.norm_sqr();
    let absorptance = 1.0 - reflectance - transmittance;

    Ok(Response {
        reflectance,
        transmittance,
        absorptance,
    })
}
