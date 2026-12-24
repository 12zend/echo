//! Optical tweezers in the Rayleigh dipole approximation: polarizability,
//! gradient and scattering forces, Gaussian focus and trap stiffness.
//!
//! A sphere of radius `a` and index `n_p` in a medium `n_m` has SI polarizability
//! `alpha = 4 pi eps0 a^3 (m^2 - 1) / (m^2 + 2)` with `m = n_p / n_m`. The dipole
//! potential `U = - alpha I / (2 n_m c eps0)` gives the gradient force
//! `F_grad = alpha / (2 n_m c eps0) grad I`; radiation pressure gives
//! `F_sca = n_m sigma_sca I / c` with the Rayleigh cross section
//! `sigma_sca = (8 pi / 3) k^4 a^6 |(m^2 - 1)/(m^2 + 2)|^2`
//! (Ashkin et al., *Opt. Lett.* 11, 288 (1986); Bohren & Huffman, 1983; card
//! PH-08-075).
//!
//! Terms: PH-08-075

use std::f64::consts::PI;

use echo_core::units::{Area, Energy, Force, Length, Velocity};

use super::{NonlinearError, non_negative, positive};

/// SI polarizability `alpha = 4 pi eps0 a^3 (m^2 - 1)/(m^2 + 2)` in F m^2 (C m^2/V)
/// of a sphere in a medium.
///
/// Terms: PH-08-075
pub fn polarizability(
    radius: Length,
    n_particle: f64,
    n_medium: f64,
    eps0: f64,
) -> Result<f64, NonlinearError> {
    let a = positive(radius.value(), "particle radius")?;
    let np = positive(n_particle, "particle index")?;
    let nm = positive(n_medium, "medium index")?;
    let e0 = positive(eps0, "vacuum permittivity")?;
    let m = np / nm;
    let k = (m * m - 1.0) / (m * m + 2.0);
    Ok(4.0 * PI * e0 * a * a * a * k)
}

/// Dipole potential energy `U = - alpha I / (2 n_m c eps0)` (J) in a beam of
/// `intensity` (W/m^2).
///
/// Terms: PH-08-075
pub fn dipole_potential(
    alpha: f64,
    intensity: f64,
    n_medium: f64,
    c: Velocity,
    eps0: f64,
) -> Result<Energy, NonlinearError> {
    if !alpha.is_finite() {
        return Err(super::invalid("polarizability must be finite"));
    }
    let i = non_negative(intensity, "intensity")?;
    let nm = positive(n_medium, "medium index")?;
    let speed = positive(c.value(), "speed of light")?;
    let e0 = positive(eps0, "vacuum permittivity")?;
    Ok(Energy::new(-alpha * i / (2.0 * nm * speed * e0)))
}

/// Gradient force `F = alpha / (2 n_m c eps0) dI/dr` (N); `grad_intensity` is
/// dI/dr in W/m^3.
///
/// Terms: PH-08-075
pub fn gradient_force(
    alpha: f64,
    grad_intensity: f64,
    n_medium: f64,
    c: Velocity,
    eps0: f64,
) -> Result<Force, NonlinearError> {
    if !alpha.is_finite() || !grad_intensity.is_finite() {
        return Err(super::invalid("polarizability and gradient must be finite"));
    }
    let nm = positive(n_medium, "medium index")?;
    let speed = positive(c.value(), "speed of light")?;
    let e0 = positive(eps0, "vacuum permittivity")?;
    Ok(Force::new(alpha * grad_intensity / (2.0 * nm * speed * e0)))
}

/// Rayleigh scattering cross section `sigma_sca = (8 pi / 3) k^4 a^6 |K|^2`
/// with `k = 2 pi n_m / lambda` and `K = (m^2 - 1)/(m^2 + 2)`.
///
/// Terms: PH-08-075
pub fn scattering_cross_section(
    radius: Length,
    wavelength: Length,
    n_particle: f64,
    n_medium: f64,
) -> Result<Area, NonlinearError> {
    let a = positive(radius.value(), "particle radius")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    let np = positive(n_particle, "particle index")?;
    let nm = positive(n_medium, "medium index")?;
    let m = np / nm;
    let k_ratio = (m * m - 1.0) / (m * m + 2.0);
    let k = 2.0 * PI * nm / lambda;
    let sigma = 8.0 * PI / 3.0 * k.powi(4) * a.powi(6) * k_ratio * k_ratio;
    Ok(Area::new(sigma))
}

/// Scattering force `F_sca = n_m sigma_sca I / c` (N) along the beam.
///
/// Terms: PH-08-075
pub fn scattering_force(
    sigma_sca: Area,
    intensity: f64,
    n_medium: f64,
    c: Velocity,
) -> Result<Force, NonlinearError> {
    let s = non_negative(sigma_sca.value(), "scattering cross section")?;
    let i = non_negative(intensity, "intensity")?;
    let nm = positive(n_medium, "medium index")?;
    let speed = positive(c.value(), "speed of light")?;
    Ok(Force::new(nm * s * i / speed))
}

/// Gaussian beam waist `w0 = 0.61 lambda / NA` (m) of a diffraction-limited focus.
///
/// Terms: PH-08-075
pub fn gaussian_waist(wavelength: Length, na: f64) -> Result<Length, NonlinearError> {
    let lambda = positive(wavelength.value(), "wavelength")?;
    let na_v = positive(na, "numerical aperture")?;
    Ok(Length::new(0.61 * lambda / na_v))
}

/// Peak intensity `I0 = 2 P / (pi w^2)` (W/m^2) of a Gaussian beam of total power
/// `power` (W) and waist `waist`.
///
/// Terms: PH-08-075
pub fn gaussian_peak_intensity(power: f64, waist: Length) -> Result<f64, NonlinearError> {
    let p = non_negative(power, "power")?;
    let w = positive(waist.value(), "waist")?;
    Ok(2.0 * p / (PI * w * w))
}

/// Gaussian beam intensity `I(r) = I0 exp(-2 r^2 / w^2)` (W/m^2).
///
/// Terms: PH-08-075
pub fn gaussian_intensity(power: f64, waist: Length, r: Length) -> Result<f64, NonlinearError> {
    let w = positive(waist.value(), "waist")?;
    let i0 = gaussian_peak_intensity(power, Length::new(w))?;
    let x = r.value();
    if !x.is_finite() {
        return Err(super::invalid("radial position must be finite"));
    }
    Ok(i0 * (-2.0 * x * x / (w * w)).exp())
}

/// Radial derivative `dI/dr = -(4 r / w^2) I(r)` (W/m^3) of the Gaussian beam.
///
/// Terms: PH-08-075
pub fn gaussian_gradient(power: f64, waist: Length, r: Length) -> Result<f64, NonlinearError> {
    let w = positive(waist.value(), "waist")?;
    let i = gaussian_intensity(power, Length::new(w), r)?;
    Ok(-4.0 * r.value() / (w * w) * i)
}

/// Small-displacement trap stiffness `k = 2 alpha I0 / (n_m c eps0 w^2)` (N/m) of a
/// Gaussian focus.
///
/// Terms: PH-08-075
pub fn trap_stiffness(
    alpha: f64,
    power: f64,
    waist: Length,
    n_medium: f64,
    c: Velocity,
    eps0: f64,
) -> Result<f64, NonlinearError> {
    if !alpha.is_finite() {
        return Err(super::invalid("polarizability must be finite"));
    }
    let i0 = gaussian_peak_intensity(power, waist)?;
    let nm = positive(n_medium, "medium index")?;
    let speed = positive(c.value(), "speed of light")?;
    let e0 = positive(eps0, "vacuum permittivity")?;
    let w = positive(waist.value(), "waist")?;
    Ok(2.0 * alpha * i0 / (nm * speed * e0 * w * w))
}
