//! Provisional spectral sky of the D1 scene (T-0063, P1 stand-in for the atmosphere of P2).
//!
//! Shape. `g(λ) = B(λ, T_sky) (λ / 550 nm)⁻⁴` with `T_sky` from the scene (5772 K). The shape is a
//! choice, not a measurement: it is recorded as a non-physical input.
//!
//! Level. The sky is a uniform radiance `L(λ) = s g(λ)` over the upper hemisphere, which gives the
//! horizontal irradiance `E_sky(λ) = π L(λ)`. The scalar `s` is set so that the sky's integrated
//! horizontal irradiance is `horizontal_ratio` times the integrated direct solar horizontal
//! irradiance `E_sun(λ) = ∫_disk L_sun(λ, ω) (ω · ŷ) dΩ`. The direct irradiance is taken over the
//! solar disk with the limb darkening of [`echo_light::integrator::SunDisk`], by a midpoint rule
//! in the angle from the Sun's centre and a uniform rule in azimuth.
//!
//! No atmospheric attenuation of the direct sun is applied (P2); the ratio is the only link
//! between the sky and the Sun.
//!
//! Terms: PH-08-087, PH-08-059, PH-28-004

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, Temperature};
use echo_light::integrator::SunDisk;
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};

use crate::{CliError, err};

/// Wavelengths of the sky and of the integrals (nm), `[360, 830]` every 5 nm.
pub fn wavelengths_nm() -> Vec<f64> {
    (0..=94).map(|k| 360.0 + 5.0 * f64::from(k)).collect()
}

/// Number of rings of the disk quadrature. The limb law has a square-root edge at the rim
/// (`μ = √(1 − ρ²)`), so the midpoint rule converges as `RINGS^(-3/2)`.
const RINGS: usize = 512;
/// Number of azimuths of the disk quadrature.
const AZIMUTHS: usize = 16;

/// Direct horizontal solar irradiance `E_sun(λ)` (W m⁻² m⁻¹) at each wavelength of
/// [`wavelengths_nm`], over the disk of `sun`. `up` is the unit normal of the ground.
///
/// Terms: PH-08-087
pub fn direct_horizontal_irradiance(sun: &SunDisk, up: Vec3<f64>, nm: &[f64]) -> Vec<f64> {
    let s = sun.direction();
    let alpha = sun.half_angle();
    // Orthonormal basis of the plane perpendicular to the Sun's direction.
    let helper = if s.x.abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let t = s.cross(helper).normalized();
    let b = s.cross(t);
    // Directions and their solid-angle weights, `sin θ dθ dφ` on midpoints.
    let mut dirs = Vec::with_capacity(RINGS * AZIMUTHS);
    for i in 0..RINGS {
        let theta = (i as f64 + 0.5) * alpha / RINGS as f64;
        let dtheta = alpha / RINGS as f64;
        for j in 0..AZIMUTHS {
            let phi = std::f64::consts::TAU * (j as f64 + 0.5) / AZIMUTHS as f64;
            let dphi = std::f64::consts::TAU / AZIMUTHS as f64;
            let (st, ct) = theta.sin_cos();
            let (sp, cp) = phi.sin_cos();
            let dir = s * ct + (t * cp + b * sp) * st;
            let weight = st * dtheta * dphi;
            dirs.push((dir.normalized(), weight * dir.normalized().dot(up)));
        }
    }
    nm.iter()
        .map(|&lambda_nm| {
            let lambda = Length::new(lambda_nm * 1e-9);
            dirs.iter()
                .map(|(dir, w)| sun.radiance(lambda, *dir).value() * w)
                .sum()
        })
        .collect()
}

/// Trapezoid integral of `values` over the wavelength grid `nm` (metres of wavelength).
fn integrate_nm(nm: &[f64], values: &[f64]) -> f64 {
    nm.windows(2)
        .zip(values.windows(2))
        .map(|(a, v)| 0.5 * (v[0] + v[1]) * (a[1] - a[0]) * 1e-9)
        .sum()
}

/// The provisional sky spectrum: the shape `g` scaled to the horizontal ratio of the direct sun.
///
/// Returns the spectrum on the wavelength grid of [`wavelengths_nm`] and the scale `s`.
///
/// Terms: PH-08-087, PH-28-004
pub fn sky_spectrum(
    constants: &PlanckConstants,
    sun: &SunDisk,
    up: Vec3<f64>,
    temperature_k: f64,
    horizontal_ratio: f64,
) -> Result<(Spectrum, f64), CliError> {
    if !(temperature_k.is_finite() && temperature_k > 0.0) {
        return Err(CliError("sky temperature must be positive".into()));
    }
    if !(horizontal_ratio.is_finite() && horizontal_ratio > 0.0 && horizontal_ratio <= 1.0) {
        return Err(CliError(format!(
            "sky horizontal_ratio must be in (0, 1], got {horizontal_ratio}"
        )));
    }
    let nm = wavelengths_nm();
    let t = Temperature::new(temperature_k);
    let shape: Vec<f64> = nm
        .iter()
        .map(|&l| {
            let lambda = Length::new(l * 1e-9);
            spectral_radiance(constants, lambda, t).value() * (l / 550.0).powi(-4)
        })
        .collect();
    let sun_direct = direct_horizontal_irradiance(sun, up, &nm);
    let e_sun = integrate_nm(&nm, &sun_direct);
    let g = integrate_nm(&nm, &shape);
    if !(e_sun > 0.0 && g > 0.0) {
        return Err(CliError("sky normalisation: empty integral".into()));
    }
    let scale = horizontal_ratio * e_sun / (std::f64::consts::PI * g);
    let points: Vec<(Length, f64)> = nm
        .iter()
        .zip(&shape)
        .map(|(&l, &v)| (Length::new(l * 1e-9), scale * v))
        .collect();
    let spectrum = Spectrum::new(&points).map_err(err)?;
    Ok((spectrum, scale))
}
