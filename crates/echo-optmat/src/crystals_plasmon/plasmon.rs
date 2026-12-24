//! Surface plasmon resonance (dispersion relation and Kretschmann reflectivity)
//! and localized plasmon extinction in the quasistatic limit.
//!
//! Dispersion: `k_sp = k0 sqrt(eps_m eps_d / (eps_m + eps_d))` (Raether,
//! *Surface Plasmons*, 1988; card PH-08-100). Kretschmann reflectivity uses the
//! multilayer transfer matrix of [`crate::wave_optics::multilayer`] with a Drude
//! metal film. Localized plasmons use
//! `alpha = 4 pi a^3 (eps - eps_m)/(eps + 2 eps_m)`,
//! `C_ext = k Im(alpha)`, `C_sca = k^4 |alpha|^2 / (6 pi)`
//! (Bohren & Huffman, 1983, ch. 5; card PH-08-101).
//!
//! Terms: PH-08-100, PH-08-101

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::units::{Area, Length};

use crate::wave_optics::WaveError;
use crate::wave_optics::multilayer::{Film, Response, Stack, respond};

use super::{CrystalsError, invalid, non_negative, out_of_range, positive};

/// Drude plasma frequency of gold `omega_p` (rad/s), representative fit value
/// (card PH-08-100; source unverified).
///
/// Terms: PH-08-100
pub const GOLD_OMEGA_P: f64 = 1.37e16;
/// Drude damping rate of gold `gamma` (s^-1), representative fit value
/// (card PH-08-100; source unverified).
///
/// Terms: PH-08-100
pub const GOLD_GAMMA: f64 = 1.2e14;

/// Drude dielectric function in the `exp(+i omega t)`, `N = n - i k` convention:
/// `eps = 1 - omega_p^2 / (omega (omega - i gamma))`, whose imaginary part is
/// negative for `gamma > 0` so that `N = sqrt(eps)` has `Im N < 0` (loss).
///
/// Terms: PH-08-100
pub fn drude_epsilon(omega: f64, omega_p: f64, gamma: f64) -> Result<Complex64, CrystalsError> {
    let w = positive(omega, "angular frequency")?;
    let wp = positive(omega_p, "plasma frequency")?;
    let g = positive(gamma, "damping rate")?;
    let re = 1.0 - wp * wp / (w * w + g * g);
    let im = -wp * wp * g / (w * (w * w + g * g));
    Ok(Complex64::new(re, im))
}

/// Complex refractive index `N = n - i k` from `eps`, choosing the root with
/// positive real part and non-positive imaginary part.
///
/// Terms: PH-08-100
pub fn index_from_epsilon(eps: Complex64) -> Result<Complex64, CrystalsError> {
    if !(eps.re.is_finite() && eps.im.is_finite()) {
        return Err(invalid("epsilon must be finite"));
    }
    let mut root = eps.sqrt();
    if root.im > 0.0 {
        root = root.conj();
    }
    if root.re < 0.0 {
        root = -root;
    }
    Ok(root)
}

/// Complex surface-plasmon wave number `k_sp = k0 sqrt(eps_m eps_d / (eps_m + eps_d))`
/// (rad/m) for free-space wave number `k0`, metal dielectric `eps_m` and dielectric
/// `eps_d`.
///
/// Terms: PH-08-100
pub fn surface_plasmon_k(
    k0: f64,
    eps_m: Complex64,
    eps_d: f64,
) -> Result<Complex64, CrystalsError> {
    let k = positive(k0, "k0")?;
    let ed = positive(eps_d, "dielectric epsilon")?;
    if !(eps_m.re.is_finite() && eps_m.im.is_finite()) {
        return Err(invalid("metal epsilon must be finite"));
    }
    let denom = eps_m + Complex64::real(ed);
    if denom.norm_sqr() == 0.0 {
        return Err(out_of_range("eps_m + eps_d = 0"));
    }
    let ratio = eps_m * Complex64::real(ed) / denom;
    let root = ratio.sqrt();
    let root = if root.re < 0.0 { -root } else { root };
    Ok(Complex64::real(k) * root)
}

/// Kretschmann reflectance of a prism/metal-film/medium stack at angle `theta`
/// (radians) and vacuum `wavelength`, for p (TM) polarization.
///
/// Terms: PH-08-100
pub fn kretschmann_response(
    wavelength: Length,
    theta: f64,
    prism_index: f64,
    film_thickness: Length,
    omega_p: f64,
    gamma: f64,
    environment_index: f64,
    c: echo_core::units::Velocity,
) -> Result<Response, CrystalsError> {
    let lambda = positive(wavelength.value(), "wavelength")?;
    let np = positive(prism_index, "prism index")?;
    let d = positive(film_thickness.value(), "film thickness")?;
    let ne = positive(environment_index, "environment index")?;
    let speed = positive(c.value(), "speed of light")?;
    if !theta.is_finite() {
        return Err(invalid("angle must be finite"));
    }
    let omega = 2.0 * PI * speed / lambda;
    let eps = drude_epsilon(omega, omega_p, gamma)?;
    let n_metal = index_from_epsilon(eps)?;
    let stack = Stack {
        incident: Complex64::real(np),
        films: vec![Film {
            index: n_metal,
            thickness: Length::new(d),
        }],
        substrate: Complex64::real(ne),
    };
    respond(
        &stack,
        theta,
        Length::new(lambda),
        crate::thinfilm::Polarization::P,
    )
    .map_err(|e: WaveError| invalid(format!("{e:?}")))
}

/// Resonance angle from the planar dispersion relation,
/// `sin(theta) = Re(k_sp) / (k0 n_prism)` (radians).
///
/// Terms: PH-08-100
pub fn spr_resonance_angle(
    wavelength: Length,
    prism_index: f64,
    eps_m: Complex64,
    eps_d: f64,
) -> Result<f64, CrystalsError> {
    let lambda = positive(wavelength.value(), "wavelength")?;
    let np = positive(prism_index, "prism index")?;
    let k0 = 2.0 * PI / lambda;
    let ksp = surface_plasmon_k(k0, eps_m, eps_d)?;
    let s = ksp.re / (k0 * np);
    if s.abs() > 1.0 {
        return Err(out_of_range(
            "surface plasmon cannot be phase matched by the prism",
        ));
    }
    Ok(s.asin())
}

/// Quasistatic polarizability `alpha = 4 pi a^3 (eps - eps_m)/(eps + 2 eps_m)`
/// (m^3 in the optical cross-section convention).
///
/// Terms: PH-08-101
pub fn quasistatic_polarizability(
    radius: Length,
    eps_particle: Complex64,
    eps_medium: f64,
) -> Result<Complex64, CrystalsError> {
    let a = positive(radius.value(), "particle radius")?;
    let em = positive(eps_medium, "medium epsilon")?;
    let denom = eps_particle + Complex64::real(2.0 * em);
    if denom.norm_sqr() == 0.0 {
        return Err(out_of_range("eps + 2 eps_m = 0 (singular plasmon)"));
    }
    let k = (eps_particle - Complex64::real(em)) / denom;
    Ok(Complex64::real(4.0 * PI * a * a * a) * k)
}

/// Quasistatic cross sections `(extinction, scattering, absorption)` (m^2) of a
/// small sphere at vacuum `wavelength` in a medium of index `n_medium`.
///
/// Terms: PH-08-101
pub fn quasistatic_cross_sections(
    radius: Length,
    wavelength: Length,
    eps_particle: Complex64,
    eps_medium: f64,
) -> Result<(Area, Area, Area), CrystalsError> {
    let lambda = positive(wavelength.value(), "wavelength")?;
    let em = positive(eps_medium, "medium epsilon")?;
    let nm = em.sqrt();
    let k = 2.0 * PI * nm / lambda;
    let alpha = quasistatic_polarizability(radius, eps_particle, em)?;
    let ext = k * alpha.im;
    let sca = k.powi(4) * alpha.norm_sqr() / (6.0 * PI);
    let abs = ext - sca;
    Ok((Area::new(ext), Area::new(sca), Area::new(abs)))
}

/// Transmittance of a dilute suspension of identical spheres over `path_length`
/// (m) with number density `number_density` (m^-3), from `exp(-N C_ext L)`.
///
/// Terms: PH-08-101
pub fn suspension_transmittance(
    number_density: f64,
    path_length: Length,
    cross_section: Area,
) -> Result<f64, CrystalsError> {
    let n = non_negative(number_density, "number density")?;
    let l = non_negative(path_length.value(), "path length")?;
    let c = non_negative(cross_section.value(), "cross section")?;
    Ok((-n * c * l).exp())
}
