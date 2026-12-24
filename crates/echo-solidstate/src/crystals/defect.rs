//! Crystal defects: equilibrium vacancies, grain boundaries and edge dislocations
//! (PH-22-006).
//!
//! Terms: PH-22-006

use echo_core::units::{Energy, Length, Temperature};

use super::{CrystalResult, require_positive};

/// Equilibrium vacancy fraction `n/N = exp(-E_f / (k_B T))`.
///
/// Terms: PH-22-006
pub fn vacancy_fraction(
    formation_energy: Energy,
    temperature: Temperature,
    k_b: f64,
) -> CrystalResult<f64> {
    let ef = require_positive(formation_energy.value(), "formation energy")?;
    let t = require_positive(temperature.value(), "temperature")?;
    let kb = require_positive(k_b, "Boltzmann constant")?;
    Ok((-ef / (kb * t)).exp())
}

/// Grain-boundary volume fraction of cubic grains of size `d` with boundary thickness `δ`:
/// `f = 3 δ / d` (first order in `δ/d`).
///
/// Terms: PH-22-006
pub fn grain_boundary_fraction(thickness: Length, grain_size: Length) -> CrystalResult<f64> {
    let delta = require_positive(thickness.value(), "grain boundary thickness")?;
    let d = require_positive(grain_size.value(), "grain size")?;
    Ok(3.0 * delta / d)
}

/// Exact geometric boundary fraction of a cube of side `d` with a shell of thickness `δ`:
/// `1 - (1 - δ/d)³`.
///
/// Terms: PH-22-006
pub fn grain_boundary_fraction_exact(thickness: Length, grain_size: Length) -> CrystalResult<f64> {
    let delta = require_positive(thickness.value(), "grain boundary thickness")?;
    let d = require_positive(grain_size.value(), "grain size")?;
    let inner = 1.0 - delta / d;
    Ok(1.0 - inner * inner * inner)
}

/// Optical depth of an F-centre absorption band (Gaussian in photon energy):
/// `τ(λ) = σ_peak n L exp(-((E - E_0)/w)²)`.
///
/// `wavelength_nm` is the photon wavelength, `concentration` the colour-centre
/// number density (m⁻³), `thickness` the crystal thickness, `peak_wavelength_nm`
/// the F-centre band centre, `width_ev` the Gaussian width in eV and
/// `cross_section` the peak absorption cross section in m². `h`, `c`, `e` are
/// the Planck constant, speed of light and elementary charge in SI.
///
/// Terms: PH-22-006
#[allow(clippy::too_many_arguments)]
pub fn f_center_optical_depth(
    wavelength_nm: f64,
    concentration: f64,
    thickness: Length,
    peak_wavelength_nm: f64,
    width_ev: f64,
    cross_section: f64,
    h: f64,
    c: f64,
    e: f64,
) -> CrystalResult<f64> {
    let wl = require_positive(wavelength_nm, "wavelength")?;
    let n = require_positive(concentration, "colour-centre concentration")?;
    let l = require_positive(thickness.value(), "thickness")?;
    let peak = require_positive(peak_wavelength_nm, "peak wavelength")?;
    let width = require_positive(width_ev, "band width")?;
    let sigma = require_positive(cross_section, "cross section")?;
    let hp = require_positive(h, "Planck constant")?;
    let cl = require_positive(c, "speed of light")?;
    let ec = require_positive(e, "elementary charge")?;
    let e0 = hp * cl / (peak * 1.0e-9 * ec);
    let e_photon = hp * cl / (wl * 1.0e-9 * ec);
    let shape = (-((e_photon - e0) / width).powi(2)).exp();
    Ok(sigma * n * l * shape)
}

/// Stress field of an edge dislocation with Burgers vector `b` along x and line along z.
///
/// Returns `(σ_xx, σ_yy, σ_xy)` in Pa:
/// `σ_xx = -D y (3x² + y²)/(x² + y²)²`,
/// `σ_yy = D y (x² - y²)/(x² + y²)²`,
/// `σ_xy = D x (x² - y²)/(x² + y²)²`,
/// with `D = μ b / (2π (1 - ν))`.
///
/// Terms: PH-22-006
pub fn edge_dislocation_stress(
    shear_modulus: f64,
    poisson_ratio: f64,
    burgers: Length,
    x: Length,
    y: Length,
) -> CrystalResult<(f64, f64, f64)> {
    let mu = require_positive(shear_modulus, "shear modulus")?;
    let nu = super::require_finite(poisson_ratio, "Poisson ratio")?;
    if !(-1.0 < nu && nu < 0.5) {
        return Err(super::CrystalError(
            "Poisson ratio must lie in (-1, 0.5)".into(),
        ));
    }
    let b = require_positive(burgers.value(), "Burgers vector")?;
    let xv = x.value();
    let yv = y.value();
    let r2 = xv * xv + yv * yv;
    if r2 == 0.0 {
        return Err(super::CrystalError(
            "stress is singular on the dislocation line".into(),
        ));
    }
    let d = mu * b / (2.0 * core::f64::consts::PI * (1.0 - nu));
    let sxx = -d * yv * (3.0 * xv * xv + yv * yv) / (r2 * r2);
    let syy = d * yv * (xv * xv - yv * yv) / (r2 * r2);
    let sxy = d * xv * (xv * xv - yv * yv) / (r2 * r2);
    Ok((sxx, syy, sxy))
}
