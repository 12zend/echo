//! Quantum-dot emission: the Brus effective-mass model and a numerical confinement eigenvalue.
//!
//! Brus (1984, *J. Chem. Phys.* 80, 4403) gives the lowest exciton transition energy of a
//! spherical semiconductor nanocrystal of radius `R`:
//!
//! ```text
//! E(R) = Eg + hbar^2 pi^2 / (2 R^2) (1/m_e + 1/m_h) - 1.8 e^2 / (4 pi eps_0 eps_r R)
//! ```
//!
//! The confinement term is checked independently against the finite-difference lowest
//! eigenvalue of the radial Laplacian `-d^2 u / dr^2` on `(0, R)` with `u(0) = u(R) = 0`,
//! whose analytic eigenvalue is `(pi/R)^2`.
//!
//! Terms: PH-08-102

use std::f64::consts::PI;
use std::fmt;

use echo_core::units::{Dim, ElectricCharge, Energy, Length, Mass, Quantity, Velocity};
use echo_params::{ParamError, ParamSet};
use typenum::consts::{N1, N3, P2, P4, Z0};

use crate::emission::planck::Action;

/// Vacuum permittivity, F m^-1 = A^2 s^4 kg^-1 m^-3.
///
/// Terms: PH-08-102
pub type Permittivity = Quantity<Dim<N3, N1, P4, P2, Z0, Z0, Z0>, f64>;

/// Physical constants used by the Brus model, read from `params`.
///
/// Terms: PH-08-102
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrusConstants {
    /// Reduced Planck constant hbar (J s).
    pub hbar: Action,
    /// Speed of light in vacuum c (m s^-1).
    pub c: Velocity,
    /// Elementary charge e (C).
    pub elementary_charge: ElectricCharge,
    /// Vacuum permittivity epsilon_0 (F m^-1).
    pub epsilon_0: Permittivity,
    /// Free-electron mass m_e (kg).
    pub electron_mass: Mass,
}

impl BrusConstants {
    /// Reads `const.hbar`, `const.c`, `const.e`, `const.epsilon_0` and `const.m_e`.
    ///
    /// Terms: PH-08-102
    pub fn from_params(params: &ParamSet) -> Result<Self, ParamError> {
        Ok(Self {
            hbar: params.get::<Action>("const.hbar")?,
            c: params.get::<Velocity>("const.c")?,
            elementary_charge: params.get::<ElectricCharge>("const.e")?,
            epsilon_0: params.get::<Permittivity>("const.epsilon_0")?,
            electron_mass: params.get::<Mass>("const.m_e")?,
        })
    }
}

/// Material parameters of a quantum-dot semiconductor.
///
/// Terms: PH-08-102
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantumDotMaterial {
    /// Bulk band gap in joules.
    pub band_gap: Energy,
    /// Electron effective mass in units of the free-electron mass.
    pub electron_mass_ratio: f64,
    /// Hole effective mass in units of the free-electron mass.
    pub hole_mass_ratio: f64,
    /// Relative dielectric constant of the semiconductor.
    pub dielectric: f64,
}

/// Errors of the quantum-dot model.
///
/// Terms: PH-08-102
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantumDotError {
    /// A radius, mass or dielectric constant must be finite and positive.
    NonPositiveInput,
    /// A size dispersion must be finite and non-negative.
    InvalidDispersion,
    /// A radial grid needs at least one interior point.
    EmptyGrid,
    /// The eigenvalue bisection failed to bracket a positive eigenvalue.
    EigenvalueFailure,
}

impl fmt::Display for QuantumDotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositiveInput => f.write_str("radius, mass and dielectric must be positive"),
            Self::InvalidDispersion => f.write_str("size dispersion must be non-negative"),
            Self::EmptyGrid => f.write_str("radial grid must have at least one interior point"),
            Self::EigenvalueFailure => f.write_str("confined eigenvalue not bracketed"),
        }
    }
}

impl std::error::Error for QuantumDotError {}

fn check_material_radius(
    radius: Length,
    material: &QuantumDotMaterial,
) -> Result<(f64, f64, f64), QuantumDotError> {
    let r = radius.value();
    if !(r.is_finite() && r > 0.0) {
        return Err(QuantumDotError::NonPositiveInput);
    }
    if !(material.band_gap.value().is_finite() && material.band_gap.value() > 0.0) {
        return Err(QuantumDotError::NonPositiveInput);
    }
    if !(material.electron_mass_ratio.is_finite()
        && material.electron_mass_ratio > 0.0
        && material.hole_mass_ratio.is_finite()
        && material.hole_mass_ratio > 0.0
        && material.dielectric.is_finite()
        && material.dielectric > 0.0)
    {
        return Err(QuantumDotError::NonPositiveInput);
    }
    Ok((r, material.electron_mass_ratio, material.hole_mass_ratio))
}

/// Brus transition energy `E(R)` in joules.
///
/// Terms: PH-08-102
pub fn brus_energy(
    radius: Length,
    material: &QuantumDotMaterial,
    constants: &BrusConstants,
) -> Result<Energy, QuantumDotError> {
    let (r, me_ratio, mh_ratio) = check_material_radius(radius, material)?;
    let hbar = constants.hbar.value();
    let e = constants.elementary_charge.value();
    let eps0 = constants.epsilon_0.value();
    let m_free = constants.electron_mass.value();
    let me = me_ratio * m_free;
    let mh = mh_ratio * m_free;
    let confinement = hbar * hbar * PI * PI / (2.0 * r * r) * (1.0 / me + 1.0 / mh);
    let coulomb = 1.8 * e * e / (4.0 * PI * eps0 * material.dielectric * r);
    Ok(Energy::new(
        material.band_gap.value() + confinement - coulomb,
    ))
}

/// Lowest finite-difference eigenvalue of `-d^2u/dr^2` on `(0, R)` with Dirichlet ends.
///
/// `n_grid` interior points; the result in joules is `hbar^2 / (2 m) * lambda`. The analytic
/// eigenvalue is `(pi / R)^2`.
///
/// Terms: PH-08-102
pub fn confined_energy_fd(
    radius: Length,
    reduced_mass: Mass,
    hbar: Action,
    n_grid: usize,
) -> Result<Energy, QuantumDotError> {
    if n_grid == 0 {
        return Err(QuantumDotError::EmptyGrid);
    }
    let r = radius.value();
    let mass = reduced_mass.value();
    if !(r.is_finite() && r > 0.0 && mass.is_finite() && mass > 0.0) {
        return Err(QuantumDotError::NonPositiveInput);
    }
    let h = r / (n_grid as f64 + 1.0);
    // Smallest eigenvalue theta of the dimensionless tridiagonal matrix diag 2, offdiag -1.
    let mut lo = 0.0;
    let mut hi = 4.000_001;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if count_eigenvalues_below(mid, n_grid) == 0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let theta = 0.5 * (lo + hi);
    if !(theta.is_finite() && theta > 0.0) {
        return Err(QuantumDotError::EigenvalueFailure);
    }
    let lambda = theta / (h * h);
    let hbar_value = hbar.value();
    Ok(Energy::new(hbar_value * hbar_value * lambda / (2.0 * mass)))
}

fn count_eigenvalues_below(x: f64, n: usize) -> usize {
    let d = 2.0 - x;
    let mut prev = d;
    let mut count = usize::from(prev < 0.0);
    for _ in 1..n {
        if prev.abs() < 1.0e-300 {
            prev = if prev >= 0.0 { 1.0e-300 } else { -1.0e-300 };
        }
        let pivot = d - 1.0 / prev;
        if pivot < 0.0 {
            count += 1;
        }
        prev = pivot;
    }
    count
}

/// Analytic confinement energy `hbar^2 pi^2 / (2 m R^2)` for a mass `m`.
///
/// Terms: PH-08-102
pub fn confined_energy_analytic(
    radius: Length,
    reduced_mass: Mass,
    hbar: Action,
) -> Result<Energy, QuantumDotError> {
    let r = radius.value();
    let mass = reduced_mass.value();
    if !(r.is_finite() && r > 0.0 && mass.is_finite() && mass > 0.0) {
        return Err(QuantumDotError::NonPositiveInput);
    }
    let hbar_value = hbar.value();
    Ok(Energy::new(
        hbar_value * hbar_value * PI * PI / (2.0 * mass * r * r),
    ))
}

/// Peak emission wavelength `h c / E(R)` of a dot of radius `R`.
///
/// Terms: PH-08-102
pub fn peak_wavelength(
    radius: Length,
    material: &QuantumDotMaterial,
    constants: &BrusConstants,
) -> Result<Length, QuantumDotError> {
    let energy = brus_energy(radius, material, constants)?.value();
    if !(energy.is_finite() && energy > 0.0) {
        return Err(QuantumDotError::NonPositiveInput);
    }
    Ok(Length::new(
        2.0 * PI * constants.hbar.value() * constants.c.value() / energy,
    ))
}

/// Intrinsic single-dot emission line width (standard deviation in nm), not verified.
///
/// Terms: PH-08-102
pub const SINGLE_DOT_SIGMA_NM: f64 = 6.0;

/// Size-averaged emission spectrum (normalised density per nm) on `wavelengths_nm`.
///
/// The radius is normally distributed around `radius` with standard deviation
/// `size_dispersion * radius`; each dot emits a Gaussian line of width `SINGLE_DOT_SIGMA_NM`
/// centred at its Brus wavelength. Radius samples are averaged with 201-point quadrature in
/// `R ± 4 sigma`, and the weights are normalised to one.
///
/// Terms: PH-08-102
pub fn emission_spectrum(
    radius: Length,
    size_dispersion: f64,
    material: &QuantumDotMaterial,
    constants: &BrusConstants,
    wavelengths_nm: &[f64],
) -> Result<Vec<f64>, QuantumDotError> {
    let r0 = radius.value();
    if !(r0.is_finite() && r0 > 0.0) {
        return Err(QuantumDotError::NonPositiveInput);
    }
    if !(size_dispersion.is_finite() && size_dispersion >= 0.0) {
        return Err(QuantumDotError::InvalidDispersion);
    }
    let mut spectrum = vec![0.0; wavelengths_nm.len()];
    let sigma = size_dispersion * r0;
    if sigma <= 0.0 {
        let peak_nm = peak_wavelength(radius, material, constants)?.value() * 1.0e9;
        for (slot, &lambda) in spectrum.iter_mut().zip(wavelengths_nm) {
            *slot = crate::luminescence::emission::gaussian_band_nm(
                lambda,
                peak_nm,
                SINGLE_DOT_SIGMA_NM,
            );
        }
        return Ok(spectrum);
    }
    const N_SAMPLES: usize = 201;
    let lo = (r0 - 4.0 * sigma).max(r0 * 1.0e-3);
    let hi = r0 + 4.0 * sigma;
    let dr = (hi - lo) / (N_SAMPLES - 1) as f64;
    let mut weights = vec![0.0; N_SAMPLES];
    let mut sum = 0.0;
    for (i, weight) in weights.iter_mut().enumerate() {
        let r = lo + i as f64 * dr;
        let pdf = (-0.5 * ((r - r0) / sigma).powi(2)).exp();
        *weight = pdf * dr;
        sum += *weight;
    }
    if !(sum.is_finite() && sum > 0.0) {
        return Err(QuantumDotError::InvalidDispersion);
    }
    for (i, &weight) in weights.iter().enumerate() {
        let r = lo + i as f64 * dr;
        let peak_nm = peak_wavelength(Length::new(r), material, constants)?.value() * 1.0e9;
        let normalised = weight / sum;
        for (slot, &lambda) in spectrum.iter_mut().zip(wavelengths_nm) {
            *slot += normalised
                * crate::luminescence::emission::gaussian_band_nm(
                    lambda,
                    peak_nm,
                    SINGLE_DOT_SIGMA_NM,
                );
        }
    }
    Ok(spectrum)
}
