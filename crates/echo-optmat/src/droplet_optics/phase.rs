//! Wave-optical scattering by water drops (exact Mie series), for one drop and for
//! a size mixture. Angles are scattering angles `theta` in radians, with
//! `mu = cos(theta)`.
//!
//! The angular intensity is `dC/dOmega = M11 / k^2` (see [`crate::mie`]). The
//! mixture value is the number-weighted sum of `dC/dOmega` over the given drops,
//! so that `integral dC/dOmega dOmega = sum w C_sca` is the mixture's total
//! scattering. Dividing by that total gives the phase function `p(theta)` with
//! `integral p dOmega = 1`.
//!
//! The integrals over the sphere in tests are done numerically on the amplitudes,
//! independently of the `Q_sca` series in [`crate::mie::efficiencies`].
//!
//! Terms: PH-08-053, PH-08-055, PH-08-112

use echo_core::units::{Area, Length};

use crate::fresnel::ComplexIor;
use crate::mie::{
    MieError, amplitudes, coefficients, differential_cross_section, efficiencies, mueller_matrix,
    relative_index, size_parameter,
};

/// Scattering by one drop at one angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngularSample {
    /// Scattering angle `theta` (radians).
    pub theta: f64,
    /// Unpolarized differential cross section `dC/dOmega` (area per steradian).
    pub differential: Area<f64>,
    /// Degree of linear polarization `(|S1|^2 - |S2|^2) / (|S1|^2 + |S2|^2)`, signed.
    pub polarization: f64,
}

/// Mie scattering of one homogeneous drop at the given scattering angles.
///
/// `particle` is the drop's own complex index in a medium of index `n_medium`;
/// `wavelength_vacuum` is the vacuum wavelength.
///
/// Terms: PH-08-053, PH-08-055
pub fn single_drop(
    radius: Length<f64>,
    wavelength_vacuum: Length<f64>,
    particle: ComplexIor,
    n_medium: f64,
    thetas: &[f64],
) -> Result<Vec<AngularSample>, MieError> {
    let m = relative_index(particle, n_medium)?;
    let x = size_parameter(radius, wavelength_vacuum, n_medium);
    let coefs = coefficients(x, m)?;
    thetas
        .iter()
        .map(|&theta| {
            let (s1, s2) = amplitudes(&coefs, theta.cos());
            let m11 = mueller_matrix(s1, s2)[0][0];
            let p1 = s1.norm_sqr();
            let p2 = s2.norm_sqr();
            Ok(AngularSample {
                theta,
                differential: differential_cross_section(m11, wavelength_vacuum, n_medium),
                polarization: (p1 - p2) / (p1 + p2),
            })
        })
        .collect()
}

/// Extinction cross section `C_ext = Q_ext pi a^2` of one drop.
///
/// Terms: PH-08-053
pub fn extinction_cross_section(
    radius: Length<f64>,
    wavelength_vacuum: Length<f64>,
    particle: ComplexIor,
    n_medium: f64,
) -> Result<Area<f64>, MieError> {
    let m = relative_index(particle, n_medium)?;
    let x = size_parameter(radius, wavelength_vacuum, n_medium);
    let e = efficiencies(x, m)?;
    let a = radius.value();
    Ok(Area::new(e.q_ext * std::f64::consts::PI * a * a))
}

/// Number-weighted extinction `sum_i w_i C_ext,i` over a size mixture (`w` as in
/// [`mixture_phase`]). With weights in m^-3 this is the extinction coefficient in m^-1.
///
/// Terms: PH-08-053
pub fn mixture_extinction(
    samples: &[(Length<f64>, f64)],
    wavelength_vacuum: Length<f64>,
    particle: ComplexIor,
    n_medium: f64,
) -> Result<f64, MieError> {
    let mut total = 0.0;
    for &(radius, w) in samples {
        if !(w.is_finite() && w >= 0.0) {
            return Err(MieError::InvalidDistribution);
        }
        total +=
            w * extinction_cross_section(radius, wavelength_vacuum, particle, n_medium)?.value();
    }
    Ok(total)
}

/// Scattering cross section `C_sca = Q_sca pi a^2` of one drop.
///
/// Terms: PH-08-053
pub fn scattering_cross_section(
    radius: Length<f64>,
    wavelength_vacuum: Length<f64>,
    particle: ComplexIor,
    n_medium: f64,
) -> Result<Area<f64>, MieError> {
    let m = relative_index(particle, n_medium)?;
    let x = size_parameter(radius, wavelength_vacuum, n_medium);
    let e = efficiencies(x, m)?;
    let a = radius.value();
    Ok(Area::new(e.q_sca * std::f64::consts::PI * a * a))
}

/// Number-weighted sum over a size mixture, at fixed scattering angles.
#[derive(Debug, Clone, PartialEq)]
pub struct MixturePhase {
    /// `sum_i w_i dC_i/dOmega` at each angle, in the order given.
    pub differential: Vec<Area<f64>>,
    /// `sum_i w_i C_sca,i` (area).
    pub sca_cross_section: Area<f64>,
}

/// Unpolarized differential scattering of a mixture of drops, summed over
/// `samples`, each a `(radius, weight)` pair. The weight is the relative number of
/// drops in that size bin (for example `n(r) dr` on a quadrature grid, and any
/// common factor). A common factor cancels once the sum is normalized.
///
/// Terms: PH-08-053, PH-08-112
pub fn mixture_phase(
    samples: &[(Length<f64>, f64)],
    wavelength_vacuum: Length<f64>,
    particle: ComplexIor,
    n_medium: f64,
    thetas: &[f64],
) -> Result<MixturePhase, MieError> {
    let mut differential = vec![Area::new(0.0); thetas.len()];
    let mut sca = Area::new(0.0);
    for &(radius, w) in samples {
        if !(w.is_finite() && w >= 0.0) {
            return Err(MieError::InvalidDistribution);
        }
        let drops = single_drop(radius, wavelength_vacuum, particle, n_medium, thetas)?;
        for (acc, d) in differential.iter_mut().zip(drops.iter()) {
            *acc = Area::new(acc.value() + w * d.differential.value());
        }
        let c = scattering_cross_section(radius, wavelength_vacuum, particle, n_medium)?;
        sca = Area::new(sca.value() + w * c.value());
    }
    Ok(MixturePhase {
        differential,
        sca_cross_section: sca,
    })
}
