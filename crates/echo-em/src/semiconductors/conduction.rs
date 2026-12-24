//! Intrinsic and doped carrier densities, charge neutrality and conductivity.
//!
//! Model (T1): mass-action `n p = n_i^2` and charge neutrality
//! `n + N_A^- = p + N_D^+` with complete ionization. The intrinsic density
//! follows the card's constant-gap ratio relative to 300 K:
//! `n_i(T) = n_i(300) (T/300)^{3/2} exp(E_g/(2 k_B)(1/300 - 1/T))`.
//! The conductivity is `sigma = e (n mu_n + p mu_p)`.
//!
//! Terms: PH-07-009

use echo_core::units::Temperature;

use super::{
    BOLTZMANN, CarrierDensity, Conductivity, ELEMENTARY_CHARGE, Mobility,
    SILICON_INTRINSIC_DENSITY_300K, SemiconductorError,
};

const REFERENCE_TEMPERATURE: f64 = 300.0;

fn finite_positive(value: f64, what: &'static str) -> Result<f64, SemiconductorError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(SemiconductorError::InvalidInput(what))
    }
}

fn finite_nonnegative(value: f64, what: &'static str) -> Result<f64, SemiconductorError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(SemiconductorError::InvalidInput(what))
    }
}

/// Intrinsic carrier density `n_i(T)` for bandgap energy `bandgap_j` (J).
///
/// The reference value is `n_i(300 K) = 1.0e16 m^-3` for silicon and the
/// temperature factor is the card's constant-bandgap form. Returns
/// [`SemiconductorError::InvalidInput`] unless the temperature and bandgap are positive.
///
/// Terms: PH-07-009
pub fn intrinsic_carrier_density(
    temperature: Temperature,
    bandgap_j: f64,
) -> Result<CarrierDensity, SemiconductorError> {
    let t = finite_positive(temperature.value(), "temperature")?;
    let eg = finite_positive(bandgap_j, "bandgap")?;
    let ratio = t / REFERENCE_TEMPERATURE;
    let exponent = eg / (2.0 * BOLTZMANN) * (1.0 / REFERENCE_TEMPERATURE - 1.0 / t);
    Ok(CarrierDensity::new(
        SILICON_INTRINSIC_DENSITY_300K * ratio.powf(1.5) * exponent.exp(),
    ))
}

/// Equilibrium electron and hole densities `(n, p)` with complete ionization.
///
/// Solves `n p = n_i^2` and `n + N_A = p + N_D`, i.e.
/// `n = ((N_D - N_A) + sqrt((N_D - N_A)^2 + 4 n_i^2)) / 2`.
///
/// Terms: PH-07-009
pub fn carrier_densities(
    temperature: Temperature,
    bandgap_j: f64,
    donor_density: CarrierDensity,
    acceptor_density: CarrierDensity,
) -> Result<(CarrierDensity, CarrierDensity), SemiconductorError> {
    let ni = intrinsic_carrier_density(temperature, bandgap_j)?.value();
    let nd = finite_nonnegative(donor_density.value(), "donor density")?;
    let na = finite_nonnegative(acceptor_density.value(), "acceptor density")?;
    let net = nd - na;
    let disc = (net * net + 4.0 * ni * ni).sqrt();
    let (n, p) = if net >= 0.0 {
        let n = 0.5 * (net + disc);
        (n, ni * ni / n)
    } else {
        let p = 0.5 * (-net + disc);
        (ni * ni / p, p)
    };
    Ok((CarrierDensity::new(n), CarrierDensity::new(p)))
}

/// Conductivity `sigma = e (n mu_n + p mu_p)`.
///
/// Terms: PH-07-009
pub fn conductivity(
    electrons: CarrierDensity,
    holes: CarrierDensity,
    electron_mobility: Mobility,
    hole_mobility: Mobility,
) -> Result<Conductivity, SemiconductorError> {
    let n = finite_nonnegative(electrons.value(), "electron density")?;
    let p = finite_nonnegative(holes.value(), "hole density")?;
    let mun = finite_nonnegative(electron_mobility.value(), "electron mobility")?;
    let mup = finite_nonnegative(hole_mobility.value(), "hole mobility")?;
    Ok(Conductivity::new(ELEMENTARY_CHARGE * (n * mun + p * mup)))
}
