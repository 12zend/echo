//! Ideal Bose gas condensation and trapped condensate profiles.
//!
//! `T_c = (2 pi hbar^2 / (m k_B)) (n / zeta(3/2))^(2/3)`,
//! condensate fraction `1 - (T / T_c)^(3/2)` below `T_c`, and the Thomas–Fermi
//! radius `R_TF = a_ho (15 N a_s / a_ho)^(1/5)` with `a_ho = sqrt(hbar/(m omega))`.
//! Bibliographic details are unverified (Pethick & Smith 2008; Pitaevskii &
//! Stringari 2003).
//!
//! Terms: PH-06-032

use echo_core::units::{Length, Mass, Temperature};

use super::{TransitionsError, non_negative, positive};

/// zeta(3/2), the Bose integral constant.
pub const ZETA_THREE_HALVES: f64 = 2.612_375_348_685_328;

/// Ideal Bose gas critical temperature `T_c` from number density in m^-3.
///
/// `hbar` is J s and `k_b` is J/K (supplied from the parameter registry).
///
/// Terms: PH-06-032
pub fn critical_temperature(
    number_density: f64,
    mass: Mass,
    hbar: f64,
    k_b: f64,
) -> Result<Temperature, TransitionsError> {
    let n = positive(number_density, "number density")?;
    let m = positive(mass.value(), "atom mass")?;
    let h = positive(hbar, "reduced Planck constant")?;
    let kb = positive(k_b, "Boltzmann constant")?;
    let prefactor = 2.0 * core::f64::consts::PI * h * h / (m * kb);
    Ok(Temperature::new(
        prefactor * (n / ZETA_THREE_HALVES).powf(2.0 / 3.0),
    ))
}

/// Condensate fraction `N_0 / N = 1 - (T/T_c)^(3/2)` for `T < T_c`, else 0.
///
/// Terms: PH-06-032
pub fn condensate_fraction(
    temperature: Temperature,
    critical_temperature: Temperature,
) -> Result<f64, TransitionsError> {
    let t = non_negative(temperature.value(), "temperature")?;
    let tc = positive(critical_temperature.value(), "critical temperature")?;
    if t == 0.0 {
        return Ok(1.0);
    }
    if t >= tc {
        return Ok(0.0);
    }
    Ok(1.0 - (t / tc).powf(1.5))
}

/// Harmonic oscillator length `a_ho = sqrt(hbar / (m omega))`; `omega` in rad/s.
///
/// Terms: PH-06-032
pub fn harmonic_length(mass: Mass, omega: f64, hbar: f64) -> Result<Length, TransitionsError> {
    let m = positive(mass.value(), "atom mass")?;
    let w = positive(omega, "trap angular frequency")?;
    let h = positive(hbar, "reduced Planck constant")?;
    Ok(Length::new((h / (m * w)).sqrt()))
}

/// Thomas–Fermi radius of a spherical trapped condensate.
///
/// Terms: PH-06-032
pub fn thomas_fermi_radius(
    atom_number: f64,
    scattering_length: Length,
    mass: Mass,
    omega: f64,
    hbar: f64,
) -> Result<Length, TransitionsError> {
    let n_atoms = positive(atom_number, "atom number")?;
    let a_s = positive(scattering_length.value(), "scattering length")?;
    let a_ho = harmonic_length(mass, omega, hbar)?.value();
    Ok(Length::new(a_ho * (15.0 * n_atoms * a_s / a_ho).powf(0.2)))
}

/// Thomas–Fermi density profile `n(r) = n_0 (1 - r^2 / R^2)^2` inside `R`.
///
/// Returns 0 outside the cloud; `peak_density` is in m^-3.
///
/// Terms: PH-06-032
pub fn thomas_fermi_density(
    radius: Length,
    cloud_radius: Length,
    peak_density: f64,
) -> Result<f64, TransitionsError> {
    let r = radius.value();
    let big_r = positive(cloud_radius.value(), "cloud radius")?;
    let n0 = positive(peak_density, "peak density")?;
    if !(r.is_finite() && r >= 0.0) {
        return Err(TransitionsError::OutOfRange {
            quantity: "radius",
            bound: "finite and >= 0",
        });
    }
    let ratio = r / big_r;
    if ratio >= 1.0 {
        Ok(0.0)
    } else {
        let u = 1.0 - ratio * ratio;
        Ok(n0 * u * u)
    }
}
