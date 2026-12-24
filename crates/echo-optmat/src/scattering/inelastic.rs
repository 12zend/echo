//! Elastic and inelastic scattering: Raman and Brillouin events.
//!
//! - Elastic scattering (PH-08-017) keeps the photon energy and wavelength.
//! - Raman scattering (PH-08-015) shifts the wavenumber by a molecular vibration `nu_tilde`
//!   (Stokes: `1/lambda_S = 1/lambda_0 - nu_tilde`; anti-Stokes: `+ nu_tilde`).
//! - Brillouin scattering (PH-08-016) shifts the frequency by
//!   `Delta nu = 2 n v_a / lambda_0 sin(theta/2)` (Brillouin 1922; the `lambda_0` is the vacuum
//!   wavelength).
//! - The anti-Stokes/Stokes intensity ratio follows detailed balance,
//!   `I_AS/I_S = ((nu_0 + Delta nu)/(nu_0 - Delta nu))^4 exp(-h Delta nu / (k_B T))`
//!   (Long 2002, *The Raman Effect*).
//!
//! Terms: PH-08-015, PH-08-016, PH-08-017, PH-08-018

use echo_core::units::{Frequency, Length, Temperature, Velocity};

use crate::emission::planck::PlanckConstants;

use super::{ScatteringError, check_positive, invalid, out_of_range};

/// The kind of a single scattering event.
///
/// Terms: PH-08-017, PH-08-018
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScatteringProcess {
    /// No energy exchange with the medium (PH-08-017).
    ///
    /// Terms: PH-08-017
    Elastic,
    /// Raman Stokes: photon loses one vibrational quantum (redshift).
    ///
    /// Terms: PH-08-015, PH-08-018
    RamanStokes,
    /// Raman anti-Stokes: photon gains one vibrational quantum (blueshift).
    ///
    /// Terms: PH-08-015, PH-08-018
    RamanAntiStokes,
    /// Brillouin Stokes: photon loses one acoustic phonon.
    ///
    /// Terms: PH-08-016, PH-08-018
    BrillouinStokes,
    /// Brillouin anti-Stokes: photon gains one acoustic phonon.
    ///
    /// Terms: PH-08-016, PH-08-018
    BrillouinAntiStokes,
}

impl ScatteringProcess {
    /// Whether this process preserves the photon wavelength.
    ///
    /// Terms: PH-08-017, PH-08-018
    pub fn is_elastic(self) -> bool {
        matches!(self, Self::Elastic)
    }
}

/// Incident and outgoing wavelengths of one scattering event.
///
/// Terms: PH-08-015, PH-08-016, PH-08-017, PH-08-018
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScatteredLight {
    /// Process that produced the event.
    ///
    /// Terms: PH-08-017, PH-08-018
    pub process: ScatteringProcess,
    /// Incident wavelength.
    ///
    /// Terms: PH-08-015, PH-08-016, PH-08-017, PH-08-018
    pub incident: Length,
    /// Outgoing wavelength.
    ///
    /// Terms: PH-08-015, PH-08-016, PH-08-017, PH-08-018
    pub outgoing: Length,
}

/// Elastic scattering (PH-08-017): photon energy is conserved, so the wavelength is unchanged.
///
/// Terms: PH-08-017
pub fn elastic_scatter(incident: Length) -> Result<ScatteredLight, ScatteringError> {
    let lambda = check_positive(incident.value(), "wavelength")?;
    Ok(ScatteredLight {
        process: ScatteringProcess::Elastic,
        incident: Length::new(lambda),
        outgoing: Length::new(lambda),
    })
}

/// Wavelength of a Raman event with wavenumber shift `shift_wavenumber` (m^-1).
///
/// `stokes = true` gives the redshifted line (`1/lambda_S = 1/lambda_0 - nu_tilde`),
/// `stokes = false` the blueshifted anti-Stokes line (`+ nu_tilde`). The Stokes line is
/// rejected when the shift would make the wavenumber non-positive.
///
/// Terms: PH-08-015, PH-08-018
pub fn raman_wavelength(
    incident: Length,
    shift_wavenumber: f64,
    stokes: bool,
) -> Result<Length, ScatteringError> {
    let lambda = check_positive(incident.value(), "wavelength")?;
    let shift = check_positive(shift_wavenumber, "Raman shift wavenumber")?;
    let incoming = 1.0 / lambda;
    let outgoing = if stokes {
        incoming - shift
    } else {
        incoming + shift
    };
    if !(outgoing.is_finite() && outgoing > 0.0) {
        return Err(out_of_range(format!(
            "Raman shift {shift} m^-1 exceeds the incident wavenumber {incoming} m^-1"
        )));
    }
    Ok(Length::new(1.0 / outgoing))
}

/// Builds a Raman scattering event.
///
/// Terms: PH-08-015, PH-08-018
pub fn raman_scatter(
    incident: Length,
    shift_wavenumber: f64,
    stokes: bool,
) -> Result<ScatteredLight, ScatteringError> {
    let outgoing = raman_wavelength(incident, shift_wavenumber, stokes)?;
    Ok(ScatteredLight {
        process: if stokes {
            ScatteringProcess::RamanStokes
        } else {
            ScatteringProcess::RamanAntiStokes
        },
        incident,
        outgoing,
    })
}

/// Brillouin frequency shift `Delta nu = 2 n v_a sin(theta/2) / lambda_0` (Hz).
///
/// - `refractive_index`: refractive index `n` of the medium.
/// - `sound_speed`: acoustic speed `v_a` (m s^-1).
/// - `incident`: vacuum wavelength `lambda_0`.
/// - `scattering_angle`: angle between incident and scattered wavevectors (rad).
///
/// Terms: PH-08-016
pub fn brillouin_frequency_shift(
    refractive_index: f64,
    sound_speed: Velocity,
    incident: Length,
    scattering_angle: f64,
) -> Result<Frequency, ScatteringError> {
    let n = check_positive(refractive_index, "refractive index")?;
    let v = check_positive(sound_speed.value(), "sound speed")?;
    let lambda = check_positive(incident.value(), "wavelength")?;
    if !(scattering_angle.is_finite() && (0.0..=std::f64::consts::PI).contains(&scattering_angle)) {
        return Err(invalid(format!(
            "scattering angle must be in [0, pi], got {scattering_angle}"
        )));
    }
    let shift = 2.0 * n * v * (0.5 * scattering_angle).sin() / lambda;
    Ok(Frequency::new(shift))
}

/// Builds a Brillouin scattering event using the frequency shift formula.
///
/// `stokes = true` lowers the frequency; `stokes = false` raises it. `c` is the speed of
/// light in vacuum.
///
/// Terms: PH-08-016, PH-08-018
pub fn brillouin_scatter(
    incident: Length,
    refractive_index: f64,
    sound_speed: Velocity,
    scattering_angle: f64,
    stokes: bool,
    c: Velocity,
) -> Result<ScatteredLight, ScatteringError> {
    let lambda = check_positive(incident.value(), "wavelength")?;
    let speed = check_positive(c.value(), "speed of light")?;
    let shift =
        brillouin_frequency_shift(refractive_index, sound_speed, incident, scattering_angle)?
            .value();
    let nu0 = speed / lambda;
    let nu_out = if stokes { nu0 - shift } else { nu0 + shift };
    if !(nu_out.is_finite() && nu_out > 0.0) {
        return Err(out_of_range(format!(
            "Brillouin shift {shift} Hz exceeds the photon frequency {nu0} Hz"
        )));
    }
    Ok(ScatteredLight {
        process: if stokes {
            ScatteringProcess::BrillouinStokes
        } else {
            ScatteringProcess::BrillouinAntiStokes
        },
        incident,
        outgoing: Length::new(speed / nu_out),
    })
}

/// Anti-Stokes to Stokes intensity ratio for a frequency shift `shift_frequency` (positive
/// magnitude) at temperature `temperature`.
///
/// Uses `((nu_0 + Delta nu)/(nu_0 - Delta nu))^4 exp(-h Delta nu / (k_B T))`, where `nu_0` is
/// the incident photon frequency. Rejected when the anti-Stokes frequency is non-positive.
///
/// Terms: PH-08-015, PH-08-016
pub fn anti_stokes_ratio(
    incident_frequency: Frequency,
    shift_frequency: Frequency,
    temperature: Temperature,
    constants: &PlanckConstants,
) -> Result<f64, ScatteringError> {
    let nu0 = check_positive(incident_frequency.value(), "incident frequency")?;
    let dnu = check_positive(shift_frequency.value(), "frequency shift")?;
    let temp = check_positive(temperature.value(), "temperature")?;
    if dnu >= nu0 {
        return Err(out_of_range(format!(
            "frequency shift {dnu} Hz must be smaller than the incident frequency {nu0} Hz"
        )));
    }
    let prefactor = ((nu0 + dnu) / (nu0 - dnu)).powi(4);
    let exponent = constants.h.value() * dnu / (constants.k_b.value() * temp);
    Ok(prefactor * (-exponent).exp())
}

/// Raman anti-Stokes to Stokes intensity ratio for a wavenumber shift `shift_wavenumber`
/// (m^-1) at temperature `temperature`.
///
/// Terms: PH-08-015
pub fn raman_intensity_ratio(
    incident: Length,
    shift_wavenumber: f64,
    temperature: Temperature,
    constants: &PlanckConstants,
) -> Result<f64, ScatteringError> {
    let lambda = check_positive(incident.value(), "wavelength")?;
    let shift = check_positive(shift_wavenumber, "Raman shift wavenumber")?;
    let c = check_positive(constants.c.value(), "speed of light")?;
    let nu0 = Frequency::new(c / lambda);
    let dnu = Frequency::new(c * shift);
    anti_stokes_ratio(nu0, dnu, temperature, constants)
}
