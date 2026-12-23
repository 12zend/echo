//! Atmospheric absorption of sound: Stokes–Kirchhoff classical attenuation and
//! the ISO 9613-1 relaxation model.
//!
//! The classical amplitude attenuation coefficient (nepers per metre) is
//!
//! ```text
//! α_cl = ω² / (2 ρ c³) · [ (4/3) η + κ (1/c_v − 1/c_p) ]
//! ```
//!
//! from Stokes–Kirchhoff (Kinsler et al., *Fundamentals of Acoustics*; the
//! edition was not checked here, values marked unverified).
//!
//! The ISO 9613-1:1993 form (coefficients checked against the published formula,
//! original document not opened in this session; treat as unverified) gives the
//! amplitude attenuation in dB m⁻¹:
//!
//! ```text
//! α = 8.686 f² [ 1.84e-11 (p_a/p_r)⁻¹ (T/T0)^½
//!              + (T/T0)^(-5/2) ( 0.01275 e^(-2239.1/T) / (f_rO + f²/f_rO)
//!                              + 0.1068   e^(-3352/T)   / (f_rN + f²/f_rN) ) ]
//! ```
//!
//! with `f_rO` and `f_rN` the oxygen and nitrogen relaxation frequencies and
//! `h` the molar concentration of water vapour in percent.
//!
//! Terms: PH-17-027

use std::fmt;

use echo_core::units::{
    Density, Dimensionless, Frequency, InverseLength, Pressure, Temperature, Velocity,
};
use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

/// Reference temperature of ISO 9613-1 (293.15 K, 20 °C).
///
/// Terms: PH-17-027
pub const T0_K: f64 = 293.15;
/// Reference atmospheric pressure of ISO 9613-1 (101.325 kPa).
///
/// Terms: PH-17-027
pub const P_REF_PA: f64 = 101_325.0;
/// Triple-point temperature used by the ISO 9613-1 saturation vapour pressure formula.
const T01_K: f64 = 273.16;
/// 20/ln(10): converts an amplitude ratio in nepers to decibels.
///
/// Terms: PH-17-027
pub const NEPERS_TO_DECIBELS: f64 = 8.685_889_638_042_914;

/// Dynamic viscosity, kg m⁻¹ s⁻¹ (Pa s).
///
/// Terms: PH-17-027
pub type DynamicViscosity = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, f64>;
/// Thermal conductivity, W m⁻¹ K⁻¹.
///
/// Terms: PH-17-027
pub type ThermalConductivity = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>, f64>;
/// Specific heat capacity, J kg⁻¹ K⁻¹.
///
/// Terms: PH-17-027
pub type SpecificHeat = Quantity<Dim<P2, Z0, N2, Z0, N1, Z0, Z0>, f64>;

/// Atmospheric state for the absorption model.
///
/// Terms: PH-17-027
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Atmosphere {
    /// Absolute temperature (K).
    pub temperature: Temperature,
    /// Ambient pressure (Pa).
    pub pressure: Pressure,
    /// Relative humidity as a fraction in `[0, 1]`.
    pub relative_humidity: Dimensionless,
}

/// Errors from the atmospheric absorption model.
///
/// Terms: PH-17-027
#[derive(Debug, Clone, PartialEq)]
pub enum AbsorptionError {
    /// A temperature, pressure or humidity input is not physical.
    InvalidState,
    /// The request lies outside the ISO 9613-1 validity range
    /// (50 Hz–10 kHz, −20..+50 °C, 10..100 % relative humidity).
    OutOfIsoRange,
}

impl fmt::Display for AbsorptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidState => f.write_str("invalid atmospheric state"),
            Self::OutOfIsoRange => f.write_str("outside the ISO 9613-1 validity range"),
        }
    }
}

impl std::error::Error for AbsorptionError {}

impl Atmosphere {
    /// Creates an atmosphere from SI-typed temperature, pressure and relative humidity.
    ///
    /// Terms: PH-17-027
    pub fn new(
        temperature: Temperature,
        pressure: Pressure,
        relative_humidity: Dimensionless,
    ) -> Self {
        Self {
            temperature,
            pressure,
            relative_humidity,
        }
    }

    /// Molar concentration of water vapour in percent, `h = RH · p_sat / p_a · 100`.
    ///
    /// Terms: PH-17-027
    pub fn molar_humidity_percent(&self) -> f64 {
        let p_sat = saturation_vapor_pressure_iso(self.temperature).value();
        self.relative_humidity.value() * p_sat / self.pressure.value() * 100.0
    }
}

/// Saturation vapour pressure of water over liquid water (Pa), ISO 9613-1 form
/// `p_sat = p_r · 10^(-6.8346 (T01/T)^1.261 + 4.6151)`.
///
/// At 20 °C this gives about 2337 Pa; the steam-table value quoted in the card is
/// 2339 Pa (0.1 % higher).
///
/// Terms: PH-17-027
pub fn saturation_vapor_pressure_iso(temperature: Temperature) -> Pressure {
    let t = temperature.value();
    let exponent = -6.8346 * (T01_K / t).powf(1.261) + 4.6151;
    Pressure::new(P_REF_PA * 10.0_f64.powf(exponent))
}

/// Oxygen and nitrogen relaxation frequencies `(f_rO, f_rN)` in hertz.
///
/// `molar_humidity_percent` is the molar water-vapour concentration in percent.
///
/// Terms: PH-17-027
pub fn relaxation_frequencies(
    temperature: Temperature,
    pressure: Pressure,
    molar_humidity_percent: f64,
) -> (Frequency, Frequency) {
    let t = temperature.value();
    let ratio_p = pressure.value() / P_REF_PA;
    let ratio_t = t / T0_K;
    let h = molar_humidity_percent;
    let f_ro = ratio_p * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
    // 9 + 280 h exp(−4.170 [(T/T0)^(−1/3) − 1])
    let exponent = -4.170 * (ratio_t.powf(-1.0 / 3.0) - 1.0);
    let f_rn = ratio_p * ratio_t.powf(-0.5) * (9.0 + 280.0 * h * exponent.exp());
    (Frequency::new(f_ro), Frequency::new(f_rn))
}

/// ISO 9613-1 classical (viscous + thermal + rotational-relaxation) term in
/// dB m⁻¹, returned as an `InverseLength` in nepers per metre.
///
/// `κ_iso = 8.686 · 1.84e-11 (p_a/p_r)⁻¹ (T/T0)^½` (dB m⁻¹ Hz⁻²).
///
/// Terms: PH-17-027
pub fn iso_classical_attenuation(
    frequency: Frequency,
    temperature: Temperature,
    pressure: Pressure,
) -> InverseLength {
    let f = frequency.value();
    let ratio_p = pressure.value() / P_REF_PA;
    let ratio_t = temperature.value() / T0_K;
    let db_per_m = NEPERS_TO_DECIBELS * 1.84e-11 * ratio_p.recip() * ratio_t.sqrt() * f * f;
    InverseLength::new(db_per_m / NEPERS_TO_DECIBELS)
}

/// Total ISO 9613-1 amplitude attenuation coefficient in nepers per metre.
///
/// Returns [`AbsorptionError::OutOfIsoRange`] outside the documented range of
/// the empirical formula (50 Hz–10 kHz, 253.15–323.15 K, 10–100 % RH).
///
/// Terms: PH-17-027
pub fn iso_9613_1_attenuation(
    frequency: Frequency,
    atmosphere: &Atmosphere,
) -> Result<InverseLength, AbsorptionError> {
    let f = frequency.value();
    let t = atmosphere.temperature.value();
    let p = atmosphere.pressure.value();
    let rh = atmosphere.relative_humidity.value();
    if !t.is_finite()
        || !p.is_finite()
        || !rh.is_finite()
        || t <= 0.0
        || p <= 0.0
        || !(0.0..=1.0).contains(&rh)
    {
        return Err(AbsorptionError::InvalidState);
    }
    if !(50.0..=10_000.0).contains(&f)
        || !(253.15..=323.15).contains(&t)
        || !(0.10..=1.0).contains(&rh)
    {
        return Err(AbsorptionError::OutOfIsoRange);
    }
    let h = atmosphere.molar_humidity_percent();
    let (f_ro, f_rn) = relaxation_frequencies(atmosphere.temperature, atmosphere.pressure, h);
    let f_ro = f_ro.value();
    let f_rn = f_rn.value();
    let ratio_p = p / P_REF_PA;
    let ratio_t = t / T0_K;
    let classical = 1.84e-11 * ratio_p.recip() * ratio_t.sqrt();
    let relax_o = 0.01275 * (-2239.1 / t).exp() / (f_ro + f * f / f_ro);
    let relax_n = 0.1068 * (-3352.0 / t).exp() / (f_rn + f * f / f_rn);
    let db_per_m =
        NEPERS_TO_DECIBELS * f * f * (classical + ratio_t.powf(-2.5) * (relax_o + relax_n));
    Ok(InverseLength::new(db_per_m / NEPERS_TO_DECIBELS))
}

/// Converts an amplitude attenuation coefficient in nepers per metre to dB km⁻¹.
///
/// Terms: PH-17-027
pub fn to_db_per_km(attenuation: InverseLength) -> f64 {
    attenuation.value() * NEPERS_TO_DECIBELS * 1000.0
}

/// Stokes–Kirchhoff classical absorption by viscosity and thermal conduction
/// (no molecular relaxation), in nepers per metre.
///
/// The transport properties are explicit arguments so that the caller supplies
/// the values for the temperature and pressure in use.
///
/// Terms: PH-17-027
#[allow(clippy::too_many_arguments)]
pub fn stokes_kirchhoff_attenuation(
    frequency: Frequency,
    density: Density,
    sound_speed: Velocity,
    viscosity: DynamicViscosity,
    thermal_conductivity: ThermalConductivity,
    cp: SpecificHeat,
    cv: SpecificHeat,
) -> InverseLength {
    let omega = 2.0 * std::f64::consts::PI * frequency.value();
    let rho = density.value();
    let c = sound_speed.value();
    let eta = viscosity.value();
    let kappa = thermal_conductivity.value();
    let cp = cp.value();
    let cv = cv.value();
    let bracket = (4.0 / 3.0) * eta + kappa * (1.0 / cv - 1.0 / cp);
    InverseLength::new(omega * omega / (2.0 * rho * c * c * c) * bracket)
}
