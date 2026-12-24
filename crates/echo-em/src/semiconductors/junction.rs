//! Ideal pn-junction diode, photovoltaic current and avalanche multiplication.
//!
//! Models: Shockley diode `J = J_s (exp(V/(n V_T)) - 1)` with `V_T = k_B T / e`;
//! illuminated diode `J = J_s (exp(V/(n V_T)) - 1) - J_L` with bandgap cutoff for
//! the ideal external quantum efficiency; Miller multiplication
//! `M = 1 / (1 - (V/V_B)^n)` and the Chynoweth ionization coefficient
//! `alpha = a exp(-b/E)`.
//!
//! References: Shockley (1949), Sze & Ng, Miller (1955), Chynoweth (1958).
//! Editions and pages are unverified.
//!
//! Terms: PH-07-056, PH-07-057, PH-07-058

use echo_core::units::{InverseLength, Length};

use super::{
    BOLTZMANN, CurrentDensity, ELEMENTARY_CHARGE, ElectricField, SPEED_OF_LIGHT,
    SemiconductorError, Voltage,
};

/// Thermal voltage `V_T = k_B T / e`.
///
/// Terms: PH-07-056
pub fn thermal_voltage(temperature_k: f64) -> Result<Voltage, SemiconductorError> {
    if !(temperature_k.is_finite() && temperature_k > 0.0) {
        return Err(SemiconductorError::InvalidInput("temperature"));
    }
    Ok(Voltage::new(BOLTZMANN * temperature_k / ELEMENTARY_CHARGE))
}

/// Ideal diode current density `J = J_s (exp(V / (n V_T)) - 1)`.
///
/// Uses `expm1` so the small-voltage region keeps full precision.
///
/// Terms: PH-07-056
pub fn diode_current_density(
    voltage: Voltage,
    saturation: CurrentDensity,
    ideality: f64,
    temperature_k: f64,
) -> Result<CurrentDensity, SemiconductorError> {
    let js = saturation.value();
    if !(js.is_finite() && js > 0.0) {
        return Err(SemiconductorError::InvalidInput(
            "saturation current density",
        ));
    }
    if !(ideality.is_finite() && ideality > 0.0) {
        return Err(SemiconductorError::InvalidInput("ideality factor"));
    }
    let vt = thermal_voltage(temperature_k)?.value();
    let x = voltage.value() / (ideality * vt);
    if x > 700.0 {
        return Err(SemiconductorError::OutsideDomain(
            "forward bias beyond exponential range",
        ));
    }
    Ok(CurrentDensity::new(js * x.exp_m1()))
}

/// Rectification ratio `|J(+V) / J(-V)|` of the ideal diode.
///
/// Terms: PH-07-056
pub fn rectification_ratio(
    voltage: Voltage,
    saturation: CurrentDensity,
    ideality: f64,
    temperature_k: f64,
) -> Result<f64, SemiconductorError> {
    let forward = diode_current_density(voltage, saturation, ideality, temperature_k)?.value();
    let reverse = diode_current_density(
        Voltage::new(-voltage.value()),
        saturation,
        ideality,
        temperature_k,
    )?
    .value();
    if reverse == 0.0 {
        return Err(SemiconductorError::OutsideDomain("zero reverse current"));
    }
    Ok((forward / reverse).abs())
}

/// Ideal external quantum efficiency: 1 when `h c / lambda >= E_g`, else 0.
///
/// Terms: PH-07-057
pub fn ideal_eqe(wavelength: Length, bandgap_j: f64) -> Result<f64, SemiconductorError> {
    let lambda = wavelength.value();
    if !(lambda.is_finite() && lambda > 0.0) {
        return Err(SemiconductorError::InvalidInput("wavelength"));
    }
    if !(bandgap_j.is_finite() && bandgap_j > 0.0) {
        return Err(SemiconductorError::InvalidInput("bandgap"));
    }
    let photon_energy = super::PLANCK * SPEED_OF_LIGHT / lambda;
    Ok(if photon_energy >= bandgap_j { 1.0 } else { 0.0 })
}

/// Photon flux density `P lambda / (h c)` in m^-2 s^-1 for irradiance `P` (W m^-2)
/// at one wavelength.
///
/// Terms: PH-07-057
pub fn monochromatic_photon_flux(
    wavelength: Length,
    irradiance_w_m2: f64,
) -> Result<f64, SemiconductorError> {
    let lambda = wavelength.value();
    if !(lambda.is_finite() && lambda > 0.0) {
        return Err(SemiconductorError::InvalidInput("wavelength"));
    }
    if !(irradiance_w_m2.is_finite() && irradiance_w_m2 >= 0.0) {
        return Err(SemiconductorError::InvalidInput("irradiance"));
    }
    Ok(irradiance_w_m2 * lambda / (super::PLANCK * SPEED_OF_LIGHT))
}

/// Short-circuit current density `J_sc = e EQE Phi` for a single wavelength.
///
/// Terms: PH-07-057
pub fn short_circuit_current_density(
    wavelength: Length,
    irradiance_w_m2: f64,
    bandgap_j: f64,
) -> Result<CurrentDensity, SemiconductorError> {
    let flux = monochromatic_photon_flux(wavelength, irradiance_w_m2)?;
    let eqe = ideal_eqe(wavelength, bandgap_j)?;
    Ok(CurrentDensity::new(ELEMENTARY_CHARGE * eqe * flux))
}

/// Photovoltaic current density `J(V) = J_s (exp(V/(n V_T)) - 1) - J_L`.
///
/// Terms: PH-07-057
pub fn photovoltaic_current_density(
    voltage: Voltage,
    saturation: CurrentDensity,
    photocurrent: CurrentDensity,
    ideality: f64,
    temperature_k: f64,
) -> Result<CurrentDensity, SemiconductorError> {
    let jl = photocurrent.value();
    if !(jl.is_finite() && jl >= 0.0) {
        return Err(SemiconductorError::InvalidInput("photocurrent"));
    }
    let dark = diode_current_density(voltage, saturation, ideality, temperature_k)?.value();
    Ok(CurrentDensity::new(dark - jl))
}

/// Open-circuit voltage `V_oc = n V_T ln(J_L / J_s + 1)`.
///
/// Terms: PH-07-057
pub fn open_circuit_voltage(
    photocurrent: CurrentDensity,
    saturation: CurrentDensity,
    ideality: f64,
    temperature_k: f64,
) -> Result<Voltage, SemiconductorError> {
    let jl = photocurrent.value();
    let js = saturation.value();
    if !(jl.is_finite() && jl >= 0.0) {
        return Err(SemiconductorError::InvalidInput("photocurrent"));
    }
    if !(js.is_finite() && js > 0.0) {
        return Err(SemiconductorError::InvalidInput(
            "saturation current density",
        ));
    }
    if !(ideality.is_finite() && ideality > 0.0) {
        return Err(SemiconductorError::InvalidInput("ideality factor"));
    }
    let vt = thermal_voltage(temperature_k)?.value();
    Ok(Voltage::new(ideality * vt * (jl / js).ln_1p()))
}

/// Miller avalanche multiplication `M = 1 / (1 - (V / V_B)^n)` for `0 <= V < V_B`.
///
/// `v_reverse` is the magnitude of the reverse-bias voltage. Values at or above
/// `v_breakdown` are outside the domain of the empirical formula.
///
/// Terms: PH-07-058
pub fn avalanche_multiplication(
    v_reverse: Voltage,
    v_breakdown: Voltage,
    exponent: f64,
) -> Result<f64, SemiconductorError> {
    let v = v_reverse.value();
    let vb = v_breakdown.value();
    if !(v.is_finite() && v >= 0.0) {
        return Err(SemiconductorError::InvalidInput("reverse voltage"));
    }
    if !(vb.is_finite() && vb > 0.0) {
        return Err(SemiconductorError::InvalidInput("breakdown voltage"));
    }
    if !(exponent.is_finite() && exponent > 0.0) {
        return Err(SemiconductorError::InvalidInput("avalanche exponent"));
    }
    if v >= vb {
        return Err(SemiconductorError::OutsideDomain(
            "reverse voltage at or above breakdown",
        ));
    }
    let x = (v / vb).powf(exponent);
    Ok(1.0 / (1.0 - x))
}

/// Chynoweth ionization coefficient `alpha = a exp(-b / E)`.
///
/// `a` is an inverse length and `b` an electric field strength.
///
/// Terms: PH-07-058
pub fn chynoweth_alpha(
    field: ElectricField,
    a: InverseLength,
    b: ElectricField,
) -> Result<InverseLength, SemiconductorError> {
    let e = field.value();
    let av = a.value();
    let bv = b.value();
    if !(e.is_finite() && e > 0.0) {
        return Err(SemiconductorError::InvalidInput("electric field"));
    }
    if !(av.is_finite() && av > 0.0) {
        return Err(SemiconductorError::InvalidInput("alpha pre-exponential"));
    }
    if !(bv.is_finite() && bv > 0.0) {
        return Err(SemiconductorError::InvalidInput("alpha field scale"));
    }
    Ok(InverseLength::new(av * (-bv / e).exp()))
}

/// Multiplication factor from an ionization integral `I`: `M = 1 / (1 - I)`.
///
/// Requires `0 <= I < 1`; `I >= 1` is breakdown.
///
/// Terms: PH-07-058
pub fn multiplication_from_ionization(integral: f64) -> Result<f64, SemiconductorError> {
    if !integral.is_finite() || integral < 0.0 {
        return Err(SemiconductorError::InvalidInput("ionization integral"));
    }
    if integral >= 1.0 {
        return Err(SemiconductorError::OutsideDomain(
            "ionization integral reached breakdown",
        ));
    }
    Ok(1.0 / (1.0 - integral))
}
