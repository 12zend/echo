//! DLVO interaction potential between two spheres and the Fuchs stability ratio.
//!
//! The total pair potential is the sum of the van der Waals attraction (exact
//! Hamaker expression for two equal spheres) and the linearised constant-potential
//! electrostatic repulsion (Hogg, Healy & Fuerstenau 1966, equal spheres:
//! `U_R = 2 π ε a ψ_0² ln(1 + exp(−κ h))`; source text not checked, unverified).
//!
//! Terms: PH-23-001, PH-23-002

use core::f64::consts::PI;

use echo_core::units::{Dimensionless, Energy, InverseLength, Length, Temperature};

use super::{
    BOLTZMANN, ColloidError, ColloidResult, ELEMENTARY_CHARGE, VACUUM_PERMITTIVITY, Voltage,
    require_finite, require_non_negative, require_positive,
};

/// Medium and particle parameters for the DLVO potential of equal spheres.
///
/// Terms: PH-23-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DlvoParameters {
    /// Particle radius `a`, m.
    pub particle_radius: Length,
    /// Hamaker constant `A`, J (attraction; non-negative).
    pub hamaker_constant: Energy,
    /// Relative permittivity of the continuous phase `ε_r`.
    pub relative_permittivity: f64,
    /// Surface potential magnitude `ψ_0`, V. The linearised repulsion requires
    /// `|e ψ_0 / (k_B T)| ≤ 1`.
    pub surface_potential: Voltage,
    /// Inverse Debye length `κ`, m^-1.
    pub inverse_debye_length: InverseLength,
    /// Temperature `T`, K.
    pub temperature: Temperature,
}

/// Van der Waals interaction energy of two equal spheres of radius `a` separated
/// by a surface-to-surface distance `h` (Hamaker 1937):
///
/// `U_A = −A/6 [ 2a²/(h²+4ah) + 2a²/(h+2a)² + ln((h²+4ah)/(h+2a)²) ]`.
///
/// At contact (`h = 0`) the expression diverges and `−∞` is returned.
///
/// Terms: PH-23-001
pub fn van_der_waals_energy(
    separation: Length,
    radius: Length,
    hamaker_constant: Energy,
) -> ColloidResult<Energy> {
    let h = require_non_negative(separation.value(), "separation")?;
    let a = require_positive(radius.value(), "particle radius")?;
    let hamaker = require_non_negative(hamaker_constant.value(), "Hamaker constant")?;
    if hamaker == 0.0 {
        return Ok(Energy::new(0.0));
    }
    if h == 0.0 {
        return Ok(Energy::new(f64::NEG_INFINITY));
    }
    let two_a2 = 2.0 * a * a;
    let h_plus_2a = h + 2.0 * a;
    let term1 = two_a2 / (h * h + 4.0 * a * h);
    let term2 = two_a2 / (h_plus_2a * h_plus_2a);
    let ratio = (h * h + 4.0 * a * h) / (h_plus_2a * h_plus_2a);
    let term3 = ratio.ln();
    Ok(Energy::new(-hamaker / 6.0 * (term1 + term2 + term3)))
}

/// Linearised constant-potential electrostatic repulsion between two equal
/// spheres of radius `a` at surface separation `h`:
///
/// `U_R = 2 π ε_r ε_0 a ψ_0² ln(1 + exp(−κ h))`.
///
/// Hogg, Healy & Fuerstenau (1966), equal spheres, small surface potential
/// (unverified source text). Returns [`ColloidError::OutOfRange`] when
/// `|e ψ_0 / (k_B T)| > 1`.
///
/// Terms: PH-23-001
pub fn electrostatic_repulsion_energy(
    separation: Length,
    radius: Length,
    relative_permittivity: f64,
    surface_potential: Voltage,
    inverse_debye_length: InverseLength,
    temperature: Temperature,
) -> ColloidResult<Energy> {
    let h = require_non_negative(separation.value(), "separation")?;
    let a = require_positive(radius.value(), "particle radius")?;
    let eps_r = require_positive(relative_permittivity, "relative permittivity")?;
    let psi0 = require_finite(surface_potential.value(), "surface potential")?;
    let kappa = require_positive(inverse_debye_length.value(), "inverse Debye length")?;
    let t = require_positive(temperature.value(), "temperature")?;
    let dimensionless_potential = ELEMENTARY_CHARGE * psi0.abs() / (BOLTZMANN * t);
    if dimensionless_potential > 1.0 {
        return Err(ColloidError::OutOfRange {
            quantity: "surface potential",
            range: "|e psi_0 / (k_B T)| <= 1 (linearised Debye-Huckel repulsion)",
        });
    }
    let eps = eps_r * VACUUM_PERMITTIVITY;
    let energy = 2.0 * PI * eps * a * psi0 * psi0 * (1.0 + (-kappa * h).exp()).ln();
    Ok(Energy::new(energy))
}

/// Repulsion between two spheres for any surface potential: the linearised formula of
/// [`electrostatic_repulsion_energy`] with the effective potential
/// `4 (k_B T / e) tanh(e psi_0 / 4 k_B T)` of the Gouy-Chapman layer far from the wall.
/// Valid for separations beyond about one Debye length and `kappa a >> 1`; for small potentials
/// it joins the linearised formula.
///
/// Terms: PH-23-002, PH-23-015
pub fn strong_repulsion_energy(
    separation: Length,
    parameters: &DlvoParameters,
) -> ColloidResult<Energy> {
    let h = require_non_negative(separation.value(), "separation")?;
    let a = require_positive(parameters.particle_radius.value(), "particle radius")?;
    let eps_r = require_positive(parameters.relative_permittivity, "relative permittivity")?;
    let psi0 = require_finite(parameters.surface_potential.value(), "surface potential")?;
    let kappa = require_positive(
        parameters.inverse_debye_length.value(),
        "inverse Debye length",
    )?;
    let t = require_positive(parameters.temperature.value(), "temperature")?;
    let unit = BOLTZMANN * t / ELEMENTARY_CHARGE;
    let effective = 4.0 * unit * (0.25 * psi0 / unit).tanh();
    let eps = eps_r * VACUUM_PERMITTIVITY;
    Ok(Energy::new(
        2.0 * PI * eps * a * effective * effective * (1.0 + (-kappa * h).exp()).ln(),
    ))
}

/// DLVO pair potential `U(h) = U_A(h) + U_R(h)` for the given parameters.
///
/// Terms: PH-23-001
pub fn dlvo_potential(separation: Length, parameters: &DlvoParameters) -> ColloidResult<Energy> {
    let attraction = van_der_waals_energy(
        separation,
        parameters.particle_radius,
        parameters.hamaker_constant,
    )?;
    let repulsion = electrostatic_repulsion_energy(
        separation,
        parameters.particle_radius,
        parameters.relative_permittivity,
        parameters.surface_potential,
        parameters.inverse_debye_length,
        parameters.temperature,
    )?;
    Ok(Energy::new(attraction.value() + repulsion.value()))
}

/// Fuchs stability ratio
/// `W = 2a ∫_0^∞ [ exp(U(h)/(k_B T)) / (2a + h)² ] dh`.
///
/// Fuchs (1934); source text not checked (unverified). For `U = 0` the integral
/// is exactly 1. The integral is evaluated by composite Simpson's rule on
/// `[0, max_separation]` with `2^12` intervals plus the analytic tail
/// `2a exp(U(H)/k_B T) / (2a + H)` (accurate when `U` has decayed at `H`).
///
/// Terms: PH-23-002
pub fn stability_ratio_fuchs<F>(
    radius: Length,
    temperature: Temperature,
    max_separation: Length,
    potential: F,
) -> ColloidResult<Dimensionless>
where
    F: Fn(Length) -> ColloidResult<Energy>,
{
    const INTERVALS: usize = 4096;
    let a = require_positive(radius.value(), "particle radius")?;
    let t = require_positive(temperature.value(), "temperature")?;
    let max_h = require_positive(max_separation.value(), "maximum separation")?;
    let kt = BOLTZMANN * t;
    let integrand = |h: f64| -> ColloidResult<f64> {
        let energy = potential(Length::new(h))?.value();
        if energy.is_nan() {
            return Err(ColloidError::InvalidInput {
                quantity: "pair potential",
                reason: "evaluated to NaN",
            });
        }
        let exponent = energy / kt;
        if exponent > 700.0 {
            return Err(ColloidError::OutOfRange {
                quantity: "pair potential",
                range: "exp(U / k_B T) must not overflow (U / k_B T <= 700)",
            });
        }
        let weight = exponent.exp();
        Ok(2.0 * a * weight / ((2.0 * a + h) * (2.0 * a + h)))
    };

    let step = max_h / INTERVALS as f64;
    let f0 = integrand(0.0)?;
    let mut sum = f0;
    for i in 1..INTERVALS {
        let value = integrand(i as f64 * step)?;
        sum += if i % 2 == 0 { 2.0 * value } else { 4.0 * value };
    }
    let f_end = integrand(max_h)?;
    sum += f_end;
    let integral_part = sum * step / 3.0;

    // Tail assuming the potential is essentially flat at max_separation.
    let end_energy = potential(Length::new(max_h))?.value();
    let end_exponent = end_energy / kt;
    let tail = if end_exponent > 700.0 {
        return Err(ColloidError::OutOfRange {
            quantity: "pair potential",
            range: "exp(U / k_B T) must not overflow (U / k_B T <= 700)",
        });
    } else {
        2.0 * a * end_exponent.exp() / (2.0 * a + max_h)
    };
    Ok(Dimensionless::new(integral_part + tail))
}

/// Fuchs stability ratio with the DLVO potential in [`DlvoParameters`].
///
/// Terms: PH-23-002
pub fn stability_ratio_dlvo(
    parameters: &DlvoParameters,
    max_separation: Length,
) -> ColloidResult<Dimensionless> {
    stability_ratio_fuchs(
        parameters.particle_radius,
        parameters.temperature,
        max_separation,
        |h| dlvo_potential(h, parameters),
    )
}
