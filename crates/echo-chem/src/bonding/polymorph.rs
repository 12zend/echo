//! Crystallisation polymorphism and classical nucleation theory (CNT).
//!
//! Free-energy difference between polymorphs: `ΔG(T) = ΔH − T ΔS`.
//! A spherical nucleus of radius `r` has
//! `ΔG(r) = 4π r² γ − (4/3) π r³ (k_B T ln S)/v`,
//! where `γ` is the interface energy, `v` the molecular volume and `S > 1` the
//! supersaturation ratio. Its maximum is at
//! `r* = 2 γ v / (k_B T ln S)`, with barrier
//! `ΔG* = 16 π γ³ v² / (3 (k_B T ln S)²)`.
//! The nucleation rate is `J = J₀ exp(−ΔG*/(k_B T))` (Volmer–Weber / Becker–Döring;
//! unverified text).
//!
//! Terms: PH-11-057

use super::{
    AVOGADRO, BOLTZMANN, BondingResult, MolarConcentration, MolarEnergy, MolarEntropy,
    SurfaceTension, positive,
};
use echo_core::units::{Dimensionless, Energy, Length, Temperature, Time, Volume};

/// Free-energy difference `ΔG = ΔH − T ΔS` of polymorph B relative to A, J mol⁻¹.
///
/// # Errors
///
/// Returns an error for a non-positive/non-finite temperature or non-finite inputs.
///
/// Terms: PH-11-057
pub fn free_energy_difference(
    delta_h: MolarEnergy,
    delta_s: MolarEntropy,
    temperature: Temperature,
) -> BondingResult<MolarEnergy> {
    let dh = super::finite(delta_h.value(), "delta_h must be finite")?;
    let ds = super::finite(delta_s.value(), "delta_s must be finite")?;
    let t = positive(temperature.value(), "temperature must be positive")?;
    Ok(MolarEnergy::new(dh - t * ds))
}

/// Equilibrium polymorph transition temperature `T* = ΔH / ΔS`, K.
///
/// # Errors
///
/// Returns an error when `ΔS` is zero or the ratio is not positive and finite.
///
/// Terms: PH-11-057
pub fn transition_temperature(
    delta_h: MolarEnergy,
    delta_s: MolarEntropy,
) -> BondingResult<Temperature> {
    let dh = super::finite(delta_h.value(), "delta_h must be finite")?;
    let ds = super::finite(delta_s.value(), "delta_s must be finite")?;
    if ds == 0.0 {
        return Err(super::BondingError::InvalidInput(
            "delta_s must not be zero",
        ));
    }
    let t = dh / ds;
    Ok(Temperature::new(positive(
        t,
        "transition temperature must be positive",
    )?))
}

fn supersaturation_log(supersaturation: Dimensionless) -> BondingResult<f64> {
    let s = supersaturation.value();
    if !(s.is_finite() && s > 1.0) {
        return Err(super::BondingError::InvalidInput(
            "supersaturation ratio must be finite and greater than 1",
        ));
    }
    Ok(s.ln())
}

/// Critical nucleus radius `r* = 2 γ v / (k_B T ln S)`, m.
///
/// # Errors
///
/// Returns an error for non-positive `γ`, `v`, `T` or `S <= 1` / non-finite inputs.
///
/// Terms: PH-11-057
pub fn critical_radius(
    gamma: SurfaceTension,
    molecular_volume: Volume,
    temperature: Temperature,
    supersaturation: Dimensionless,
) -> BondingResult<Length> {
    let g = positive(gamma.value(), "interface energy must be positive")?;
    let v = positive(
        molecular_volume.value(),
        "molecular volume must be positive",
    )?;
    let t = positive(temperature.value(), "temperature must be positive")?;
    let ln_s = supersaturation_log(supersaturation)?;
    Ok(Length::new(2.0 * g * v / (BOLTZMANN * t * ln_s)))
}

/// Nucleation barrier `ΔG*`, J per nucleus.
///
/// # Errors
///
/// Returns an error for invalid inputs (see [`critical_radius`]).
///
/// Terms: PH-11-057
pub fn nucleation_barrier(
    gamma: SurfaceTension,
    molecular_volume: Volume,
    temperature: Temperature,
    supersaturation: Dimensionless,
) -> BondingResult<Energy> {
    let g = positive(gamma.value(), "interface energy must be positive")?;
    let v = positive(
        molecular_volume.value(),
        "molecular volume must be positive",
    )?;
    let t = positive(temperature.value(), "temperature must be positive")?;
    let ln_s = supersaturation_log(supersaturation)?;
    let kt = BOLTZMANN * t;
    let barrier = 16.0 * std::f64::consts::PI * g.powi(3) * v * v / (3.0 * (kt * ln_s).powi(2));
    Ok(Energy::new(barrier))
}

/// Free energy `ΔG(r)` of a spherical nucleus of radius `r`, J per nucleus.
///
/// # Errors
///
/// Returns an error for invalid inputs or a negative/non-finite radius.
///
/// Terms: PH-11-057
pub fn nucleus_free_energy(
    gamma: SurfaceTension,
    molecular_volume: Volume,
    temperature: Temperature,
    supersaturation: Dimensionless,
    radius: Length,
) -> BondingResult<Energy> {
    let g = positive(gamma.value(), "interface energy must be positive")?;
    let v = positive(
        molecular_volume.value(),
        "molecular volume must be positive",
    )?;
    let t = positive(temperature.value(), "temperature must be positive")?;
    let r = super::non_negative(radius.value(), "radius must be non-negative")?;
    let ln_s = supersaturation_log(supersaturation)?;
    let driving = BOLTZMANN * t * ln_s / v;
    let pi = std::f64::consts::PI;
    Ok(Energy::new(
        4.0 * pi * r * r * g - (4.0 / 3.0) * pi * r * r * r * driving,
    ))
}

/// Steady-state nucleation rate `J = J₀ exp(−ΔG*/(k_B T))` in m⁻³ s⁻¹.
///
/// # Errors
///
/// Returns an error for invalid inputs or a non-positive/non-finite `j0`.
///
/// Terms: PH-11-057
pub fn nucleation_rate(
    gamma: SurfaceTension,
    molecular_volume: Volume,
    temperature: Temperature,
    supersaturation: Dimensionless,
    j0: f64,
) -> BondingResult<f64> {
    let prefactor = positive(j0, "nucleation prefactor must be positive")?;
    let barrier = nucleation_barrier(gamma, molecular_volume, temperature, supersaturation)?;
    let kt = BOLTZMANN * positive(temperature.value(), "temperature must be positive")?;
    Ok(prefactor * (-barrier.value() / kt).exp())
}

/// Crossed-polariser transmission `sin²(π Δn d / λ)` for a birefringent plate at 45°.
///
/// # Errors
///
/// Returns an error for non-positive thickness or wavelength, or non-finite inputs.
///
/// Terms: PH-11-057
pub fn crossed_polariser_transmission(
    delta_n: Dimensionless,
    thickness: Length,
    wavelength: Length,
) -> BondingResult<f64> {
    let dn = super::finite(delta_n.value(), "birefringence must be finite")?;
    let d = positive(thickness.value(), "thickness must be positive")?;
    let lambda = positive(wavelength.value(), "wavelength must be positive")?;
    let x = std::f64::consts::PI * dn * d / lambda;
    let s = x.sin();
    Ok(s * s)
}

/// Moles of formula units in a spherical crystal of radius `radius`, mol.
///
/// # Errors
///
/// Returns an error for a negative/non-finite radius or non-positive/non-finite volume.
///
/// Terms: PH-11-057
pub fn crystal_moles(radius: Length, molecular_volume: Volume) -> BondingResult<f64> {
    let r = super::non_negative(radius.value(), "radius must be non-negative")?;
    let v = positive(
        molecular_volume.value(),
        "molecular volume must be positive",
    )?;
    let count = (4.0 / 3.0) * std::f64::consts::PI * r * r * r / v;
    Ok(count / AVOGADRO)
}

/// One state of the closed-vessel crystal growth model.
///
/// Terms: PH-11-057
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrowthState {
    /// Elapsed time, s.
    pub time: Time,
    /// Crystal radius, m.
    pub radius: Length,
    /// Solute concentration in the solution, mol m⁻³.
    pub concentration: MolarConcentration,
}

/// Closed-vessel diffusion-free growth `dR/dt = k_g (c − c_sat)` with mass conservation.
///
/// The solute consumed is `(c₀ − c) V_sol`; it equals the crystal's `crystal_moles`.
/// Returns one state every `steps` intervals of `dt` (including t = 0).
///
/// # Errors
///
/// Returns an error for non-positive/non-finite physical inputs or when concentrations
/// become negative.
///
/// Terms: PH-11-057
#[allow(clippy::too_many_arguments)]
pub fn grow_crystal(
    initial_concentration: MolarConcentration,
    saturation_concentration: MolarConcentration,
    solution_volume: Volume,
    initial_radius: Length,
    molecular_volume: Volume,
    rate_constant: f64,
    steps: usize,
    dt: Time,
) -> BondingResult<Vec<GrowthState>> {
    let c0 = positive(
        initial_concentration.value(),
        "initial concentration must be positive",
    )?;
    let cs = positive(
        saturation_concentration.value(),
        "saturation concentration must be positive",
    )?;
    if c0 <= cs {
        return Err(super::BondingError::InvalidInput(
            "initial concentration must exceed saturation",
        ));
    }
    let vs = positive(solution_volume.value(), "solution volume must be positive")?;
    let r0 = super::non_negative(
        initial_radius.value(),
        "initial radius must be non-negative",
    )?;
    let vm = positive(
        molecular_volume.value(),
        "molecular volume must be positive",
    )?;
    let kg = super::finite(rate_constant, "rate constant must be finite")?;
    let dt_s = positive(dt.value(), "time step must be positive")?;
    if steps == 0 {
        return Err(super::BondingError::InvalidInput(
            "steps must be at least 1",
        ));
    }
    let vr = (4.0 / 3.0) * std::f64::consts::PI;
    let factor = vr / (vm * AVOGADRO);
    let crystal_moles = |radius: f64| factor * radius * radius * radius;
    let concentration_at = |radius: f64| c0 - crystal_moles(radius) / vs;
    let mut out = Vec::with_capacity(steps + 1);
    let (mut t, mut r) = (0.0, r0);
    out.push(GrowthState {
        time: Time::new(t),
        radius: Length::new(r),
        concentration: MolarConcentration::new(concentration_at(r)),
    });
    for _ in 0..steps {
        // Heun step on dR/dt = kg (c(R) - c_sat); c follows from mass conservation.
        let k1 = kg * (concentration_at(r) - cs);
        let r_pred = r + dt_s * k1;
        if !(r_pred.is_finite() && r_pred >= 0.0) {
            return Err(super::BondingError::InvalidInput(
                "growth integration left the physical range",
            ));
        }
        let k2 = kg * (concentration_at(r_pred) - cs);
        r += 0.5 * dt_s * (k1 + k2);
        t += dt_s;
        let c = concentration_at(r);
        if r < 0.0 || c <= 0.0 || !r.is_finite() || !c.is_finite() {
            return Err(super::BondingError::InvalidInput(
                "growth integration left the physical range",
            ));
        }
        out.push(GrowthState {
            time: Time::new(t),
            radius: Length::new(r),
            concentration: MolarConcentration::new(c),
        });
    }
    Ok(out)
}
