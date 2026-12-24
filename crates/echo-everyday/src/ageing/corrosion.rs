//! Aqueous corrosion of iron: Faraday mass loss, the oxygen diffusion limit, and the
//! mixed potential of an anodic and a cathodic Tafel branch (PH-27-017, PH-11-028,
//! PH-11-051).
//!
//! Sign convention: the corrosion current density `i` (A m⁻²) is positive for the
//! anodic dissolution (oxidation) of the metal. Cathodic branches are given by their
//! exchange current density and Tafel slope, and the mixed potential is found where
//! the anodic and cathodic currents balance.
//!
//! Models:
//! - Faraday: `m = i t M / (z F)` per unit area, for a metal of molar mass `M`
//!   dissolving with `z` electrons per atom (Fe → Fe²⁺ + 2e⁻, so `z = 2`).
//!   Source: Faraday's law, textbook standard form.
//! - Oxygen reduction limited by diffusion through a liquid film of thickness `δ`
//!   (O₂ + 2H₂O + 4e⁻ → 4OH⁻, so `z = 4`): `i_lim = z F D C / δ` from Fick's first
//!   law with a linear profile across the film. Source: textbook standard form.
//! - Tafel branches: `i_a = i_0a 10^{(E − E_a)/b_a}` (anodic) and
//!   `i_c = i_0c 10^{−(E − E_c)/b_c}` (cathodic, magnitude). With a diffusion limit,
//!   the cathodic branch is `1/i_c = 1/i_kin + 1/i_lim`. Source: Tafel law and
//!   mixed-potential theory (Wagner and Traud 1938; Jones, *Principles and
//!   Prevention of Corrosion*, 2nd ed., 1996; edition and pages unverified).
//!
//! Validity: uniform corrosion of a single metal in a thin electrolyte film, with no
//! ohmic drop and no passivation. Pitting and crevice corrosion are not modelled.
//!
//! Terms: PH-27-017, PH-11-028, PH-11-051

use super::constants::FARADAY;
use super::units::{
    ArealMass, Concentration, CurrentDensity, Density, Diffusivity, Length, MolarMass, Time,
    Velocity, Voltage,
};
use super::{AgeingError, AgeingResult, non_negative, positive};

/// Electrons transferred per O₂ molecule in neutral oxygen reduction, O₂ + 2H₂O + 4e⁻ → 4OH⁻.
///
/// Terms: PH-11-028
pub const OXYGEN_ELECTRONS: u32 = 4;

/// One Tafel branch (anodic or cathodic) of a mixed-potential problem.
///
/// Terms: PH-11-051
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TafelBranch {
    /// Exchange current density `i_0` of the branch, A m⁻² (must be > 0).
    pub exchange_current_density: CurrentDensity,
    /// Equilibrium (reversible) potential of the branch, V.
    pub equilibrium_potential: Voltage,
    /// Tafel slope `b` in V per decade of current (must be > 0).
    pub tafel_slope: Voltage,
}

/// Result of a mixed-potential calculation.
///
/// Terms: PH-11-051
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixedPotential {
    /// Corrosion potential `E_corr`, V.
    pub potential: Voltage,
    /// Corrosion current density `i_corr` (anodic = cathodic magnitude), A m⁻².
    pub corrosion_current_density: CurrentDensity,
}

/// Mass of metal dissolved per unit area, `m = i t M / (z F)` (kg m⁻²).
///
/// Terms: PH-27-017, PH-11-028
///
/// # Errors
/// `InvalidInput` if `i` is negative, `t` is negative, `M` is not positive, or `z` is 0.
pub fn mass_loss_per_area(
    current_density: CurrentDensity,
    duration: Time,
    molar_mass: MolarMass,
    electrons: u32,
) -> AgeingResult<ArealMass> {
    let i = non_negative(current_density.value(), "current density must be >= 0")?;
    let t = non_negative(duration.value(), "duration must be >= 0")?;
    let m = positive(molar_mass.value(), "molar mass must be > 0")?;
    let z = electrons_check(electrons)?;
    Ok(ArealMass::new(i * t * m / (f64::from(z) * FARADAY.value())))
}

/// Thickness loss rate of the metal, `v = i M / (z F ρ)` (m s⁻¹).
///
/// Terms: PH-27-017, PH-11-028
///
/// # Errors
/// `InvalidInput` for a negative current density or non-positive density, molar mass or
/// electron count of 0.
pub fn thickness_loss_rate(
    current_density: CurrentDensity,
    molar_mass: MolarMass,
    electrons: u32,
    density: Density,
) -> AgeingResult<Velocity> {
    let i = non_negative(current_density.value(), "current density must be >= 0")?;
    let m = positive(molar_mass.value(), "molar mass must be > 0")?;
    let rho = positive(density.value(), "density must be > 0")?;
    let z = electrons_check(electrons)?;
    Ok(Velocity::new(
        i * m / (f64::from(z) * FARADAY.value() * rho),
    ))
}

/// Diffusion-limited cathodic current density of oxygen, `i_lim = 4 F D C / δ` (A m⁻²).
///
/// Terms: PH-11-028
///
/// # Errors
/// `InvalidInput` for a non-positive diffusivity, concentration or film thickness.
pub fn oxygen_limiting_current_density(
    diffusivity: Diffusivity,
    oxygen_concentration: Concentration,
    film_thickness: Length,
) -> AgeingResult<CurrentDensity> {
    let d = positive(diffusivity.value(), "diffusivity must be > 0")?;
    let c = positive(oxygen_concentration.value(), "concentration must be > 0")?;
    let delta = positive(film_thickness.value(), "film thickness must be > 0")?;
    Ok(CurrentDensity::new(
        f64::from(OXYGEN_ELECTRONS) * FARADAY.value() * d * c / delta,
    ))
}

/// Closed-form mixed potential of two Tafel branches with no diffusion limit.
///
/// Solving `i_a(E) = i_c(E)` on the logarithms gives
/// `E_corr = [log₁₀(i_0c / i_0a) + E_a / b_a + E_c / b_c] / (1 / b_a + 1 / b_c)`.
///
/// Terms: PH-11-051
///
/// # Errors
/// `InvalidInput` if an exchange current density or Tafel slope is not positive.
pub fn mixed_potential_tafel(
    anodic: &TafelBranch,
    cathodic: &TafelBranch,
) -> AgeingResult<MixedPotential> {
    check_branch(anodic)?;
    check_branch(cathodic)?;
    let ba = anodic.tafel_slope.value();
    let bc = cathodic.tafel_slope.value();
    let ea = anodic.equilibrium_potential.value();
    let ec = cathodic.equilibrium_potential.value();
    let i0a = anodic.exchange_current_density.value();
    let i0c = cathodic.exchange_current_density.value();
    let e = ((i0c / i0a).log10() + ea / ba + ec / bc) / (1.0 / ba + 1.0 / bc);
    let i = anodic_current(anodic, e);
    Ok(MixedPotential {
        potential: Voltage::new(e),
        corrosion_current_density: CurrentDensity::new(i),
    })
}

/// Mixed potential of an anodic branch and a cathodic branch that is also limited by
/// oxygen diffusion with the limiting current density `limit`.
///
/// The cathodic current is `1/i_c = 1/i_kin + 1/i_lim`. Since the anodic current rises
/// and the cathodic current falls with potential, the root is unique and is found by
/// bisection, which converges to the machine precision of the potential.
///
/// Terms: PH-11-028, PH-11-051
///
/// # Errors
/// `InvalidInput` for invalid branches or a non-positive limit. `OutsideValidity` if no
/// sign change is found within the search window.
pub fn mixed_potential_oxygen_limited(
    anodic: &TafelBranch,
    cathodic: &TafelBranch,
    limit: CurrentDensity,
) -> AgeingResult<MixedPotential> {
    check_branch(anodic)?;
    check_branch(cathodic)?;
    let lim = positive(limit.value(), "limiting current density must be > 0")?;
    let f = |e: f64| anodic_current(anodic, e) - cathodic_current(cathodic, Some(lim), e);

    let mut lo = anodic
        .equilibrium_potential
        .value()
        .min(cathodic.equilibrium_potential.value())
        - 1.0;
    let mut hi = anodic
        .equilibrium_potential
        .value()
        .max(cathodic.equilibrium_potential.value())
        + 1.0;
    let mut expansions = 0;
    while !(f(lo) < 0.0 && f(hi) > 0.0) {
        if expansions >= 60 {
            return Err(AgeingError::OutsideValidity(
                "no sign change of the balance found",
            ));
        }
        lo -= 2.0_f64.powi(expansions);
        hi += 2.0_f64.powi(expansions);
        expansions += 1;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let e = 0.5 * (lo + hi);
    Ok(MixedPotential {
        potential: Voltage::new(e),
        corrosion_current_density: CurrentDensity::new(anodic_current(anodic, e)),
    })
}

/// Anodic Tafel current density at potential `e` (V), A m⁻².
fn anodic_current(branch: &TafelBranch, e: f64) -> f64 {
    branch.exchange_current_density.value()
        * 10f64.powf((e - branch.equilibrium_potential.value()) / branch.tafel_slope.value())
}

/// Cathodic current magnitude at potential `e` (V), A m⁻², optionally diffusion-limited.
fn cathodic_current(branch: &TafelBranch, limit: Option<f64>, e: f64) -> f64 {
    let kinetic = branch.exchange_current_density.value()
        * 10f64.powf(-(e - branch.equilibrium_potential.value()) / branch.tafel_slope.value());
    match limit {
        None => kinetic,
        Some(lim) => 1.0 / (1.0 / kinetic + 1.0 / lim),
    }
}

fn check_branch(branch: &TafelBranch) -> AgeingResult<()> {
    positive(
        branch.exchange_current_density.value(),
        "exchange current density must be > 0",
    )?;
    positive(branch.tafel_slope.value(), "Tafel slope must be > 0")?;
    if !branch.equilibrium_potential.value().is_finite() {
        return Err(AgeingError::InvalidInput(
            "equilibrium potential must be finite",
        ));
    }
    Ok(())
}

fn electrons_check(z: u32) -> AgeingResult<u32> {
    if z == 0 {
        Err(AgeingError::InvalidInput("electron count must be >= 1"))
    } else {
        Ok(z)
    }
}
