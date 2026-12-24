//! Oxide and rust films: growth laws, the Pilling–Bedworth volume balance, and the
//! stoichiometric mass balance of rust formation (PH-27-017, PH-11-012, PH-11-050).
//!
//! Growth laws (thickness `x`, time `t`):
//! - Parabolic (diffusion-limited, thick films; PH-11-012 applies to this law only):
//!   `x² = x_0² + k_p t`, so `dx/dt = k_p / (2 x)`. Source: Wagner's oxidation
//!   theory (1933), textbook form.
//! - Logarithmic (thin passive films, Cabrera–Mott type, PH-11-050):
//!   `dx/dt = A exp(−x / a)`, which integrates to `x(t) = a ln(1 + t / τ)` with
//!   `τ = a / A`. Source: Cabrera and Mott (1949, *Rep. Prog. Phys.*; edition and
//!   pages unverified).
//! - Pilling–Bedworth ratio (volume of oxide per volume of consumed metal). For iron
//!   the ratio is about 2 (value unverified; coverage of PH-27-017 marks it 要確認),
//!   so it is passed in as an argument and never defaulted here.
//!
//! Terms: PH-27-017, PH-11-012, PH-11-050

use echo_core::units::Dimensionless;

use super::constants::{MOLAR_MASS_FE, MOLAR_MASS_FE_OH2, MOLAR_MASS_H2O, MOLAR_MASS_O2};
use super::units::{ArealMass, Density, Diffusivity, Length, MolarMass, Time, Velocity};
use super::{AgeingError, AgeingResult, non_negative, positive};

/// Thickness of a parabolic oxide film, `x = sqrt(x_0² + k_p t)` (m).
///
/// Terms: PH-11-012, PH-27-017
///
/// # Errors
/// `InvalidInput` for a negative initial thickness, `k_p` or time.
pub fn parabolic_thickness(
    initial_thickness: Length,
    growth_constant: Diffusivity,
    duration: Time,
) -> AgeingResult<Length> {
    let x0 = non_negative(initial_thickness.value(), "initial thickness must be >= 0")?;
    let kp = non_negative(growth_constant.value(), "growth constant must be >= 0")?;
    let t = non_negative(duration.value(), "duration must be >= 0")?;
    Ok(Length::new((x0 * x0 + kp * t).sqrt()))
}

/// Growth rate of a parabolic oxide film, `dx/dt = k_p / (2 x)` (m s⁻¹).
///
/// Terms: PH-11-012
///
/// # Errors
/// `InvalidInput` if the thickness is not positive.
pub fn parabolic_growth_rate(
    thickness: Length,
    growth_constant: Diffusivity,
) -> AgeingResult<Velocity> {
    let x = positive(thickness.value(), "thickness must be > 0")?;
    let kp = non_negative(growth_constant.value(), "growth constant must be >= 0")?;
    Ok(Velocity::new(kp / (2.0 * x)))
}

/// Thickness of a logarithmic (Cabrera–Mott) film, `x(t) = a ln(1 + t / τ)` (m).
///
/// Terms: PH-11-050
///
/// # Errors
/// `InvalidInput` if `a` or `τ` is not positive or `t` is negative.
pub fn log_law_thickness(
    characteristic_thickness: Length,
    tau: Time,
    duration: Time,
) -> AgeingResult<Length> {
    let a = positive(
        characteristic_thickness.value(),
        "characteristic thickness must be > 0",
    )?;
    let tau = positive(tau.value(), "tau must be > 0")?;
    let t = non_negative(duration.value(), "duration must be >= 0")?;
    Ok(Length::new(a * (t / tau).ln_1p()))
}

/// Growth rate of a logarithmic film, `dx/dt = A exp(−x / a)` (m s⁻¹).
///
/// Terms: PH-11-050
///
/// # Errors
/// `InvalidInput` if `a` is not positive or `x` is negative.
pub fn log_law_growth_rate(
    thickness: Length,
    characteristic_thickness: Length,
    prefactor: Velocity,
) -> AgeingResult<Velocity> {
    let x = non_negative(thickness.value(), "thickness must be >= 0")?;
    let a = positive(
        characteristic_thickness.value(),
        "characteristic thickness must be > 0",
    )?;
    let big_a = positive(prefactor.value(), "prefactor must be > 0")?;
    Ok(Velocity::new(big_a * (-x / a).exp()))
}

/// Thickness of metal consumed for a given areal mass loss, `h = m / ρ` (m).
///
/// Terms: PH-27-017
///
/// # Errors
/// `InvalidInput` for a negative mass loss or a non-positive density.
pub fn consumed_metal_thickness(mass_loss: ArealMass, density: Density) -> AgeingResult<Length> {
    let m = non_negative(mass_loss.value(), "mass loss must be >= 0")?;
    let rho = positive(density.value(), "density must be > 0")?;
    Ok(Length::new(m / rho))
}

/// Oxide (rust) thickness formed in place from consumed metal, `x = PBR · h` (m).
///
/// This assumes the rust stays in place with no spalling, so the volume is conserved.
///
/// Terms: PH-27-017
///
/// # Errors
/// `InvalidInput` for a negative consumed thickness or a non-positive ratio.
pub fn pilling_bedworth_thickness(
    consumed_metal_thickness: Length,
    pilling_bedworth_ratio: Dimensionless,
) -> AgeingResult<Length> {
    let h = non_negative(
        consumed_metal_thickness.value(),
        "consumed thickness must be >= 0",
    )?;
    let pbr = positive(
        pilling_bedworth_ratio.value(),
        "Pilling–Bedworth ratio must be > 0",
    )?;
    Ok(Length::new(pbr * h))
}

/// Mass of the reaction products and reactants for the rust formation
/// 2 Fe + O₂ + 2 H₂O → 2 Fe(OH)₂, expressed per mole of iron.
///
/// Terms: PH-27-017, PH-11-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RustBalance {
    /// Molar mass of iron per mole of Fe, kg mol⁻¹ (the reactant).
    pub iron: MolarMass,
    /// Molar mass of O₂ taken up per mole of Fe (0.5 mol), kg mol⁻¹.
    pub oxygen: MolarMass,
    /// Molar mass of H₂O taken up per mole of Fe (1 mol), kg mol⁻¹.
    pub water: MolarMass,
    /// Molar mass of Fe(OH)₂ formed per mole of Fe, kg mol⁻¹.
    pub product: MolarMass,
}

/// Stoichiometric mass balance of the first rust step per mole of iron.
///
/// The reactants and products are computed from the atomic masses in `constants`.
/// The balance holds within the rounding of those masses.
///
/// Terms: PH-27-017
#[must_use]
pub fn rust_mass_balance() -> RustBalance {
    RustBalance {
        iron: MolarMass::new(MOLAR_MASS_FE.value()),
        oxygen: MolarMass::new(0.5 * MOLAR_MASS_O2.value()),
        water: MolarMass::new(MOLAR_MASS_H2O.value()),
        product: MolarMass::new(MOLAR_MASS_FE_OH2.value()),
    }
}

/// Error for a rust balance that is not conserved within `tolerance` (relative).
///
/// Terms: PH-27-017
///
/// # Errors
/// `OutsideValidity` if the reactant and product masses differ by more than `tolerance`.
pub fn check_rust_balance(balance: &RustBalance, tolerance: f64) -> AgeingResult<()> {
    let reactants = balance.iron.value() + balance.oxygen.value() + balance.water.value();
    let products = balance.product.value();
    if ((reactants - products) / products).abs() <= tolerance {
        Ok(())
    } else {
        Err(AgeingError::OutsideValidity(
            "rust mass balance is not conserved",
        ))
    }
}
