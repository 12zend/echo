//! Hydrogen molecule ion (H2⁺) LCAO molecular orbital and Hückel ring model.
//!
//! H2⁺ in the minimal basis of two hydrogenic 1s orbitals (energies in atomic units,
//! `a₀` and `E_h`):
//! - overlap `S(R) = e⁻ᴿ (1 + R + R²/3)`;
//! - Coulomb integral `J(R) = 1/R − e⁻²ᴿ (1 + 1/R)`;
//! - exchange integral `K(R) = e⁻ᴿ (1 + R)`;
//! - electronic levels `E± = E_1s − (J ± K)/(1 ± S)`, `E_1s = −1/2`,
//!   total energies add nuclear repulsion `1/R`.
//!
//! LCAO derivation standard; hydrogenic integrals textbook; unverified text.
//!
//! Hückel ring of `n` identical atoms with resonance magnitude `β` (positive):
//! levels relative to the Coulomb integral are `−2 β cos(2π k / n)`.
//!
//! Terms: PH-11-001, PH-11-002

use std::f64::consts::TAU;

use echo_core::units::{Dimensionless, Energy, Length};

use super::{BondingError, BondingResult, positive};

/// Bohr radius `a₀`, m (CODATA 2018; unverified text).
///
/// Terms: PH-11-002
pub const BOHR_RADIUS: f64 = 5.291_772_109_03e-11;

/// Hartree energy `E_h`, J (CODATA 2018; unverified text).
///
/// Terms: PH-11-002
pub const HARTREE_ENERGY: f64 = 4.359_744_722_207_1e-18;

/// Hydrogenic 1s–1s overlap integral `S(R)` (dimensionless).
///
/// # Errors
///
/// Returns an error for a non-positive separation or one below 0.05 a₀.
///
/// Terms: PH-11-002
pub fn hydrogen_1s_overlap(separation: Length) -> BondingResult<Dimensionless> {
    let rho = atomic_distance(separation)?;
    let e = (-rho).exp();
    Ok(Dimensionless::new(e * (1.0 + rho + rho * rho / 3.0)))
}

fn atomic_distance(separation: Length) -> BondingResult<f64> {
    let r = positive(separation.value(), "separation must be positive")?;
    let rho = r / BOHR_RADIUS;
    if !(0.05..=1.0e6).contains(&rho) {
        return Err(BondingError::InvalidInput(
            "H2+ LCAO separation is outside the model range (0.05 a0 to 1e6 a0)",
        ));
    }
    Ok(rho)
}

/// Total (bonding/gerade, antibonding/ungerade) energies of H2⁺, J per molecule.
///
/// Both include the nuclear repulsion `1/R`.
///
/// # Errors
///
/// Returns an error for a separation outside the model range.
///
/// Terms: PH-11-001, PH-11-002
pub fn h2_plus_energies(separation: Length) -> BondingResult<(Energy, Energy)> {
    let rho = atomic_distance(separation)?;
    let e1 = (-rho).exp();
    let e2 = (-2.0 * rho).exp();
    let s = e1 * (1.0 + rho + rho * rho / 3.0);
    let j = 1.0 / rho - e2 * (1.0 + 1.0 / rho);
    let k = e1 * (1.0 + rho);
    let e1s = -0.5;
    let repulsion = 1.0 / rho;
    let bonding = e1s - (j + k) / (1.0 + s) + repulsion;
    let antibonding = e1s - (j - k) / (1.0 - s) + repulsion;
    Ok((
        Energy::new(bonding * HARTREE_ENERGY),
        Energy::new(antibonding * HARTREE_ENERGY),
    ))
}

/// Probability density of a hydrogen 1s orbital (per m³) at radius `r`.
///
/// `|φ(r)|² = exp(−2r/a₀) / (π a₀³)`.
///
/// # Errors
///
/// Returns an error for a negative or non-finite radius.
///
/// Terms: PH-11-002
pub fn hydrogen_1s_density(radius: Length) -> BondingResult<f64> {
    let r = super::non_negative(radius.value(), "radius must be non-negative")?;
    let a0 = BOHR_RADIUS;
    Ok((-2.0 * r / a0).exp() / (std::f64::consts::PI * a0 * a0 * a0))
}

/// Bonding molecular-orbital electron density of H2⁺ at a point, m⁻³.
///
/// The nuclei are on the z axis at `z = ±R/2`; the point is `(x, y, z)`. The orbital is
/// `(φ_A + φ_B)/sqrt(2(1 + S))`.
///
/// # Errors
///
/// Returns an error for an invalid separation or non-finite coordinates.
///
/// Terms: PH-11-001, PH-11-002
pub fn h2_plus_bonding_density(
    separation: Length,
    x: Length,
    y: Length,
    z: Length,
) -> BondingResult<f64> {
    let s = hydrogen_1s_overlap(separation)?.value();
    let half = 0.5 * separation.value();
    let (x, y, z) = (
        super::finite(x.value(), "x must be finite")?,
        super::finite(y.value(), "y must be finite")?,
        super::finite(z.value(), "z must be finite")?,
    );
    let r_a = (x * x + y * y + (z + half) * (z + half)).sqrt();
    let r_b = (x * x + y * y + (z - half) * (z - half)).sqrt();
    let phi_a = hydrogen_1s_density(Length::new(r_a))?.sqrt();
    let phi_b = hydrogen_1s_density(Length::new(r_b))?.sqrt();
    Ok((phi_a + phi_b).powi(2) / (2.0 * (1.0 + s)))
}

/// Hückel energy levels of an `n`-membered ring, J per molecule.
///
/// Levels relative to the Coulomb integral α are `−2 β cos(2π k / n)` for `k = 0..n`,
/// where `β` is the resonance magnitude (positive). Returned in ascending order.
///
/// # Errors
///
/// Returns an error for `n = 0` or a non-positive/non-finite resonance.
///
/// Terms: PH-11-001, PH-11-002
pub fn huckel_ring_levels(n: usize, resonance: Energy) -> BondingResult<Vec<Energy>> {
    if n == 0 {
        return Err(BondingError::InvalidInput("ring size must be at least 1"));
    }
    let beta = positive(resonance.value(), "resonance must be positive")?;
    let mut levels: Vec<Energy> = (0..n)
        .map(|k| {
            let angle = TAU * k as f64 / n as f64;
            Energy::new(-2.0 * beta * angle.cos())
        })
        .collect();
    levels.sort_by(|a, b| a.value().total_cmp(&b.value()));
    Ok(levels)
}

/// Total Hückel π energy of `electrons` in an `n`-membered ring, J per molecule.
///
/// Fills the lowest levels with two electrons each (aufbau). For benzene (`n = 6`) with six
/// π electrons this gives `−8 β`.
///
/// # Errors
///
/// Returns an error for an invalid ring, an odd/too large electron count, or bad resonance.
///
/// Terms: PH-11-001, PH-11-002
pub fn huckel_total_pi_energy(
    n: usize,
    electrons: usize,
    resonance: Energy,
) -> BondingResult<Energy> {
    if electrons == 0 || electrons > 2 * n || electrons % 2 != 0 {
        return Err(BondingError::InvalidInput(
            "electron count must be positive, even and at most 2n",
        ));
    }
    let levels = huckel_ring_levels(n, resonance)?;
    let filled = electrons / 2;
    let total = levels.iter().take(filled).map(|e| 2.0 * e.value()).sum();
    Ok(Energy::new(total))
}
