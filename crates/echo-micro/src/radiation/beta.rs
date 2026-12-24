//! Beta decay allowed spectrum and Cherenkov threshold (PH-02-025).
//!
//! Allowed beta-minus shape (Fermi function included):
//! `dN/dE ∝ p E_tot (Q - E)² F(Z, E)` with `p c = sqrt(E_tot² - (m_e c²)²)`
//! and `F = 2πη / (1 - exp(-2πη))`, `η = α Z E_tot / (p c)`.
//!
//! Terms: PH-02-025

use echo_core::units::Energy;

use crate::radiation::{
    ELECTRON_MASS, ELEMENTARY_CHARGE, FINE_STRUCTURE, SPEED_OF_LIGHT, classical_electron_radius,
};

/// Electron rest energy `m_e c²` (J).
///
/// Terms: PH-02-025, PH-02-049, PH-02-051
pub fn electron_rest_energy() -> f64 {
    ELECTRON_MASS.value() * SPEED_OF_LIGHT.value() * SPEED_OF_LIGHT.value()
}

/// Point-nucleus Fermi function `F(Z, E_tot)` for beta-minus electrons.
///
/// Terms: PH-02-025
pub fn fermi_function(z_daughter: f64, total_energy_j: f64, pc_j: f64) -> f64 {
    if pc_j <= 0.0 {
        return 0.0;
    }
    let eta = FINE_STRUCTURE * z_daughter * total_energy_j / pc_j;
    let x = 2.0 * std::f64::consts::PI * eta;
    if x.abs() < 1e-8 {
        1.0
    } else {
        x / (1.0 - (-x).exp())
    }
}

/// Unnormalised allowed beta-minus spectrum `dN/dE` at kinetic energy (J^-1 scale).
///
/// Returns zero outside `0..=Q`.
///
/// Terms: PH-02-025
pub fn beta_spectrum_density(q: Energy, kinetic: Energy, z_daughter: f64) -> f64 {
    let t = kinetic.value();
    let qv = q.value();
    if !(t >= 0.0 && t <= qv) {
        return 0.0;
    }
    let mc2 = electron_rest_energy();
    let etot = t + mc2;
    let pc = (etot * etot - mc2 * mc2).max(0.0).sqrt();
    // pc * F(Z, E) stays finite as pc -> 0: F ~ 2πη, so pc F -> 2π α Z E_tot.
    let pc_f = if pc <= 1e-30 * etot {
        2.0 * std::f64::consts::PI * FINE_STRUCTURE * z_daughter * etot
    } else {
        pc * fermi_function(z_daughter, etot, pc)
    };
    pc_f * etot * (qv - t).powi(2)
}

/// Simpson integral of `f` on `[a, b]` with `steps` intervals (even, >= 2).
///
/// Terms: PH-02-025
fn simpson(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, steps: usize) -> f64 {
    let n = if steps < 2 { 2 } else { steps + (steps % 2) };
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(a + i as f64 * h);
    }
    sum * h / 3.0
}

/// Normalisation integral `∫_0^Q dN/dE dE` of the unnormalised spectrum.
///
/// Terms: PH-02-025
pub fn beta_spectrum_norm(q: Energy, z_daughter: f64, steps: usize) -> f64 {
    simpson(
        |e| beta_spectrum_density(q, Energy::new(e), z_daughter),
        0.0,
        q.value(),
        steps,
    )
}

/// Normalised spectrum density (J^-1).
///
/// Terms: PH-02-025
pub fn beta_spectrum_normalized(q: Energy, kinetic: Energy, z_daughter: f64, steps: usize) -> f64 {
    let norm = beta_spectrum_norm(q, z_daughter, steps);
    if norm > 0.0 {
        beta_spectrum_density(q, kinetic, z_daughter) / norm
    } else {
        0.0
    }
}

/// Mean beta kinetic energy `∫ E dN / ∫ dN` by Simpson quadrature.
///
/// Terms: PH-02-025
pub fn mean_beta_energy(q: Energy, z_daughter: f64, steps: usize) -> Energy {
    let norm = beta_spectrum_norm(q, z_daughter, steps);
    if norm <= 0.0 {
        return Energy::new(0.0);
    }
    let first = simpson(
        |e| e * beta_spectrum_density(q, Energy::new(e), z_daughter),
        0.0,
        q.value(),
        steps,
    );
    Energy::new(first / norm)
}

/// Cherenkov threshold kinetic energy `m_e c² (γ - 1)` with `β = 1/n`.
///
/// Fails for `n <= 1` because no charged particle exceeds the vacuum light speed.
///
/// Terms: PH-02-025
pub fn cherenkov_threshold_kinetic_energy(index: f64) -> Result<Energy, &'static str> {
    if !(index > 1.0 && index.is_finite()) {
        return Err("refractive index must be finite and greater than 1");
    }
    let beta = 1.0 / index;
    let gamma = 1.0 / (1.0 - beta * beta).sqrt();
    Ok(Energy::new((gamma - 1.0) * electron_rest_energy()))
}

/// Electron speed `β = pc / E_tot` from kinetic energy (J).
///
/// Terms: PH-02-025
pub fn speed_over_c(kinetic: Energy) -> f64 {
    let mc2 = electron_rest_energy();
    let etot = kinetic.value() + mc2;
    let pc = (etot * etot - mc2 * mc2).max(0.0).sqrt();
    if etot > 0.0 { pc / etot } else { 0.0 }
}

/// Conversion from MeV to joules using the SI exact elementary charge.
///
/// Terms: PH-02-025
pub fn mev_to_j(mev: f64) -> f64 {
    mev * 1.0e6 * ELEMENTARY_CHARGE
}

/// Conversion from joules to MeV.
///
/// Terms: PH-02-025
pub fn j_to_mev(j: f64) -> f64 {
    j / (1.0e6 * ELEMENTARY_CHARGE)
}

/// Classical electron radius helper re-exported for spectrum tests (m).
///
/// Terms: PH-02-025, PH-02-049
pub fn electron_radius() -> f64 {
    classical_electron_radius()
}
