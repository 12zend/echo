//! Ionization equilibrium (Saha) and the time evolution of ionization and recombination.
//!
//! Saha (1920) for one ionization step `k -> k+1`:
//! `n_{k+1} n_e / n_k = (2 pi m_e k_B T / h^2)^{3/2} * (2 g_{k+1} / g_k) * exp(-U_k / k_B T)`.
//! The weight `2 g_{k+1} / g_k` is passed in by the caller (for hydrogen, `1`).
//! Reference: Lieberman & Lichtenberg, *Principles of Plasma Discharges and
//! Materials Processing*, 2nd ed., Wiley, 2005 (chapter and page unverified).
//!
//! Rate equations (electron impact ionization `S(T_e)`, radiative recombination
//! `alpha(T_e)`, three-body recombination `beta(T_e)`):
//! `d n_e / dt = S n_e n_0 - alpha n_e n_i - beta n_e^2 n_i`, with `d n_i / dt = d n_e / dt`
//! and `d n_0 / dt = -d n_e / dt`. Detailed balance gives `beta = S / K(T)` with
//! `K(T) = n_e n_i / n_0` from Saha, so the equilibrium of the rate equations is the Saha state.
//!
//! Terms: PH-21-001, PH-21-002

use echo_core::units::{Dim, Energy, Quantity, Temperature, Time};
use typenum::consts::{N1, P3, P6, Z0};

use super::NumberDensity;
use super::constants::{BOLTZMANN, ELECTRON_MASS, PLANCK};

/// Rate coefficient of two-body processes, `L^3 T^-1` (m^3 s^-1).
///
/// Terms: PH-21-001, PH-21-002
pub type RateCoefficient<T = f64> = Quantity<Dim<P3, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Rate coefficient of three-body processes, `L^6 T^-1` (m^6 s^-1).
///
/// Terms: PH-21-002
pub type ThreeBodyCoefficient<T = f64> = Quantity<Dim<P6, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// One ionization step of the Saha equation.
///
/// Terms: PH-21-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SahaStep {
    /// Ionization energy `U_k` of the step.
    pub ionization_energy: Energy,
    /// Statistical weight factor `2 g_{k+1} / g_k`.
    pub weight: f64,
}

/// Saha ratio `n_{k+1} n_e / n_k` for one ionization step.
///
/// Terms: PH-21-001
pub fn saha_ratio(
    temperature: Temperature,
    ionization_energy: Energy,
    weight: f64,
) -> NumberDensity {
    let kt = BOLTZMANN * temperature.value();
    let thermal = 2.0 * std::f64::consts::PI * ELECTRON_MASS * kt / (PLANCK * PLANCK);
    let value = thermal.powf(1.5) * weight * (-ionization_energy.value() / kt).exp();
    NumberDensity::new(value)
}

/// Result of a Saha equilibrium solve.
///
/// Terms: PH-21-001
#[derive(Debug, Clone, PartialEq)]
pub struct SahaSolution {
    /// Electron density `n_e`.
    pub electron_density: NumberDensity,
    /// Populations `n_0, n_1, ..., n_Z` of the charge states.
    pub populations: Vec<NumberDensity>,
}

/// Solves the Saha equilibrium of one element with a fixed total number density
/// `N = sum_k n_k` and quasi-neutrality `n_e = sum_k k n_k`.
///
/// The charge balance is monotone in `n_e`, so it is solved by bisection on `log n_e`.
///
/// Terms: PH-21-001
pub fn saha_equilibrium(
    total: NumberDensity,
    temperature: Temperature,
    steps: &[SahaStep],
) -> SahaSolution {
    let big_n = total.value();
    let ratios: Vec<f64> = steps
        .iter()
        .map(|s| saha_ratio(temperature, s.ionization_energy, s.weight).value())
        .collect();
    // Populations relative to the neutral, for a trial electron density.
    let populations_for = |ne: f64| -> Vec<f64> {
        let mut w = Vec::with_capacity(ratios.len() + 1);
        let mut acc = 1.0;
        w.push(acc);
        for r in &ratios {
            acc *= r / ne;
            w.push(acc);
        }
        let sum: f64 = w.iter().sum();
        w.iter().map(|x| big_n * x / sum).collect()
    };
    // g(ne) = sum_k k n_k(ne) - ne: decreasing in ne.
    let g = |ne: f64| -> f64 {
        let pops = populations_for(ne);
        let charge: f64 = pops.iter().enumerate().map(|(k, n)| k as f64 * n).sum();
        charge - ne
    };
    let mut lo = (big_n * 1e-30).ln();
    let mut hi = (big_n * (steps.len() as f64 + 1.0)).ln();
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if g(mid.exp()) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let ne = (0.5 * (lo + hi)).exp();
    SahaSolution {
        electron_density: NumberDensity::new(ne),
        populations: populations_for(ne)
            .into_iter()
            .map(NumberDensity::new)
            .collect(),
    }
}

/// Rate coefficients as functions of the electron temperature.
///
/// Terms: PH-21-001, PH-21-002
pub struct RateModel<'a> {
    /// Electron impact ionization `S(T_e)`, m^3 s^-1 (data supplied by the caller).
    pub ionization: &'a dyn Fn(Temperature) -> RateCoefficient,
    /// Radiative recombination `alpha(T_e)`, m^3 s^-1.
    pub radiative: &'a dyn Fn(Temperature) -> RateCoefficient,
    /// Three-body recombination `beta(T_e)`, m^6 s^-1.
    pub three_body: &'a dyn Fn(Temperature) -> ThreeBodyCoefficient,
    /// Electron temperature, held fixed over the integration.
    pub electron_temperature: Temperature,
}

/// Densities of electrons, ions and neutrals, m^-3.
///
/// Terms: PH-21-001, PH-21-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChargeState {
    /// Electron density.
    pub electron_density: NumberDensity,
    /// Ion density.
    pub ion_density: NumberDensity,
    /// Neutral density.
    pub neutral_density: NumberDensity,
}

/// Right-hand side of the rate equations, returns `(d n_e/dt, d n_i/dt, d n_0/dt)` in m^-3 s^-1.
fn rhs(state: [f64; 3], s: f64, alpha: f64, beta: f64) -> [f64; 3] {
    let [ne, ni, n0] = state;
    let produced = s * ne * n0;
    let lost = alpha * ne * ni + beta * ne * ne * ni;
    let dne = produced - lost;
    [dne, dne, -dne]
}

/// Advances the rate equations with fixed-step RK4 over `duration`.
///
/// Terms: PH-21-001, PH-21-002
pub fn integrate_rates(
    initial: ChargeState,
    model: &RateModel<'_>,
    duration: Time,
    steps: usize,
) -> ChargeState {
    let s = (model.ionization)(model.electron_temperature).value();
    let alpha = (model.radiative)(model.electron_temperature).value();
    let beta = (model.three_body)(model.electron_temperature).value();
    let dt = duration.value() / steps as f64;
    let mut y = [
        initial.electron_density.value(),
        initial.ion_density.value(),
        initial.neutral_density.value(),
    ];
    for _ in 0..steps {
        let add =
            |a: [f64; 3], b: [f64; 3], h: f64| [a[0] + h * b[0], a[1] + h * b[1], a[2] + h * b[2]];
        let k1 = rhs(y, s, alpha, beta);
        let k2 = rhs(add(y, k1, 0.5 * dt), s, alpha, beta);
        let k3 = rhs(add(y, k2, 0.5 * dt), s, alpha, beta);
        let k4 = rhs(add(y, k3, dt), s, alpha, beta);
        for (i, yi) in y.iter_mut().enumerate() {
            *yi += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    ChargeState {
        electron_density: NumberDensity::new(y[0]),
        ion_density: NumberDensity::new(y[1]),
        neutral_density: NumberDensity::new(y[2]),
    }
}
