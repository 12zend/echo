//! Electric double layer for a symmetric 1:1 electrolyte: Debye length,
//! Debye–Hückel decay, Gouy–Chapman exact profile / surface charge and a
//! one-dimensional Poisson–Boltzmann solver.
//!
//! Terms: PH-23-015

use echo_core::units::{InverseLength, Length, Temperature};

use super::{
    AVOGADRO, BOLTZMANN, ColloidError, ColloidResult, ELEMENTARY_CHARGE, MolarConcentration,
    NumberDensity, SurfaceChargeDensity, VACUUM_PERMITTIVITY, Voltage, require_finite,
    require_non_negative, require_positive,
};

/// Ionic strength `I = (1/2) Σ c_i z_i²` for a list of `(molar concentration, charge number)`.
///
/// Concentrations are in mol m^-3 (SI); the returned ionic strength is in mol m^-3.
/// Zero concentration is accepted for absent species but the total must be positive.
///
/// Terms: PH-23-015
pub fn ionic_strength(species: &[(MolarConcentration, i32)]) -> ColloidResult<MolarConcentration> {
    if species.is_empty() {
        return Err(ColloidError::InvalidInput {
            quantity: "species",
            reason: "at least one ionic species is required",
        });
    }
    let mut sum = 0.0;
    for &(concentration, charge) in species {
        let c = require_non_negative(concentration.value(), "concentration")?;
        if charge == 0 {
            return Err(ColloidError::InvalidInput {
                quantity: "charge",
                reason: "charge number must be non-zero",
            });
        }
        let z = f64::from(charge);
        sum += c * z * z;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(ColloidError::InvalidInput {
            quantity: "ionic strength",
            reason: "total ionic strength must be finite and > 0",
        });
    }
    Ok(MolarConcentration::new(0.5 * sum))
}

/// Debye screening length for a 1:1 electrolyte:
/// `λ_D = sqrt(ε_r ε_0 k_B T / (2 N_A e² I))`, with `I` in mol m^-3.
///
/// At 25 °C in water (ε_r = 78.5) and `I` in mol L^-1 this evaluates to
/// `≈ 0.304 nm / sqrt(I)`. The formula is Debye & Hückel (1923); the numerical
/// coefficient 0.304 nm is the rounded card value (unverified source text).
///
/// Terms: PH-23-015
pub fn debye_length(
    epsilon_r: f64,
    temperature: Temperature,
    ionic_strength: MolarConcentration,
) -> ColloidResult<Length> {
    let eps_r = require_positive(epsilon_r, "relative permittivity")?;
    let t = require_positive(temperature.value(), "temperature")?;
    let i = require_positive(ionic_strength.value(), "ionic strength")?;
    let eps = eps_r * VACUUM_PERMITTIVITY;
    let kt = BOLTZMANN * t;
    let denom = 2.0 * AVOGADRO * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE * i;
    Ok(Length::new((eps * kt / denom).sqrt()))
}

/// Linearised Debye–Hückel potential `ψ(x) = ψ_0 exp(−κ x)` for `x ≥ 0`.
///
/// Valid for `|e ψ_0 / (k_B T)| ≪ 1` (surface potential below about 25 mV).
///
/// Terms: PH-23-015
pub fn debye_huckel_potential(
    surface_potential: Voltage,
    kappa: InverseLength,
    distance: Length,
) -> ColloidResult<Voltage> {
    let psi0 = require_finite(surface_potential.value(), "surface potential")?;
    let k = require_positive(kappa.value(), "inverse Debye length")?;
    let x = require_non_negative(distance.value(), "distance")?;
    Ok(Voltage::new(psi0 * (-k * x).exp()))
}

/// Exact Gouy–Chapman potential profile of a planar surface in a 1:1 electrolyte:
/// `ψ(x) = (4 k_B T / e) artanh(tanh(e ψ_0 / 4 k_B T) exp(−κ x))`.
///
/// Gouy (1910), Chapman (1913) (source text not checked; unverified).
///
/// Terms: PH-23-015
pub fn gouy_chapman_potential(
    surface_potential: Voltage,
    kappa: InverseLength,
    distance: Length,
    temperature: Temperature,
) -> ColloidResult<Voltage> {
    let psi0 = require_finite(surface_potential.value(), "surface potential")?;
    let k = require_positive(kappa.value(), "inverse Debye length")?;
    let x = require_non_negative(distance.value(), "distance")?;
    let t = require_positive(temperature.value(), "temperature")?;
    let kt_e = BOLTZMANN * t / ELEMENTARY_CHARGE;
    let gamma = (psi0 / (4.0 * kt_e)).tanh();
    let arg = gamma * (-k * x).exp();
    Ok(Voltage::new(4.0 * kt_e * arg.atanh()))
}

/// Gouy–Chapman surface charge density of a planar surface in a 1:1 electrolyte:
/// `σ = sqrt(8 ε k_B T n) sinh(e ψ_0 / 2 k_B T)`,
/// where `n` is the bulk number density of each ionic species (`n = N_A c`).
///
/// The sign follows `ψ_0` (positive surface potential gives positive surface
/// charge); the diffuse layer carries `−σ`.
///
/// Terms: PH-23-015
pub fn gouy_chapman_surface_charge(
    epsilon_r: f64,
    temperature: Temperature,
    ion_number_density: NumberDensity,
    surface_potential: Voltage,
) -> ColloidResult<SurfaceChargeDensity> {
    let eps_r = require_positive(epsilon_r, "relative permittivity")?;
    let t = require_positive(temperature.value(), "temperature")?;
    let n = require_positive(ion_number_density.value(), "ion number density")?;
    let psi0 = require_finite(surface_potential.value(), "surface potential")?;
    let eps = eps_r * VACUUM_PERMITTIVITY;
    let kt = BOLTZMANN * t;
    let x = ELEMENTARY_CHARGE * psi0 / (2.0 * kt);
    Ok(SurfaceChargeDensity::new(
        (8.0 * eps * kt * n).sqrt() * x.sinh(),
    ))
}

/// Solution of the planar 1-D Poisson–Boltzmann equation in a 1:1 electrolyte.
///
/// Terms: PH-23-015
#[derive(Debug, Clone, PartialEq)]
pub struct PoissonBoltzmannProfile {
    /// Grid positions measured from the surface.
    pub distance: Vec<Length>,
    /// Electric potential at each grid position.
    pub potential: Vec<Voltage>,
    /// Surface charge density `σ = −ε dψ/dx|_{x=0}` inferred from the numerical slope.
    pub surface_charge: SurfaceChargeDensity,
}

/// Solves `d²ψ/dx² = κ² sinh(e ψ / k_B T)` on `0 ≤ x ≤ domain_length` with
/// `ψ(0) = ψ_0` and `ψ(domain_length) = 0`, using Newton iteration on a uniform
/// finite-difference grid (second-order central differences).
///
/// The Dirichlet condition at `domain_length` is accurate only when the domain
/// spans many Debye lengths; the caller chooses the length.
///
/// Terms: PH-23-015
pub fn solve_planar_poisson_boltzmann(
    epsilon_r: f64,
    temperature: Temperature,
    surface_potential: Voltage,
    kappa: InverseLength,
    domain_length: Length,
    intervals: usize,
) -> ColloidResult<PoissonBoltzmannProfile> {
    let eps_r = require_positive(epsilon_r, "relative permittivity")?;
    let t = require_positive(temperature.value(), "temperature")?;
    let psi0 = require_finite(surface_potential.value(), "surface potential")?;
    let k = require_positive(kappa.value(), "inverse Debye length")?;
    let domain = require_positive(domain_length.value(), "domain length")?;
    if intervals < 4 {
        return Err(ColloidError::InvalidInput {
            quantity: "intervals",
            reason: "at least 4 grid intervals are required",
        });
    }

    let kt_e = BOLTZMANN * t / ELEMENTARY_CHARGE;
    let y0 = psi0 / kt_e;
    let total_xi = k * domain;
    let h_xi = total_xi / intervals as f64;

    // Dimensionless grid in ξ = κ x: y'' = sinh(y), y(0) = y0, y(total_xi) = 0.
    let mut y: Vec<f64> = (0..=intervals)
        .map(|i| y0 * (-h_xi * i as f64).exp())
        .collect();
    y[0] = y0;
    y[intervals] = 0.0;

    let inner = intervals - 1;
    let off = 1.0 / (h_xi * h_xi);
    let mut converged = false;
    for _ in 0..200 {
        let mut rhs = vec![0.0; inner];
        let mut diag = vec![0.0; inner];
        for i in 1..intervals {
            let lap = (y[i + 1] - 2.0 * y[i] + y[i - 1]) / (h_xi * h_xi);
            rhs[i - 1] = -(lap - y[i].sinh());
            diag[i - 1] = -2.0 / (h_xi * h_xi) - y[i].cosh();
        }
        let delta = solve_tridiagonal(&diag, off, &rhs);
        let mut change = 0.0_f64;
        for i in 1..intervals {
            y[i] += delta[i - 1];
            change = change.max(delta[i - 1].abs());
        }
        if change < 1.0e-13 {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(ColloidError::NotConverged {
            procedure: "planar Poisson-Boltzmann Newton iteration",
        });
    }

    // Second-order one-sided derivative dy/dξ at ξ = 0.
    let dy_dxi0 = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * h_xi);
    let eps = eps_r * VACUUM_PERMITTIVITY;
    let sigma = -eps * kt_e * k * dy_dxi0;

    let distance: Vec<Length> = (0..=intervals)
        .map(|i| Length::new(domain * i as f64 / intervals as f64))
        .collect();
    let potential: Vec<Voltage> = y.iter().map(|&v| Voltage::new(v * kt_e)).collect();

    Ok(PoissonBoltzmannProfile {
        distance,
        potential,
        surface_charge: SurfaceChargeDensity::new(sigma),
    })
}

/// Thomas algorithm for a tridiagonal system with constant off-diagonals.
fn solve_tridiagonal(diag: &[f64], off: f64, rhs: &[f64]) -> Vec<f64> {
    let m = diag.len();
    let mut cp = vec![0.0; m];
    let mut dp = vec![0.0; m];
    cp[0] = off / diag[0];
    dp[0] = rhs[0] / diag[0];
    for i in 1..m {
        let denom = diag[i] - off * cp[i - 1];
        cp[i] = off / denom;
        dp[i] = (rhs[i] - off * dp[i - 1]) / denom;
    }
    let mut x = vec![0.0; m];
    x[m - 1] = dp[m - 1];
    for i in (0..m - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    x
}
