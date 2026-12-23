//! Single-particle diffusion inside a spherical electrode particle (PH-24-001, T2 reduced).
//!
//! Lithium (or any intercalating species) diffuses in a sphere of radius `R` with
//! diffusivity `D`. The deviation `u(r,t) = c(r,t) − c₀` from the initial uniform
//! concentration `c₀` satisfies `∂u/∂t = D (∂²u/∂r² + (2/r) ∂u/∂r)`, with regularity
//! at the centre, `∂u/∂r(0) = 0`, and a constant outward molar flux `j` (mol m⁻² s⁻¹)
//! at the surface: `−D ∂u/∂r(R, t) = j`.
//!
//! Analytic solution (for `u(r,0) = 0`):
//!
//! `u(r,t) = −(3 j t / R) − (j / (2 D R)) r² + a₀ + Σ_n a_n (sin λ_n r / r) exp(−D λ_n² t)`
//!
//! with the constant mode `a₀ = 3 j R / (10 D)` (λ₀ = 0, needed because the Neumann
//! modes below have zero mean and cannot represent the initial `r²` profile alone).
//!
//! where `λ_n = β_n / R` and `β_n` are the positive roots of `tan β = β` (Neumann
//! condition at R). The coefficients are
//! `a_n = (j / (2 D R)) I₃(n) / N(n)` with
//! `I₃ = ∫₀^R r³ sin(λr) dr = −R³ cos(λR)/λ + 3R² sin(λR)/λ² + 6R cos(λR)/λ³ − 6 sin(λR)/λ⁴`
//! and `N = ∫₀^R sin²(λr) dr = R/2 − sin(2λR)/(4λ)`.
//!
//! The mean deviation is `ū(t) = −3 j t / R` exactly, and the lithium inventory changes
//! by `−j · 4πR² t`. This is the balance that the cell model uses.
//!
//! Terms: PH-24-001

use echo_core::units::{Length, Time};

use super::units::{Concentration, Diffusivity, MolarFlux};
use super::{ElectrochemError, ElectrochemResult};

/// Number of series terms used by default.
pub const DEFAULT_TERMS: usize = 200;

/// Spherical electrode particle with a constant outward surface flux.
///
/// Terms: PH-24-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphericalParticle {
    radius: f64,
    diffusivity: f64,
    terms: usize,
}

impl SphericalParticle {
    /// Creates a particle with `DEFAULT_TERMS` series terms.
    ///
    /// Terms: PH-24-001
    pub fn new(radius: Length, diffusivity: Diffusivity) -> ElectrochemResult<Self> {
        Self::with_terms(radius, diffusivity, DEFAULT_TERMS)
    }

    /// Creates a particle with an explicit number of series terms (at least 1).
    ///
    /// Terms: PH-24-001
    pub fn with_terms(
        radius: Length,
        diffusivity: Diffusivity,
        terms: usize,
    ) -> ElectrochemResult<Self> {
        if !(radius.value() > 0.0 && radius.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput(
                "particle radius must be > 0",
            ));
        }
        if !(diffusivity.value() > 0.0 && diffusivity.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput("diffusivity must be > 0"));
        }
        if terms == 0 {
            return Err(ElectrochemError::InvalidInput(
                "at least one series term is needed",
            ));
        }
        Ok(Self {
            radius: radius.value(),
            diffusivity: diffusivity.value(),
            terms,
        })
    }

    /// Deviation `c(r,t) − c₀` at radius `r` and time `t` for a constant outward flux `j`.
    ///
    /// Terms: PH-24-001
    pub fn concentration_change(&self, r: Length, t: Time, flux: MolarFlux) -> Concentration {
        let rr = r.value();
        let tt = t.value();
        let j = flux.value();
        let big_r = self.radius;
        let d = self.diffusivity;
        // Constant mode a₀ = 3 j R / (10 D): the λ = 0 eigenfunction, which does not decay.
        let mut u = -3.0 * j * tt / big_r - j * rr * rr / (2.0 * d * big_r) + 0.3 * j * big_r / d;
        // Transient series. At r = 0 each term tends to λ_n (finite), so use the limit.
        let prefactor = j / (2.0 * d * big_r);
        for n in 1..=self.terms {
            let (lambda, i3, norm) = self.mode(n);
            let a_n = prefactor * i3 / norm;
            let decay = (-d * lambda * lambda * tt).exp();
            let shape = if rr == 0.0 {
                lambda
            } else {
                (lambda * rr).sin() / rr
            };
            u += a_n * shape * decay;
        }
        Concentration::new(u)
    }

    /// Mean deviation over the sphere, `ū(t) = −3 j t / R`, which is exact for all `t`.
    ///
    /// Terms: PH-24-001
    #[must_use]
    pub fn mean_concentration_change(&self, t: Time, flux: MolarFlux) -> Concentration {
        Concentration::new(-3.0 * flux.value() * t.value() / self.radius)
    }

    /// Eigenvalue `λ_n = β_n / R`, the mode quantities `I₃` and `N`, for mode `n` (1-based).
    fn mode(&self, n: usize) -> (f64, f64, f64) {
        let beta = neumann_root(n);
        let lambda = beta / self.radius;
        let big_r = self.radius;
        let x = lambda * big_r; // = β_n
        let c = x.cos();
        let s = x.sin();
        let i3 = -big_r.powi(3) * c / lambda
            + 3.0 * big_r * big_r * s / (lambda * lambda)
            + 6.0 * big_r * c / lambda.powi(3)
            - 6.0 * s / lambda.powi(4);
        let norm = big_r / 2.0 - (2.0 * x).sin() / (4.0 * lambda);
        (lambda, i3, norm)
    }
}

/// The n-th positive root of `tan β = β` (n ≥ 1), found by bisection in
/// `(nπ, nπ + π/2)`, where `tan β − β` changes sign.
///
/// Terms: PH-24-001
fn neumann_root(n: usize) -> f64 {
    let base = n as f64 * std::f64::consts::PI;
    let mut lo = base + 1.0e-12;
    let mut hi = base + std::f64::consts::FRAC_PI_2 - 1.0e-12;
    // f(β) = tan β − β is negative just above nπ and +∞ near nπ + π/2.
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid.tan() - mid < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::neumann_root;

    #[test]
    fn first_roots_of_tan_x_equals_x() {
        // Known value: first positive root of tan x = x is 4.493409457909...
        assert!((neumann_root(1) - 4.493_409_457_909_064).abs() < 1.0e-9);
        assert!((neumann_root(2) - 7.725_251_836_937_707).abs() < 1.0e-9);
    }
}
