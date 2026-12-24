//! Metallic bonding: fcc copper with a second-moment (Gupta / Cleri–Rosato) potential.
//!
//! For an atom `i`, the cohesive energy is
//! `E_i = -ξ sqrt(Σ_j exp(-2 q (r_ij/r₀ - 1))) + A Σ_j exp(-p (r_ij/r₀ - 1))`,
//! summed over fcc neighbours within the cutoff, with `E = -E_coh` per atom.
//! Parameters for Cu: `A = 0.0855 eV`, `ξ = 1.224 eV`, `p = 10.96`, `q = 2.278`,
//! `r₀ = 2.556 Å` (Cleri & Rosato, Phys. Rev. B 48, 22 (1993); unverified text).
//!
//! The measured Cu lattice constant is 3.615 Å and the cohesive energy about 3.49 eV/atom
//! (338 kJ mol⁻¹; Kittel, Introduction to Solid State Physics; unverified text).
//!
//! Terms: PH-11-004

use echo_core::units::{Dimensionless, Energy, Length};

use super::{ATOMIC_MASS_UNIT, BondingResult, positive};

/// Electron-volt in joules (SI 2019 defining relation, exact).
const ELECTRON_VOLT: f64 = 1.602_176_634e-19;

/// Cu fcc cutoff distance, m (Cleri–Rosato; unverified text).
const CUTOFF: f64 = 6.0e-10;

/// A fcc metal with a second-moment potential.
///
/// Terms: PH-11-004
#[derive(Debug, Clone, PartialEq)]
pub struct FccMetal {
    a: f64,
    xi: f64,
    p: f64,
    q: f64,
    r0: f64,
    cutoff: f64,
    neighbors: Vec<f64>,
    energy_scale: f64,
}

impl FccMetal {
    /// Copper potential (Cleri–Rosato parameters), with `nearest_neighbor` `r₀` and an
    /// overall `energy_scale` (1 = reality).
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive or non-finite `nearest_neighbor` or `energy_scale`.
    ///
    /// Terms: PH-11-004
    pub fn copper(nearest_neighbor: Length, energy_scale: Dimensionless) -> BondingResult<Self> {
        let r0 = positive(
            nearest_neighbor.value(),
            "nearest-neighbour distance must be positive",
        )?;
        let scale = positive(energy_scale.value(), "energy scale must be positive")?;
        let mut neighbors = Vec::new();
        // fcc lattice points are (a/2) (i, j, k) with i+j+k even. Store distance / a.
        let span = 8_i32;
        for i in -span..=span {
            for j in -span..=span {
                for k in -span..=span {
                    if i == 0 && j == 0 && k == 0 {
                        continue;
                    }
                    if (i + j + k).rem_euclid(2) != 0 {
                        continue;
                    }
                    let r_over_a = 0.5 * f64::from(i * i + j * j + k * k).sqrt();
                    // Cutoff / typical a = 0.6 / 0.36 < 2.0; keep a wide margin.
                    if r_over_a <= 2.0 {
                        neighbors.push(r_over_a);
                    }
                }
            }
        }
        Ok(Self {
            a: 0.0855,
            xi: 1.224,
            p: 10.96,
            q: 2.278,
            r0,
            cutoff: CUTOFF,
            neighbors,
            energy_scale: scale,
        })
    }

    /// Energy per atom as a function of fcc lattice constant `a`, J per atom (negative).
    ///
    /// # Errors
    ///
    /// Returns an error for a non-positive or non-finite lattice constant.
    ///
    /// Terms: PH-11-004
    pub fn energy_per_atom(&self, lattice_constant: Length) -> BondingResult<Energy> {
        let a_lat = positive(
            lattice_constant.value(),
            "lattice constant must be positive",
        )?;
        let mut rho = 0.0;
        let mut repulsion = 0.0;
        let mut any = false;
        for &r_over_a in &self.neighbors {
            let r = r_over_a * a_lat;
            if r > self.cutoff {
                continue;
            }
            any = true;
            let x = r / self.r0 - 1.0;
            rho += (-2.0 * self.q * x).exp();
            repulsion += (-self.p * x).exp();
        }
        if !any {
            return Err(super::BondingError::InvalidInput(
                "no fcc neighbours inside the cutoff at this lattice constant",
            ));
        }
        let energy_ev = self.energy_scale * (-self.xi * rho.sqrt() + self.a * repulsion);
        Ok(Energy::new(energy_ev * ELECTRON_VOLT))
    }

    /// Molar cohesive energy at a lattice constant, J mol⁻¹ (positive).
    ///
    /// # Errors
    ///
    /// Propagates [`FccMetal::energy_per_atom`].
    ///
    /// Terms: PH-11-004
    pub fn cohesive_energy_molar(
        &self,
        lattice_constant: Length,
    ) -> BondingResult<super::MolarEnergy> {
        let e = self.energy_per_atom(lattice_constant)?.value();
        Ok(super::MolarEnergy::new(-e * super::AVOGADRO))
    }
}

/// Standard atomic weight of copper, kg (IUPAC 2021; unverified text).
///
/// Terms: PH-11-004
pub const COPPER_ATOMIC_MASS: f64 = 63.546 * ATOMIC_MASS_UNIT;

/// Measured Cu fcc lattice constant, m (Kittel; unverified text).
///
/// Terms: PH-11-004
pub const COPPER_LATTICE_CONSTANT: f64 = 3.615e-10;

/// Measured Cu cohesive energy, J mol⁻¹ (338 kJ mol⁻¹; Kittel / card PH-11-001; unverified).
///
/// Terms: PH-11-004
pub const COPPER_COHESIVE_ENERGY: f64 = 338_000.0;
