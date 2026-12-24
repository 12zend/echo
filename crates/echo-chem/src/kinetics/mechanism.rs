//! Reaction mechanisms: elementary reactions, mass-action rates and the concentration ODE.
//!
//! A reaction `Σ a_s S_s → Σ b_s S_s` with rate constant `k` has the rate
//! `r = k ∏ c_s^{a_s}` (mass action, the elementary-reaction form). The concentration
//! change is `dc_s/dt = Σ_j (b_sj − a_sj) r_j`. Every reaction must conserve each element
//! and the charge (`composition` counts per element, charge included as its own entry).
//!
//! Rate constants follow the Arrhenius law `k(T) = A exp(−E_a / (R T))` (Arrhenius,
//! *Z. Phys. Chem.* 4, 226 (1889); source text unverified). The pre-exponential factor
//! `A` has the SI unit `(m³ mol⁻¹)^(n−1) s⁻¹` for total reaction order `n`; the unit
//! depends on the order, so `A` is a documented `f64` and not a typed dimension.
//!
//! Terms: PH-11-007, PH-11-008, PH-11-009, PH-11-035, PH-11-037, PH-11-038

use echo_core::units::{Temperature, Time};

use super::gibbs::MolarEntropy;
use super::ode::{self, Solution, StepOptions};
use super::{KineticsError, KineticsResult};
use crate::electrochemistry::constants::{BOLTZMANN, GAS_CONSTANT};
use crate::electrochemistry::units::{Concentration, MolarEnergy};

/// Rate-constant law of one reaction.
///
/// Terms: PH-11-008, PH-11-009
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RateLaw {
    /// A temperature-independent constant, in the units of the caller's concentrations.
    Constant(f64),
    /// `k(T) = A exp(−E_a / (R T))`. `pre_exponential` is `A` in `(m³ mol⁻¹)^(n−1) s⁻¹`.
    Arrhenius {
        /// Pre-exponential factor `A` (SI, see the module documentation).
        pre_exponential: f64,
        /// Activation energy `E_a` per mole, J mol⁻¹ (positive for a barrier).
        activation_energy: MolarEnergy,
    },
    /// Eyring transition-state rate `k(T) = (k_B T/h) exp(ΔS‡/R) exp(−ΔH‡/(RT))`
    /// (Eyring, *J. Chem. Phys.* 3, 107 (1935); source text unverified). The result is in s⁻¹
    /// for a unimolecular step; for other molecularities the caller applies the standard
    /// concentration factor. Its apparent activation energy is `E_a = ΔH‡ + RT`.
    Eyring {
        /// Activation enthalpy `ΔH‡`, J mol⁻¹.
        delta_h: MolarEnergy,
        /// Activation entropy `ΔS‡`, J mol⁻¹ K⁻¹.
        delta_s: MolarEntropy,
    },
}

/// Planck constant, J s (SI definition, exact).
const PLANCK: f64 = 6.626_070_15e-34;

impl RateLaw {
    /// Rate constant at temperature `t`.
    ///
    /// Terms: PH-11-008, PH-11-009
    #[must_use]
    pub fn value(&self, t: Temperature) -> f64 {
        match *self {
            Self::Constant(k) => k,
            Self::Arrhenius {
                pre_exponential,
                activation_energy,
            } => {
                let exponent = -activation_energy.value() / (GAS_CONSTANT.value() * t.value());
                pre_exponential * exponent.exp()
            }
            Self::Eyring { delta_h, delta_s } => {
                let prefactor = BOLTZMANN * t.value() / PLANCK;
                let entropy = (delta_s.value() / GAS_CONSTANT.value()).exp();
                let enthalpy = (-delta_h.value() / (GAS_CONSTANT.value() * t.value())).exp();
                prefactor * entropy * enthalpy
            }
        }
    }
}

/// A chemical species with its element and charge counts.
///
/// Terms: PH-11-007
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Species {
    name: String,
    composition: Vec<i32>,
}

impl Species {
    /// Creates a species. `composition[e]` counts element `e` (or the charge, as its own entry).
    ///
    /// Terms: PH-11-007
    #[must_use]
    pub fn new(name: &str, composition: &[i32]) -> Self {
        Self {
            name: name.to_owned(),
            composition: composition.to_vec(),
        }
    }

    /// Species name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// One elementary reaction, given as `(species index, coefficient)` lists.
///
/// Terms: PH-11-007
#[derive(Debug, Clone, PartialEq)]
pub struct Reaction {
    reactants: Vec<(usize, u32)>,
    products: Vec<(usize, u32)>,
    rate: RateLaw,
}

impl Reaction {
    /// Creates a reaction. Repeated species in a list are merged when the mechanism is built.
    ///
    /// Terms: PH-11-007
    #[must_use]
    pub fn new(reactants: &[(usize, u32)], products: &[(usize, u32)], rate: RateLaw) -> Self {
        Self {
            reactants: reactants.to_vec(),
            products: products.to_vec(),
            rate,
        }
    }
}

/// A validated reaction mechanism.
///
/// Terms: PH-11-007
#[derive(Debug, Clone, PartialEq)]
pub struct Mechanism {
    elements: Vec<String>,
    species: Vec<Species>,
    reactions: Vec<Reaction>,
}

impl Mechanism {
    /// Validates and builds a mechanism.
    ///
    /// # Errors
    ///
    /// Returns [`KineticsError::InvalidInput`] when an index is out of range, a coefficient
    /// is zero, a composition has the wrong length, a rate constant is not finite, or a
    /// reaction does not conserve every element and the charge.
    ///
    /// Terms: PH-11-007
    pub fn new(
        elements: &[&str],
        species: Vec<Species>,
        reactions: Vec<Reaction>,
    ) -> KineticsResult<Self> {
        if species
            .iter()
            .any(|s| s.composition.len() != elements.len())
        {
            return Err(KineticsError::InvalidInput(
                "composition length differs from elements",
            ));
        }
        let mut merged = Vec::with_capacity(reactions.len());
        for r in &reactions {
            let reactants = merge_terms(&r.reactants, species.len())?;
            let products = merge_terms(&r.products, species.len())?;
            if reactants.is_empty() || products.is_empty() {
                return Err(KineticsError::InvalidInput(
                    "reaction needs reactants and products",
                ));
            }
            let balance = element_balance(&reactants, &products, &species, elements.len());
            if balance.iter().any(|&d| d != 0) {
                return Err(KineticsError::InvalidInput(
                    "reaction does not conserve elements or charge",
                ));
            }
            let finite = match r.rate {
                RateLaw::Constant(k) => k.is_finite() && k >= 0.0,
                RateLaw::Arrhenius {
                    pre_exponential,
                    activation_energy,
                } => {
                    pre_exponential.is_finite()
                        && pre_exponential >= 0.0
                        && activation_energy.value().is_finite()
                }
                RateLaw::Eyring { delta_h, delta_s } => {
                    delta_h.value().is_finite() && delta_s.value().is_finite()
                }
            };
            if !finite {
                return Err(KineticsError::InvalidInput(
                    "rate constant must be finite and non-negative",
                ));
            }
            merged.push(Reaction {
                reactants,
                products,
                rate: r.rate,
            });
        }
        Ok(Self {
            elements: elements.iter().map(|e| (*e).to_owned()).collect(),
            species,
            reactions: merged,
        })
    }

    /// Number of species.
    #[must_use]
    pub fn species_count(&self) -> usize {
        self.species.len()
    }

    /// Index of a species by name.
    #[must_use]
    pub fn species_index(&self, name: &str) -> Option<usize> {
        self.species.iter().position(|s| s.name == name)
    }

    /// Element and charge totals `Σ_s composition_s c_s`, one per element.
    ///
    /// Terms: PH-11-007
    #[must_use]
    pub fn element_totals(&self, c: &[f64]) -> Vec<f64> {
        (0..self.elements.len())
            .map(|e| {
                self.species
                    .iter()
                    .zip(c)
                    .map(|(s, &x)| f64::from(s.composition[e]) * x)
                    .sum()
            })
            .collect()
    }

    /// Builds the rate system at temperature `t` (evaluates every Arrhenius constant once).
    ///
    /// Terms: PH-11-008
    #[must_use]
    pub fn at_temperature(&self, t: Temperature) -> ReactionSystem {
        let n = self.species.len();
        let mut nu = vec![vec![0.0; self.reactions.len()]; n];
        for (j, r) in self.reactions.iter().enumerate() {
            for &(s, a) in &r.reactants {
                nu[s][j] -= f64::from(a);
            }
            for &(s, b) in &r.products {
                nu[s][j] += f64::from(b);
            }
        }
        ReactionSystem {
            n,
            nu,
            reactants: self.reactions.iter().map(|r| r.reactants.clone()).collect(),
            k: self.reactions.iter().map(|r| r.rate.value(t)).collect(),
        }
    }

    /// Integrates the concentrations from `initial` and returns them at each of `times`.
    ///
    /// The integration uses the ROS2 method of [`super::ode`] with the analytic Jacobian.
    ///
    /// # Errors
    ///
    /// Returns [`KineticsError::InvalidInput`] for a wrong-length `initial` or negative
    /// concentrations, and propagates the solver errors.
    ///
    /// Terms: PH-11-008, PH-11-033
    pub fn solve(
        &self,
        temperature: Temperature,
        initial: &[Concentration],
        times: &[Time],
        options: &StepOptions,
    ) -> KineticsResult<Vec<Vec<Concentration>>> {
        if initial.len() != self.species.len() {
            return Err(KineticsError::InvalidInput(
                "initial state length differs from species",
            ));
        }
        let y0: Vec<f64> = initial.iter().map(|c| c.value()).collect();
        if y0.iter().any(|&c| !c.is_finite() || c < 0.0) {
            return Err(KineticsError::InvalidInput(
                "initial concentrations must be finite and non-negative",
            ));
        }
        let t_values: Vec<f64> = times.iter().map(|t| t.value()).collect();
        let system = self.at_temperature(temperature);
        let Solution { states, .. } = ode::ros2(
            |c, dc| system.rhs(c, dc),
            |c, jac| system.jacobian(c, jac),
            &y0,
            &t_values,
            options,
        )?;
        Ok(states
            .into_iter()
            .map(|s| s.into_iter().map(Concentration::new).collect())
            .collect())
    }
}

/// Mass-action right-hand side and Jacobian at a fixed temperature.
///
/// Terms: PH-11-007, PH-11-008
#[derive(Debug, Clone, PartialEq)]
pub struct ReactionSystem {
    n: usize,
    /// Net stoichiometry `nu[s][j]`.
    nu: Vec<Vec<f64>>,
    reactants: Vec<Vec<(usize, u32)>>,
    k: Vec<f64>,
}

impl ReactionSystem {
    /// Mass-action rates `r_j = k_j ∏ c_s^{a_s}` for the current state.
    ///
    /// Terms: PH-11-007
    #[must_use]
    pub fn rates(&self, c: &[f64]) -> Vec<f64> {
        self.reactants
            .iter()
            .zip(&self.k)
            .map(|(terms, &k)| {
                terms.iter().fold(k, |acc, &(s, a)| {
                    acc * c[s].powi(i32::try_from(a).unwrap_or(i32::MAX))
                })
            })
            .collect()
    }

    /// Writes `dc/dt = ν r(c)` into `dc`.
    ///
    /// Terms: PH-11-007
    pub fn rhs(&self, c: &[f64], dc: &mut [f64]) {
        let r = self.rates(c);
        for (s, out) in dc.iter_mut().enumerate().take(self.n) {
            *out = self.nu[s].iter().zip(&r).map(|(v, rj)| v * rj).sum();
        }
    }

    /// Writes the row-major Jacobian `∂(dc_s/dt)/∂c_m` into `jac` (length `n²`).
    ///
    /// Terms: PH-11-008
    pub fn jacobian(&self, c: &[f64], jac: &mut [f64]) {
        let n = self.n;
        jac.iter_mut().for_each(|v| *v = 0.0);
        for (j, terms) in self.reactants.iter().enumerate() {
            for &(m, a) in terms {
                // ∂r_j/∂c_m = k_j a_m c_m^(a_m−1) ∏_{s≠m} c_s^{a_s}
                let exp_m = i32::try_from(a).unwrap_or(i32::MAX);
                let mut d = self.k[j] * f64::from(a) * c[m].powi(exp_m - 1);
                for &(s, b) in terms {
                    if s != m {
                        d *= c[s].powi(i32::try_from(b).unwrap_or(i32::MAX));
                    }
                }
                for s in 0..n {
                    jac[s * n + m] += self.nu[s][j] * d;
                }
            }
        }
    }
}

/// Merges repeated species and checks indices and coefficients.
fn merge_terms(terms: &[(usize, u32)], n_species: usize) -> KineticsResult<Vec<(usize, u32)>> {
    let mut merged: Vec<(usize, u32)> = Vec::new();
    for &(s, a) in terms {
        if s >= n_species {
            return Err(KineticsError::InvalidInput("species index out of range"));
        }
        if a == 0 {
            return Err(KineticsError::InvalidInput(
                "stoichiometric coefficient must be positive",
            ));
        }
        match merged.iter_mut().find(|(t, _)| *t == s) {
            Some(entry) => entry.1 += a,
            None => merged.push((s, a)),
        }
    }
    Ok(merged)
}

/// `Σ products − Σ reactants` of the element counts, per element (charge included).
fn element_balance(
    reactants: &[(usize, u32)],
    products: &[(usize, u32)],
    species: &[Species],
    n_elements: usize,
) -> Vec<i64> {
    let mut balance = vec![0_i64; n_elements];
    for &(s, a) in reactants {
        for (e, b) in balance.iter_mut().enumerate() {
            *b -= i64::from(species[s].composition[e]) * i64::from(a);
        }
    }
    for &(s, a) in products {
        for (e, b) in balance.iter_mut().enumerate() {
            *b += i64::from(species[s].composition[e]) * i64::from(a);
        }
    }
    balance
}
