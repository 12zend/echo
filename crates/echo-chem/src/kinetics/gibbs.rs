//! Chemical equilibrium by Gibbs-energy minimisation under element balance.
//!
//! The minimum of `G = Σ n_i μ_i` subject to `Σ_i a_ki n_i = b_k` is characterised by
//! Lagrange multipliers `π_k`: `μ_i/(RT) = Σ_k a_ki π_k` for every species. Gas species
//! form one ideal-gas phase, `μ_i/(RT) = g_i + ln(n_i/N_g) + ln(P/P°)` with `g_i = G_i°/(RT)`
//! and `P° = 1 bar`. Condensed species form one ideal-solution phase with mole-fraction
//! activities `μ_i/(RT) = g_i + ln(n_i/N_c)`, which gives a pure condensed species unit
//! activity.
//!
//! The unknowns are `y_i = ln n_i` (so every amount is positive by construction) and `π_k`.
//! The equations are solved by Newton's method with a backtracking line search and a cap on
//! `|Δy|`, so tiny amounts stay positive and never go negative.
//!
//! Limitation: a phase that vanishes at the solution (for example the liquid below its
//! saturation pressure, or the vapour above it) is a limit `n → 0` that the log-variable Newton
//! does not reach; the solver then reports [`KineticsError::NotConverged`]. Phases with an
//! interior solution (for example graphite in excess in the Boudouard equilibrium) converge.
//!
//! Standard thermochemical data follow the constant-`C_p` form:
//! `H°(T) = ΔfH°(298.15 K) + C_p (T − 298.15 K)`, `S°(T) = S°(298.15 K) + C_p ln(T/298.15 K)`,
//! `G°(T) = H°(T) − T S°(T)`. Input values are arguments (NIST-JANAF Thermochemical Tables,
//! Chase 1998, *J. Phys. Chem. Ref. Data* Monograph 9; version and table values unverified).
//!
//! Terms: PH-11-033, PH-11-037

use echo_core::units::{AmountOfSubstance, Dim, Pressure, Quantity, Temperature};
use typenum::consts::{N1, N2, P1, P2, Z0};

use super::ode::{lu_factor, lu_solve};
use super::{KineticsError, KineticsResult};
use crate::electrochemistry::constants::{GAS_CONSTANT, REFERENCE_TEMPERATURE, STANDARD_PRESSURE};
use crate::electrochemistry::units::MolarEnergy;

/// Molar entropy or molar heat capacity, J mol⁻¹ K⁻¹.
///
/// Terms: PH-11-033
pub type MolarEntropy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, N1, N1, Z0>, T>;

/// Phase of a species: gas (one ideal-gas phase) or condensed (one ideal-solution phase).
///
/// Terms: PH-11-033
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Ideal gas phase.
    Gas,
    /// Condensed phase (ideal solution of the condensed species).
    Condensed,
}

/// Standard thermochemical data of a species (constant `C_p`).
///
/// Terms: PH-11-033
#[derive(Debug, Clone, PartialEq)]
pub struct SpeciesThermo {
    name: String,
    phase: Phase,
    composition: Vec<u32>,
    delta_f_h298: MolarEnergy,
    s298: MolarEntropy,
    cp: MolarEntropy,
}

impl SpeciesThermo {
    /// Creates species data. `composition[e]` counts element `e`.
    ///
    /// Terms: PH-11-033
    #[must_use]
    pub fn new(
        name: &str,
        phase: Phase,
        composition: &[u32],
        delta_f_h298: MolarEnergy,
        s298: MolarEntropy,
        cp: MolarEntropy,
    ) -> Self {
        Self {
            name: name.to_owned(),
            phase,
            composition: composition.to_vec(),
            delta_f_h298,
            s298,
            cp,
        }
    }

    /// Species name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Standard molar enthalpy `H°(T)` including the formation enthalpy.
    ///
    /// Terms: PH-11-033
    #[must_use]
    pub fn enthalpy(&self, t: Temperature) -> MolarEnergy {
        MolarEnergy::new(
            self.delta_f_h298.value()
                + self.cp.value() * (t.value() - REFERENCE_TEMPERATURE.value()),
        )
    }

    /// Standard molar entropy `S°(T)`.
    ///
    /// Terms: PH-11-033
    #[must_use]
    pub fn entropy(&self, t: Temperature) -> MolarEntropy {
        MolarEntropy::new(
            self.s298.value() + self.cp.value() * (t.value() / REFERENCE_TEMPERATURE.value()).ln(),
        )
    }

    /// Standard molar Gibbs energy `G°(T) = H°(T) − T S°(T)`.
    ///
    /// Terms: PH-11-033
    #[must_use]
    pub fn gibbs(&self, t: Temperature) -> MolarEnergy {
        MolarEnergy::new(self.enthalpy(t).value() - t.value() * self.entropy(t).value())
    }
}

/// Result of a Gibbs-minimisation equilibrium.
///
/// Terms: PH-11-033
#[derive(Debug, Clone, PartialEq)]
pub struct GibbsSolution {
    /// Equilibrium amounts, in the species order of the input.
    pub moles: Vec<AmountOfSubstance>,
    /// Lagrange multipliers `π_k` (dimensionless `μ/RT` scale), one per element.
    pub multipliers: Vec<f64>,
    /// Newton iterations used.
    pub iterations: usize,
}

/// Solves the equilibrium of `species` at `temperature` and `pressure` with the element
/// totals of the `initial` amounts. `initial` also serves as the starting guess; species that
/// are absent should be given a small positive amount (for example `1e-12` mol).
///
/// # Errors
///
/// Returns [`KineticsError::InvalidInput`] for mismatched lengths, negative amounts, an element
/// with zero total, or non-positive temperature or pressure, and [`KineticsError::NotConverged`]
/// when Newton's method does not reach the residual tolerance.
///
/// Terms: PH-11-033
pub fn equilibrium(
    species: &[SpeciesThermo],
    elements: usize,
    initial: &[AmountOfSubstance],
    temperature: Temperature,
    pressure: Pressure,
) -> KineticsResult<GibbsSolution> {
    let n_sp = species.len();
    if n_sp == 0 || initial.len() != n_sp || elements == 0 {
        return Err(KineticsError::InvalidInput(
            "species, initial amounts and elements must agree",
        ));
    }
    if species.iter().any(|s| s.composition.len() != elements) {
        return Err(KineticsError::InvalidInput(
            "composition length differs from elements",
        ));
    }
    if !(temperature.value() > 0.0 && pressure.value() > 0.0) {
        return Err(KineticsError::InvalidInput(
            "temperature and pressure must be positive",
        ));
    }
    let n0: Vec<f64> = initial.iter().map(|n| n.value()).collect();
    if n0.iter().any(|&n| !n.is_finite() || n < 0.0) {
        return Err(KineticsError::InvalidInput(
            "initial amounts must be finite and non-negative",
        ));
    }
    let total_moles: f64 = n0.iter().sum();
    let floor = 1.0e-14 * total_moles.max(1.0e-300);
    let b: Vec<f64> = (0..elements)
        .map(|e| {
            species
                .iter()
                .zip(&n0)
                .map(|(s, &n)| f64::from(s.composition[e]) * n)
                .sum()
        })
        .collect();
    if b.iter().any(|&x| x.is_nan() || x <= 0.0) {
        return Err(KineticsError::InvalidInput(
            "every element needs a positive total",
        ));
    }

    let rt = GAS_CONSTANT.value() * temperature.value();
    let g: Vec<f64> = species
        .iter()
        .map(|s| s.gibbs(temperature).value() / rt)
        .collect();
    let ln_p = (pressure.value() / STANDARD_PRESSURE).ln();
    let gas: Vec<bool> = species.iter().map(|s| s.phase == Phase::Gas).collect();
    // Only linearly independent element rows enter the Newton system; the dependent ones are
    // implied by them (the feed is consistent) and their multipliers are not unique.
    let rows = independent_elements(species, elements);
    let m = rows.len();
    let dim = n_sp + m;

    let mut y: Vec<f64> = n0.iter().map(|&n| n.max(floor).ln()).collect();
    let mut pi = vec![0.0_f64; m];

    let residual = |y: &[f64], pi: &[f64], out: &mut [f64]| {
        let n: Vec<f64> = y.iter().map(|v| v.exp()).collect();
        let (ln_ng, ln_nc) = phase_logs(&n, &gas);
        for i in 0..n_sp {
            let shift = if gas[i] { ln_p } else { 0.0 };
            let ln_phase = if gas[i] { ln_ng } else { ln_nc };
            let mut r = g[i] + y[i] - ln_phase + shift;
            for (q, &k) in rows.iter().enumerate() {
                r -= f64::from(species[i].composition[k]) * pi[q];
            }
            out[i] = r;
        }
        for (q, &k) in rows.iter().enumerate() {
            let total: f64 = (0..n_sp)
                .map(|i| f64::from(species[i].composition[k]) * n[i])
                .sum();
            out[n_sp + q] = (total - b[k]) / b[k];
        }
    };

    let jacobian = |y: &[f64], jac: &mut [f64]| {
        let n: Vec<f64> = y.iter().map(|v| v.exp()).collect();
        let (ng, nc) = phase_totals(&n, &gas);
        jac.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..n_sp {
            let total = if gas[i] { ng } else { nc };
            for j in 0..n_sp {
                let same = gas[i] == gas[j];
                jac[i * dim + j] =
                    if i == j { 1.0 } else { 0.0 } - if same { n[j] / total } else { 0.0 };
            }
            for (q, &k) in rows.iter().enumerate() {
                jac[i * dim + n_sp + q] = -f64::from(species[i].composition[k]);
            }
        }
        for (q, &k) in rows.iter().enumerate() {
            for j in 0..n_sp {
                jac[(n_sp + q) * dim + j] = f64::from(species[j].composition[k]) * n[j] / b[k];
            }
        }
    };

    let mut r = vec![0.0; dim];
    residual(&y, &pi, &mut r);
    let mut norm = inf_norm(&r);
    let mut jac = vec![0.0; dim * dim];
    let mut piv = vec![0_usize; dim];
    let max_iter = 300;
    let mut iterations = 0;
    while norm > 1.0e-13 {
        if iterations >= max_iter {
            return Err(KineticsError::NotConverged("Gibbs Newton iteration limit"));
        }
        iterations += 1;
        jacobian(&y, &mut jac);
        lu_factor(&mut jac, &mut piv, dim)?;
        let mut du: Vec<f64> = r.iter().map(|v| -v).collect();
        lu_solve(&jac, &piv, &mut du, dim);
        let cap = du[..n_sp].iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let scale = if cap > 5.0 { 5.0 / cap } else { 1.0 };

        let mut step = scale;
        let mut accepted = false;
        let mut trial_r = vec![0.0; dim];
        for _ in 0..60 {
            let y_try: Vec<f64> = (0..n_sp).map(|i| y[i] + step * du[i]).collect();
            let pi_try: Vec<f64> = (0..m).map(|q| pi[q] + step * du[n_sp + q]).collect();
            residual(&y_try, &pi_try, &mut trial_r);
            let trial_norm = inf_norm(&trial_r);
            if trial_norm.is_finite() && trial_norm < (1.0 - 1.0e-4 * step) * norm {
                y = y_try;
                pi = pi_try;
                r.copy_from_slice(&trial_r);
                norm = trial_norm;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            // Stagnation at round-off level is still a converged solution.
            if norm < 1.0e-9 {
                break;
            }
            return Err(KineticsError::NotConverged("Gibbs line search failed"));
        }
    }
    let mut multipliers = vec![0.0; elements];
    for (q, &k) in rows.iter().enumerate() {
        multipliers[k] = pi[q];
    }
    Ok(GibbsSolution {
        moles: y.iter().map(|v| AmountOfSubstance::new(v.exp())).collect(),
        multipliers,
        iterations,
    })
}

/// Indices of a maximal set of linearly independent element columns of the composition matrix
/// (Gram–Schmidt with a relative tolerance). Dependent elements are dropped.
fn independent_elements(species: &[SpeciesThermo], elements: usize) -> Vec<usize> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut kept = Vec::new();
    for k in 0..elements {
        let mut v: Vec<f64> = species
            .iter()
            .map(|s| f64::from(s.composition[k]))
            .collect();
        let norm0 = inf_norm(&v);
        if norm0 == 0.0 {
            continue;
        }
        for q in &basis {
            let dot: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
            for (a, b) in v.iter_mut().zip(q) {
                *a -= dot * b;
            }
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 1.0e-9 * norm0.max(1.0) {
            basis.push(v.iter().map(|a| a / norm).collect());
            kept.push(k);
        }
    }
    kept
}

/// `ln N_gas` and `ln N_condensed`, with `N_phase = 0` replaced by 1 to avoid `ln 0`.
fn phase_logs(n: &[f64], gas: &[bool]) -> (f64, f64) {
    let (ng, nc) = phase_totals(n, gas);
    (ng.ln(), nc.ln())
}

fn phase_totals(n: &[f64], gas: &[bool]) -> (f64, f64) {
    let mut ng = 0.0;
    let mut nc = 0.0;
    for (&x, &is_gas) in n.iter().zip(gas) {
        if is_gas {
            ng += x;
        } else {
            nc += x;
        }
    }
    (ng.max(f64::MIN_POSITIVE), nc.max(f64::MIN_POSITIVE))
}

fn inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |a, x| a.max(x.abs()))
}
