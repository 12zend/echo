//! Aqueous acid–base equilibria: weak, polyprotic and buffered solutions, and titration.
//!
//! The proton (charge) balance is solved for `[H⁺]`. For an acid `H_nA` of total
//! concentration `C` with stepwise constants `K_a1 … K_an` (pKₐ values), the fraction of the
//! species with `j` protons removed is `α_j = K_j h^(n−j) / Σ_k K_k h^(n−k)`, with
//! `K_0 = 1` and `K_j = ∏_{i≤j} K_ai`. The charge balance with a net added strong base `B`
//! (negative for a strong acid) is
//! `h + B = K_w/h + C · n̄(h)`, where `n̄ = Σ_j j α_j` and `h = [H⁺]`.
//! The left side increases and the right side decreases monotonically with `h`, so the root
//! is unique and is found by bisection in `log₁₀ h`.
//!
//! Activity coefficients are 1 (ideal dilute solution). The Debye–Hückel or Davies corrections
//! (cards PH-11-014 T2) are not applied; the model is valid only for low ionic strength.
//! A strong acid is represented by a very small pKₐ (for example −10).
//!
//! Buffer capacity `β = dB/dpH = ln10 · [C Var(j) + [H⁺] + K_w/[H⁺]]`, where `Var(j)` is the
//! variance of the protonation-level distribution. For a monoprotic acid this is the standard
//! Van Slyke form `2.303 (C K_a h/(K_a+h)² + h + K_w/h)` (Van Slyke, *J. Biol. Chem.* 52, 525 (1922);
//! source text unverified).
//!
//! Terms: PH-11-014, PH-11-015, PH-11-041

use echo_core::units::{Dimensionless, Volume};

use super::{KineticsError, KineticsResult};
use crate::electrochemistry::units::Concentration;

/// Acid (possibly polyprotic) of a given total concentration.
///
/// Terms: PH-11-014
#[derive(Debug, Clone, PartialEq)]
pub struct ProtolyteSystem {
    /// Stepwise pKₐ values, in the order of removal.
    pka: Vec<f64>,
    /// Total acid concentration `C` (mol m⁻³).
    total: f64,
}

impl ProtolyteSystem {
    /// Creates an acid with the given stepwise pKₐ values and total concentration.
    ///
    /// # Errors
    ///
    /// Returns [`KineticsError::InvalidInput`] for an empty list, non-finite values, or a
    /// negative total concentration.
    ///
    /// Terms: PH-11-014
    pub fn new(pka: &[Dimensionless], total: Concentration) -> KineticsResult<Self> {
        if pka.is_empty() || pka.iter().any(|p| !p.value().is_finite()) {
            return Err(KineticsError::InvalidInput(
                "pKa values must be finite and non-empty",
            ));
        }
        if !(total.value().is_finite() && total.value() >= 0.0) {
            return Err(KineticsError::InvalidInput(
                "total concentration must be finite and non-negative",
            ));
        }
        Ok(Self {
            pka: pka.iter().map(|p| p.value()).collect(),
            total: total.value(),
        })
    }

    /// Number of dissociable protons.
    #[must_use]
    pub fn protons(&self) -> usize {
        self.pka.len()
    }
}

/// Speciation of an aqueous solution at equilibrium.
///
/// Terms: PH-11-014
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AqueousState {
    /// `pH = −log₁₀ [H⁺]`.
    pub ph: Dimensionless,
    /// `[H⁺]`.
    pub h_plus: Concentration,
    /// `[OH⁻]`.
    pub oh_minus: Concentration,
}

/// Solves the proton balance for a solution of `system` with a net added strong base
/// `net_base` (positive for base, negative for strong acid) at `pK_w`.
///
/// # Errors
///
/// Returns [`KineticsError::InvalidInput`] for non-finite inputs or when the balance has no
/// sign change in `[H⁺] ∈ [10⁻¹⁶, 10²]` mol m⁻³ (outside the model range).
///
/// Terms: PH-11-014, PH-11-015
pub fn solve_ph(
    system: &ProtolyteSystem,
    net_base: Concentration,
    pkw: Dimensionless,
) -> KineticsResult<AqueousState> {
    if !net_base.value().is_finite() || !pkw.value().is_finite() {
        return Err(KineticsError::InvalidInput(
            "net base and pKw must be finite",
        ));
    }
    // Internally all concentrations are in mol L⁻¹, the standard state of pKa and pKw.
    let kw = 10.0_f64.powf(-pkw.value());
    let base = net_base.value() / MOL_PER_M3_PER_MOLAR;
    let total = system.total / MOL_PER_M3_PER_MOLAR;
    let f = |x: f64| {
        let h = 10.0_f64.powf(x);
        let (nbar, _) = protonation_moments(system, h);
        h + base - kw / h - total * nbar
    };
    let (mut lo, mut hi) = (-16.0_f64, 2.0_f64);
    if !(f(lo) < 0.0 && f(hi) > 0.0) {
        return Err(KineticsError::InvalidInput(
            "proton balance has no root in the model range",
        ));
    }
    for _ in 0..300 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1.0e-15 {
            break;
        }
    }
    let h = 10.0_f64.powf(0.5 * (lo + hi));
    Ok(AqueousState {
        ph: Dimensionless::new(-h.log10()),
        h_plus: Concentration::new(h * MOL_PER_M3_PER_MOLAR),
        oh_minus: Concentration::new(kw / h * MOL_PER_M3_PER_MOLAR),
    })
}

/// Conversion factor: 1 mol L⁻¹ = 1000 mol m⁻³.
const MOL_PER_M3_PER_MOLAR: f64 = 1000.0;

/// Buffer capacity `β = dB/dpH` (mol m⁻³ per pH unit) of the solution at `net_base`.
///
/// # Errors
///
/// Propagates the errors of [`solve_ph`].
///
/// Terms: PH-11-041
pub fn buffer_capacity(
    system: &ProtolyteSystem,
    net_base: Concentration,
    pkw: Dimensionless,
) -> KineticsResult<Concentration> {
    let state = solve_ph(system, net_base, pkw)?;
    let h = state.h_plus.value() / MOL_PER_M3_PER_MOLAR;
    let kw = 10.0_f64.powf(-pkw.value());
    let (_, variance) = protonation_moments(system, h);
    let ln10 = std::f64::consts::LN_10;
    // β = ln10 [C Var + h + K_w/h]; the water terms are in mol L⁻¹, converted to mol m⁻³.
    Ok(Concentration::new(
        ln10 * (system.total * variance + MOL_PER_M3_PER_MOLAR * (h + kw / h)),
    ))
}

/// One point of a titration curve.
///
/// Terms: PH-11-015
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TitrationPoint {
    /// Titrant volume added.
    pub titrant_volume: Volume,
    /// pH of the mixture.
    pub ph: Dimensionless,
}

/// Titrates `sample_volume` of the acid `analyte` (total concentration `analyte_total`,
/// pKₐ values in `pka`) with a strong base of concentration `titrant`, at each titrant volume.
///
/// # Errors
///
/// Propagates the input and solver errors.
///
/// Terms: PH-11-015
pub fn titrate(
    pka: &[Dimensionless],
    analyte_total: Concentration,
    sample_volume: Volume,
    titrant: Concentration,
    titrant_volumes: &[Volume],
    pkw: Dimensionless,
) -> KineticsResult<Vec<TitrationPoint>> {
    let v0 = sample_volume.value();
    if !(v0 > 0.0 && titrant.value() >= 0.0) {
        return Err(KineticsError::InvalidInput(
            "sample volume must be positive",
        ));
    }
    titrant_volumes
        .iter()
        .map(|vt| {
            let vt = vt.value();
            if vt.is_nan() || vt < 0.0 {
                return Err(KineticsError::InvalidInput(
                    "titrant volume must be non-negative",
                ));
            }
            let total_volume = v0 + vt;
            let diluted = Concentration::new(analyte_total.value() * v0 / total_volume);
            let system = ProtolyteSystem::new(pka, diluted)?;
            let added = Concentration::new(titrant.value() * vt / total_volume);
            let state = solve_ph(&system, added, pkw)?;
            Ok(TitrationPoint {
                titrant_volume: Volume::new(vt),
                ph: state.ph,
            })
        })
        .collect()
}

/// Equivalence volume of a titration with a strong base: `V_eq = n C V_0 / c_titrant`,
/// where `n` is the number of protons of the acid.
///
/// Terms: PH-11-015
///
/// # Errors
///
/// Returns [`KineticsError::InvalidInput`] when the titrant concentration is not positive.
pub fn equivalence_volume(
    system: &ProtolyteSystem,
    sample_volume: Volume,
    titrant: Concentration,
) -> KineticsResult<Volume> {
    if titrant.value().is_nan() || titrant.value() <= 0.0 {
        return Err(KineticsError::InvalidInput(
            "titrant concentration must be positive",
        ));
    }
    let n = system.protons() as f64;
    Ok(Volume::new(
        n * system.total * sample_volume.value() / titrant.value(),
    ))
}

/// Mean protonation level `n̄` and its variance for the acid at `[H⁺] = h`.
fn protonation_moments(system: &ProtolyteSystem, h: f64) -> (f64, f64) {
    let n = system.pka.len();
    // w_j = K_j h^(n−j), with K_j = ∏_{i<j} K_ai.
    let mut weights = Vec::with_capacity(n + 1);
    let mut k_j = 1.0_f64;
    for j in 0..=n {
        if j > 0 {
            k_j *= 10.0_f64.powf(-system.pka[j - 1]);
        }
        weights.push(k_j * h.powi(i32::try_from(n - j).unwrap_or(0)));
    }
    let sum: f64 = weights.iter().sum();
    let mean: f64 = weights
        .iter()
        .enumerate()
        .map(|(j, w)| j as f64 * w)
        .sum::<f64>()
        / sum;
    let second: f64 = weights
        .iter()
        .enumerate()
        .map(|(j, w)| (j as f64) * (j as f64) * w)
        .sum::<f64>()
        / sum;
    (mean, second - mean * mean)
}
