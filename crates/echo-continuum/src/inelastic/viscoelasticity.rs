//! 一般化マクスウェル模型（プロニー級数）の 3 次元の材料点。
//!
//! 構成則：
//! - 体積は弾性：p = K tr(ε)。
//! - 偏差は並列の要素の和：s = 2 G_∞ e + Σ_k h_k、e = dev(ε)。
//! - 各枝の内部変数（偏差応力の寄与）は ḣ_k = −h_k / τ_k + 2 G_k ė。
//!
//! 時間積分（指数積分）：ひずみ増分の中で ε が直線的に変わると仮定すると、
//! 枝 k の更新は次の式で正確になる（直線の載荷に対して誤差ゼロ）。
//!
//! - α_k = exp(−Δt / τ_k)
//! - β_k = (1 − α_k) τ_k / Δt
//! - h_k ← α_k h_k + 2 G_k β_k Δe
//!
//! α_k ∈ (0, 1) なので、Δt が τ_k より長くても更新は安定である。
//!
//! 参照：Simo & Hughes, *Computational Inelasticity* (1998)、指数積分の節。
//! 本文は確認していない（unverified）。
//!
//! 試験に使う材料値はすべて「試験用（現実値ではない）」であり、テストの中に書く。
//!
//! Terms: PH-04-003 PH-04-004 PH-04-005

use echo_core::units::{Dimensionless, Pressure, Seconds};

use super::{
    InelasticError, RAW_ZERO, Raw3, Result, SymTensor, add, dev, raw_strain, scale, sub, trace,
    typed_strain, typed_stress,
};

/// One Maxwell branch of the generalized Maxwell (Prony) model.
///
/// Terms: PH-04-003
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PronyBranch {
    /// Shear modulus of the branch spring `G_k` (Pa).
    pub shear_modulus: Pressure,
    /// Relaxation time `τ_k` (s).
    pub relaxation_time: Seconds,
}

/// Generalized Maxwell model: bulk spring, equilibrium shear spring, and Maxwell branches.
///
/// Terms: PH-04-003 PH-04-004 PH-04-005
#[derive(Debug, Clone, PartialEq)]
pub struct ViscoelasticModel {
    /// Bulk modulus `K` (Pa), elastic and without relaxation.
    pub bulk_modulus: Pressure,
    /// Equilibrium shear modulus `G_∞` (Pa), the spring that never relaxes.
    pub equilibrium_shear_modulus: Pressure,
    /// Maxwell branches.
    pub branches: Vec<PronyBranch>,
}

/// History state of one material point.
///
/// Terms: PH-04-003
#[derive(Debug, Clone, PartialEq)]
pub struct ViscoelasticState {
    strain: Raw3,
    branch_stress: Vec<Raw3>,
}

impl ViscoelasticState {
    /// Total strain of the material point.
    ///
    /// Terms: PH-04-003
    pub fn strain(&self) -> SymTensor<Dimensionless> {
        typed_strain(&self.strain)
    }
}

impl ViscoelasticModel {
    /// Creates a model and checks that every parameter is physical.
    ///
    /// Terms: PH-04-003
    pub fn new(
        bulk_modulus: Pressure,
        equilibrium_shear_modulus: Pressure,
        branches: Vec<PronyBranch>,
    ) -> Result<Self> {
        if bulk_modulus.value() <= 0.0 {
            return Err(InelasticError::InvalidParameter(
                "bulk modulus must be positive",
            ));
        }
        if equilibrium_shear_modulus.value() < 0.0 {
            return Err(InelasticError::InvalidParameter(
                "equilibrium shear modulus must not be negative",
            ));
        }
        for b in &branches {
            if b.shear_modulus.value() < 0.0 {
                return Err(InelasticError::InvalidParameter(
                    "branch modulus must not be negative",
                ));
            }
            if b.relaxation_time.value() <= 0.0 {
                return Err(InelasticError::InvalidParameter(
                    "relaxation time must be positive",
                ));
            }
        }
        Ok(Self {
            bulk_modulus,
            equilibrium_shear_modulus,
            branches,
        })
    }

    /// Unloaded state with zero history.
    ///
    /// Terms: PH-04-003
    pub fn initial_state(&self) -> ViscoelasticState {
        ViscoelasticState {
            strain: RAW_ZERO,
            branch_stress: vec![RAW_ZERO; self.branches.len()],
        }
    }

    /// Exact exponential update coefficients `(α_k, β_k)` for a step of length `dt`.
    fn coefficients(&self, dt: f64) -> Result<Vec<(f64, f64)>> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(InelasticError::InvalidParameter(
                "time step must be positive",
            ));
        }
        Ok(self
            .branches
            .iter()
            .map(|b| {
                let tau = b.relaxation_time.value();
                let x = dt / tau;
                // β = (1 − e^{−x}) / x, written with expm1 to keep precision for small x.
                (f64::exp(-x), -(-x).exp_m1() / x)
            })
            .collect())
    }

    /// Advances the history with a strain increment `d_strain` over `dt`.
    fn advance(&self, state: &mut ViscoelasticState, new_strain: Raw3, coeff: &[(f64, f64)]) {
        let de = dev(&sub(&new_strain, &state.strain));
        for ((h, branch), (alpha, beta)) in state
            .branch_stress
            .iter_mut()
            .zip(&self.branches)
            .zip(coeff)
        {
            let g = branch.shear_modulus.value();
            *h = add(&scale(h, *alpha), &scale(&de, 2.0 * g * beta));
        }
        state.strain = new_strain;
    }

    /// Updates the material point with a new total strain at time step `dt`, and returns the stress.
    ///
    /// Terms: PH-04-003 PH-04-005
    pub fn step(
        &self,
        state: &mut ViscoelasticState,
        strain: &SymTensor<Dimensionless>,
        dt: Seconds,
    ) -> Result<SymTensor<Pressure>> {
        let coeff = self.coefficients(dt.value())?;
        self.advance(state, raw_strain(strain), &coeff);
        Ok(typed_stress(&self.stress_of(state)))
    }

    /// Stress from the current state (raw Pa).
    fn stress_of(&self, state: &ViscoelasticState) -> Raw3 {
        let eps = state.strain;
        let k = self.bulk_modulus.value();
        let g_inf = self.equilibrium_shear_modulus.value();
        let p = k * trace(&eps);
        let mut s = scale(&dev(&eps), 2.0 * g_inf);
        for h in &state.branch_stress {
            s = add(&s, h);
        }
        // Volumetric part p I.
        add(
            &s,
            &std::array::from_fn(|i| std::array::from_fn(|j| if i == j { p } else { 0.0 })),
        )
    }

    /// Pure shear with a prescribed shear stress `τ_xy` over `dt`.
    ///
    /// Returns the engineering shear strain `γ_xy = 2 ε_xy` after the step. Used for the
    /// creep test. Only `τ_xy` is prescribed, and the other stress components stay zero.
    ///
    /// Terms: PH-04-004
    pub fn shear_stress_step(
        &self,
        state: &mut ViscoelasticState,
        shear_stress: Pressure,
        dt: Seconds,
    ) -> Result<Dimensionless> {
        let coeff = self.coefficients(dt.value())?;
        let g_inf = self.equilibrium_shear_modulus.value();
        let gamma_old = 2.0 * state.strain[0][1];
        // σ_xy(new) = G_∞ γ_old + Σ α_k h_k,xy + c Δγ, with c = G_∞ + Σ β_k G_k.
        let history: f64 = state
            .branch_stress
            .iter()
            .zip(&coeff)
            .map(|(h, (alpha, _))| alpha * h[0][1])
            .sum();
        let c = g_inf
            + self
                .branches
                .iter()
                .zip(&coeff)
                .map(|(b, (_, beta))| beta * b.shear_modulus.value())
                .sum::<f64>();
        let d_gamma = (shear_stress.value() - g_inf * gamma_old - history) / c;
        let mut new_strain = state.strain;
        new_strain[0][1] += 0.5 * d_gamma;
        new_strain[1][0] += 0.5 * d_gamma;
        self.advance(state, new_strain, &coeff);
        Ok(Dimensionless::new(2.0 * new_strain[0][1]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nonphysical_parameters() {
        let bad = ViscoelasticModel::new(
            Pressure::new(1.0e9),
            Pressure::new(1.0e6),
            vec![PronyBranch {
                shear_modulus: Pressure::new(1.0e6),
                relaxation_time: Seconds::new(0.0),
            }],
        );
        assert!(bad.is_err());
    }
}
