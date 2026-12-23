//! J2（フォン・ミーゼス）の弾塑性：等方硬化と移動硬化、戻し写像と整合接線。
//!
//! 定式化（小ひずみ、Prandtl–Reuss の流れ則、Prager の移動硬化）：
//!
//! - ε = ε_e + ε_p、体積は弾性 p = K tr ε、偏差は s = 2 G dev(ε_e)。
//! - 降伏関数 f = √(3/2) ‖ξ‖ − σ_Y(ε̄_p)、ξ = dev σ − α（α は背応力）。
//! - 流れ則 Δε_p = √(3/2) Δλ n̂、n̂ = ξ_tr / ‖ξ_tr‖。相当塑性ひずみ ε̄_p ← ε̄_p + Δλ。
//! - 移動硬化（Prager）：Δα = (2/3) C Δε_p。
//! - 硬化則：線形 σ_Y = σ_Y0 + H ε̄、Voce 型 σ_Y = σ_Y0 + Q(1 − e^{−b ε̄})。
//!
//! 戻し写像（後退オイラー）は、線形硬化なら閉じた形、Voce 型ではニュートン法で解く。
//! 整合接線は戻し写像の線形化から導出し、数値微分と照合する（試験を参照）。
//!
//! 参照：Simo & Hughes, *Computational Inelasticity* (1998)、戻し写像の節（本文は確認していない、unverified）。
//!
//! Terms: PH-04-002 PH-04-006 PH-04-007 PH-04-029

use echo_core::units::{Dimensionless, Pressure};

use super::{
    InelasticError, RAW_ZERO, Raw3, Result, SymTensor, add, dev, dot, identity, norm, raw_strain,
    scale, sub, trace, typed_strain, typed_stress,
};

/// Isotropic hardening law for the yield stress as a function of the equivalent plastic strain.
///
/// Terms: PH-04-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IsotropicHardening {
    /// No isotropic hardening (perfect plasticity).
    None,
    /// `σ_Y = σ_Y0 + H ε̄_p`, with `H` the linear hardening modulus (Pa).
    Linear {
        /// Hardening modulus `H` (Pa, must not be negative).
        modulus: Pressure,
    },
    /// Voce saturation law `σ_Y = σ_Y0 + Q (1 − exp(−b ε̄_p))`.
    Voce {
        /// Saturation increment `Q` (Pa, must not be negative).
        saturation_stress: Pressure,
        /// Saturation rate `b` (dimensionless, must not be negative).
        rate: Dimensionless,
    },
}

/// Parameters of the J2 elastoplastic material point.
///
/// Terms: PH-04-002 PH-04-006 PH-04-007
#[derive(Debug, Clone, PartialEq)]
pub struct J2Model {
    /// Bulk modulus `K` (Pa).
    pub bulk_modulus: Pressure,
    /// Shear modulus `G` (Pa).
    pub shear_modulus: Pressure,
    /// Initial yield stress `σ_Y0` (Pa), the uniaxial yield stress.
    pub initial_yield_stress: Pressure,
    /// Isotropic hardening law.
    pub isotropic: IsotropicHardening,
    /// Prager kinematic hardening constant `C` (Pa): `Δα = (2/3) C Δε_p`.
    pub kinematic_modulus: Pressure,
}

/// History of one material point (total strain, plastic strain, back stress, hardening variable).
///
/// Terms: PH-04-002
#[derive(Debug, Clone, PartialEq)]
pub struct J2State {
    total_strain: Raw3,
    plastic_strain: Raw3,
    back_stress: Raw3,
    eq_plastic_strain: f64,
}

impl J2State {
    /// Total strain of the material point.
    ///
    /// Terms: PH-04-002
    pub fn total_strain(&self) -> SymTensor<Dimensionless> {
        typed_strain(&self.total_strain)
    }

    /// Plastic strain tensor `ε_p`.
    ///
    /// Terms: PH-04-002
    pub fn plastic_strain(&self) -> SymTensor<Dimensionless> {
        typed_strain(&self.plastic_strain)
    }

    /// Equivalent plastic strain `ε̄_p`.
    ///
    /// Terms: PH-04-007
    pub fn equivalent_plastic_strain(&self) -> Dimensionless {
        Dimensionless::new(self.eq_plastic_strain)
    }

    /// Back stress `α` (Pa).
    ///
    /// Terms: PH-04-007
    pub fn back_stress(&self) -> SymTensor<Pressure> {
        typed_stress(&self.back_stress)
    }
}

/// Consistent (algorithmic) tangent of the return map at one step.
///
/// Terms: PH-04-002
#[derive(Debug, Clone, PartialEq)]
pub struct ConsistentTangent {
    bulk: f64,
    shear: f64,
    plastic: Option<PlasticLinearization>,
}

#[derive(Debug, Clone, PartialEq)]
struct PlasticLinearization {
    normal: Raw3,
    /// `√(3/2) · 2G / D`, where `D = (3/2) μ + H` is the consistency denominator.
    a: f64,
    /// `2 G Δλ / ‖ξ_tr‖`.
    beta: f64,
    shear: f64,
}

impl ConsistentTangent {
    /// Applies the tangent to a strain increment, returning the stress increment (Pa).
    ///
    /// Terms: PH-04-002
    pub fn apply(&self, strain_increment: &SymTensor<Dimensionless>) -> SymTensor<Pressure> {
        let de = raw_strain(strain_increment);
        let dv = dev(&de);
        let vol = scale(&identity(), self.bulk * trace(&de));
        let dev_part = match &self.plastic {
            None => scale(&dv, 2.0 * self.shear),
            Some(p) => {
                let nd = dot(&p.normal, &dv);
                let c1 = 1.0 - 1.5_f64.sqrt() * p.beta;
                let c2 = 1.5_f64.sqrt() * (p.a - p.beta);
                let g = 2.0 * p.shear;
                add(&scale(&dv, g * c1), &scale(&p.normal, -g * c2 * nd))
            }
        };
        typed_stress(&add(&dev_part, &vol))
    }
}

/// Result of one strain-driven update.
///
/// Terms: PH-04-002
#[derive(Debug, Clone, PartialEq)]
pub struct Response {
    /// Stress after the step.
    pub stress: SymTensor<Pressure>,
    /// Consistent tangent at this step.
    pub tangent: ConsistentTangent,
    /// Whether the step was plastic (`Δλ > 0`).
    pub plastic: bool,
}

impl J2Model {
    /// Creates a model from Young's modulus and Poisson's ratio, and checks the parameters.
    ///
    /// Terms: PH-04-002
    pub fn from_elastic_constants(
        youngs_modulus: Pressure,
        poisson_ratio: Dimensionless,
        initial_yield_stress: Pressure,
        isotropic: IsotropicHardening,
        kinematic_modulus: Pressure,
    ) -> Result<Self> {
        let e = youngs_modulus.value();
        let nu = poisson_ratio.value();
        if e <= 0.0 {
            return Err(InelasticError::InvalidParameter(
                "Young's modulus must be positive",
            ));
        }
        if !(-1.0 < nu && nu < 0.5) {
            return Err(InelasticError::OutOfRange(
                "Poisson's ratio must lie in (-1, 0.5)",
            ));
        }
        if initial_yield_stress.value() <= 0.0 {
            return Err(InelasticError::InvalidParameter(
                "yield stress must be positive",
            ));
        }
        if kinematic_modulus.value() < 0.0 {
            return Err(InelasticError::InvalidParameter(
                "kinematic modulus must not be negative",
            ));
        }
        match isotropic {
            IsotropicHardening::None => {}
            IsotropicHardening::Linear { modulus } => {
                if modulus.value() < 0.0 {
                    return Err(InelasticError::InvalidParameter(
                        "hardening modulus must not be negative",
                    ));
                }
            }
            IsotropicHardening::Voce {
                saturation_stress,
                rate,
            } => {
                if saturation_stress.value() < 0.0 || rate.value() < 0.0 {
                    return Err(InelasticError::InvalidParameter(
                        "Voce parameters must not be negative",
                    ));
                }
            }
        }
        let k = e / (3.0 * (1.0 - 2.0 * nu));
        let g = e / (2.0 * (1.0 + nu));
        Ok(Self {
            bulk_modulus: Pressure::new(k),
            shear_modulus: Pressure::new(g),
            initial_yield_stress,
            isotropic,
            kinematic_modulus,
        })
    }

    /// Young's modulus `E = 9KG / (3K + G)` (Pa).
    ///
    /// Terms: PH-04-001
    pub fn youngs_modulus(&self) -> Pressure {
        let k = self.bulk_modulus.value();
        let g = self.shear_modulus.value();
        Pressure::new(9.0 * k * g / (3.0 * k + g))
    }

    /// Unloaded virgin state.
    ///
    /// Terms: PH-04-002
    pub fn initial_state(&self) -> J2State {
        J2State {
            total_strain: RAW_ZERO,
            plastic_strain: RAW_ZERO,
            back_stress: RAW_ZERO,
            eq_plastic_strain: 0.0,
        }
    }

    /// Yield stress `σ_Y(ε̄)` and its derivative `H(ε̄) = dσ_Y/dε̄`.
    fn hardening(&self, eq: f64) -> (f64, f64) {
        let s0 = self.initial_yield_stress.value();
        match self.isotropic {
            IsotropicHardening::None => (s0, 0.0),
            IsotropicHardening::Linear { modulus } => {
                let h = modulus.value();
                (s0 + h * eq, h)
            }
            IsotropicHardening::Voce {
                saturation_stress,
                rate,
            } => {
                let q = saturation_stress.value();
                let b = rate.value();
                let decay = (-b * eq).exp();
                (s0 + q * (1.0 - decay), q * b * decay)
            }
        }
    }

    /// Updates the material point with a new total strain (strain-driven).
    ///
    /// Terms: PH-04-002 PH-04-006 PH-04-007
    pub fn step(&self, state: &mut J2State, strain: &SymTensor<Dimensionless>) -> Result<Response> {
        let (stress, tangent, plastic) = self.step_raw(state, raw_strain(strain))?;
        Ok(Response {
            stress: typed_stress(&stress),
            tangent,
            plastic,
        })
    }

    /// Raw-valued step: returns the stress (Pa), the tangent, and whether it yielded.
    fn step_raw(&self, state: &mut J2State, eps: Raw3) -> Result<(Raw3, ConsistentTangent, bool)> {
        let k = self.bulk_modulus.value();
        let g = self.shear_modulus.value();
        let c = self.kinematic_modulus.value();
        let trial_elastic = sub(&eps, &state.plastic_strain);
        let s_tr = scale(&dev(&trial_elastic), 2.0 * g);
        let p = k * trace(&eps);
        let xi_tr = sub(&s_tr, &state.back_stress);
        let xi_norm = norm(&xi_tr);
        let sqrt32 = 1.5_f64.sqrt();
        let q_tr = sqrt32 * xi_norm;
        let (sy_n, _) = self.hardening(state.eq_plastic_strain);

        let elastic = ConsistentTangent {
            bulk: k,
            shear: g,
            plastic: None,
        };
        state.total_strain = eps;
        if q_tr <= sy_n {
            let stress = add(&s_tr, &scale(&identity(), p));
            return Ok((stress, elastic, false));
        }

        // Consistency condition: q_tr − (3/2) μ Δλ − σ_Y(ε̄_n + Δλ) = 0, μ = 2G + (2/3) C.
        let mu = 2.0 * g + 2.0 * c / 3.0;
        let dlambda = self.solve_dlambda(q_tr, state.eq_plastic_strain, mu)?;
        let n_hat = scale(&xi_tr, 1.0 / xi_norm);
        let d_eps_p = scale(&n_hat, sqrt32 * dlambda);
        state.plastic_strain = add(&state.plastic_strain, &d_eps_p);
        state.back_stress = add(&state.back_stress, &scale(&d_eps_p, 2.0 * c / 3.0));
        state.eq_plastic_strain += dlambda;
        let s_new = sub(&s_tr, &scale(&d_eps_p, 2.0 * g));
        let (_, h) = self.hardening(state.eq_plastic_strain);
        let denom = 1.5 * mu + h;
        let tangent = ConsistentTangent {
            bulk: k,
            shear: g,
            plastic: Some(PlasticLinearization {
                normal: n_hat,
                a: sqrt32 * 2.0 * g / denom,
                beta: 2.0 * g * dlambda / xi_norm,
                shear: g,
            }),
        };
        Ok((add(&s_new, &scale(&identity(), p)), tangent, true))
    }

    /// Solves the scalar consistency equation `q_tr − (3/2) μ Δλ − σ_Y(ε̄_n + Δλ) = 0` for `Δλ`.
    ///
    /// The residual is convex and decreasing for hardening laws with a concave yield stress,
    /// so Newton iteration from `Δλ = 0` converges monotonically from the left.
    fn solve_dlambda(&self, q_tr: f64, eq_n: f64, mu: f64) -> Result<f64> {
        let coeff = 1.5 * mu;
        let mut x = 0.0_f64;
        for _ in 0..200 {
            let (sy, h) = self.hardening(eq_n + x);
            let r = q_tr - coeff * x - sy;
            if r.abs() <= 1e-13 * q_tr.abs().max(1.0) {
                return Ok(x);
            }
            x += r / (coeff + h);
        }
        Err(InelasticError::NoConvergence("plastic multiplier"))
    }

    /// Uniaxial-stress driver: prescribes the axial strain and sets the lateral stresses to zero
    /// by solving for the lateral strain (`ε_22 = ε_33`). Returns the axial stress (Pa).
    ///
    /// Terms: PH-04-002 PH-04-029
    pub fn uniaxial_stress_step(
        &self,
        state: &mut J2State,
        axial: Dimensionless,
    ) -> Result<Pressure> {
        let a = axial.value();
        let e = self.youngs_modulus().value();
        let tol = 1e-12 * e;
        let eval = |lat: f64| -> Result<(f64, J2State, Raw3)> {
            let mut trial = state.clone();
            let eps: Raw3 = [[a, 0.0, 0.0], [0.0, lat, 0.0], [0.0, 0.0, lat]];
            let (s, _, _) = self.step_raw(&mut trial, eps)?;
            Ok((s[1][1], trial, s))
        };
        let mut x0 = -0.3 * a;
        let mut x1 = x0 + 1e-3 * (a.abs() + 1e-6);
        let (mut f0, _, _) = eval(x0)?;
        let (mut f1, mut st1, mut s1) = eval(x1)?;
        for _ in 0..100 {
            if f1.abs() <= tol {
                *state = st1;
                return Ok(Pressure::new(s1[0][0]));
            }
            let denom = f1 - f0;
            if denom == 0.0 {
                break;
            }
            let x2 = x1 - f1 * (x1 - x0) / denom;
            x0 = x1;
            f0 = f1;
            x1 = x2;
            let (f, st, s) = eval(x1)?;
            f1 = f;
            st1 = st;
            s1 = s;
        }
        if f1.abs() <= tol {
            *state = st1;
            return Ok(Pressure::new(s1[0][0]));
        }
        Err(InelasticError::NoConvergence(
            "uniaxial stress lateral strain",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elastic_constants_are_consistent() {
        let m = J2Model::from_elastic_constants(
            Pressure::new(200.0e9),
            Dimensionless::new(0.3),
            Pressure::new(250.0e6),
            IsotropicHardening::None,
            Pressure::new(0.0),
        )
        .expect("valid");
        assert!((m.youngs_modulus().value() - 200.0e9).abs() < 1.0);
    }
}
