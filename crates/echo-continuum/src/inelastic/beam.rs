//! 繊維モデルによる弾塑性の梁の曲げ（平面保持、1 次元の応力状態の繊維）。
//!
//! 長方形断面（幅 b、高さ h）を n 本の繊維に分ける。中立軸からの距離 y の繊維の
//! ひずみは ε = κ y（κ は曲率、平面保持）。繊維ごとに [`J2Model`] の単軸応力の
//! 駆動（横の応力 0）で応力を求め、モーメント M = Σ σ_i y_i dA を数値的に積分する。
//!
//! 弾完全塑性（H = 0、C = 0）の長方形の解析解（参照：Timoshenko, *Strength of Materials*、
//! 本文は確認していない、unverified）：
//!
//! - 降伏モーメント M_y = σ_Y0 b h² / 6、降伏曲率 κ_y = 2 σ_Y0 / (E h)。
//! - κ ≥ κ_y で M(κ) = (3/2) M_y − (1/2) M_y (κ_y / κ)²。全塑性の極限は M_p = (3/2) M_y。
//!
//! 中点則の繊維分割の誤差は O(1/n²)。
//!
//! Terms: PH-04-002 PH-04-029

use echo_core::units::{Dimensionless, Energy, InverseLength, Length, Pressure};

use super::plasticity::{J2Model, J2State};
use super::{InelasticError, Result};

/// A rectangular section discretized into fibers of equal height.
///
/// Terms: PH-04-002
#[derive(Debug, Clone, PartialEq)]
pub struct FiberBeam {
    width: f64,
    height: f64,
    fibers: usize,
    model: J2Model,
}

impl FiberBeam {
    /// Creates a beam of width `b`, height `h`, with `n` fibers.
    ///
    /// Terms: PH-04-002
    pub fn new(width: Length, height: Length, fibers: usize, model: J2Model) -> Result<Self> {
        if width.value() <= 0.0 || height.value() <= 0.0 {
            return Err(InelasticError::InvalidParameter(
                "section dimensions must be positive",
            ));
        }
        if fibers == 0 {
            return Err(InelasticError::InvalidParameter(
                "at least one fiber is required",
            ));
        }
        Ok(Self {
            width: width.value(),
            height: height.value(),
            fibers,
            model,
        })
    }

    /// Unloaded state of every fiber.
    ///
    /// Terms: PH-04-002
    pub fn initial_states(&self) -> Vec<J2State> {
        vec![self.model.initial_state(); self.fibers]
    }

    /// Distance from the neutral axis to fiber `i` (m), positive upward.
    fn fiber_y(&self, i: usize) -> f64 {
        -0.5 * self.height + (i as f64 + 0.5) * self.height / self.fibers as f64
    }

    /// Area of one fiber (m²).
    fn fiber_area(&self) -> f64 {
        self.width * self.height / self.fibers as f64
    }

    /// Applies a curvature `κ` with plane sections and returns the bending moment (N m).
    ///
    /// `states` must hold one [`J2State`] per fiber, as returned by [`Self::initial_states`].
    /// Each fiber is updated in place with the uniaxial-stress driver (lateral stress zero).
    ///
    /// Terms: PH-04-002 PH-04-029
    pub fn apply_curvature(
        &self,
        states: &mut [J2State],
        curvature: InverseLength,
    ) -> Result<Energy> {
        if states.len() != self.fibers {
            return Err(InelasticError::InvalidParameter(
                "one state per fiber is required",
            ));
        }
        let kappa = curvature.value();
        let da = self.fiber_area();
        let mut moment = 0.0;
        for (i, st) in states.iter_mut().enumerate() {
            let y = self.fiber_y(i);
            let sigma: Pressure = self
                .model
                .uniaxial_stress_step(st, Dimensionless::new(kappa * y))?;
            moment += sigma.value() * y * da;
        }
        Ok(Energy::new(moment))
    }

    /// Fiber stresses (Pa) at the current states, from bottom to top.
    ///
    /// Terms: PH-04-029
    pub fn fiber_stresses(&self, states: &[J2State]) -> Vec<Pressure> {
        // The stress of a fiber is recomputed from its total strain and plastic strain.
        states
            .iter()
            .map(|st| {
                let total = st.total_strain().0[0][0].value();
                let plastic = st.plastic_strain().0[0][0].value();
                // Uniaxial stress relation of the lateral-zero state: σ = E (ε_11 − ε_p11).
                Pressure::new(self.model.youngs_modulus().value() * (total - plastic))
            })
            .collect()
    }

    /// Lateral position (m) of fiber `i`, for analysis.
    pub fn position(&self, i: usize) -> Length {
        Length::new(self.fiber_y(i))
    }

    /// Yield curvature `κ_y = 2 σ_Y0 / (E h)` (1/m) of the elastic-perfectly plastic beam.
    pub fn yield_curvature(&self) -> InverseLength {
        InverseLength::new(
            2.0 * self.model.initial_yield_stress.value()
                / (self.model.youngs_modulus().value() * self.height),
        )
    }
}
