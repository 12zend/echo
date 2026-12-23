//! くびれ（ネッキング）：コンシデールの条件と引張の最大荷重。
//!
//! 体積一定の一軸引張。真応力 σ = F / A、真ひずみ ε = ln(1 + e)（e は工学ひずみ）、
//! 断面積 A = A_0 e^{−ε}。荷重 F(ε) = σ(ε) A_0 e^{−ε} の極値は
//!
//! dF/dε = A_0 e^{−ε} (σ′(ε) − σ(ε)) = 0
//!
//! すなわち、真応力が硬化の傾きに等しくなる点（コンシデールの条件）で最大荷重となる。
//! べき乗則 σ = K ε^n では ε_c = n、F_max = A_0 K n^n e^{−n}、
//! その時の工学ひずみは e^n − 1 である（導出は上式より）。
//!
//! 一般の硬化則は、コンシデールの条件を二分法で解く。
//!
//! Terms: PH-04-030 PH-04-002

use echo_core::units::{Area, Dimensionless, Force, Pressure};

use super::{InelasticError, Result};

/// Power-law hardening `σ = K ε^n` (true stress and true strain).
///
/// Terms: PH-04-030
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerLawHardening {
    /// Strength coefficient `K` (Pa).
    pub strength_coefficient: Pressure,
    /// Strain-hardening exponent `n` (dimensionless, in (0, 1]).
    pub exponent: Dimensionless,
}

impl PowerLawHardening {
    /// Creates the hardening law after checking that `K > 0` and `0 < n ≤ 1`.
    ///
    /// Terms: PH-04-030
    pub fn new(strength_coefficient: Pressure, exponent: Dimensionless) -> Result<Self> {
        if strength_coefficient.value() <= 0.0 {
            return Err(InelasticError::InvalidParameter(
                "strength coefficient must be positive",
            ));
        }
        let n = exponent.value();
        if !(n > 0.0 && n <= 1.0) {
            return Err(InelasticError::OutOfRange(
                "hardening exponent must lie in (0, 1]",
            ));
        }
        Ok(Self {
            strength_coefficient,
            exponent,
        })
    }

    /// True stress `σ(ε) = K ε^n`.
    ///
    /// Terms: PH-04-030
    pub fn true_stress(&self, strain: Dimensionless) -> Pressure {
        Pressure::new(
            self.strength_coefficient.value() * strain.value().max(0.0).powf(self.exponent.value()),
        )
    }

    /// Slope `σ′(ε) = n K ε^{n−1}` of the hardening law.
    ///
    /// Terms: PH-04-030
    pub fn hardening_slope(&self, strain: Dimensionless) -> Pressure {
        let n = self.exponent.value();
        let e = strain.value().max(f64::MIN_POSITIVE);
        Pressure::new(n * self.strength_coefficient.value() * e.powf(n - 1.0))
    }

    /// Engineering load `F(ε) = σ(ε) A_0 e^{−ε}` at the true strain `ε`.
    ///
    /// Terms: PH-04-030
    pub fn load_at(&self, initial_area: Area, strain: Dimensionless) -> Force {
        Force::new(
            self.true_stress(strain).value() * initial_area.value() * (-strain.value()).exp(),
        )
    }

    /// Analytic true strain at necking, `ε_c = n` (Considère's condition for a power law).
    ///
    /// Terms: PH-04-030
    pub fn necking_strain(&self) -> Dimensionless {
        self.exponent
    }

    /// Analytic maximum engineering load `F_max = A_0 K n^n e^{−n}`.
    ///
    /// Terms: PH-04-030
    pub fn maximum_load(&self, initial_area: Area) -> Force {
        let n = self.exponent.value();
        Force::new(
            initial_area.value() * self.strength_coefficient.value() * n.powf(n) * (-n).exp(),
        )
    }
}

/// Solves Considère's condition `σ′(ε) = σ(ε)` by bisection on a bracket `[lo, hi]`
/// where `σ′ − σ` changes sign.
///
/// Terms: PH-04-030
pub fn considere_strain_by_bisection(
    stress: impl Fn(Dimensionless) -> Pressure,
    slope: impl Fn(Dimensionless) -> Pressure,
    bracket: (Dimensionless, Dimensionless),
) -> Result<Dimensionless> {
    let g = |e: f64| slope(Dimensionless::new(e)).value() - stress(Dimensionless::new(e)).value();
    let (mut a, mut b) = (bracket.0.value(), bracket.1.value());
    if a.is_nan() || b.is_nan() || a >= b {
        return Err(InelasticError::InvalidParameter(
            "bracket must satisfy lo < hi",
        ));
    }
    let (ga, gb) = (g(a), g(b));
    if ga.signum() == gb.signum() {
        return Err(InelasticError::OutOfRange(
            "no sign change of σ′ − σ in the bracket",
        ));
    }
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        let gm = g(m);
        if gm == 0.0 || (b - a) <= 1e-15 * m.abs().max(1.0) {
            return Ok(Dimensionless::new(m));
        }
        if gm.signum() == ga.signum() {
            a = m;
        } else {
            b = m;
        }
    }
    Err(InelasticError::NoConvergence("Considère bisection"))
}
