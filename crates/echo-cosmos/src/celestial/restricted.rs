//! 円制限三体問題（平面、無次元）。
//!
//! 一次（質量 1 − μ）を `(−μ, 0)`、二次（質量 μ）を `(1 − μ, 0)` に置く。長さは二天体の距離、
//! 時間は二天体の平均運動の逆数で正規化する。回転座標系の有効ポテンシャルは
//!
//! `Ω(x, y) = ½(x² + y²) + (1 − μ)/r₁ + μ/r₂`
//!
//! 運動方程式（コリオリ項と遠心項を含む）は `ẍ − 2ẏ = Ω_x`、`ÿ + 2ẋ = Ω_y`。
//! ヤコビ積分 `C = 2Ω − (ẋ² + ẏ²)` は時間に依らず一定である（微分すると 0 になる）。
//!
//! ラグランジュ点は、力の釣り合い `Ω_x = 0`（共線点）と `Ω_x = Ω_y = 0`（三角点）の根。
//! 共線点は、力の式を二分法で解く経路と、Szebehely（1967）の五次多項式（距離 γ で書いたもの）を
//! 二分法で解く経路の二通りで求め、試験で比べる。L4 と L5 の線形安定性の限界は
//! `μ_R = (1 − √(23/27)) / 2 ≈ 0.0385209`（Routh の条件）。
//!
//! 出典：Szebehely, *Theory of Orbits* (1967)、Murray & Dermott, *Solar System Dynamics* (1999)。
//! 本文は未確認のため、ここに書く式は標準的な導出（力の釣り合いと特性方程式）として与える。
//! 特性方程式 `λ⁴ + λ² + (27/4) μ(1 − μ) = 0` は L4 周りの線形化から導いたものである。
//!
//! Terms: PH-18-036, PH-18-037

use super::CelestialError;
use super::integrator::integrate_rk4;

/// 共線ラグランジュ点の番号。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollinearPoint {
    /// 二天体の間。
    L1,
    /// 二次の外側。
    L2,
    /// 一次の外側。
    L3,
}

/// 五つのラグランジュ点の位置（無次元、回転座標系）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LagrangePoints {
    /// L1 の位置 (x, y)。
    pub l1: [f64; 2],
    /// L2 の位置。
    pub l2: [f64; 2],
    /// L3 の位置。
    pub l3: [f64; 2],
    /// L4 の位置（正三角形の頂点、y > 0）。
    pub l4: [f64; 2],
    /// L5 の位置（正三角形の頂点、y < 0）。
    pub l5: [f64; 2],
}

/// 円制限三体問題の定義（質量比 μ）。
///
/// Terms: PH-18-036
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestrictedProblem {
    mu: f64,
}

impl RestrictedProblem {
    /// 質量比 μ = m₂ / (m₁ + m₂) から作る。`0 < μ < 1/2` の範囲のみ受け付ける。
    ///
    /// # Errors
    /// μ が範囲の外のとき。
    ///
    /// Terms: PH-18-036
    pub fn new(mu: f64) -> Result<Self, CelestialError> {
        if !(mu > 0.0 && mu < 0.5) {
            return Err(CelestialError::InvalidParameter(
                "mu must satisfy 0 < mu < 1/2",
            ));
        }
        Ok(Self { mu })
    }

    /// 質量比 μ。
    pub fn mu(&self) -> f64 {
        self.mu
    }

    /// 有効ポテンシャル Ω(x, y)（無次元）。
    ///
    /// Terms: PH-18-036
    pub fn pseudo_potential(&self, x: f64, y: f64) -> f64 {
        let mu = self.mu;
        let r1 = ((x + mu).powi(2) + y * y).sqrt();
        let r2 = ((x - 1.0 + mu).powi(2) + y * y).sqrt();
        0.5 * (x * x + y * y) + (1.0 - mu) / r1 + mu / r2
    }

    /// 有効ポテンシャルの勾配 (Ω_x, Ω_y)。
    ///
    /// Terms: PH-18-036
    pub fn gradient(&self, x: f64, y: f64) -> [f64; 2] {
        let mu = self.mu;
        let d1 = x + mu;
        let d2 = x - 1.0 + mu;
        let r1 = (d1 * d1 + y * y).sqrt();
        let r2 = (d2 * d2 + y * y).sqrt();
        let r1_3 = r1 * r1 * r1;
        let r2_3 = r2 * r2 * r2;
        [
            x - (1.0 - mu) * d1 / r1_3 - mu * d2 / r2_3,
            y - (1.0 - mu) * y / r1_3 - mu * y / r2_3,
        ]
    }

    /// ヤコビ積分 C = 2Ω − (ẋ² + ẏ²)。状態は `[x, y, ẋ, ẏ]`。
    ///
    /// Terms: PH-18-036
    pub fn jacobi(&self, s: [f64; 4]) -> f64 {
        2.0 * self.pseudo_potential(s[0], s[1]) - (s[2] * s[2] + s[3] * s[3])
    }

    /// 回転座標系の運動方程式の右辺。状態は `[x, y, ẋ, ẏ]`。
    ///
    /// Terms: PH-18-036
    pub fn derivative(&self, s: &[f64; 4]) -> [f64; 4] {
        let g = self.gradient(s[0], s[1]);
        [s[2], s[3], g[0] + 2.0 * s[3], g[1] - 2.0 * s[2]]
    }

    /// 状態 `s0` から時刻 `t_end` まで RK4 で積分した終端の状態（`steps` 歩）。
    ///
    /// Terms: PH-18-037
    pub fn propagate(&self, s0: [f64; 4], t_end: f64, steps: usize) -> [f64; 4] {
        integrate_rk4(s0, t_end, steps, &|_t, s: &[f64; 4]| self.derivative(s))
    }

    /// 五つのラグランジュ点を求める。共線点は二分法で力の釣り合いを解き、三角点は解析解を使う。
    ///
    /// # Errors
    /// 二分法の区間が根を挟まないとき。
    ///
    /// Terms: PH-18-036
    pub fn lagrange_points(&self) -> Result<LagrangePoints, CelestialError> {
        let mu = self.mu;
        let eps = 1e-12;
        let f = |x: f64| self.gradient(x, 0.0)[0];
        let l1 = bisect(&f, -mu + eps, 1.0 - mu - eps, "L1 force balance")?;
        let l2 = bisect(&f, 1.0 - mu + eps, 2.0, "L2 force balance")?;
        let l3 = bisect(&f, -2.0, -mu - eps, "L3 force balance")?;
        let h = 3.0_f64.sqrt() / 2.0;
        Ok(LagrangePoints {
            l1: [l1, 0.0],
            l2: [l2, 0.0],
            l3: [l3, 0.0],
            l4: [0.5 - mu, h],
            l5: [0.5 - mu, -h],
        })
    }

    /// 共線点までの距離 γ を、Szebehely の五次多項式の二分法で求める（力の式とは独立な経路）。
    ///
    /// L1、L2 は二次からの距離、L3 は一次からの距離。
    ///
    /// # Errors
    /// 区間が根を挟まないとき。
    ///
    /// Terms: PH-18-036
    pub fn collinear_distance_from_quintic(
        &self,
        point: CollinearPoint,
    ) -> Result<f64, CelestialError> {
        let p = |g: f64| self.collinear_quintic(point, g);
        bisect(&p, 1e-12, 2.0, "collinear quintic")
    }

    /// 共線点の五次多項式 P(γ)。γ は L1、L2 では二次からの距離、L3 では一次からの距離。
    ///
    /// L1: γ⁵ − (3−μ)γ⁴ + (3−2μ)γ³ − μγ² + 2μγ − μ
    /// L2: γ⁵ + (3−μ)γ⁴ + (3−2μ)γ³ − μγ² − 2μγ − μ
    /// L3: γ⁵ + (2+μ)γ⁴ + (1+2μ)γ³ − (1−μ)γ² − 2(1−μ)γ − (1−μ)
    ///
    /// Terms: PH-18-036
    pub fn collinear_quintic(&self, point: CollinearPoint, g: f64) -> f64 {
        let mu = self.mu;
        let g2 = g * g;
        let g3 = g2 * g;
        let g4 = g3 * g;
        let g5 = g4 * g;
        match point {
            CollinearPoint::L1 => {
                g5 - (3.0 - mu) * g4 + (3.0 - 2.0 * mu) * g3 - mu * g2 + 2.0 * mu * g - mu
            }
            CollinearPoint::L2 => {
                g5 + (3.0 - mu) * g4 + (3.0 - 2.0 * mu) * g3 - mu * g2 - 2.0 * mu * g - mu
            }
            CollinearPoint::L3 => {
                g5 + (2.0 + mu) * g4 + (1.0 + 2.0 * mu) * g3
                    - (1.0 - mu) * g2
                    - 2.0 * (1.0 - mu) * g
                    - (1.0 - mu)
            }
        }
    }
}

/// Routh の条件による L4、L5 の安定限界の質量比 μ_R = (1 − √(23/27)) / 2（約 0.0385209）。
///
/// 導出：特性方程式 `λ⁴ + λ² + (27/4)μ(1 − μ) = 0` の根が純虚数であるための条件
/// `27 μ (1 − μ) < 1` から、等号の根 μ を求める。
///
/// Terms: PH-18-036
pub fn routh_mass_ratio() -> f64 {
    0.5 * (1.0 - (23.0_f64 / 27.0).sqrt())
}

/// L4、L5 が線形安定か（`27 μ (1 − μ) < 1`、すなわち `μ < μ_R`）。
///
/// Terms: PH-18-036
pub fn triangular_points_linearly_stable(mu: f64) -> bool {
    27.0 * mu * (1.0 - mu) < 1.0
}

/// 二分法。`f(a)` と `f(b)` の符号が異なる区間で根を求める。
fn bisect<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    label: &'static str,
) -> Result<f64, CelestialError> {
    let mut lo = a;
    let mut hi = b;
    let mut f_lo = f(lo);
    let f_hi = f(hi);
    if !f_lo.is_finite() || !f_hi.is_finite() || f_lo * f_hi > 0.0 {
        return Err(CelestialError::NoBracket(label));
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            return Ok(mid);
        }
        let f_mid = f(mid);
        if f_mid == 0.0 {
            return Ok(mid);
        }
        if f_lo * f_mid < 0.0 {
            hi = mid;
        } else {
            lo = mid;
            f_lo = f_mid;
        }
    }
    Ok(0.5 * (lo + hi))
}
