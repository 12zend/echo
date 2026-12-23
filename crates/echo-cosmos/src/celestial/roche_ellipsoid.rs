//! 流体のロッシュ限界：一様・非圧縮・同期回転する楕円体の衛星の釣り合い（PH-18-039）。
//!
//! 定式化（単位 πGρ = 1 とする。ρ は衛星の密度）：
//!
//! - 楕円体（半軸 a₁ を惑星の方向、a₂ を公転の方向、a₃ を自転軸）の内部の自己重力ポテンシャルは
//!   `Φ_in(x) = −P (I₀ − Σ I_i x_i²)`（`P = a₁a₂a₃`、`πGρ` を掛けた値）、
//!   `I_i = ∫₀^∞ du / ((a_i² + u) Δ(u))`、`Δ(u) = √((a₁²+u)(a₂²+u)(a₃²+u))`。
//!   球（a_i = a）では `I_i = 2/(3a³)` となり、`Φ_in = −2πGρa² + (2/3)πGρ r²` と一致する（試験で確かめる）。
//! - 同期回転の外部ポテンシャル（潮汐と遠心力の和）：ω² = GM_p/d³ のとき
//!   `Φ_ext = −(GM_p/(2d³)) (3x² − z²)`。y 方向の係数はゼロになる。
//! - 釣り合い：全ポテンシャルが楕円体の表面で一定。表面 `Σ x_i²/a_i² = 1` 上で `Σ c_i x_i²` が一定になる
//!   条件は `c_i a_i²` が i によらないこと。ここで `c_i = P I_i + e_i`、`e = (−3K/2, 0, K/2)`、
//!   `K = GM_p/(d³ πGρ) = (4/3)(R/d)³(ρ_p/ρ_s)`。
//! - 三つの式のうち独立なのは二つ（スケールに依らない形の方程式）。a₁ = 1 として (a₂, a₃) を Newton 法で解き、
//!   K を球（K = 0）から増やしながら解の枝を追う。解が無くなる（ヤコビ行列が特異になる）K が臨界値 K_c。
//! - 臨界値から、ロッシュ限界 `d_c = R (4/3 · ρ_p/ρ_s / K_c)^{1/3}`、係数 `f = ((4/3)/K_c)^{1/3}`。
//!
//! 小さい K の極限（解析解）：表面の変形は、潮汐と遠心力（同期）の l = 2 成分から
//! `a₁ ≈ 1 + (5/4)K`、`a₂ ≈ a₃ ≈ 1 − (5/8)K`（一様流体の Love 数 h₂ = 5/2 の帰結。体積は一次で保存）。
//! 一様流体の h₂ = 5/2 は教科書の値で、出典の版は要確認。
//!
//! 軸の積分は、`u = s³/(1−s)³` と置いた Simpson 則（端点の特異性を弱める。試験で収束を確認）。
//!
//! Terms: PH-18-039

use super::CelestialError;

/// 半軸 `a = [a₁, a₂, a₃]` の軸積分 `I_i = ∫₀^∞ du / ((a_i² + u) Δ(u))`（i = 1, 2, 3）。
///
/// `n` は Simpson 則の区間数（偶数）。
///
/// # Errors
/// 半軸が正でないとき、または `n` が偶数でないとき。
///
/// Terms: PH-18-039
pub fn axis_integrals(a: [f64; 3], n: usize) -> Result<[f64; 3], CelestialError> {
    if a.iter()
        .any(|&x| x.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater))
    {
        return Err(CelestialError::InvalidParameter(
            "semi-axes must be positive",
        ));
    }
    if n < 2 || n % 2 != 0 {
        return Err(CelestialError::InvalidParameter(
            "n must be an even number >= 2",
        ));
    }
    let a2 = [a[0] * a[0], a[1] * a[1], a[2] * a[2]];
    let h = 1.0 / n as f64;
    let mut sums = [0.0; 3];
    for k in 0..=n {
        let s = k as f64 * h;
        // s = 1 の端点では被積分関数が 0（u → ∞）。
        if k == n {
            break;
        }
        let w = if k == 0 {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        // u = s³/(1−s)³、du/ds = 3s²/(1−s)⁴。
        let om = 1.0 - s;
        let u = (s / om).powi(3);
        let du = 3.0 * s * s / om.powi(4);
        let delta = ((a2[0] + u) * (a2[1] + u) * (a2[2] + u)).sqrt();
        for i in 0..3 {
            sums[i] += w * du / ((a2[i] + u) * delta);
        }
    }
    Ok(sums.map(|x| x * h / 3.0))
}

/// 同期回転する楕円体の釣り合いの残差（a₁ = 1 とし、a₂, a₃ を未知数とする）。
///
/// 戻り値は `(c₁ − c₂ a₂², c₁ − c₃ a₃²)`。ここで `c_i = P I_i + e_i`（πGρ = 1 の単位）。
fn residual(a2: f64, a3: f64, k: f64, n: usize) -> Result<[f64; 2], CelestialError> {
    let a = [1.0, a2, a3];
    let p = a[0] * a[1] * a[2];
    let ii = axis_integrals(a, n)?;
    let c1 = p * ii[0] - 1.5 * k;
    let c2 = p * ii[1];
    let c3 = p * ii[2] + 0.5 * k;
    Ok([c1 - c2 * a2 * a2, c1 - c3 * a3 * a3])
}

/// 2 × 2 の Newton 法で `(a₂, a₃)` を解く（有限差分のヤコビ行列）。
fn newton(k: f64, n: usize, start: [f64; 2]) -> Option<[f64; 2]> {
    let mut x = start;
    for _ in 0..60 {
        let f = residual(x[0], x[1], k, n).ok()?;
        if f[0].abs() + f[1].abs() < 1e-13 {
            return Some(x);
        }
        let eps = 1e-7;
        let fa = residual(x[0] + eps, x[1], k, n).ok()?;
        let fb = residual(x[0], x[1] + eps, k, n).ok()?;
        let j = [
            [(fa[0] - f[0]) / eps, (fb[0] - f[0]) / eps],
            [(fa[1] - f[1]) / eps, (fb[1] - f[1]) / eps],
        ];
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if !det.is_finite() || det.abs() < 1e-14 {
            return None;
        }
        let dx0 = (j[1][1] * f[0] - j[0][1] * f[1]) / det;
        let dx1 = (-j[1][0] * f[0] + j[0][0] * f[1]) / det;
        x = [x[0] - dx0, x[1] - dx1];
        if !(x[0] > 0.0 && x[1] > 0.0) || x[0] > 10.0 || x[1] > 10.0 {
            return None;
        }
    }
    None
}

/// 同期回転する楕円体の平衡の解（K に対する枝）。
///
/// 戻り値は `[1, a₂, a₃]`（a₁ = 1 に対する比）。
///
/// # Errors
/// K が負のとき、または Newton 法が収束しないとき（K が臨界値を超えたことを表す）。
///
/// Terms: PH-18-039
pub fn equilibrium_shape(k: f64, n: usize) -> Result<[f64; 3], CelestialError> {
    if k < 0.0 {
        return Err(CelestialError::InvalidParameter("K must be non-negative"));
    }
    // K = 0 は球。枝を K 方向に連続的に追う（小さい刻みから）。
    let mut x = [1.0, 1.0];
    let steps = 200;
    for s in 1..=steps {
        let target = k * s as f64 / steps as f64;
        x = newton(target, n, x).ok_or(CelestialError::NoConvergence("Roche ellipsoid branch"))?;
    }
    Ok([1.0, x[0], x[1]])
}

/// 臨界値 K_c（枝が無くなる K）を二分法で求める。
///
/// 球から K を増やして枝を追い、Newton 法が収束しなくなる直前の K を、区間の二分法で絞る。
/// 戻り値は `(K_c, その直前の (a₂, a₃))`。
///
/// # Errors
/// 数値の評価に失敗したとき。
///
/// Terms: PH-18-039
pub fn critical_k(n: usize) -> Result<(f64, [f64; 2]), CelestialError> {
    let mut x = [1.0, 1.0];
    let mut k_ok = 0.0;
    let mut dk = 0.01;
    let mut k_try = dk;
    // 枝を追う：成功したら K を増やし、失敗したら刻みを半分にする。
    while dk > 1e-10 {
        match newton(k_try, n, x) {
            Some(sol) => {
                x = sol;
                k_ok = k_try;
                k_try += dk;
            }
            None => {
                dk *= 0.5;
                k_try = k_ok + dk;
            }
        }
        if k_try > 1.0 {
            return Err(CelestialError::NoConvergence("no fold below K = 1"));
        }
    }
    Ok((k_ok, x))
}

/// 流体のロッシュ係数 `f = ((4/3)/K_c)^{1/3}`（d_c = f R (ρ_p/ρ_s)^{1/3}）。
///
/// # Errors
/// 臨界値の計算に失敗したとき。
///
/// Terms: PH-18-039
pub fn fluid_roche_coefficient(n: usize) -> Result<f64, CelestialError> {
    let (k_c, _) = critical_k(n)?;
    Ok(((4.0 / 3.0) / k_c).cbrt())
}
