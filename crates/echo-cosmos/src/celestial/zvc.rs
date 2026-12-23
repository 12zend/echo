//! ゼロ速度曲線（ZVC）：円制限三体問題で、ヤコビ積分 C に対し `2Ω(x, y) = C` を満たす曲線。
//!
//! 粒子の速さの二乗は `v² = 2Ω − C` なので、ZVC の上で粒子は静止し、`2Ω < C` の領域には入れない。
//! ここでは x 軸（二天体を結ぶ直線）上の根だけを求める。L1 は `C = 2Ω(L1)` のとき ZVC の峠（鞍点）に当たり、
//! C が `2Ω(L1)` より小さいと二天体の間に許される領域が開き、大きいと閉じる。
//!
//! Ω の定義は `tides::cr3bp` と同じ（無次元単位、主天体 `(−μ, 0)` と `(1−μ, 0)`）。重複は意図的な
//! 最小限の定義で、統合時は `tides::cr3bp::effective_potential` に置き換えてよい。
//!
//! Terms: PH-18-036

use super::CelestialError;

/// 有効ポテンシャル Ω(x, y)（無次元）。`tides::cr3bp::effective_potential` と同じ定義。
///
/// Terms: PH-18-036
pub fn pseudo_potential(mu: f64, x: f64, y: f64) -> f64 {
    let r1 = ((x + mu).powi(2) + y * y).sqrt();
    let r2 = ((x - 1.0 + mu).powi(2) + y * y).sqrt();
    0.5 * (x * x + y * y) + (1.0 - mu) / r1 + mu / r2
}

/// x 軸上で `2Ω(x, 0) = C` の根をすべて求める（左外、二天体の間、右外のそれぞれで符号変化を走査し二分法）。
///
/// # Errors
/// `0 < μ < 1/2` でないとき。
///
/// Terms: PH-18-036
pub fn zvc_roots_on_x_axis(mu: f64, jacobi: f64) -> Result<Vec<f64>, CelestialError> {
    if !(mu > 0.0 && mu < 0.5) {
        return Err(CelestialError::InvalidParameter(
            "mu must satisfy 0 < mu < 1/2",
        ));
    }
    let g = |x: f64| 2.0 * pseudo_potential(mu, x, 0.0) - jacobi;
    // 各区間は主天体の近傍を避けて走査する。
    let segments = [
        (-4.0, -mu - 1e-6),
        (-mu + 1e-6, 1.0 - mu - 1e-6),
        (1.0 - mu + 1e-6, 4.0),
    ];
    let mut roots = Vec::new();
    for (a, b) in segments {
        let n = 40_000;
        let mut x_prev = a;
        let mut g_prev = g(a);
        for i in 1..=n {
            let x = a + (b - a) * i as f64 / n as f64;
            let gx = g(x);
            if g_prev.signum() != gx.signum() {
                roots.push(bisect(&g, x_prev, x));
            }
            x_prev = x;
            g_prev = gx;
        }
    }
    Ok(roots)
}

/// 符号の異なる区間 `[lo, hi]` で根を二分法で求める。
fn bisect<F: Fn(f64) -> f64>(f: &F, mut lo: f64, mut hi: f64) -> f64 {
    let mut f_lo = f(lo);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let f_mid = f(mid);
        if f_mid == 0.0 || (hi - lo) < 1e-15 {
            return mid;
        }
        if f_lo.signum() == f_mid.signum() {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}
