//! 固定刻みの 4 次 Runge–Kutta 法（古典的 RK4）。
//!
//! 1 歩の局所誤差は O(h⁵)、大域誤差は O(h⁴)。円制限三体問題の積分で使う。
//! 出典：古典的 4 段公式（Kutta 1901）。標準的な数値解析の教科書の記述による（版は未確認）。
//!
//! Terms: PH-18-037

/// 1 歩の RK4。`f(t, y)` は導関数を返す。
pub fn rk4_step<const N: usize, F>(y: &[f64; N], t: f64, h: f64, f: &F) -> [f64; N]
where
    F: Fn(f64, &[f64; N]) -> [f64; N],
{
    let k1 = f(t, y);
    let k2 = f(t + 0.5 * h, &add_scaled(y, &k1, 0.5 * h));
    let k3 = f(t + 0.5 * h, &add_scaled(y, &k2, 0.5 * h));
    let k4 = f(t + h, &add_scaled(y, &k3, h));
    let mut out = *y;
    for i in 0..N {
        out[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    out
}

/// 区間 `[0, t_end]` を `steps` 等分して積分し、終端の状態を返す。
///
/// Terms: PH-18-037
pub fn integrate_rk4<const N: usize, F>(y0: [f64; N], t_end: f64, steps: usize, f: &F) -> [f64; N]
where
    F: Fn(f64, &[f64; N]) -> [f64; N],
{
    let h = t_end / steps as f64;
    let mut y = y0;
    for s in 0..steps {
        y = rk4_step(&y, s as f64 * h, h, f);
    }
    y
}

fn add_scaled<const N: usize>(y: &[f64; N], k: &[f64; N], s: f64) -> [f64; N] {
    let mut out = *y;
    for i in 0..N {
        out[i] += s * k[i];
    }
    out
}
