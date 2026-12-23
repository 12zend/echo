//! 平均運動共鳴の判定と共鳴角（PH-18-035）。
//!
//! 二天体の平均運動の比 `n₁/n₂` が小さな整数比 `p:q` に近いとき、
//! 平均運動共鳴とみなす。共鳴角はカード PH-18-035 §2 T1 に従い
//!
//! `φ = p λ₂ − q λ₁ − (p − q) ϖ`
//!
//! （λ は平均経度、ϖ は近日点経度）。`n₁/n₂ = p/q` のとき
//! `dφ/dt = p n₂ − q n₁ = 0` になり、φ は回転せずに振動（または平衡）する。
//!
//! 共鳴位置の長半径：外側の天体の平均運動 `n_outer` に対して
//! `n_inner / n_outer = p/q` なら、ケプラーの第三法則から
//! `a_inner = a_outer (q/p)^{2/3}`。例：木星（a_J = 5.2 AU）の 3:1 共鳴は
//! `a = 5.2 × 3^{−2/3} ≈ 2.50 AU`、2:1 は `5.2 × 2^{−2/3} ≈ 3.28 AU`
//! （カークウッドの空隙、カード PH-18-035 §10 L1）。
//!
//! Terms: PH-18-035

use echo_core::units::{Length, Time};

use super::TideError;
use crate::GravitationalParameter;

/// 検出した平均運動共鳴 `p:q = n₁:n₂`。
///
/// Terms: PH-18-035
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeanMotionResonance {
    /// 内側（速い方）の整数比の分子 p。
    pub p: u32,
    /// 外側（遅い方）の整数比の分母 q。
    pub q: u32,
    /// 入力の平均運動の比 `n₁/n₂`。
    pub ratio: f64,
    /// 共鳴の厳密な比 `p/q`。
    pub exact_ratio: f64,
    /// 相対的なずれ `(ratio − p/q) / (p/q)`。
    pub relative_detuning: f64,
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn wrap_pi(angle: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    let a = angle.rem_euclid(tau);
    if a > std::f64::consts::PI { a - tau } else { a }
}

/// 平均運動 `n₁`、`n₂`（rad s⁻¹）の比から、`max_integer` 以下の互いに素な
/// 整数 `p:q` の共鳴を探す。
///
/// `p/q` と `n₁/n₂` の相対的なずれが `tolerance` 以内なら、最も近いものを返す。
/// 同程度に近いものは小さい `p + q` を優先する。見つからなければ `None`。
///
/// # Errors
/// 平均運動が正でない・有限でない、`max_integer = 0`、または `tolerance <= 0` のとき。
///
/// Terms: PH-18-035
pub fn detect_mean_motion_resonance(
    n1: f64,
    n2: f64,
    max_integer: u32,
    tolerance: f64,
) -> Result<Option<MeanMotionResonance>, TideError> {
    if !(n1 > 0.0 && n2 > 0.0 && n1.is_finite() && n2.is_finite()) {
        return Err(TideError::InvalidParameter(
            "mean motions must be positive and finite",
        ));
    }
    if max_integer == 0 {
        return Err(TideError::InvalidParameter("max_integer must be positive"));
    }
    if !(tolerance > 0.0 && tolerance.is_finite()) {
        return Err(TideError::InvalidParameter(
            "tolerance must be positive and finite",
        ));
    }
    let ratio = n1 / n2;
    let mut best: Option<MeanMotionResonance> = None;
    for p in 1..=max_integer {
        for q in 1..=max_integer {
            if gcd(p, q) != 1 {
                continue;
            }
            let exact = p as f64 / q as f64;
            let relative = (ratio - exact) / exact;
            let absolute = relative.abs();
            let candidate = MeanMotionResonance {
                p,
                q,
                ratio,
                exact_ratio: exact,
                relative_detuning: relative,
            };
            let better = match best {
                None => true,
                Some(b) => {
                    let key_new = (absolute, p + q, p);
                    let key_old = (b.relative_detuning.abs(), b.p + b.q, b.p);
                    key_new < key_old
                }
            };
            if better {
                best = Some(candidate);
            }
        }
    }
    match best {
        Some(found) if found.relative_detuning.abs() <= tolerance => Ok(Some(found)),
        _ => Ok(None),
    }
}

/// 共鳴角 `φ = p λ₂ − q λ₁ − (p − q) ϖ`（rad、−π〜π に戻す）。
///
/// # Errors
/// p または q が 0、または角度が有限でないとき。
///
/// Terms: PH-18-035
pub fn resonant_angle(
    p: u32,
    q: u32,
    lambda1: f64,
    lambda2: f64,
    varpi: f64,
) -> Result<f64, TideError> {
    if p == 0 || q == 0 {
        return Err(TideError::InvalidParameter("p and q must be positive"));
    }
    if !lambda1.is_finite() || !lambda2.is_finite() || !varpi.is_finite() {
        return Err(TideError::InvalidParameter("angles must be finite"));
    }
    let raw = p as f64 * lambda2 - q as f64 * lambda1 - (p as f64 - q as f64) * varpi;
    Ok(wrap_pi(raw))
}

/// ラプラス共鳴の角 `φ_L = λ₁ − 3 λ₂ + 2 λ₃`（rad、−π〜π に戻す）。
///
/// 木星のガニメデ・エウロパ・イオ（4:2:1）の平均経度の関係。
///
/// # Errors
/// 角度が有限でないとき。
///
/// Terms: PH-18-035
pub fn laplace_resonant_angle(
    lambda_inner: f64,
    lambda_middle: f64,
    lambda_outer: f64,
) -> Result<f64, TideError> {
    if !lambda_inner.is_finite() || !lambda_middle.is_finite() || !lambda_outer.is_finite() {
        return Err(TideError::InvalidParameter("angles must be finite"));
    }
    Ok(wrap_pi(
        lambda_inner - 3.0 * lambda_middle + 2.0 * lambda_outer,
    ))
}

/// ケプラーの第三法則による平均運動 `n = sqrt(GM / a³)`（rad s⁻¹）。
///
/// # Errors
/// 長半径または GM が正でない・有限でないとき。
///
/// Terms: PH-18-035
pub fn mean_motion_from_semimajor_axis(
    semi_major_axis: Length,
    central_gm: GravitationalParameter,
) -> Result<f64, TideError> {
    let a = semi_major_axis.value();
    let gm = central_gm.m3_per_s2();
    if !(a > 0.0 && gm > 0.0 && a.is_finite() && gm.is_finite()) {
        return Err(TideError::InvalidParameter(
            "semi-major axis and GM must be positive and finite",
        ));
    }
    Ok((gm / (a * a * a)).sqrt())
}

/// ケプラーの第三法則による公転周期 `T = 2π sqrt(a³ / GM)`。
///
/// # Errors
/// 長半径または GM が正でない・有限でないとき。
///
/// Terms: PH-18-035
pub fn orbital_period(
    semi_major_axis: Length,
    central_gm: GravitationalParameter,
) -> Result<Time, TideError> {
    let n = mean_motion_from_semimajor_axis(semi_major_axis, central_gm)?;
    Ok(Time::new(std::f64::consts::TAU / n))
}

/// 外側の天体の長半径 `outer_semimajor_axis` に対する、平均運動比 `n_inner/n_outer = p/q`
/// の共鳴位置（内側の天体の長半径）。
///
/// `a_inner = a_outer (q/p)^{2/3}`。`p > q ≥ 1` を要する（内側が速い）。
///
/// # Errors
/// 長半径が正でない・有限でない、または `p <= q` / `q = 0` のとき。
///
/// Terms: PH-18-035
pub fn inner_semimajor_axis_for_resonance(
    outer_semimajor_axis: Length,
    p: u32,
    q: u32,
) -> Result<Length, TideError> {
    let a = outer_semimajor_axis.value();
    if !(a > 0.0 && a.is_finite()) {
        return Err(TideError::InvalidParameter(
            "semi-major axis must be positive and finite",
        ));
    }
    if q == 0 || p <= q {
        return Err(TideError::InvalidParameter(
            "resonance integers must satisfy p > q >= 1",
        ));
    }
    let ratio = q as f64 / p as f64;
    Ok(Length::new(a * ratio.powf(2.0 / 3.0)))
}
