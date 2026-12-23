//! Schwarzschild 時空の光線追跡（零測地線）、影、光の偏向、近日点移動。
//!
//! 計量：`ds² = −(1 − r_s/r) c² dt² + (1 − r_s/r)⁻¹ dr² + r² dΩ²`、
//! `r_s = 2GM/c² = 2 r_g`。
//!
//! 零測地線は軌道面内の `u = 1/r` の式
//! `d²u/dφ² + u = 3 r_g u²`
//! （Schwarzschild の測地線方程式から導出。正規化 `U = r_g/r` で `U'' + U = 3 U²`）
//! を RK4 で積分する。`U = 0`（無限遠）の根から漸近方向を求め、地平面 `U = 1/2` を
//! 越えたら捕獲とする。積分は 4 次の収束（`GeodesicOptions::tolerance = 0` の固定刻み）を持つ。
//!
//! 時間成分の近日点移動は、時間的測地線の軌道式
//! `d²u/dφ² + u = r_g/ℓ² + 3 r_g u²`（`ℓ` は単位質量あたり角運動量を c で割った長さ）
//! を数値積分し、解析式 `6π r_g / (a (1−e²))` と比較できるようにする。
//!
//! 弱場の光の偏向：`α = 4 r_g/b + (15π/4)(r_g/b)² + O((r_g/b)³)`。
//! 第 2 項の係数は Schwarzschild 測地線の弱場展開（教科書的な値。本文は未確認、
//! 数値積分との比較で検証する）。
//!
//! Terms: PH-18-005, PH-18-006, PH-18-008, PH-18-021

use echo_core::units::{Length, Velocity};

use super::RelativityError;
use super::gravity::gravitational_radius;
use crate::GravitationalParameter;

/// 光子球の半径（Schwarzschild）`3 GM/c² = 3 r_g`。
///
/// Terms: PH-18-021
pub fn photon_sphere_radius(
    gm: GravitationalParameter,
    c: Velocity,
) -> Result<Length, RelativityError> {
    Ok(Length::new(3.0 * gravitational_radius(gm, c)?.value()))
}

/// 臨界衝突径数（影の半径）`b_c = 3√3 GM/c² = √27 r_g`。
///
/// Terms: PH-18-006, PH-18-021
pub fn shadow_impact_parameter(
    gm: GravitationalParameter,
    c: Velocity,
) -> Result<Length, RelativityError> {
    Ok(Length::new(
        3.0_f64.sqrt() * 3.0 * gravitational_radius(gm, c)?.value(),
    ))
}

/// `shadow_impact_parameter` の別名（臨界衝突径数）。
///
/// Terms: PH-18-021
pub fn critical_impact_parameter(
    gm: GravitationalParameter,
    c: Velocity,
) -> Result<Length, RelativityError> {
    shadow_impact_parameter(gm, c)
}

/// 弱い重力場の光の偏向角（一次）`α = 4 GM / (c² b) = 4 r_g / b`。
///
/// `impact_parameter` は衝突径数 b（m）。戻り値はラジアン。
///
/// Terms: PH-18-005, PH-18-006
pub fn weak_field_deflection_angle(
    gm: GravitationalParameter,
    impact_parameter: Length,
    c: Velocity,
) -> Result<f64, RelativityError> {
    let rg = gravitational_radius(gm, c)?.value();
    let b = impact_parameter.value();
    if !b.is_finite() || b <= 0.0 {
        return Err(RelativityError::LengthOutOfRange {
            quantity: "impact_parameter",
            value: b,
        });
    }
    Ok(4.0 * rg / b)
}

/// 弱い重力場の光の偏向角（第 2 項まで）`α = 4 r_g/b + (15π/4)(r_g/b)²`。
///
/// 第 2 項は弱場展開の相対補正 `(15π/64)(4 r_g/b)` に相当する。
/// 係数は数値積分との比較で検証する（文献の本文は未確認）。
///
/// Terms: PH-18-005, PH-18-006
pub fn weak_field_deflection_second_order(
    gm: GravitationalParameter,
    impact_parameter: Length,
    c: Velocity,
) -> Result<f64, RelativityError> {
    let first = weak_field_deflection_angle(gm, impact_parameter, c)?;
    let rg = gravitational_radius(gm, c)?.value();
    let ratio = rg / impact_parameter.value();
    Ok(first + 0.25 * 15.0 * std::f64::consts::PI * ratio * ratio)
}

/// 測地線積分の制御。
///
/// `tolerance = 0` のときは `step_rad` の固定刻み（RK4、4 次収束）。
/// `tolerance > 0` のときは刻み 2 分割の誤差推定で `step_rad` を上限に自動調整する。
///
/// Terms: PH-18-005, PH-18-021
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeodesicOptions {
    /// 最大の角度刻み Δφ（rad）。
    pub step_rad: f64,
    /// 適応刻みの許容誤差。0 なら固定刻み。
    pub tolerance: f64,
    /// 最大ステップ数。
    pub max_steps: usize,
}

impl Default for GeodesicOptions {
    fn default() -> Self {
        Self {
            step_rad: 0.01,
            tolerance: 1.0e-12,
            max_steps: 200_000,
        }
    }
}

/// 無限遠から入射した光線の結果。
///
/// Terms: PH-18-005, PH-18-006, PH-18-021
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DeflectionOutcome {
    /// 無限遠へ抜けた。`deflection_rad` は直進（π）からのずれ。
    Escaped {
        /// 偏向角（rad）。
        deflection_rad: f64,
        /// 積分の採用ステップ数。
        steps: usize,
    },
    /// 事象の地平面に捕獲された。
    Captured {
        /// 積分の採用ステップ数。
        steps: usize,
    },
}

/// 観測点から出した視線の結果。
///
/// Terms: PH-18-021
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NullRayOutcome {
    /// 無限遠へ抜けた。`direction` は無限遠での進行方向（単位ベクトル）。
    Escaped {
        /// 無限遠での方向。
        direction: [f64; 3],
        /// 積分の採用ステップ数。
        steps: usize,
    },
    /// 事象の地平面に捕獲された。
    Captured {
        /// 積分の採用ステップ数。
        steps: usize,
    },
}

fn rk4_step<F>(y: (f64, f64), h: f64, f: &F) -> (f64, f64)
where
    F: Fn(f64, f64) -> (f64, f64),
{
    let (u, v) = y;
    let (k1u, k1v) = f(u, v);
    let (k2u, k2v) = f(u + 0.5 * h * k1u, v + 0.5 * h * k1v);
    let (k3u, k3v) = f(u + 0.5 * h * k2u, v + 0.5 * h * k2v);
    let (k4u, k4v) = f(u + h * k3u, v + h * k3v);
    (
        u + h / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u),
        v + h / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v),
    )
}

fn hermite(t: f64, f0: f64, f1: f64, d0: f64, d1: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    (2.0 * t3 - 3.0 * t2 + 1.0) * f0
        + (t3 - 2.0 * t2 + t) * d0
        + (-2.0 * t3 + 3.0 * t2) * f1
        + (t3 - t2) * d1
}

fn hermite_root(f0: f64, f1: f64, d0: f64, d1: f64) -> f64 {
    if f0 == 0.0 {
        return 0.0;
    }
    if f1 == 0.0 {
        return 1.0;
    }
    let positive_start = f0 > 0.0;
    let mut lo = 0.0;
    let mut hi = 1.0;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let fm = hermite(mid, f0, f1, d0, d1);
        if (fm > 0.0) == positive_start {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn step_once<F>(
    y: (f64, f64),
    h_max: f64,
    h_cur: f64,
    f: &F,
    tolerance: f64,
) -> Result<((f64, f64), f64, f64), RelativityError>
where
    F: Fn(f64, f64) -> (f64, f64),
{
    let mut h = h_cur.min(h_max);
    if tolerance <= 0.0 {
        return Ok((rk4_step(y, h, f), h, h));
    }
    for _ in 0..80 {
        let full = rk4_step(y, h, f);
        let half = rk4_step(rk4_step(y, 0.5 * h, f), 0.5 * h, f);
        let err_u = (full.0 - half.0).abs();
        let err_v = (full.1 - half.1).abs();
        let scale = tolerance * (1.0 + half.0.abs().max(half.1.abs()));
        if err_u.max(err_v) <= scale {
            let h_next = (2.0 * h).min(h_max);
            return Ok((half, h, h_next));
        }
        h *= 0.5;
        if h < 1.0e-15 * h_max.max(1.0) {
            return Err(RelativityError::NumericalFailure(
                "adaptive step size underflow",
            ));
        }
    }
    Err(RelativityError::NumericalFailure(
        "adaptive step size did not converge",
    ))
}

fn validate_rg(gm: GravitationalParameter, c: Velocity) -> Result<f64, RelativityError> {
    let rg = gravitational_radius(gm, c)?.value();
    if !rg.is_finite() || rg <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "GM/c^2",
            value: rg,
        });
    }
    Ok(rg)
}

/// 無限遠から衝突径数 `b` で入射した光線の測地線を数値積分する。
///
/// `impact_parameter` は衝突径数 b（m）。動径式 `U'' + U = 3 U²`（`U = r_g/r`）を
/// 無限遠 `U = 0`、`dU/dφ = r_g/b` から積分し、次の `U = 0` までの角度から
/// 偏向角 `Δφ − π` を求める。`b <= 3√3 r_g` では地平面に捕獲される。
///
/// Terms: PH-18-005, PH-18-006, PH-18-021
pub fn null_deflection_from_infinity(
    gm: GravitationalParameter,
    c: Velocity,
    impact_parameter: Length,
    options: &GeodesicOptions,
) -> Result<DeflectionOutcome, RelativityError> {
    let rg = validate_rg(gm, c)?;
    let b = impact_parameter.value();
    if !b.is_finite() || b <= 0.0 {
        return Err(RelativityError::LengthOutOfRange {
            quantity: "impact_parameter",
            value: b,
        });
    }
    if !options.step_rad.is_finite() || options.step_rad <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "step_rad",
            value: options.step_rad,
        });
    }
    let big_b = b / rg;
    let f = |u: f64, v: f64| (v, 3.0 * u * u - u);
    let mut y = (0.0, 1.0 / big_b);
    let mut phi = 0.0;
    let mut h_cur = options.step_rad;
    for step in 1..=options.max_steps {
        let y_prev = y;
        let (y_new, h_used, h_next) = step_once(y, options.step_rad, h_cur, &f, options.tolerance)?;
        h_cur = h_next;
        let phi_prev = phi;
        phi += h_used;
        if y_new.0 >= 0.5 {
            return Ok(DeflectionOutcome::Captured { steps: step });
        }
        if y_prev.0 > 0.0 && y_new.0 <= 0.0 && y_new.1 < 0.0 {
            let t = hermite_root(y_prev.0, y_new.0, h_used * y_prev.1, h_used * y_new.1);
            let phi_zero = phi_prev + t * h_used;
            return Ok(DeflectionOutcome::Escaped {
                deflection_rad: phi_zero - std::f64::consts::PI,
                steps: step,
            });
        }
        y = y_new;
    }
    Err(RelativityError::NumericalFailure(
        "null geodesic did not reach infinity or the horizon",
    ))
}

/// 観測点から出した視線（零測地線）を追跡し、無限遠の方向か地平面かを返す。
///
/// `observer_position` は Schwarzschild 座標の位置（中心が原点）、
/// `direction` は静的観測者の局所正規直交系での視線の向き（動径軸は位置ベクトルの向き、
/// 接平面は全体座標の成分をそのまま射影する）。向きは正規化して使う。
/// 観測点は `r > r_s` が必要。
///
/// 軌道面内の基底 `e_r, e_t` を作り、`U(φ) = r_g / r(φ)` を
/// `U'' + U = 3 U²` で積分する。`U = 0` を越えたら
/// `cos φ∞ e_r + sin φ∞ e_t` を無限遠の方向として返す。`U = 1/2` を越えたら捕獲。
///
/// Terms: PH-18-005, PH-18-006, PH-18-021
pub fn trace_null_ray(
    gm: GravitationalParameter,
    c: Velocity,
    observer_position: [Length; 3],
    direction: [f64; 3],
    options: &GeodesicOptions,
) -> Result<NullRayOutcome, RelativityError> {
    let rg = validate_rg(gm, c)?;
    if !options.step_rad.is_finite() || options.step_rad <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "step_rad",
            value: options.step_rad,
        });
    }
    let pos = [
        observer_position[0].value(),
        observer_position[1].value(),
        observer_position[2].value(),
    ];
    let r0 = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt();
    let rs = 2.0 * rg;
    if !r0.is_finite() || r0 <= rs {
        return Err(RelativityError::RadiusNotOutsideHorizon {
            radius: r0,
            horizon: rs,
        });
    }
    let dn =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    if !dn.is_finite() || dn <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "direction",
            value: dn,
        });
    }
    let n = [direction[0] / dn, direction[1] / dn, direction[2] / dn];
    let e_r = [pos[0] / r0, pos[1] / r0, pos[2] / r0];
    let cos_alpha = n[0] * e_r[0] + n[1] * e_r[1] + n[2] * e_r[2];
    let tangential = [
        n[0] - cos_alpha * e_r[0],
        n[1] - cos_alpha * e_r[1],
        n[2] - cos_alpha * e_r[2],
    ];
    let tan_norm = (tangential[0] * tangential[0]
        + tangential[1] * tangential[1]
        + tangential[2] * tangential[2])
        .sqrt();
    let u0 = rg / r0;
    let f0 = 1.0 - 2.0 * u0;
    if tan_norm < 1.0e-14 {
        if cos_alpha >= 0.0 {
            return Ok(NullRayOutcome::Escaped {
                direction: e_r,
                steps: 0,
            });
        }
        return Ok(NullRayOutcome::Captured { steps: 0 });
    }
    let e_t = [
        tangential[0] / tan_norm,
        tangential[1] / tan_norm,
        tangential[2] / tan_norm,
    ];
    let big_b = tan_norm / (u0 * f0.sqrt());
    let v_mag = ((1.0 / (big_b * big_b) - u0 * u0 * f0).max(0.0)).sqrt();
    let v0 = if cos_alpha >= 0.0 { -v_mag } else { v_mag };
    let f = |u: f64, v: f64| (v, 3.0 * u * u - u);
    let mut y = (u0, v0);
    let mut phi = 0.0;
    let mut h_cur = options.step_rad;
    for step in 1..=options.max_steps {
        let y_prev = y;
        let (y_new, h_used, h_next) = step_once(y, options.step_rad, h_cur, &f, options.tolerance)?;
        h_cur = h_next;
        let phi_prev = phi;
        phi += h_used;
        if y_new.0 >= 0.5 {
            return Ok(NullRayOutcome::Captured { steps: step });
        }
        if y_prev.0 > 0.0 && y_new.0 <= 0.0 && y_new.1 < 0.0 {
            let t = hermite_root(y_prev.0, y_new.0, h_used * y_prev.1, h_used * y_new.1);
            let phi_inf = phi_prev + t * h_used;
            let (sin, cos) = phi_inf.sin_cos();
            let direction = [
                cos * e_r[0] + sin * e_t[0],
                cos * e_r[1] + sin * e_t[1],
                cos * e_r[2] + sin * e_t[2],
            ];
            let norm = (direction[0] * direction[0]
                + direction[1] * direction[1]
                + direction[2] * direction[2])
                .sqrt();
            return Ok(NullRayOutcome::Escaped {
                direction: [
                    direction[0] / norm,
                    direction[1] / norm,
                    direction[2] / norm,
                ],
                steps: step,
            });
        }
        y = y_new;
    }
    Err(RelativityError::NumericalFailure(
        "null ray did not escape or get captured within max_steps",
    ))
}

/// 近日点移動の解析式（弱場）`Δφ = 6π GM / (c² a (1−e²))`（1 公転あたり、rad）。
///
/// `semi_major_axis` は長半径 a、`eccentricity` は離心率 e（`0 <= e < 1`）。
///
/// Terms: PH-18-005
pub fn apsidal_precession_per_orbit(
    gm: GravitationalParameter,
    semi_major_axis: Length,
    eccentricity: f64,
    c: Velocity,
) -> Result<f64, RelativityError> {
    let rg = validate_rg(gm, c)?;
    let a = semi_major_axis.value();
    if !a.is_finite() || a <= 0.0 {
        return Err(RelativityError::LengthOutOfRange {
            quantity: "semi_major_axis",
            value: a,
        });
    }
    if !(eccentricity.is_finite() && (0.0..1.0).contains(&eccentricity)) {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "eccentricity",
            value: eccentricity,
        });
    }
    Ok(6.0 * std::f64::consts::PI * rg / (a * (1.0 - eccentricity * eccentricity)))
}

/// 時間的測地線を数値積分した 1 公転あたりの近日点移動（rad）。
///
/// 軌道式 `U'' + U = r_g/(a(1−e²)) + 3 U²`（`U = r_g/r`）を近点
/// `U = r_g/(a(1−e))`、`U' = 0` から出発し、次の近点（`U' = 0` を正から負へ越える点）
/// までの角度 `Δφ` を求めて `Δφ − 2π` を返す。
///
/// Terms: PH-18-005
pub fn timelike_precession_per_orbit(
    gm: GravitationalParameter,
    c: Velocity,
    semi_major_axis: Length,
    eccentricity: f64,
    options: &GeodesicOptions,
) -> Result<f64, RelativityError> {
    let rg = validate_rg(gm, c)?;
    let a = semi_major_axis.value();
    if !a.is_finite() || a <= 0.0 {
        return Err(RelativityError::LengthOutOfRange {
            quantity: "semi_major_axis",
            value: a,
        });
    }
    if !(eccentricity.is_finite() && (0.0..1.0).contains(&eccentricity)) {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "eccentricity",
            value: eccentricity,
        });
    }
    if !options.step_rad.is_finite() || options.step_rad <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "step_rad",
            value: options.step_rad,
        });
    }
    let inv_l2 = rg / (a * (1.0 - eccentricity * eccentricity));
    let u0 = rg / (a * (1.0 - eccentricity));
    let f = move |u: f64, v: f64| (v, inv_l2 + 3.0 * u * u - u);
    let mut y = (u0, 0.0);
    let mut phi = 0.0;
    let mut h_cur = options.step_rad;
    let mut seen_negative = false;
    for _ in 0..options.max_steps {
        let y_prev = y;
        let (y_new, h_used, h_next) = step_once(y, options.step_rad, h_cur, &f, options.tolerance)?;
        h_cur = h_next;
        let phi_prev = phi;
        phi += h_used;
        if y_new.1 < 0.0 {
            seen_negative = true;
        }
        if seen_negative && y_prev.1 > 0.0 && y_new.1 <= 0.0 {
            let a0 = f(y_prev.0, y_prev.1).1;
            let a1 = f(y_new.0, y_new.1).1;
            let t = hermite_root(y_prev.1, y_new.1, h_used * a0, h_used * a1);
            let phi_cross = phi_prev + t * h_used;
            return Ok(phi_cross - std::f64::consts::TAU);
        }
        y = y_new;
    }
    Err(RelativityError::NumericalFailure(
        "timelike orbit did not return to pericenter within max_steps",
    ))
}
