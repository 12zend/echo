//! 平均運動共鳴（PH-18-035）の数値的な秤動と循環。
//!
//! 共鳴の位置と比の判定は T-0219 の `tides::resonance` が担当する。本モジュールは、
//! 共鳴角 `φ = p λ_b − q λ_p − (p − q) ϖ_b` を数値積分の軌道から記録し、有界（秤動）か
//! 循環かを見る。
//!
//! - 共鳴角（d'Alembert の関係）：φ の変化が遅ければ共鳴の中、一周（循環）すれば共鳴の外。
//! - 状態（位置と速度）から λ と ϖ を求める経路は、ケプラーの要素を経由しない（`planar_longitudes`）。
//!
//! 数値積分は、摂動天体が一定の円軌道を回る平面制限問題（摂動天体の反作用は無視）。
//! 単位は呼び出し側が決める（試験では AU と年、GM_☉ = 4π² AU³ yr⁻²）。
//! 摂動天体の軌道の位相は t = 0 で長軸方向（λ_p(0) = 0）とする。
//!
//! 出典：Murray & Dermott, *Solar System Dynamics* (1999)（共鳴の定義と共鳴角の式。版と章は要確認）。
//!
//! Terms: PH-18-035

use echo_core::units::{Length, Time, Velocity};

use super::CelestialError;
use super::integrator::rk4_step;
use crate::GravitationalParameter;

/// 平面軌道（prograde、`h > 0`）の状態から平均経度 λ と近点経度 ϖ（rad）を求める。
///
/// 近点経度 ϖ は離心ベクトルの向き、平均経度は `λ = ϖ + M`（M は平均近点角、
/// 離心近点角 E から `M = E − e sin E`）。
///
/// # Errors
/// 円軌道（ϖ が定義されない）、または後退軌道（`h ≤ 0`）のとき。
///
/// Terms: PH-18-035
pub fn planar_longitudes(
    pos: [Length; 2],
    vel: [Velocity; 2],
    gm: GravitationalParameter,
) -> Result<(f64, f64), CelestialError> {
    let mu = gm.m3_per_s2();
    let (x, y) = (pos[0].value(), pos[1].value());
    let (vx, vy) = (vel[0].value(), vel[1].value());
    let r = x.hypot(y);
    let h = x * vy - y * vx;
    if h <= 0.0 {
        return Err(CelestialError::InvalidParameter(
            "need prograde planar motion (h > 0)",
        ));
    }
    // 離心ベクトル e = (v × h)/μ − r̂ を平面で書く（v × h = (v_y h, −v_x h)）。
    let ex = vy * h / mu - x / r;
    let ey = -vx * h / mu - y / r;
    let e = ex.hypot(ey);
    if e < 1e-12 {
        return Err(CelestialError::InvalidParameter(
            "circular orbit: varpi undefined",
        ));
    }
    let varpi = ey.atan2(ex);
    // p̂ = e/|e|、q̂ = ẑ × p̂。真近点角 ν は r が (p̂, q̂) の成分で決まる。
    let (px, py) = (ex / e, ey / e);
    let (qx, qy) = (-py, px);
    let nu = (x * qx + y * qy).atan2(x * px + y * py);
    // 離心近点角 E と平均近点角 M。
    let big_e =
        2.0 * ((1.0 - e).sqrt() * (0.5 * nu).sin()).atan2((1.0 + e).sqrt() * (0.5 * nu).cos());
    let m = big_e - e * big_e.sin();
    Ok((varpi + m, varpi))
}

/// 角度の列の、連続化した（巻き戻しを補正した）範囲 max − min（rad）。
///
/// 秤動は範囲が有界（2π より小さいことが多い）、循環は範囲が増え続ける。
///
/// Terms: PH-18-035
pub fn unwrapped_span(angles: &[f64]) -> f64 {
    let mut unwrapped = Vec::with_capacity(angles.len());
    let mut offset = 0.0;
    let mut prev: Option<f64> = None;
    for &a in angles {
        if let Some(p) = prev {
            let mut d = a - p;
            while d > std::f64::consts::PI {
                d -= std::f64::consts::TAU;
                offset -= std::f64::consts::TAU;
            }
            while d < -std::f64::consts::PI {
                d += std::f64::consts::TAU;
                offset += std::f64::consts::TAU;
            }
        }
        unwrapped.push(a + offset);
        prev = Some(a);
    }
    let max = unwrapped.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let min = unwrapped.iter().cloned().fold(f64::INFINITY, f64::min);
    max - min
}

/// 共鳴角（rad）。小天体と摂動天体の平均運動の比 `n_b / n_p = p / q`（`p > q ≥ 1`）に対し、
/// `φ = q λ_b − p λ_p + (p − q) ϖ_b`。平均運動の比で `q n_b − p n_p = 0` なので、
/// 共鳴の中心の周りでは φ の時間変化は小さい（小天体の平均運動が共鳴からずれると φ は回る）。
///
/// 例：Hilda 群は `n_b / n_J = 3/2`、`φ = 2λ_b − 3λ_J + ϖ_b`。
fn resonant_angle(p: u32, q: u32, lambda_b: f64, lambda_p: f64, varpi_b: f64) -> f64 {
    let (p, q) = (p as f64, q as f64);
    q * lambda_b - p * lambda_p + (p - q) * varpi_b
}

/// 摂動天体が一定の円軌道を回る平面制限問題（小天体は質量ゼロ）。
///
/// 加速度（慣性系、原点は主天体）：
/// `a = −GM_h r / r³ − GM_p (r − r_p)/|r − r_p|³ − GM_p r_p / |r_p|³`（最後の項は主天体の反跳）。
///
/// Terms: PH-18-035
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarRestrictedResonance {
    /// 主天体の GM。
    pub host: GravitationalParameter,
    /// 摂動天体の GM。
    pub perturber: GravitationalParameter,
    /// 摂動天体の軌道半径（円軌道）。
    pub perturber_a: Length,
}

impl PlanarRestrictedResonance {
    /// 摂動天体の平均運動 `n_p = √((GM_h + GM_p) / a_p³)`（二体の公転。主天体の反跳を含む）。
    fn perturber_rate(&self) -> f64 {
        let a = self.perturber_a.value();
        ((self.host.m3_per_s2() + self.perturber.m3_per_s2()) / (a * a * a)).sqrt()
    }

    /// 時刻 `0` から `t_end` まで `steps` 歩の RK4 で積分し、終端の位置と速度を返す。
    ///
    /// # Errors
    /// `steps` が 0 のとき。
    ///
    /// Terms: PH-18-035
    pub fn propagate(
        &self,
        pos: [Length; 2],
        vel: [Velocity; 2],
        t_end: Time,
        steps: usize,
    ) -> Result<([Length; 2], [Velocity; 2]), CelestialError> {
        if steps == 0 {
            return Err(CelestialError::InvalidParameter("steps must be positive"));
        }
        let s0 = [
            pos[0].value(),
            pos[1].value(),
            vel[0].value(),
            vel[1].value(),
        ];
        let s =
            super::integrator::integrate_rk4(s0, t_end.value(), steps, &|t: f64, y: &[f64; 4]| {
                self.derivative(t, y)
            });
        Ok((
            [Length::new(s[0]), Length::new(s[1])],
            [Velocity::new(s[2]), Velocity::new(s[3])],
        ))
    }

    /// 時刻 `t0` の状態から `duration` の間、`steps` 歩の RK4 で積分し、
    /// 各歩の境界で（`samples` 個おきに）小天体の軌道長半径（二体の vis-viva）を記録する。
    ///
    /// 主天体の周りの二体の軌道長半径 `a = 1 / (2/r − v²/GM_h)` を、摂動の下でも各時刻で求める。
    /// 戻り値の最初の要素は `t0` の値。
    ///
    /// # Errors
    /// `steps` が 0、または `samples` が 0 のとき。
    ///
    /// Terms: PH-18-035, PH-18-039
    pub fn track_semi_major_axis(
        &self,
        pos: [f64; 2],
        vel: [f64; 2],
        t0: f64,
        duration: f64,
        steps: usize,
        samples: usize,
    ) -> Result<Vec<f64>, CelestialError> {
        if steps == 0 || samples == 0 {
            return Err(CelestialError::InvalidParameter(
                "steps and samples must be positive",
            ));
        }
        let gm_h = self.host.m3_per_s2();
        let a_of = |s: &[f64; 4]| {
            let r = s[0].hypot(s[1]);
            let v2 = s[2] * s[2] + s[3] * s[3];
            1.0 / (2.0 / r - v2 / gm_h)
        };
        let h = duration / steps as f64;
        let mut s = [pos[0], pos[1], vel[0], vel[1]];
        let mut t = t0;
        let mut out = vec![a_of(&s)];
        for k in 0..steps {
            s = rk4_step(&s, t, h, &|tt: f64, ss: &[f64; 4]| self.derivative(tt, ss));
            t += h;
            if (k + 1) % (steps / samples).max(1) == 0 {
                out.push(a_of(&s));
            }
        }
        Ok(out)
    }

    /// 円制限三体問題のヤコビ定数（正規化単位）。
    ///
    /// 前提：`a_p = 1` かつ `GM_h + GM_p = 1`（平均運動 1、二天体の重心を原点にした回転座標系）。
    /// 慣性系の状態を、重心の周りの回転座標系に変換し、`tides::cr3bp::effective_potential` で
    /// `C = 2Ω − v²` を求める。
    ///
    /// # Errors
    /// 正規化単位でないとき、または Ω の特異点のとき。
    ///
    /// Terms: PH-18-036, PH-18-037
    pub fn jacobi_constant(
        &self,
        pos: [Length; 2],
        vel: [Velocity; 2],
        t: Time,
    ) -> Result<f64, CelestialError> {
        let gm_p = self.perturber.m3_per_s2();
        let total = self.host.m3_per_s2() + gm_p;
        if (total - 1.0).abs() > 1e-12 || (self.perturber_a.value() - 1.0).abs() > 1e-12 {
            return Err(CelestialError::InvalidParameter(
                "normalized units required: a_p = 1, GM_h + GM_p = 1",
            ));
        }
        let mu = gm_p;
        let (sn, cs) = t.value().sin_cos();
        // 重心の位置：主天体は −μ r_p、摂動天体は (1−μ) r_p（r_p は摂動天体の位置、|r_p| = 1）。
        let (x, y) = (pos[0].value(), pos[1].value());
        let (vx, vy) = (vel[0].value(), vel[1].value());
        let xb = [x - mu * cs, y - mu * sn];
        let vb = [vx - mu * (-sn), vy - mu * cs];
        // 角速度 1 で回る座標系へ（R(−t)）。
        let xr = [cs * xb[0] + sn * xb[1], -sn * xb[0] + cs * xb[1]];
        let vi = [cs * vb[0] + sn * vb[1], -sn * vb[0] + cs * vb[1]];
        // v_rot = R(−t) v_b − ω × x_rot、ω × x = (−y, x)。
        let vr = [vi[0] + xr[1], vi[1] - xr[0]];
        let omega = crate::tides::cr3bp::effective_potential(mu, [xr[0], xr[1], 0.0])
            .map_err(|_| CelestialError::InvalidParameter("singular point in Jacobi constant"))?;
        Ok(2.0 * omega - (vr[0] * vr[0] + vr[1] * vr[1]))
    }

    /// 時刻 `t` の摂動天体の位置（λ_p(t) = n_p t）。
    fn perturber_position(&self, t: f64) -> [f64; 2] {
        let a = self.perturber_a.value();
        let phase = self.perturber_rate() * t;
        [a * phase.cos(), a * phase.sin()]
    }

    /// 状態 `[x, y, ẋ, ẏ]` の時間微分。
    fn derivative(&self, t: f64, s: &[f64; 4]) -> [f64; 4] {
        let (x, y) = (s[0], s[1]);
        let r2 = x * x + y * y;
        let r3 = r2 * r2.sqrt();
        let rp = self.perturber_position(t);
        let a_p = self.perturber_a.value();
        let dx = x - rp[0];
        let dy = y - rp[1];
        let d2 = dx * dx + dy * dy;
        let d3 = d2 * d2.sqrt();
        let gm_h = self.host.m3_per_s2();
        let gm_p = self.perturber.m3_per_s2();
        let ax = -gm_h * x / r3 - gm_p * dx / d3 - gm_p * rp[0] / (a_p * a_p * a_p);
        let ay = -gm_h * y / r3 - gm_p * dy / d3 - gm_p * rp[1] / (a_p * a_p * a_p);
        [s[2], s[3], ax, ay]
    }

    /// 初期の位置と速度から、共鳴角 `φ` を `steps` 歩（刻み `dt`）ごとに記録する。
    ///
    /// 戻り値は `steps + 1` 個の値（t = 0 を含む）。RK4 で積分する。
    ///
    /// # Errors
    /// 円軌道、後退軌道、または `dt` が正でないとき。
    ///
    /// Terms: PH-18-035
    pub fn sample_resonant_angle(
        &self,
        pos: [Length; 2],
        vel: [Velocity; 2],
        p: u32,
        q: u32,
        dt: Time,
        steps: usize,
    ) -> Result<Vec<f64>, CelestialError> {
        let h = dt.value();
        if h.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Err(CelestialError::InvalidParameter("dt must be positive"));
        }
        let mut s = [
            pos[0].value(),
            pos[1].value(),
            vel[0].value(),
            vel[1].value(),
        ];
        let mut t = 0.0;
        let mut out = Vec::with_capacity(steps + 1);
        let record = |t: f64, s: &[f64; 4]| -> Result<f64, CelestialError> {
            let p_state = [Length::new(s[0]), Length::new(s[1])];
            let v_state = [Velocity::new(s[2]), Velocity::new(s[3])];
            let (lb, vb) = planar_longitudes(p_state, v_state, self.host)?;
            let lp = self.perturber_rate() * t;
            Ok(resonant_angle(p, q, lb, lp, vb))
        };
        out.push(record(t, &s)?);
        for _ in 0..steps {
            s = rk4_step(&s, t, h, &|tt: f64, ss: &[f64; 4]| self.derivative(tt, ss));
            t += h;
            out.push(record(t, &s)?);
        }
        Ok(out)
    }
}
