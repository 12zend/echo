//! 二体問題のケプラー運動（楕円のみ）。
//!
//! 軌道要素から任意時刻の位置・速度を解析的に求める。ケプラー方程式は
//! Newton 法で解く（離心率 0.99 まで収束する開始値を使う）。
//!
//! 式の出典：Vallado, *Fundamentals of Astrodynamics and Applications*（4th ed.）の
//! 軌道要素から位置・速度への変換（perifocal 座標の回転）。ケプラー方程式は
//! `M = E − e sin E`（JPL 近似位置の表の注記と同じ）。
//!
//! Terms: PH-18-003, PH-18-002

use echo_core::units::{Length, Time, Velocity};

use crate::{CosmosError, GravitationalParameter};

/// 楕円軌道の要素（元期での値）。
///
/// 角度はすべてラジアン。元期は TT の J2000.0 からの秒で表す。
/// Terms: PH-18-003
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeplerElements {
    /// 長半径 a。
    pub semi_major_axis: Length,
    /// 離心率 e（`0 <= e < 1`）。
    pub eccentricity: f64,
    /// 軌道傾斜角 i（基準面からの角度）。
    pub inclination_rad: f64,
    /// 昇交点経度 Ω。
    pub node_rad: f64,
    /// 近点引数 ω。
    pub arg_periapsis_rad: f64,
    /// 元期での平均近点角 M₀。
    pub mean_anomaly_epoch_rad: f64,
    /// 元期（TT の J2000.0 からの秒）。
    pub epoch: Time,
}

/// 位置と速度（基準面の直交座標）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StateVector {
    /// 位置 r。
    pub position: [Length; 3],
    /// 速度 v。
    pub velocity: [Velocity; 3],
}

/// ケプラー方程式 `M = E − e sin E` を解いて離心近点角 E を返す。
///
/// `mean_anomaly` は任意の実数（内部で −π〜π に戻す）。戻り値は同じ範囲の E。
/// Newton 法の開始値は Danby（1987）の `M + 0.85 e sign(sin M)`。
///
/// # Errors
/// 離心率が `0 <= e < 1` の外、または反復が収束しない場合に返す。
///
/// Terms: PH-18-003
pub fn solve_kepler(mean_anomaly: f64, eccentricity: f64) -> Result<f64, CosmosError> {
    if !(0.0..1.0).contains(&eccentricity) {
        return Err(CosmosError::EccentricityOutOfRange(eccentricity));
    }
    let m = wrap_pi(mean_anomaly);
    let mut e_anom = m + 0.85 * eccentricity * m.sin().signum();
    for _ in 0..100 {
        let f = e_anom - eccentricity * e_anom.sin() - m;
        let fp = 1.0 - eccentricity * e_anom.cos();
        let delta = f / fp;
        e_anom -= delta;
        if delta.abs() < 1e-15 {
            return Ok(e_anom);
        }
    }
    Err(CosmosError::KeplerNoConvergence)
}

/// 角度を −π〜π に戻す。
pub fn wrap_pi(angle: f64) -> f64 {
    let two_pi = std::f64::consts::TAU;
    let a = angle.rem_euclid(two_pi);
    if a > std::f64::consts::PI {
        a - two_pi
    } else {
        a
    }
}

/// 平均近点角 `m` での位置と速度（SI の値、m と m s⁻¹）。
///
/// `mean_motion` は平均近点角の変化率 dM/dt（rad s⁻¹）で、速度の計算に使う。
/// 位置は `m` だけで決まる。ケプラー運動では `mean_motion = sqrt(GM / a³)`。
///
/// # Errors
/// ケプラー方程式の解が得られないとき。
///
/// Terms: PH-18-003
pub fn state_si_from_mean_anomaly(
    a: f64,
    e: f64,
    inclination: f64,
    node: f64,
    arg_periapsis: f64,
    mean_anomaly: f64,
    mean_motion: f64,
) -> Result<([f64; 3], [f64; 3]), CosmosError> {
    let e_anom = solve_kepler(mean_anomaly, e)?;
    let (sin_e, cos_e) = e_anom.sin_cos();
    let beta = (1.0 - e * e).sqrt();
    let denom = 1.0 - e * cos_e;

    // perifocal 座標（近点を x 軸）の位置と速度。
    let xp = a * (cos_e - e);
    let yp = a * beta * sin_e;
    let vxp = -a * mean_motion * sin_e / denom;
    let vyp = a * mean_motion * beta * cos_e / denom;

    // 3 つの回転 R3(−Ω) R1(−i) R3(−ω) を明示した列ベクトルで適用する。
    let (so, co) = node.sin_cos();
    let (si, ci) = inclination.sin_cos();
    let (sw, cw) = arg_periapsis.sin_cos();
    let p_hat = [co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si];
    let q_hat = [-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si];
    let mut r = [0.0; 3];
    let mut v = [0.0; 3];
    for k in 0..3 {
        r[k] = xp * p_hat[k] + yp * q_hat[k];
        v[k] = vxp * p_hat[k] + vyp * q_hat[k];
    }
    Ok((r, v))
}

impl KeplerElements {
    /// 時刻 `t`（TT の J2000.0 からの秒）での位置と速度を、GM のケプラー運動として求める。
    ///
    /// 平均運動は `n = sqrt(GM / a³)`。`gm` は中心天体の GM（m³ s⁻²）。
    ///
    /// # Errors
    /// 離心率が範囲外のとき、またはケプラー方程式が解けないとき。
    ///
    /// Terms: PH-18-003
    pub fn state_at(
        &self,
        gm: GravitationalParameter,
        t: Time,
    ) -> Result<StateVector, CosmosError> {
        let a = self.semi_major_axis.value();
        let n = (gm.m3_per_s2() / (a * a * a)).sqrt();
        let dt = t.value() - self.epoch.value();
        let m = self.mean_anomaly_epoch_rad + n * dt;
        let (r, v) = state_si_from_mean_anomaly(
            a,
            self.eccentricity,
            self.inclination_rad,
            self.node_rad,
            self.arg_periapsis_rad,
            m,
            n,
        )?;
        Ok(StateVector {
            position: r.map(Length::new),
            velocity: v.map(Velocity::new),
        })
    }

    /// 軌道周期 T = 2π sqrt(a³ / GM)。
    ///
    /// Terms: PH-18-003
    pub fn period(&self, gm: GravitationalParameter) -> Time {
        let a = self.semi_major_axis.value();
        Time::new(std::f64::consts::TAU * (a * a * a / gm.m3_per_s2()).sqrt())
    }
}
