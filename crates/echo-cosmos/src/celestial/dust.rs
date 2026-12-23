//! 彗星の塵の尾（PH-18-040）：輻射圧と重力の比 β、塵の軌道、シンクロンとシンダイン、イオンの尾の向き。
//!
//! 輻射圧と重力の比（球形の粒子、幾何光学の極限で効率 Q_pr）：
//!
//! - 輻射圧：`F_rad = Q_pr (L / (4π r² c)) π s²`（外向き、r⁻²）。
//! - 太陽の重力：`F_g = (G M / r²) (4/3) π s³ ρ`（内向き、r⁻²）。
//! - 比：`β = F_rad / F_g = 3 Q_pr L / (16 π G M c ρ s)`（Burns, Lamy, Soter 1979 の形。版は要確認）。
//!
//! 両方が r⁻² なので β は距離に依らない。塵の運動は有効な重力 `GM (1 − β)` の下の軌道になる。
//! β = 1 では直線運動、β > 1 では斥力。
//!
//! シンクロン：同じ時刻に放出された粒子の集まり（β を変える）。シンダイン：同じ β の粒子が、
//! 異なる時刻に放出された集まり。どちらも、核は半径 `R_c` の円軌道を回るとし、放出時には核の速度を持つ
//! 単純化を置く（試験では β = 0 で核と一致することを確かめる）。
//!
//! イオンの尾：太陽風の方向に沿う現象論。向きは太陽から核へ向かう方向（太陽の反対側へ伸びる）。
//!
//! 出典：Burns, Lamy, Soter (1979), Icarus 40（書誌は要確認）。太陽の GM、光度は呼び出し側が与える。
//!
//! Terms: PH-18-040

use echo_core::units::{Density, Length, Power, Time, Velocity};

use super::CelestialError;
use crate::GravitationalParameter;

/// 輻射圧と重力の比 β = 3 Q_pr L / (16 π G M c ρ s)。
///
/// `gm` は太陽の GM（`G M`）。
///
/// # Errors
/// 効率、光度、密度、半径、光速のいずれかが正でないとき。
///
/// Terms: PH-18-040
pub fn radiation_pressure_ratio(
    q_pr: f64,
    luminosity: Power,
    gm: GravitationalParameter,
    light_speed: Velocity,
    density: Density,
    radius: Length,
) -> Result<f64, CelestialError> {
    let l = luminosity.value();
    let c = light_speed.value();
    let rho = density.value();
    let s = radius.value();
    let mu = gm.m3_per_s2();
    if !(q_pr > 0.0 && l > 0.0 && c > 0.0 && rho > 0.0 && s > 0.0 && mu > 0.0) {
        return Err(CelestialError::InvalidParameter(
            "all inputs must be positive",
        ));
    }
    Ok(3.0 * q_pr * l / (16.0 * std::f64::consts::PI * mu * c * rho * s))
}

/// 塵の運動（平面、慣性系、主天体の周り）。有効な GM は `GM (1 − β)`。
///
/// Terms: PH-18-040
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DustDynamics {
    /// 太陽の GM。
    pub gm: GravitationalParameter,
    /// 輻射圧と重力の比 β。
    pub beta: f64,
}

impl DustDynamics {
    /// 状態 `[x, y, ẋ, ẏ]` の時間微分（有効な重力の下）。
    fn derivative(&self, s: &[f64; 4]) -> [f64; 4] {
        let r2 = s[0] * s[0] + s[1] * s[1];
        let r3 = r2 * r2.sqrt();
        let k = self.gm.m3_per_s2() * (1.0 - self.beta) / r3;
        [s[2], s[3], -k * s[0], -k * s[1]]
    }

    /// 初期の位置と速度から、時刻 `t` まで RK4 で `steps` 歩進める。
    ///
    /// # Errors
    /// `steps` が 0 のとき。
    ///
    /// Terms: PH-18-040
    pub fn propagate(
        &self,
        pos: [Length; 2],
        vel: [Velocity; 2],
        t: Time,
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
        let s = super::integrator::integrate_rk4(s0, t.value(), steps, &|_t: f64, y: &[f64; 4]| {
            self.derivative(y)
        });
        Ok((
            [Length::new(s[0]), Length::new(s[1])],
            [Velocity::new(s[2]), Velocity::new(s[3])],
        ))
    }
}

/// 彗星の核の位置（半径 `R_c` の円軌道、`ω = √(GM / R_c³)`、平面、角度 `ω t`）。
///
/// Terms: PH-18-040
pub fn comet_position(gm: GravitationalParameter, orbit_radius: Length, t: Time) -> [Length; 2] {
    let r = orbit_radius.value();
    let omega = (gm.m3_per_s2() / (r * r * r)).sqrt();
    let (sn, cs) = (omega * t.value()).sin_cos();
    [Length::new(r * cs), Length::new(r * sn)]
}

/// 核の速度 `v = ω R_c (−sin ω t, cos ω t)`。
///
/// Terms: PH-18-040
pub fn comet_velocity(gm: GravitationalParameter, orbit_radius: Length, t: Time) -> [Velocity; 2] {
    let r = orbit_radius.value();
    let omega = (gm.m3_per_s2() / (r * r * r)).sqrt();
    let phase = omega * t.value();
    let (sn, cs) = phase.sin_cos();
    [
        Velocity::new(-omega * r * sn),
        Velocity::new(omega * r * cs),
    ]
}

/// 時刻 `release` に核から放出された塵（核の速度を持つ）の、時刻 `t` の位置。
///
/// Terms: PH-18-040
pub fn dust_position(
    dynamics: &DustDynamics,
    gm: GravitationalParameter,
    orbit_radius: Length,
    release: Time,
    t: Time,
    steps: usize,
) -> Result<[Length; 2], CelestialError> {
    let pos0 = comet_position(gm, orbit_radius, release);
    let vel0 = comet_velocity(gm, orbit_radius, release);
    let (pos, _) = dynamics.propagate(pos0, vel0, Time::new(t.value() - release.value()), steps)?;
    Ok(pos)
}

/// 塵の尾の向き（イオンの尾）：太陽から核へ向かう単位ベクトル（太陽の反対側へ伸びる現象論）。
///
/// # Errors
/// 核が太陽の位置と一致するとき。
///
/// Terms: PH-18-040
pub fn ion_tail_direction(sun_to_comet: [Length; 2]) -> Result<[f64; 2], CelestialError> {
    let x = sun_to_comet[0].value();
    let y = sun_to_comet[1].value();
    let n = x.hypot(y);
    if n == 0.0 {
        return Err(CelestialError::InvalidParameter(
            "comet at the sun position",
        ));
    }
    Ok([x / n, y / n])
}
