//! 潮汐トルクによる自転と軌道の進化（PH-18-034）。
//!
//! 一定の時間の遅れ（constant time lag）の線形化した円軌道・共面モデル。
//! 潮汐を起こす伴天体の質量 M_c（質量パラメータ GM_c）、伴天体までの距離 a、
//! 主天体（自転する惑星）の半径 R、二次のポテンシャル Love 数 k₂、時間の遅れ Δt
//! に対して、自転への潮汐トルクは
//!
//! `τ = −3 k₂ Δt (ω − n) G M_c² R⁵ / a⁶`
//!
//! である。ここで `n = sqrt((GM_p + GM_c) / a³)` は公転の平均運動。
//! 導出：二次の潮汐ポテンシャルの伴天体の周波数 `2|ω − n|` の成分による
//! 散逸トルク `−(3/2) k₂ sin(2ε) G M_c² R⁵ / a⁶` に、時間の遅れ
//! `2ε ≈ 2 Δt (ω − n)` を入れた線形近似。モデルの形は Mignard (1979) および
//! Hut (1981) の constant time-lag モデルの円軌道・小さい遅れの極限
//! （書誌の版は要確認）。軌道の運動方程式は角運動量の反作用
//! `dL_orb/dt = −τ`、`L_orb = μ_red sqrt(G (M_p + M_c) a)` から
//! `da/dt = −2 a τ / L_orb` とし、全角運動量 `C ω + L_orb` を保存させる。
//!
//! 同期回転は `ω = n`（トルク 0）。ω > n なら自転が減速して a が増え、
//! ω < n なら自転が加速して a が減る。
//!
//! 適用範囲：円軌道・共面・ω ≈ n 近傍の線形時間の遅れ・一定の物性値。
//! 偏心軌道、軌道面の傾き、自転軸の歳差、内部の粘弾性の周波数依存は含まない。
//!
//! Terms: PH-18-034

use echo_core::units::{AngularMomentum, Dim, Length, Power, Quantity, Time};
use typenum::consts::{N2, P1, P2, Z0};

use super::TideError;
use crate::GravitationalParameter;
use crate::nbody::NEWTON_G;

/// 力のモーメント（kg m² s⁻² = N m）。エネルギーと同じ SI 次元。
///
/// Terms: PH-18-034
pub type Torque = Quantity<Dim<P2, P1, N2, Z0, Z0, Z0, Z0>, f64>;

/// 円軌道・共面の潮汐進化モデルの構成。
///
/// `planet_*` は自転する主天体、`companion_gm` は潮汐を起こす伴天体。
/// 主天体の慣性モーメントは `C = inertia_factor × M_p R²`（`inertia_factor` は無次元）。
///
/// Terms: PH-18-034
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircularTideSystem {
    /// 主天体の質量パラメータ GM_p（m³ s⁻²）。
    pub planet_gm: GravitationalParameter,
    /// 伴天体の質量パラメータ GM_c（m³ s⁻²）。
    pub companion_gm: GravitationalParameter,
    /// 主天体の半径 R（m）。
    pub planet_radius: Length,
    /// 慣性モーメント係数 C / (M_p R²)（無次元、例：一様球で 0.4）。
    pub inertia_factor: f64,
    /// 二次のポテンシャル Love 数 k₂（無次元）。
    pub love_k2: f64,
    /// 一定の時間の遅れ Δt（s）。
    pub time_lag: Time,
}

/// 円軌道の潮汐進化の状態。
///
/// Terms: PH-18-034
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircularTideState {
    /// 主天体の自転角速度 ω（rad s⁻¹、順行が正）。
    pub spin_rad_s: f64,
    /// 相対軌道の長半径 a（m）。
    pub semi_major_axis: Length,
}

fn validate_system(system: &CircularTideSystem) -> Result<f64, TideError> {
    let gm_p = system.planet_gm.m3_per_s2();
    let gm_c = system.companion_gm.m3_per_s2();
    let radius = system.planet_radius.value();
    let lag = system.time_lag.value();
    if !(gm_p > 0.0 && gm_p.is_finite() && gm_c > 0.0 && gm_c.is_finite()) {
        return Err(TideError::InvalidParameter(
            "planet and companion GM must be positive and finite",
        ));
    }
    if !(radius > 0.0 && radius.is_finite()) {
        return Err(TideError::InvalidParameter(
            "radius must be positive and finite",
        ));
    }
    if !(system.inertia_factor > 0.0 && system.inertia_factor.is_finite()) {
        return Err(TideError::InvalidParameter(
            "inertia factor must be positive and finite",
        ));
    }
    if !(system.love_k2 >= 0.0 && system.love_k2.is_finite()) {
        return Err(TideError::InvalidParameter(
            "k2 must be non-negative and finite",
        ));
    }
    if !(lag >= 0.0 && lag.is_finite()) {
        return Err(TideError::InvalidParameter(
            "time lag must be non-negative and finite",
        ));
    }
    Ok(gm_p)
}

fn validate_state(
    system: &CircularTideSystem,
    state: &CircularTideState,
) -> Result<f64, TideError> {
    let gm_p = validate_system(system)?;
    let a = state.semi_major_axis.value();
    if !(a > 0.0 && a.is_finite()) {
        return Err(TideError::InvalidParameter(
            "semi-major axis must be positive and finite",
        ));
    }
    if !state.spin_rad_s.is_finite() {
        return Err(TideError::InvalidParameter("spin must be finite"));
    }
    Ok(gm_p)
}

/// 公転の平均運動 `n = sqrt((GM_p + GM_c) / a³)`（rad s⁻¹）。
///
/// # Errors
/// 構成と長半径が有効でないとき。
///
/// Terms: PH-18-034
pub fn orbital_mean_motion(
    system: &CircularTideSystem,
    semi_major_axis: Length,
) -> Result<f64, TideError> {
    validate_system(system)?;
    let a = semi_major_axis.value();
    if !(a > 0.0 && a.is_finite()) {
        return Err(TideError::InvalidParameter(
            "semi-major axis must be positive and finite",
        ));
    }
    let total_gm = system.planet_gm.m3_per_s2() + system.companion_gm.m3_per_s2();
    Ok((total_gm / (a * a * a)).sqrt())
}

/// 同期回転の自転角速度（rad s⁻¹）。`ω_sync = n(a)`。
///
/// # Errors
/// 構成と長半径が有効でないとき。
///
/// Terms: PH-18-034
pub fn synchronous_spin(
    system: &CircularTideSystem,
    semi_major_axis: Length,
) -> Result<f64, TideError> {
    orbital_mean_motion(system, semi_major_axis)
}

/// 主天体の慣性モーメント C = inertia_factor × M_p R²（kg m²）。
fn moment_of_inertia(system: &CircularTideSystem) -> f64 {
    let m_p = system.planet_gm.m3_per_s2() / NEWTON_G;
    let r = system.planet_radius.value();
    system.inertia_factor * m_p * r * r
}

/// 換算質量 μ_red = m_p m_c / (m_p + m_c)（kg）。
fn reduced_mass(system: &CircularTideSystem) -> f64 {
    let gm_p = system.planet_gm.m3_per_s2();
    let gm_c = system.companion_gm.m3_per_s2();
    gm_p * gm_c / (NEWTON_G * (gm_p + gm_c))
}

/// 自転に働く潮汐トルク `τ = −3 k₂ Δt (ω − n) (GM_c)² R⁵ / (G a⁶)`（N m）。
///
/// ω > n のとき負（減速）、ω < n のとき正（加速）、同期で 0。
///
/// # Errors
/// 構成・状態が有効でないとき。
///
/// Terms: PH-18-034
pub fn tidal_torque(
    system: &CircularTideSystem,
    state: &CircularTideState,
) -> Result<Torque, TideError> {
    validate_state(system, state)?;
    let a = state.semi_major_axis.value();
    let n = orbital_mean_motion(system, state.semi_major_axis)?;
    let gm_c = system.companion_gm.m3_per_s2();
    let r = system.planet_radius.value();
    let r5 = r * r * r * r * r;
    let a6 = a * a * a * a * a * a;
    let coefficient =
        3.0 * system.love_k2 * system.time_lag.value() * (gm_c * gm_c / NEWTON_G) * r5 / a6;
    Ok(Torque::new(-coefficient * (state.spin_rad_s - n)))
}

/// 自転側と軌道側の角運動量（kg m² s⁻¹）を返す。
///
/// 自転 `L_spin = C ω`、軌道 `L_orb = μ_red sqrt(G (M_p + M_c) a)`。
///
/// # Errors
/// 構成・状態が有効でないとき。
///
/// Terms: PH-18-034
pub fn angular_momenta(
    system: &CircularTideSystem,
    state: &CircularTideState,
) -> Result<(AngularMomentum, AngularMomentum), TideError> {
    validate_state(system, state)?;
    let c = moment_of_inertia(system);
    let spin = c * state.spin_rad_s;
    let mu = reduced_mass(system);
    let total_gm = system.planet_gm.m3_per_s2() + system.companion_gm.m3_per_s2();
    let a = state.semi_major_axis.value();
    let orbital = mu * (total_gm * a).sqrt();
    Ok((AngularMomentum::new(spin), AngularMomentum::new(orbital)))
}

/// 系全体の角運動量 `L_spin + L_orb`（kg m² s⁻¹）。
///
/// # Errors
/// 構成・状態が有効でないとき。
///
/// Terms: PH-18-034
pub fn total_angular_momentum(
    system: &CircularTideSystem,
    state: &CircularTideState,
) -> Result<AngularMomentum, TideError> {
    let (spin, orbital) = angular_momenta(system, state)?;
    Ok(spin + orbital)
}

/// 潮汐散逸のパワー `P = −τ (ω − n) = 3 k₂ Δt (ω − n)² (GM_c)² R⁵ / (G a⁶)`（W）。
///
/// 常に 0 以上で、同期では 0。機械エネルギーの減少率に等しい。
///
/// # Errors
/// 構成・状態が有効でないとき。
///
/// Terms: PH-18-034
pub fn dissipated_power(
    system: &CircularTideSystem,
    state: &CircularTideState,
) -> Result<Power, TideError> {
    let torque = tidal_torque(system, state)?.value();
    let n = orbital_mean_motion(system, state.semi_major_axis)?;
    Ok(Power::new(-torque * (state.spin_rad_s - n)))
}

/// 状態の時間微分 `(dω/dt, da/dt)`（内部計算用の f64）。
fn derivatives(
    system: &CircularTideSystem,
    state: &CircularTideState,
) -> Result<(f64, f64), TideError> {
    validate_state(system, state)?;
    let tau = tidal_torque(system, state)?.value();
    let c = moment_of_inertia(system);
    let d_spin = tau / c;
    let mu = reduced_mass(system);
    let total_gm = system.planet_gm.m3_per_s2() + system.companion_gm.m3_per_s2();
    let a = state.semi_major_axis.value();
    let l_orb = mu * (total_gm * a).sqrt();
    let d_a = -2.0 * a * tau / l_orb;
    Ok((d_spin, d_a))
}

/// 時間刻み `dt` の 4 次ルンゲ・クッタ法の 1 歩。
///
/// # Errors
/// 構成・状態が有効でない、または `dt` が有限でないとき。
///
/// Terms: PH-18-034
pub fn rk4_step(
    system: &CircularTideSystem,
    state: &CircularTideState,
    dt: Time,
) -> Result<CircularTideState, TideError> {
    validate_state(system, state)?;
    let h = dt.value();
    if !h.is_finite() {
        return Err(TideError::InvalidParameter("time step must be finite"));
    }
    let offset = |base: &CircularTideState, k_spin: f64, k_a: f64, factor: f64| CircularTideState {
        spin_rad_s: base.spin_rad_s + factor * h * k_spin,
        semi_major_axis: Length::new(base.semi_major_axis.value() + factor * h * k_a),
    };
    let k1 = derivatives(system, state)?;
    let s2 = offset(state, k1.0, k1.1, 0.5);
    let k2 = derivatives(system, &s2)?;
    let s3 = offset(state, k2.0, k2.1, 0.5);
    let k3 = derivatives(system, &s3)?;
    let s4 = offset(state, k3.0, k3.1, 1.0);
    let k4 = derivatives(system, &s4)?;
    Ok(CircularTideState {
        spin_rad_s: state.spin_rad_s + h / 6.0 * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0),
        semi_major_axis: Length::new(
            state.semi_major_axis.value() + h / 6.0 * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1),
        ),
    })
}

/// `steps` 歩、`rk4_step` で進めた状態を返す。
///
/// # Errors
/// 構成・状態・刻みが有効でないとき。
///
/// Terms: PH-18-034
pub fn integrate(
    system: &CircularTideSystem,
    initial: &CircularTideState,
    dt: Time,
    steps: usize,
) -> Result<CircularTideState, TideError> {
    validate_state(system, initial)?;
    if !dt.value().is_finite() {
        return Err(TideError::InvalidParameter("time step must be finite"));
    }
    let mut state = *initial;
    for _ in 0..steps {
        state = rk4_step(system, &state, dt)?;
    }
    Ok(state)
}

/// 同期（`|ω − n| / n ≤ tolerance`）に達するまで積分する。
///
/// 初期状態が既に同期に近ければ 0 歩で返す。`max_steps` 以内に達しないときは
/// [`TideError::NoConvergence`] を返す。
///
/// # Errors
/// 構成・状態・刻み・許容度が有効でない、または `max_steps` 以内に同期に
/// 達しないとき。
///
/// Terms: PH-18-034
pub fn integrate_until_synchronous(
    system: &CircularTideSystem,
    initial: &CircularTideState,
    dt: Time,
    max_steps: usize,
    tolerance: f64,
) -> Result<(CircularTideState, usize), TideError> {
    validate_state(system, initial)?;
    if !dt.value().is_finite() || !(tolerance > 0.0 && tolerance.is_finite()) {
        return Err(TideError::InvalidParameter(
            "time step and tolerance must be finite and tolerance positive",
        ));
    }
    let mut state = *initial;
    for step in 0..=max_steps {
        let n = orbital_mean_motion(system, state.semi_major_axis)?;
        if n > 0.0 && ((state.spin_rad_s - n) / n).abs() <= tolerance {
            return Ok((state, step));
        }
        if step == max_steps {
            break;
        }
        state = rk4_step(system, &state, dt)?;
    }
    Err(TideError::NoConvergence)
}
