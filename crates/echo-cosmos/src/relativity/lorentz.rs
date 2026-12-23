//! 特殊相対論：ローレンツ変換、光行差、ドップラー効果、時間の遅れ、長さの収縮、
//! 分光放射輝度の変換。
//!
//! 式の出典：特殊相対論の標準的な結果（Einstein 1905）。4 元運動量・4 元速度の
//! ローレンツ変換から直接導く。放射輝度の不変量 `I_ν / ν³` は Rybicki & Lightman,
//! *Radiative Processes in Astrophysics* (1979) §4.9 の標準的な結果（本文は未確認）。
//!
//! Terms: PH-18-008, PH-18-009, PH-18-010, PH-18-011

use echo_core::units::{Frequency, Length, Time, Velocity};

use super::RelativityError;

/// 時空の事象（座標時間と位置）。
///
/// Terms: PH-18-009
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpacetimeEvent {
    /// 座標時間。
    pub time: Time,
    /// 位置。
    pub position: [Length; 3],
}

/// 光子の変換結果（周波数比・赤方偏移・観測者系での進行方向）。
///
/// Terms: PH-18-010, PH-18-011
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DopplerResult {
    /// 観測周波数 / 放出周波数 `ν_obs / ν_emit`。
    pub frequency_ratio: f64,
    /// 赤方偏移 `z = ν_emit / ν_obs − 1`。
    pub redshift: f64,
    /// 観測者系での光子の進行方向（単位ベクトル）。
    pub observed_direction: [f64; 3],
}

/// 周波数あたりの分光放射輝度 `I_ν`（SI: W m⁻² sr⁻¹ Hz⁻¹）。
///
/// `I_ν / ν³` がローレンツ不変であることを表すために使う。
///
/// Terms: PH-18-010, PH-18-011
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpecificIntensity(f64);

impl SpecificIntensity {
    /// SI 単位（W m⁻² sr⁻¹ Hz⁻¹）の値から作る。
    ///
    /// Terms: PH-18-010
    pub const fn from_w_per_m2_sr_hz(value: f64) -> Self {
        Self(value)
    }

    /// SI 単位（W m⁻² sr⁻¹ Hz⁻¹）の値を返す。
    ///
    /// Terms: PH-18-010
    pub const fn w_per_m2_sr_hz(self) -> f64 {
        self.0
    }
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn validate_c(c: Velocity) -> Result<f64, RelativityError> {
    let cv = c.value();
    if !cv.is_finite() || cv <= 0.0 {
        return Err(RelativityError::NonPositiveSpeedOfLight(cv));
    }
    Ok(cv)
}

fn boost_gamma(velocity: [Velocity; 3], c: Velocity) -> Result<(f64, [f64; 3]), RelativityError> {
    let cv = validate_c(c)?;
    let beta = [
        velocity[0].value() / cv,
        velocity[1].value() / cv,
        velocity[2].value() / cv,
    ];
    let beta2 = beta[0] * beta[0] + beta[1] * beta[1] + beta[2] * beta[2];
    if !beta2.is_finite() || beta2 >= 1.0 {
        let speed = beta2.max(0.0).sqrt() * cv;
        return Err(RelativityError::VelocityOutOfRange { speed, c: cv });
    }
    Ok((1.0 / (1.0 - beta2).sqrt(), beta))
}

/// ローレンツ因子 `γ = 1 / sqrt(1 − v²/c²)`。
///
/// `speed` は速さの大きさ（`Velocity` として渡す）。`0 <= speed < c` の外ではエラー。
///
/// Terms: PH-18-008, PH-18-009
pub fn gamma(speed: Velocity, c: Velocity) -> Result<f64, RelativityError> {
    let cv = validate_c(c)?;
    let beta = speed.value() / cv;
    if !beta.is_finite() || !(0.0..1.0).contains(&beta) {
        return Err(RelativityError::VelocityOutOfRange {
            speed: speed.value(),
            c: cv,
        });
    }
    Ok(1.0 / (1.0 - beta * beta).sqrt())
}

/// 運動する時計の進み率 `dτ / dt = sqrt(1 − v²/c²)`。
///
/// Terms: PH-18-008
pub fn time_dilation_rate(speed: Velocity, c: Velocity) -> Result<f64, RelativityError> {
    Ok(1.0 / gamma(speed, c)?)
}

/// 運動方向に測ったローレンツ収縮後の長さ `L = L₀ sqrt(1 − v²/c²)`。
///
/// `proper_length` は静止系での長さ。横方向の長さは変わらない。
///
/// Terms: PH-18-009
pub fn length_contraction(
    proper_length: Length,
    speed: Velocity,
    c: Velocity,
) -> Result<Length, RelativityError> {
    if proper_length.value() < 0.0 {
        return Err(RelativityError::LengthOutOfRange {
            quantity: "proper_length",
            value: proper_length.value(),
        });
    }
    Ok(Length::new(
        proper_length.value() * time_dilation_rate(speed, c)?,
    ))
}

/// 速度 `v` のローレンツ変換を事象に適用する。
///
/// `boost_velocity` は変換先の系 `S'` が元の系 `S` に対して持つ速度。
/// `t' = γ (t − v·x / c²)`、`x' = x + [(γ−1)(v·x)/v² − γ t] v`。
/// `|v| < c` の外ではエラー。
///
/// Terms: PH-18-008, PH-18-009
pub fn lorentz_boost(
    event: SpacetimeEvent,
    boost_velocity: [Velocity; 3],
    c: Velocity,
) -> Result<SpacetimeEvent, RelativityError> {
    let (g, beta) = boost_gamma(boost_velocity, c)?;
    let cv = c.value();
    let t = event.time.value();
    let x = [
        event.position[0].value(),
        event.position[1].value(),
        event.position[2].value(),
    ];
    let beta_dot_x = beta[0] * x[0] + beta[1] * x[1] + beta[2] * x[2];
    let t_new = g * (t - beta_dot_x / cv);
    let v = [
        boost_velocity[0].value(),
        boost_velocity[1].value(),
        boost_velocity[2].value(),
    ];
    let beta2 = beta[0] * beta[0] + beta[1] * beta[1] + beta[2] * beta[2];
    if beta2 == 0.0 {
        return Ok(event);
    }
    let v_dot_x = v[0] * x[0] + v[1] * x[1] + v[2] * x[2];
    let v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let factor = (g - 1.0) * v_dot_x / v2 - g * t;
    let x_new = [
        x[0] + factor * v[0],
        x[1] + factor * v[1],
        x[2] + factor * v[2],
    ];
    Ok(SpacetimeEvent {
        time: Time::new(t_new),
        position: [
            Length::new(x_new[0]),
            Length::new(x_new[1]),
            Length::new(x_new[2]),
        ],
    })
}

fn normalized_direction(direction: [f64; 3]) -> Result<[f64; 3], RelativityError> {
    let n = norm3(direction);
    if !n.is_finite() || n <= 0.0 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "direction",
            value: n,
        });
    }
    Ok([direction[0] / n, direction[1] / n, direction[2] / n])
}

/// 光の進行方向の光行差（観測者の速度による向きの変化）。
///
/// `direction` は元の系（放出源の静止系など）での光子の進行方向。
/// `observer_velocity` は観測者（変換先の系）が元の系に対して持つ速度。
/// 戻り値は観測者系での単位方向ベクトル。
///
/// 式：`n' = [n/γ + (γ/(γ+1))(β·n)β − β] / (1 − β·n)`（ローレンツ変換から導出）。
///
/// Terms: PH-18-010, PH-18-011
pub fn aberrate_direction(
    direction: [f64; 3],
    observer_velocity: [Velocity; 3],
    c: Velocity,
) -> Result<[f64; 3], RelativityError> {
    let n = normalized_direction(direction)?;
    let (g, beta) = boost_gamma(observer_velocity, c)?;
    let beta2 = beta[0] * beta[0] + beta[1] * beta[1] + beta[2] * beta[2];
    if beta2 == 0.0 {
        return Ok(n);
    }
    let beta_dot_n = beta[0] * n[0] + beta[1] * n[1] + beta[2] * n[2];
    let denom = 1.0 - beta_dot_n;
    let coeff = g / (g + 1.0) * beta_dot_n;
    let mut out = [0.0; 3];
    for i in 0..3 {
        out[i] = (n[i] / g + coeff * beta[i] - beta[i]) / denom;
    }
    normalized_direction(out)
}

/// 観測者が運動しているときのドップラー因子 `ν_obs / ν_emit = γ (1 − β·n)`。
///
/// `photon_direction` は放出源の静止系での光子の進行方向、
/// `observer_velocity` は観測者が放出源の静止系に対して持つ速度。
/// 観測者が遠ざかるときは 1 より小さく（赤方偏移）、近づくときは 1 より大きい。
///
/// Terms: PH-18-010, PH-18-011
pub fn doppler_factor(
    photon_direction: [f64; 3],
    observer_velocity: [Velocity; 3],
    c: Velocity,
) -> Result<f64, RelativityError> {
    let n = normalized_direction(photon_direction)?;
    let (g, beta) = boost_gamma(observer_velocity, c)?;
    let beta_dot_n = beta[0] * n[0] + beta[1] * n[1] + beta[2] * n[2];
    Ok(g * (1.0 - beta_dot_n))
}

/// 観測者系で与えた光源の速度と光子の進行方向から `1 + z` を返す。
///
/// `photon_direction_observer_frame` は観測者系での光子の進行方向、
/// `source_velocity` は観測者系での光源の速度。
/// 式：`1 + z = γ (1 − β·n)`（光源が近づく（`β·n > 0`）と 1 より小さい＝青方偏移）。
/// 光源が観測者から遠ざかる向きなら `β·n < 0` で 1 より大きい。
///
/// Terms: PH-18-010, PH-18-011
pub fn doppler_redshift_from_source(
    photon_direction_observer_frame: [f64; 3],
    source_velocity: [Velocity; 3],
    c: Velocity,
) -> Result<f64, RelativityError> {
    let n = normalized_direction(photon_direction_observer_frame)?;
    let (g, beta) = boost_gamma(source_velocity, c)?;
    let beta_dot_n = beta[0] * n[0] + beta[1] * n[1] + beta[2] * n[2];
    Ok(g * (1.0 - beta_dot_n))
}

/// 光子の周波数・進行方向・赤方偏移をまとめて変換する。
///
/// `direction_emitter_frame` は放出源の静止系での光子の進行方向、
/// `observer_velocity` は観測者が放出源の静止系に対して持つ速度。
///
/// Terms: PH-18-010, PH-18-011
pub fn transform_photon(
    direction_emitter_frame: [f64; 3],
    observer_velocity: [Velocity; 3],
    c: Velocity,
) -> Result<DopplerResult, RelativityError> {
    let ratio = doppler_factor(direction_emitter_frame, observer_velocity, c)?;
    let observed_direction = aberrate_direction(direction_emitter_frame, observer_velocity, c)?;
    Ok(DopplerResult {
        frequency_ratio: ratio,
        redshift: 1.0 / ratio - 1.0,
        observed_direction,
    })
}

/// 周波数比 `D = ν_obs / ν_emit` で分光放射輝度を変換する。
///
/// 不変量 `I_ν / ν³` より `I_obs = D³ I_emit`。
///
/// Terms: PH-18-010, PH-18-011
pub fn transform_specific_intensity(
    emitted: SpecificIntensity,
    frequency_ratio: f64,
) -> SpecificIntensity {
    SpecificIntensity(emitted.0 * frequency_ratio * frequency_ratio * frequency_ratio)
}

/// 周波数比 `D` で周波数を変換する（`ν_obs = D ν_emit`）。
///
/// Terms: PH-18-010, PH-18-011
pub fn transform_frequency(emitted: Frequency, frequency_ratio: f64) -> Frequency {
    Frequency::new(emitted.value() * frequency_ratio)
}
