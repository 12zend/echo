//! 平衡潮汐（PH-18-004）：潮汐ポテンシャル、Love 数による変形、調和成分、大潮と小潮。
//!
//! 点質量の天体（質量パラメータ GM、惑星中心からの位置 d ベクトル）が
//! 惑星表面の点 r に作る二次の潮汐ポテンシャル：
//!
//! `W₂ = GM/(2 d³) (3 (r·n)² − r²)`
//!
//! （n は惑星中心から天体への単位ベクトル）。この勾配は
//! [`super::force::tidal_acceleration_linear`] の一次近似の潮汐加速度に等しい。
//!
//! Love 数 `h₂`（鉛直変位）と `k₂`（重力ポテンシャルの自己重力応答）を引数で受ける。
//! - 固体表面の鉛直変位：`u = h₂ W₂ / g`
//! - 固体表面に対する海面の平衡潮位：`η = (1 + k₂ − h₂) W₂ / g`
//!   （外部ポテンシャル + 自己重力ポテンシャル k₂W₂ と固体変形 h₂ の差）。
//!
//! 剛体の地球（h₂ = k₂ = 0）では η = W₂/g となり、月で最大約 0.36 m、
//! 太陽で最大約 0.16 m になる（カード PH-18-004 の受け入れ条件の数値）。
//! Love 数の現実の値は本書では与えない（引数、カード §4 で「要確認」）。
//!
//! 調和分解（緯度 φ、天体の赤緯 δ、時角 H）：
//! `P₂(cos ψ) = (1/4)(3 sin²φ − 1)(3 sin²δ − 1)`
//! `           + (3/4) sin 2φ sin 2δ cos H`
//! `           + (3/4) cos²φ cos²δ cos 2H`
//! ここで `cos ψ = sin φ sin δ + cos φ cos δ cos H`。
//! 第 2 項が日周成分（D₁）、第 3 項が半日周成分（D₂）。
//! 赤道傾斜 ε の惑星では、公転黄経 L に対する太陽の赤緯は `sin δ = sin ε sin L`。
//!
//! 大潮・小潮：複数の潮汐天体の二次ポテンシャルは対称トレース零テンソル
//! `M = Σ (GM_i/(2 d_i³))(3 n_i n_iᵀ − I)` で表され、表面の極値は R² × M の
//! 最大・最小固有値で与えられる。
//!
//! Terms: PH-18-004, PH-03-033

use echo_core::units::{Acceleration, Dim, Length, Quantity, Time};
use typenum::consts::{N2, P2, Z0};

use super::TideError;
use crate::GravitationalParameter;

/// 比エネルギー（m² s⁻²）。潮汐ポテンシャルに使う。
///
/// Terms: PH-18-004
pub type SpecificEnergy = Quantity<Dim<P2, Z0, N2, Z0, Z0, Z0, Z0>, f64>;

/// 無次元の Love 数（2 次）。
///
/// `h₂` は鉛直変位、`k₂` は自己重力ポテンシャルの応答。値は材料と内部構造に依存し、
/// 呼び出し側が与える（既定値は本書では定めない）。
///
/// Terms: PH-18-004
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoveNumbers {
    /// 鉛直変位の Love 数 h₂（無次元）。
    pub h2: f64,
    /// ポテンシャルの Love 数 k₂（無次元）。
    pub k2: f64,
}

impl LoveNumbers {
    /// 剛体（h₂ = k₂ = 0）。固体の変形も自己重力応答もない。
    ///
    /// Terms: PH-18-004
    pub const fn rigid() -> Self {
        Self { h2: 0.0, k2: 0.0 }
    }
}

/// 潮汐を起こす天体。位置は惑星中心を原点とする（m）。
///
/// Terms: PH-18-004
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TideSource {
    /// 天体の質量パラメータ GM（m³ s⁻²）。
    pub gm: GravitationalParameter,
    /// 惑星中心からの位置（m）。
    pub position: [Length; 3],
}

/// 惑星表面の平衡潮位の最大・最小と振幅（range = high − low）。
///
/// Terms: PH-18-004
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TideExtremes {
    /// 表面の最大潮位（m）。
    pub high: Length,
    /// 表面の最小潮位（m、負になりうる）。
    pub low: Length,
    /// 最大と最小の差（m）。
    pub range: Length,
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn check_love(love: LoveNumbers) -> Result<(), TideError> {
    if !love.h2.is_finite() || !love.k2.is_finite() {
        return Err(TideError::InvalidParameter("Love numbers must be finite"));
    }
    Ok(())
}

fn check_gravity(gravity: Acceleration) -> Result<f64, TideError> {
    let g = gravity.value();
    if !(g > 0.0 && g.is_finite()) {
        return Err(TideError::InvalidParameter(
            "surface gravity must be positive",
        ));
    }
    Ok(g)
}

/// 位置 `body_position`（惑星中心から）の点質量天体が、点 `point`（惑星中心から）に
/// 作る二次の潮汐ポテンシャル W₂（m² s⁻²）。
///
/// W₂ は天体方向の軸上で正（膨らみ）、垂直方向で負（−1/2 倍）。
///
/// # Errors
/// 天体の距離が 0、または値が有限でないとき。
///
/// Terms: PH-18-004
pub fn tide_generating_potential(
    gm_body: GravitationalParameter,
    body_position: [Length; 3],
    point: [Length; 3],
) -> Result<SpecificEnergy, TideError> {
    let d_vec = body_position.map(Length::value);
    let r = point.map(Length::value);
    let d2 = dot(d_vec, d_vec);
    if !(d2 > 0.0 && d2.is_finite()) {
        return Err(TideError::ZeroDistance);
    }
    let d = d2.sqrt();
    let n = scale(d_vec, 1.0 / d);
    let along = dot(r, n);
    let r2 = dot(r, r);
    let gm = gm_body.m3_per_s2();
    if !gm.is_finite() {
        return Err(TideError::InvalidParameter(
            "gravitational parameter must be finite",
        ));
    }
    let value = 0.5 * gm / (d2 * d) * (3.0 * along * along - r2);
    Ok(SpecificEnergy::new(value))
}

/// 固体表面の鉛直変位 `u = h₂ W₂ / g`（m、外側が正）。
///
/// # Errors
/// 表面重力が正でない、または Love 数が有限でないとき。
///
/// Terms: PH-18-004
pub fn vertical_displacement(
    potential: SpecificEnergy,
    gravity: Acceleration,
    love: LoveNumbers,
) -> Result<Length, TideError> {
    check_love(love)?;
    let g = check_gravity(gravity)?;
    Ok(Length::new(love.h2 * potential.value() / g))
}

/// 固体表面に対する海面の平衡潮位 `η = (1 + k₂ − h₂) W₂ / g`（m）。
///
/// 剛体（h₂ = k₂ = 0）では `W₂ / g`。流体の平衡形（h₂ = 1 + k₂）では 0 になる。
///
/// # Errors
/// 表面重力が正でない、または Love 数が有限でないとき。
///
/// Terms: PH-18-004
pub fn equilibrium_ocean_height(
    potential: SpecificEnergy,
    gravity: Acceleration,
    love: LoveNumbers,
) -> Result<Length, TideError> {
    check_love(love)?;
    let g = check_gravity(gravity)?;
    Ok(Length::new(
        (1.0 + love.k2 - love.h2) * potential.value() / g,
    ))
}

/// 表面の点 `point`（惑星中心から）での海面の平衡潮位（m）。
///
/// # Errors
/// 天体の距離が 0、重力が正でない、または Love 数・GM が有限でないとき。
///
/// Terms: PH-18-004
pub fn equilibrium_tide_height_at_point(
    gm_body: GravitationalParameter,
    body_position: [Length; 3],
    point: [Length; 3],
    gravity: Acceleration,
    love: LoveNumbers,
) -> Result<Length, TideError> {
    let w = tide_generating_potential(gm_body, body_position, point)?;
    equilibrium_ocean_height(w, gravity, love)
}

/// 天体による平衡潮位の最大振幅（m）。
///
/// 剛体の地球では `GM_body/GM_planet × R⁴/d³`（W₂ の最大値 `GM_body R²/d³` を g で割った値）。
/// 一般の Love 数では `(1 + k₂ − h₂)` を掛ける。
///
/// # Errors
/// 距離・半径・惑星 GM が正でない、または Love 数が有限でないとき。
///
/// Terms: PH-18-004
pub fn equilibrium_tide_amplitude(
    gm_body: GravitationalParameter,
    distance: Length,
    gm_planet: GravitationalParameter,
    planet_radius: Length,
    love: LoveNumbers,
) -> Result<Length, TideError> {
    check_love(love)?;
    let d = distance.value();
    let radius = planet_radius.value();
    let gm_p = gm_planet.m3_per_s2();
    let gm_b = gm_body.m3_per_s2();
    if !(d > 0.0
        && radius > 0.0
        && gm_p > 0.0
        && d.is_finite()
        && radius.is_finite()
        && gm_p.is_finite())
    {
        return Err(TideError::InvalidParameter(
            "distance, radius and planet GM must be positive and finite",
        ));
    }
    if !gm_b.is_finite() {
        return Err(TideError::InvalidParameter(
            "gravitational parameter must be finite",
        ));
    }
    let w_over_g = (gm_b / gm_p) * radius * radius * radius * radius / (d * d * d);
    Ok(Length::new((1.0 + love.k2 - love.h2) * w_over_g))
}

/// 緯度 φ・天体の赤緯 δ での二次潮汐ポテンシャルの調和係数（無次元）。
///
/// 単位振幅 `GM_body r²/d³`（点の半径 r）を掛けた値が W₂ になる。
/// `value_at(H)` は時角 H での `P₂(cos ψ)` を返す。
///
/// Terms: PH-18-004
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TideHarmonics {
    /// 時角に依らない定数項。
    pub mean: f64,
    /// cos H（日周成分）の係数。
    pub diurnal: f64,
    /// cos 2H（半日周成分）の係数。
    pub semidiurnal: f64,
}

impl TideHarmonics {
    /// 時角 `hour_angle`（rad）での値 `P₂(cos ψ)`。
    ///
    /// Terms: PH-18-004
    pub fn value_at(&self, hour_angle: f64) -> f64 {
        self.mean + self.diurnal * hour_angle.cos() + self.semidiurnal * (2.0 * hour_angle).cos()
    }

    /// 天体の子午線通過（H = 0）と反対側（H = π）の潮位の差。
    ///
    /// `2 × diurnal` に等しい。緯度 0 または赤緯 0 では 0（日潮不等なし）。
    ///
    /// Terms: PH-18-004
    pub fn diurnal_inequality(&self) -> f64 {
        2.0 * self.diurnal
    }
}

/// 緯度 `latitude_rad`、天体の赤緯 `declination_rad` での潮汐調和係数。
///
/// 導出：`P₂(cos ψ)` に `cos ψ = sin φ sin δ + cos φ cos δ cos H` を代入して
/// H の倍角・和公式で整理した上のモジュール doc の式。
///
/// Terms: PH-18-004
pub fn tidal_harmonics(latitude_rad: f64, declination_rad: f64) -> TideHarmonics {
    let (sin_phi, cos_phi) = latitude_rad.sin_cos();
    let (sin_delta, cos_delta) = declination_rad.sin_cos();
    let mean = 0.25 * (3.0 * sin_phi * sin_phi - 1.0) * (3.0 * sin_delta * sin_delta - 1.0);
    let diurnal = 0.75 * (2.0 * latitude_rad).sin() * (2.0 * declination_rad).sin();
    let semidiurnal = 0.75 * cos_phi * cos_phi * cos_delta * cos_delta;
    TideHarmonics {
        mean,
        diurnal,
        semidiurnal,
    }
}

/// 赤道傾斜 `obliquity_rad` の惑星で、春分点から測った公転黄経 `orbital_longitude_rad`
/// に対する太陽の赤緯 δ（rad）。
///
/// `sin δ = sin ε sin L`（球面三角の標準式）。`|ε| ≤ π/2` を要する。
///
/// # Errors
/// 赤道傾斜が範囲外、または値が有限でないとき。
///
/// Terms: PH-18-004
pub fn declination_from_obliquity(
    obliquity_rad: f64,
    orbital_longitude_rad: f64,
) -> Result<f64, TideError> {
    if !obliquity_rad.is_finite()
        || !orbital_longitude_rad.is_finite()
        || obliquity_rad.abs() > std::f64::consts::FRAC_PI_2
    {
        return Err(TideError::InvalidParameter(
            "obliquity must be within [-pi/2, pi/2] and finite",
        ));
    }
    let s = (obliquity_rad.sin() * orbital_longitude_rad.sin()).clamp(-1.0, 1.0);
    Ok(s.asin())
}

/// 対称 3×3 行列の固有値を降順に返す（Jacobi 回転、決定的）。
fn symmetric_eigenvalues_3(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    for _ in 0..60 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0_f64;
        for &(i, j) in &PAIRS {
            let v = a[i][j].abs();
            if v > max_off {
                max_off = v;
                p = i;
                q = j;
            }
        }
        let diag = a[0][0].abs().max(a[1][1].abs()).max(a[2][2].abs());
        if max_off <= 1e-15 * diag {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in [0usize, 1, 2] {
            if r == p || r == q {
                continue;
            }
            let arp = a[r][p];
            let arq = a[r][q];
            let nrp = c * arp - s * arq;
            let nrq = s * arp + c * arq;
            a[r][p] = nrp;
            a[p][r] = nrp;
            a[r][q] = nrq;
            a[q][r] = nrq;
        }
    }
    let mut values = [a[0][0], a[1][1], a[2][2]];
    values.sort_by(|x, y| y.total_cmp(x));
    values
}

/// 複数の潮汐天体による惑星表面の平衡潮位の最大・最小（m）。
///
/// 各天体の二次ポテンシャルを足したテンソル
/// `M = Σ GM_i/(2 d_i³) (3 n_i n_iᵀ − I)` の固有値 λ₁ ≥ λ₂ ≥ λ₃ から
/// `W_max = R² λ₁`、`W_min = R² λ₃` を求め、Love 数の因子 `(1 + k₂ − h₂)/g` を掛ける。
///
/// # Errors
/// 天体の位置が原点（距離 0）、半径が正でない、重力が正でない、
/// または Love 数・GM が有限でないとき。
///
/// Terms: PH-18-004
pub fn combined_tide_extremes(
    sources: &[TideSource],
    planet_radius: Length,
    gravity: Acceleration,
    love: LoveNumbers,
) -> Result<TideExtremes, TideError> {
    check_love(love)?;
    let g = check_gravity(gravity)?;
    let radius = planet_radius.value();
    if !(radius > 0.0 && radius.is_finite()) {
        return Err(TideError::InvalidParameter(
            "planet radius must be positive",
        ));
    }
    let mut m = [[0.0_f64; 3]; 3];
    for source in sources {
        let d_vec = source.position.map(Length::value);
        let d2 = dot(d_vec, d_vec);
        if !(d2 > 0.0 && d2.is_finite()) {
            return Err(TideError::ZeroDistance);
        }
        let gm = source.gm.m3_per_s2();
        if !gm.is_finite() {
            return Err(TideError::InvalidParameter(
                "gravitational parameter must be finite",
            ));
        }
        let d = d2.sqrt();
        let n = scale(d_vec, 1.0 / d);
        let k = 0.5 * gm / (d2 * d);
        for i in 0..3 {
            for j in 0..3 {
                let delta = if i == j { 1.0 } else { 0.0 };
                m[i][j] += k * (3.0 * n[i] * n[j] - delta);
            }
        }
    }
    let eigenvalues = symmetric_eigenvalues_3(m);
    let factor = (1.0 + love.k2 - love.h2) * radius * radius / g;
    let high = Length::new(factor * eigenvalues[0]);
    let low = Length::new(factor * eigenvalues[2]);
    Ok(TideExtremes {
        high,
        low,
        range: high - low,
    })
}

/// 自転と公転による日周・半日周潮汐の強制周期。
///
/// 自転角速度 ω、天体の公転平均運動 n（rad s⁻¹）に対して
/// 日周の角振動数 `|ω − n|`、半日周 `2|ω − n|`。
///
/// Terms: PH-18-004
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TidePeriods {
    /// 日周成分の周期（H の 2π 周期）。
    pub diurnal: Time,
    /// 半日周成分の周期（cos 2H の周期、日周の半分）。
    pub semidiurnal: Time,
}

/// 自転角速度 `spin_rad_s` と公転平均運動 `orbit_rad_s`（rad s⁻¹）から
/// 日周・半日周成分の周期を返す。
///
/// # Errors
/// 値が有限でない、または同期（`spin = orbit`）で周期が無限大になるとき。
///
/// Terms: PH-18-004
pub fn constituent_periods(spin_rad_s: f64, orbit_rad_s: f64) -> Result<TidePeriods, TideError> {
    if !spin_rad_s.is_finite() || !orbit_rad_s.is_finite() {
        return Err(TideError::InvalidParameter(
            "spin and orbit rates must be finite",
        ));
    }
    let delta = (spin_rad_s - orbit_rad_s).abs();
    if delta == 0.0 {
        return Err(TideError::InvalidParameter(
            "synchronous rotation has no periodic tide",
        ));
    }
    let tau = std::f64::consts::TAU;
    Ok(TidePeriods {
        diurnal: Time::new(tau / delta),
        semidiurnal: Time::new(tau / (2.0 * delta)),
    })
}

/// 位置ベクトルの和（テストで使う補助）。
///
/// Terms: PH-18-004
pub fn add_positions(a: [Length; 3], b: [Length; 3]) -> [Length; 3] {
    add(a.map(Length::value), b.map(Length::value)).map(Length::new)
}

/// 位置ベクトルの差（テストで使う補助）。
///
/// Terms: PH-18-004
pub fn sub_positions(a: [Length; 3], b: [Length; 3]) -> [Length; 3] {
    sub(a.map(Length::value), b.map(Length::value)).map(Length::new)
}

/// 位置ベクトルの長さ（m）。
///
/// Terms: PH-18-004
pub fn position_norm(a: [Length; 3]) -> Length {
    Length::new(norm(a.map(Length::value)))
}
