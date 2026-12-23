//! 太陽系の N 体の数値積分と、天体の位置・速度の表（T-0086）。
//!
//! - 対象：太陽、水星、金星、地球、月、火星、木星、土星、天王星、海王星（冥王星は入れない）。
//!   惑星は惑星の中心（系の重心ではない）、地球は地球の中心、月は月の中心で扱う。
//!   地球と月を別々の天体として積分する（地球・月重心は使わない）。
//! - 初期値：`data/cosmos/horizons_j2000_states.toml`（JPL Horizons、DE441、J2000.0 TDB、
//!   太陽系重心基準の ICRF、幾何学的状態。取得条件はそのファイルに書く）。
//! - 時刻：J2000.0 TDB からの秒（[`echo_core::units::Time`]）。TDB と TT の差は約 1.7 ms で、
//!   本モジュールでは同一とみなす。
//! - 力（[`ForceModel`]）：
//!   1. Newton の万有引力（点質量、GM のみ）。
//!   2. 地球の扁平 J2（[`EARTH_J2`]、地心に対する月の加速度）。既定で入れる。
//!   3. 1 次のポストニュートン（EIH、Einstein–Infeld–Hoffmann、β = γ = 1）。全天体どうし。
//!      式は Damour, Soffel & Xu（arXiv:gr-qc/0504016）の式 (5.5) に従う（[`eih_accelerations`]）。
//!      光速は SI の定義値（[`SPEED_OF_LIGHT`]）を既定とし、`speed_of_light` で変えられる。
//!
//!   太陽・惑星の扁平、冥王星、小惑星は含まない。残差の見積もりは下の節を参照。
//! - 積分：固定刻みの古典的 4 次の Runge–Kutta（RK4）。EIH の項は速度に依存するため、
//!   分離型のシンプレクティック積分は使えない。刻みは、刻みを半分にしたときの
//!   月の位置の変化が 26 年で 1 km 未満であることを試験で確かめて決めた（既定 0.025 日）。
//! - 表：節点（既定 0.5 日ごと）で位置と速度を保つ。任意時刻は三次の Hermite 補間で得る。
//!
//! # 残差（JPL Horizons DE441 との差）の見積もり
//!
//! 地心の月の位置（`tests/ephemeris.rs` の照合点、既定の力）の差は、2001 年の 0.8 km から
//! 2026-12-21 の 20 km（0.0032°）まで、ほぼ直線的に増える（EIH を切ると約 90 km）。
//! 月の沿軌道方向の 1 km は、新月付近で最大食の時刻の約 1 s に当たる。
//! 残りの原因の候補（大きさは桁の見積もり、未検証）：
//! - 月の扁平 J2_M ≈ 2×10⁻⁴（要確認）：地球の扁平（J2 ≈ 1.1×10⁻³）の寄与の約 1.5% → 26 年で約 1 km 程度。
//! - 地球の潮汐の永年加速（月の平均運動の二次の項）：約 2 km 程度（26 年）。
//! - 小惑星（ケレスなど）と冥王星：地球・月の相対運動への寄与は 1 km 未満と見積もる。
//! - 太陽の扁平（J2_☉ ≈ 2×10⁻⁷）：地球の運動には効くが、地心の月の位置への寄与は小さい。
//!
//! - 地球の扁平の軸を ICRS の z 軸に固定している（歳差・章動を無視。26 年で 0.15°）：未検証。
//!
//! 上の見積もりでは 20 km の全部は説明できない。残差の主因は未同定のままである。
//!
//! 角度は持たない。すべての SI 量は [`echo_core::units`] の型で受け渡す（内部の積分は m、m/s の `f64`）。
//!
//! Terms: PH-18-001, PH-18-002, PH-18-052, PH-18-053

use std::collections::BTreeMap;

use echo_core::units::{Length, Time, Velocity};
use serde::Deserialize;

use crate::nbody::NEWTON_G;
use crate::{CosmosError, GravitationalParameter};

/// 真空中の光速（m/s）。SI 2019 の定義値（厳密）。`params/core/constants.toml` の `const.c` と一致する。
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;

/// 天体の数。
pub const BODY_COUNT: usize = 10;

/// 既定の積分の一歩（秒）。0.025 日。刻みを半分にしたときの月の位置の変化が 26 年で 1 km 未満であることを
/// `tests/ephemeris.rs` で確かめている（RK4 の打ち切り誤差は 0.05 日で約 9 km、0.025 日で約 0.6 km）。
pub const STEP_S: f64 = 2_160.0;

/// 既定の表の節点の間隔（積分の歩数）。20 歩 = 0.5 日。
pub const NODE_STRIDE: usize = 20;

/// 地球の帯状調和係数 J2（無次元）。出典：NSSDC Earth Fact Sheet
/// https://nssdc.gsfc.nasa.gov/planetary/factsheet/earthfact.html の "J 2 (x 10^-6) 1082.63"。
/// 第二の出典（IERS / EGM 版）との照合は未了（要確認）。
pub const EARTH_J2: f64 = 1.08263e-3;

/// 地球の赤道半径（m）。出典：JPL 惑星の物理定数 6378.1366 km（±0.0001 km）。
/// `params/astro/earth.toml` の `astro.earth.equatorial_radius` と一致する（テストで確認）。
pub const EARTH_EQUATORIAL_RADIUS_M: f64 = 6_378_136.6;

/// 元期 J2000.0 TDB の初期値を格納したデータファイル。
const INITIAL_STATES_TOML: &str = include_str!("../../../data/cosmos/horizons_j2000_states.toml");

/// 力のモデル。
///
/// Terms: PH-18-002
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForceModel {
    /// 地球の扁平（J2）による月の加速度を入れるか。
    pub earth_j2: bool,
    /// 1 次のポストニュートン（EIH）の項を入れるか。
    pub eih_1pn: bool,
    /// 光速（m/s）。既定は SI の定義値。
    pub speed_of_light: f64,
}

impl Default for ForceModel {
    /// 既定：Newton + J2 + EIH（1 次のポストニュートン）、光速は SI の定義値。
    fn default() -> Self {
        Self {
            earth_j2: true,
            eih_1pn: true,
            speed_of_light: SPEED_OF_LIGHT,
        }
    }
}

impl ForceModel {
    /// Newton + J2 のみ（エネルギーが保存される設定。試験に使う）。
    pub fn newton_j2() -> Self {
        Self {
            eih_1pn: false,
            ..Self::default()
        }
    }
}

/// 太陽系の天体。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Body {
    /// 太陽。
    Sun,
    /// 水星。
    Mercury,
    /// 金星。
    Venus,
    /// 地球（地球の中心）。
    Earth,
    /// 月（月の中心）。
    Moon,
    /// 火星。
    Mars,
    /// 木星（木星の中心）。
    Jupiter,
    /// 土星（土星の中心）。
    Saturn,
    /// 天王星（天王星の中心）。
    Uranus,
    /// 海王星（海王星の中心）。
    Neptune,
}

impl Body {
    /// 全天体（内部の配列の順）。
    pub const ALL: [Body; BODY_COUNT] = [
        Body::Sun,
        Body::Mercury,
        Body::Venus,
        Body::Earth,
        Body::Moon,
        Body::Mars,
        Body::Jupiter,
        Body::Saturn,
        Body::Uranus,
        Body::Neptune,
    ];

    /// データファイルの表の鍵。
    pub fn key(self) -> &'static str {
        match self {
            Body::Sun => "sun",
            Body::Mercury => "mercury",
            Body::Venus => "venus",
            Body::Earth => "earth",
            Body::Moon => "moon",
            Body::Mars => "mars",
            Body::Jupiter => "jupiter",
            Body::Saturn => "saturn",
            Body::Uranus => "uranus",
            Body::Neptune => "neptune",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// 元期の状態（SI 単位に変換済み）。
///
/// Terms: PH-18-002
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InitialState {
    /// 天体。
    pub body: Body,
    /// 質量パラメータ GM。
    pub gm: GravitationalParameter,
    /// 太陽系重心基準の位置（ICRF）。
    pub position: [Length; 3],
    /// 太陽系重心基準の速度（ICRF）。
    pub velocity: [Velocity; 3],
}

#[derive(Deserialize)]
struct StatesFile {
    body: BTreeMap<String, BodyEntry>,
}

#[derive(Deserialize)]
struct BodyEntry {
    gm_km3_s2: f64,
    position_km: [f64; 3],
    velocity_km_s: [f64; 3],
}

/// データファイルから、J2000.0 TDB の初期状態を全天体ぶん読む（[`Body::ALL`] の順）。
///
/// km、km/s、km³/s² の値を m、m/s、m³/s² に換算する（1 km = 10³ m の定義どおり）。
///
/// Terms: PH-18-002
pub fn j2000_initial_states() -> Result<Vec<InitialState>, CosmosError> {
    let file: StatesFile =
        toml::from_str(INITIAL_STATES_TOML).map_err(|e| CosmosError::Data(e.to_string()))?;
    Body::ALL
        .iter()
        .map(|&body| {
            let entry = file
                .body
                .get(body.key())
                .ok_or_else(|| CosmosError::Data(format!("missing body {}", body.key())))?;
            Ok(InitialState {
                body,
                gm: GravitationalParameter::from_m3_per_s2(entry.gm_km3_s2 * 1.0e9),
                position: entry.position_km.map(|x| Length::new(x * 1.0e3)),
                velocity: entry.velocity_km_s.map(|v| Velocity::new(v * 1.0e3)),
            })
        })
        .collect()
}

type Vec3 = [f64; 3];

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

/// 任意個数の天体の加速度（m s⁻²）。Newton と、その 1 次のポストニュートン補正（EIH）。
///
/// `pos`、`vel` は同じ基準（ICRF、重心基準）の位置（m）と速度（m/s）。`gm` は各天体の GM（m³ s⁻²）。
/// `c` が `Some(光速)` のとき EIH の項を加える。`None` なら Newton のみ。
///
/// 式（Damour, Soffel & Xu, arXiv:gr-qc/0504016, 式 (5.5)、ただし Newton の項を含む）。
/// n_ab = (x_a − x_b)/r_ab。
///
/// a_a = −Σ_b (GM_b/r_ab²) n_ab { 1 + (1/c²)[ v_a² + 2v_b² − 4 v_a·v_b − (3/2)(n_ab·v_b)²
///        − 4 Σ_{d≠a} GM_d/r_ad − Σ_{d≠b} (GM_d/r_bd)(1 + (r_ab/(2 r_bd)) n_ab·n_db) ] }
///      − (7/(2c²)) Σ_b (GM_b/r_ab) Σ_{d≠b} (GM_d/r_bd²) n_bd
///      + (1/c²) Σ_b (GM_b/r_ab²) [n_ab·(4v_a − 3v_b)] (v_a − v_b)
///
/// 物体の内部構造による項（6T_a/M_a など）は点質量なので 0。δ_b は質量の繰り込みに吸収される。
///
/// Terms: PH-18-002
pub fn n_body_accelerations(pos: &[Vec3], vel: &[Vec3], gm: &[f64], c: Option<f64>) -> Vec<Vec3> {
    let n = pos.len();
    // 単位ベクトル n_ij = (x_i − x_j)/r_ij と距離（i ≠ j）。
    let mut dist = vec![vec![0.0; n]; n];
    let mut unit = vec![vec![[0.0; 3]; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                let d = sub(pos[i], pos[j]);
                let r = norm(d);
                dist[i][j] = r;
                unit[i][j] = [d[0] / r, d[1] / r, d[2] / r];
            }
        }
    }
    let mut acc = vec![[0.0; 3]; n];
    match c {
        None => {
            for a in 0..n {
                for b in 0..n {
                    if a != b {
                        let f = -gm[b] / (dist[a][b] * dist[a][b]);
                        for k in 0..3 {
                            acc[a][k] += f * unit[a][b][k];
                        }
                    }
                }
            }
        }
        Some(c) => {
            let c2 = c * c;
            // 三体の項に使う w_b = Σ_{d≠b} (GM_d/r_bd²) n_bd = −（b の Newton の加速度）。a によらない。
            // 距離のべきは b–d 側が 2、a–b 側が 1。二体では r_ab = r_bd なので、入れ替えても差が出ない
            // （三体の試験 tests/eih_two_body.rs で固定する）。
            // s_ab = Σ_{d≠b} (GM_d/r_bd)(1 + (r_ab/(2 r_bd)) n_ab·n_db) = S1_b + (r_ab/2) n_ab·S2_b
            // （S1_b = Σ_{d≠b} GM_d/r_bd、S2_b = Σ_{d≠b} (GM_d/r_bd²) n_db）。O(N²) で同じ値になる。
            let mut w = vec![[0.0; 3]; n];
            let mut s1 = vec![0.0; n];
            let mut s2 = vec![[0.0; 3]; n];
            for b in 0..n {
                for d in 0..n {
                    if d != b {
                        let f = gm[d] / dist[b][d];
                        s1[b] += f;
                        for k in 0..3 {
                            w[b][k] += f / dist[b][d] * unit[b][d][k];
                            s2[b][k] += f / dist[b][d] * unit[d][b][k];
                        }
                    }
                }
            }
            for a in 0..n {
                // 4 Σ_{d≠a} GM_d/r_ad は b によらない。
                let u_a: f64 = (0..n).filter(|&d| d != a).map(|d| gm[d] / dist[a][d]).sum();
                let va = vel[a];
                let va2 = dot(va, va);
                for b in 0..n {
                    if b == a {
                        continue;
                    }
                    let rab = dist[a][b];
                    let nab = unit[a][b];
                    let vb = vel[b];
                    let vb2 = dot(vb, vb);
                    let nab_vb = dot(nab, vb);
                    // s = Σ_{d≠b} (GM_d/r_bd)(1 + (r_ab/(2 r_bd)) n_ab·n_db)（n_db = (x_d − x_b)/r_bd）。
                    let s = s1[b] + 0.5 * rab * dot(nab, s2[b]);
                    let bracket = 1.0
                        + (va2 + 2.0 * vb2
                            - 4.0 * dot(va, vb)
                            - 1.5 * nab_vb * nab_vb
                            - 4.0 * u_a
                            - s)
                            / c2;
                    let f = -gm[b] / (rab * rab) * bracket;
                    // 速度の項：(1/c²)(GM_b/r_ab²) [n_ab·(4v_a − 3v_b)](v_a − v_b)
                    let g = gm[b] / (rab * rab) / c2
                        * dot(
                            nab,
                            [
                                4.0 * va[0] - 3.0 * vb[0],
                                4.0 * va[1] - 3.0 * vb[1],
                                4.0 * va[2] - 3.0 * vb[2],
                            ],
                        );
                    for k in 0..3 {
                        acc[a][k] += f * nab[k] + g * (va[k] - vb[k]);
                    }
                    // 三体の項：−(7/(2c²)) (GM_b/r_ab) w_b。次元：(m²/s²)(m/s²)/(m²/s²) = m/s²。
                    let t = -7.0 / (2.0 * c2) * gm[b] / rab;
                    for k in 0..3 {
                        acc[a][k] += t * w[b][k];
                    }
                }
            }
        }
    }
    acc
}

/// 1 次のポストニュートン（EIH）の全天体の加速度（m s⁻²）。Newton の項を含む。
///
/// Terms: PH-18-002
pub fn eih_accelerations(pos: &[Vec3], vel: &[Vec3], gm: &[f64], c: f64) -> Vec<Vec3> {
    n_body_accelerations(pos, vel, gm, Some(c))
}

/// 状態（位置と速度、全天体）。
#[derive(Clone)]
struct State {
    pos: Vec<Vec3>,
    vel: Vec<Vec3>,
}

/// 右辺：(速度, 加速度)。地球の扁平は月にだけ加える。
fn rhs(s: &State, gm: &[f64], model: ForceModel) -> (Vec<Vec3>, Vec<Vec3>) {
    let c = model.eih_1pn.then_some(model.speed_of_light);
    let mut acc = n_body_accelerations(&s.pos, &s.vel, gm, c);
    if model.earth_j2 {
        let rel = sub(s.pos[Body::Moon.index()], s.pos[Body::Earth.index()]);
        let a = j2_acceleration(
            rel,
            gm[Body::Earth.index()],
            EARTH_J2,
            EARTH_EQUATORIAL_RADIUS_M,
        );
        for k in 0..3 {
            acc[Body::Moon.index()][k] += a[k];
        }
    }
    (s.vel.clone(), acc)
}

/// 地球の扁平（J2）による月の加速度（m s⁻²）。地心に対する月の相対位置 `rel` と、地球の極（ICRS の z 軸）で計算する。
///
/// a = −(3/2) J2 GM R² / r⁵ · (x (1 − 5z²/r²), y (1 − 5z²/r²), z (3 − 5z²/r²))。
/// 地球の反作用（月の引力による地球の扁平の揺れ）は入れない。
fn j2_acceleration(rel: Vec3, gm_earth: f64, j2: f64, radius: f64) -> Vec3 {
    let r2 = dot(rel, rel);
    let r = r2.sqrt();
    let z2_over_r2 = rel[2] * rel[2] / r2;
    let fac = -1.5 * j2 * gm_earth * radius * radius / (r2 * r2 * r);
    let a = 1.0 - 5.0 * z2_over_r2;
    let b = 3.0 - 5.0 * z2_over_r2;
    [fac * rel[0] * a, fac * rel[1] * a, fac * rel[2] * b]
}

/// 古典的 4 次の Runge–Kutta の一歩。
fn rk4_step(s: &State, gm: &[f64], model: ForceModel, h: f64) -> State {
    fn axpy(s: &State, ks: (&[Vec3], &[Vec3]), f: f64) -> State {
        State {
            pos: s
                .pos
                .iter()
                .zip(ks.0)
                .map(|(p, k)| [p[0] + f * k[0], p[1] + f * k[1], p[2] + f * k[2]])
                .collect(),
            vel: s
                .vel
                .iter()
                .zip(ks.1)
                .map(|(v, k)| [v[0] + f * k[0], v[1] + f * k[1], v[2] + f * k[2]])
                .collect(),
        }
    }
    let (k1p, k1v) = rhs(s, gm, model);
    let (k2p, k2v) = rhs(&axpy(s, (&k1p, &k1v), 0.5 * h), gm, model);
    let (k3p, k3v) = rhs(&axpy(s, (&k2p, &k2v), 0.5 * h), gm, model);
    let (k4p, k4v) = rhs(&axpy(s, (&k3p, &k3v), h), gm, model);
    let mut out = s.clone();
    for i in 0..BODY_COUNT {
        for k in 0..3 {
            out.pos[i][k] += h / 6.0 * (k1p[i][k] + 2.0 * k2p[i][k] + 2.0 * k3p[i][k] + k4p[i][k]);
            out.vel[i][k] += h / 6.0 * (k1v[i][k] + 2.0 * k2v[i][k] + 2.0 * k3v[i][k] + k4v[i][k]);
        }
    }
    out
}

/// 節点（位置と速度）の表と、補間の関数を持つ天体の表。
///
/// Terms: PH-18-002, PH-18-052, PH-18-053
#[derive(Clone, Debug)]
pub struct Ephemeris {
    /// 表の最初の節点の時刻（J2000.0 TDB からの秒）。
    t_first_s: f64,
    /// 節点の間隔（秒）。
    spacing_s: f64,
    /// 天体の GM（m³ s⁻²）。
    gm: [f64; BODY_COUNT],
    /// 積分に使った力のモデル。
    model: ForceModel,
    /// 節点ごとの (位置 3, 速度 3) × 天体。添字は (node × BODY_COUNT + body) × 6。
    samples: Vec<f64>,
    /// 節点の数。
    node_count: usize,
}

impl Ephemeris {
    /// 既定の力のモデル（[`ForceModel::default`]）と既定の刻みで、元期の前後へ積分して表を作る。
    ///
    /// `t_min` と `t_max` は J2000.0 TDB からの秒（`t_min <= 0 <= t_max`）。
    ///
    /// Terms: PH-18-002, PH-18-052
    pub fn integrate(
        initial: &[InitialState],
        t_min: Time,
        t_max: Time,
    ) -> Result<Self, CosmosError> {
        Self::integrate_with_model(
            initial,
            t_min,
            t_max,
            STEP_S,
            NODE_STRIDE,
            ForceModel::default(),
        )
    }

    /// 力のモデル `model`、歩の大きさ `step_s`（秒）、節点の歩数 `node_stride` を指定して積分する。
    ///
    /// Terms: PH-30-023, PH-18-002
    pub fn integrate_with_model(
        initial: &[InitialState],
        t_min: Time,
        t_max: Time,
        step_s: f64,
        node_stride: usize,
        model: ForceModel,
    ) -> Result<Self, CosmosError> {
        if initial.len() != BODY_COUNT {
            return Err(CosmosError::Data(format!(
                "expected {BODY_COUNT} bodies, got {}",
                initial.len()
            )));
        }
        let (t_min, t_max) = (t_min.value(), t_max.value());
        if !(t_min <= 0.0 && 0.0 <= t_max) {
            return Err(CosmosError::Data(
                "the integration range must contain the epoch J2000.0".into(),
            ));
        }
        if step_s.is_nan() || step_s <= 0.0 || node_stride == 0 {
            return Err(CosmosError::Data(
                "step and node stride must be positive".into(),
            ));
        }
        let mut gm = [0.0; BODY_COUNT];
        let mut start = State {
            pos: vec![[0.0; 3]; BODY_COUNT],
            vel: vec![[0.0; 3]; BODY_COUNT],
        };
        for (i, s) in initial.iter().enumerate() {
            if s.body.index() != i {
                return Err(CosmosError::Data(
                    "initial states must be in Body::ALL order".into(),
                ));
            }
            gm[i] = s.gm.m3_per_s2();
            start.pos[i] = s.position.map(|x| x.value());
            start.vel[i] = s.velocity.map(|v| v.value());
        }
        // 範囲を覆うように、歩数を節点の間隔（stride 歩）の整数倍に切り上げる。
        let block = node_stride as f64 * step_s;
        let n_fwd = ((t_max / block).ceil() as usize) * node_stride;
        let n_back = ((-t_min / block).ceil() as usize) * node_stride;
        let fwd = run(&start, &gm, model, step_s, n_fwd, node_stride);
        let back = run(&start, &gm, model, -step_s, n_back, node_stride);

        // 節点の列を時刻の昇順に並べる（back の 0 番は fwd の 0 番と重複するので除く）。
        let mut samples = Vec::new();
        let back_nodes = back.len() - 1;
        for node in back.iter().rev().take(back_nodes) {
            samples.extend_from_slice(node);
        }
        for node in &fwd {
            samples.extend_from_slice(node);
        }
        let node_count = back_nodes + fwd.len();
        Ok(Self {
            t_first_s: -(back_nodes as f64) * node_stride as f64 * step_s,
            spacing_s: node_stride as f64 * step_s,
            gm,
            model,
            samples,
            node_count,
        })
    }

    /// 表の範囲（J2000.0 TDB からの秒）。
    pub fn time_range(&self) -> (Time, Time) {
        let last = self.t_first_s + (self.node_count - 1) as f64 * self.spacing_s;
        (Time::new(self.t_first_s), Time::new(last))
    }

    /// 天体の GM（m³ s⁻²）。
    pub fn gm(&self, body: Body) -> GravitationalParameter {
        GravitationalParameter::from_m3_per_s2(self.gm[body.index()])
    }

    /// 積分に使った力のモデル。
    pub fn model(&self) -> ForceModel {
        self.model
    }

    /// 時刻 `t`（J2000.0 TDB からの秒）における、天体の位置と速度（ICRF、太陽系重心基準）。
    ///
    /// 節点の間の値は三次の Hermite 補間で得る。表の範囲の外は [`CosmosError::Data`]。
    ///
    /// Terms: PH-18-002
    pub fn state(&self, body: Body, t: Time) -> Result<([Length; 3], [Velocity; 3]), CosmosError> {
        let (p, v) = self.state_si(body, t.value())?;
        Ok((p.map(Length::new), v.map(Velocity::new)))
    }

    /// 時刻 `t` における天体の位置（ICRF、太陽系重心基準）。
    ///
    /// Terms: PH-18-002
    pub fn position(&self, body: Body, t: Time) -> Result<[Length; 3], CosmosError> {
        Ok(self.state(body, t)?.0)
    }

    /// 時刻 `t` における、天体の地心位置（ICRF、地球の中心基準、m）。
    ///
    /// Terms: PH-18-052, PH-18-053
    pub fn geocentric_si(&self, body: Body, t: Time) -> Result<[f64; 3], CosmosError> {
        let (p, _) = self.state_si(body, t.value())?;
        let (e, _) = self.state_si(Body::Earth, t.value())?;
        Ok(sub(p, e))
    }

    /// 時刻 `t` に地球の中心へ届く光で見た、天体の地心位置（m）：x_body(t − τ) − x_earth(t)。
    ///
    /// 太陽系重心の座標系では光は直線に進むので、影の軸や食の幾何は、この位置の組で決まる。
    /// 月から地球まで光が進む約 1.3 秒の間に地球は公転で約 38 km 動く（20.5″）。瞬間の位置で
    /// 計算すると、最大食が約 40 秒ずれる。光速は力のモデルの `speed_of_light`（反事実の光速に従う）。
    /// 重力による光の曲がりは入れない（太陽の縁で 1.75″、約 3 km）。
    ///
    /// Terms: PH-18-052
    pub fn light_time_geocentric_si(&self, body: Body, t: Time) -> Result<[f64; 3], CosmosError> {
        let (e, _) = self.state_si(Body::Earth, t.value())?;
        let mut tau = 0.0;
        let mut rel = [0.0; 3];
        // The map contracts by v/c ≈ 1e-4 per pass; four passes reach rounding.
        for _ in 0..4 {
            let (p, _) = self.state_si(body, t.value() - tau)?;
            rel = sub(p, e);
            tau = norm(rel) / self.model.speed_of_light;
        }
        Ok(rel)
    }

    /// 時刻 `t` における全エネルギー（J）と全角運動量（kg m² s⁻¹、重心基準）。
    ///
    /// 質量は m = GM / G（G は [`NEWTON_G`]）で与える。エネルギーは Newton と J2 の項で定義する。
    /// EIH の項を含むモデルでは、この量は保存しない（1 次のポストニュートンの運動エネルギーと
    /// 位置エネルギーの定義が異なるため）。保存の試験は `ForceModel::newton_j2()` で行う。
    ///
    /// Terms: PH-18-002
    pub fn energy_and_angular_momentum(&self, t: Time) -> Result<(f64, [f64; 3]), CosmosError> {
        let mut pos = [[0.0; 3]; BODY_COUNT];
        let mut vel = [[0.0; 3]; BODY_COUNT];
        for body in Body::ALL {
            let (p, v) = self.state_si(body, t.value())?;
            pos[body.index()] = p;
            vel[body.index()] = v;
        }
        let mass: Vec<f64> = self.gm.iter().map(|g| g / NEWTON_G).collect();
        let mut kinetic = 0.0;
        let mut potential = 0.0;
        let mut l = [0.0; 3];
        for i in 0..BODY_COUNT {
            let v = vel[i];
            let r = pos[i];
            kinetic += 0.5 * mass[i] * dot(v, v);
            l[0] += mass[i] * (r[1] * v[2] - r[2] * v[1]);
            l[1] += mass[i] * (r[2] * v[0] - r[0] * v[2]);
            l[2] += mass[i] * (r[0] * v[1] - r[1] * v[0]);
            for j in (i + 1)..BODY_COUNT {
                let dist = norm(sub(pos[i], pos[j]));
                potential -= NEWTON_G * mass[i] * mass[j] / dist;
            }
        }
        if self.model.earth_j2 {
            let rel = sub(pos[Body::Moon.index()], pos[Body::Earth.index()]);
            let r2 = dot(rel, rel);
            let r = r2.sqrt();
            let z2_over_r2 = rel[2] * rel[2] / r2;
            let p2 = 0.5 * (3.0 * z2_over_r2 - 1.0);
            potential += mass[Body::Moon.index()]
                * self.gm[Body::Earth.index()]
                * EARTH_J2
                * EARTH_EQUATORIAL_RADIUS_M
                * EARTH_EQUATORIAL_RADIUS_M
                * p2
                / (r2 * r);
        }
        Ok((kinetic + potential, l))
    }

    /// 節点 `k` の位置と速度（ICRF、SI）。表の内部の値をそのまま返す。
    fn node_state(&self, k: usize, body: Body) -> (Vec3, Vec3) {
        let base = (k * BODY_COUNT + body.index()) * 6;
        let s = &self.samples[base..base + 6];
        ([s[0], s[1], s[2]], [s[3], s[4], s[5]])
    }

    fn state_si(&self, body: Body, t: f64) -> Result<(Vec3, Vec3), CosmosError> {
        let (t0, t1) = {
            let (a, b) = self.time_range();
            (a.value(), b.value())
        };
        if !(t0..=t1).contains(&t) {
            return Err(CosmosError::Data(format!(
                "time {t} s is outside the ephemeris range [{t0}, {t1}] s"
            )));
        }
        let x = (t - self.t_first_s) / self.spacing_s;
        let mut k = x.floor() as usize;
        if k >= self.node_count - 1 {
            k = self.node_count - 2;
        }
        let s = x - k as f64;
        let dt = self.spacing_s;
        let (p0, v0) = self.node_state(k, body);
        let (p1, v1) = self.node_state(k + 1, body);
        let (s2, s3) = (s * s, s * s * s);
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        let d00 = 6.0 * s2 - 6.0 * s;
        let d10 = 3.0 * s2 - 4.0 * s + 1.0;
        let d01 = -6.0 * s2 + 6.0 * s;
        let d11 = 3.0 * s2 - 2.0 * s;
        let mut pos = [0.0; 3];
        let mut vel = [0.0; 3];
        for c in 0..3 {
            pos[c] = h00 * p0[c] + h10 * dt * v0[c] + h01 * p1[c] + h11 * dt * v1[c];
            vel[c] = (d00 * p0[c] + d10 * dt * v0[c] + d01 * p1[c] + d11 * dt * v1[c]) / dt;
        }
        Ok((pos, vel))
    }
}

/// 一方向へ `n` 歩積分し、節点ごとの (位置・速度) の列を返す（最初の要素は元期）。
fn run(
    start: &State,
    gm: &[f64; BODY_COUNT],
    model: ForceModel,
    h: f64,
    n: usize,
    node_stride: usize,
) -> Vec<Vec<f64>> {
    let mut s = start.clone();
    let mut nodes = Vec::with_capacity(n / node_stride + 2);
    nodes.push(pack(&s));
    for step in 1..=n {
        s = rk4_step(&s, gm, model, h);
        if step % node_stride == 0 {
            nodes.push(pack(&s));
        }
    }
    nodes
}

fn pack(s: &State) -> Vec<f64> {
    let mut out = Vec::with_capacity(BODY_COUNT * 6);
    for i in 0..BODY_COUNT {
        out.extend_from_slice(&s.pos[i]);
        out.extend_from_slice(&s.vel[i]);
    }
    out
}
