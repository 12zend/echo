//! 太陽系の N 体の数値積分と、天体の位置・速度の表（T-0086）。
//!
//! - 対象：太陽、水星、金星、地球、月、火星、木星、土星、天王星、海王星（冥王星は入れない）。
//!   惑星は惑星の中心（系の重心ではない）、地球は地球の中心、月は月の中心で扱う。
//!   地球と月を別々の天体として積分する（地球・月重心は使わない）。
//! - 初期値：`data/cosmos/horizons_j2000_states.toml`（JPL Horizons、DE441、J2000.0 TDB、
//!   太陽系重心基準の ICRF、幾何学的状態。取得条件はそのファイルに書く）。
//! - 時刻：J2000.0 TDB からの秒（[`echo_core::units::Time`]）。TDB と TT の差は約 1.7 ms で、
//!   本モジュールでは同一とみなす。
//! - 力：Newton の万有引力（点質量）に、地球の扁平（J2、[`EARTH_J2`]）による月の加速度を加える
//!   （[`Ephemeris::integrate_with_step`] の `earth_j2` で切り替える）。太陽の一般相対論は
//!   月の軌道では見積もりで無視できる（近日点の移動が 10⁻⁵ 度程度）。冥王星と小惑星は含まない。
//!   残る誤差の内容と大きさは `tests/ephemeris.rs` と T-0086 の報告を参照。
//! - 積分：Yoshida（1990）の 4 次のシンプレクティック合成（2 次の leapfrog を三回の三重ジャンプで組む）。
//!   Yoshida, H. (1990), Phys. Lett. A 150, 262。係数 w₁ = 1/(2 − 2^{1/3})、w₀ = −2^{1/3} w₁。
//! - 表：歩ごとに状態を保存し、一定間隔の節点で位置と速度を保つ。任意時刻は三次の Hermite 補間で得る。
//!
//! 角度は持たない。すべての SI 量は [`echo_core::units`] の型で受け渡す（内部の積分は m、m/s の `f64`）。
//!
//! Terms: PH-18-001, PH-18-002, PH-18-052, PH-18-053

use std::collections::BTreeMap;

use echo_core::units::{Length, Time, Velocity};
use serde::Deserialize;

use crate::nbody::NEWTON_G;
use crate::{CosmosError, GravitationalParameter};

/// 天体の数。
pub const BODY_COUNT: usize = 10;

/// 積分の一歩（秒）。0.1 日。
pub const STEP_S: f64 = 8_640.0;

/// 表の節点の間隔（積分の歩数）。5 歩 = 0.5 日。
pub const NODE_STRIDE: usize = 5;

/// 地球の帯状調和係数 J2（無次元）。出典：NSSDC Earth Fact Sheet
/// https://nssdc.gsfc.nasa.gov/planetary/factsheet/earthfact.html の "J 2 (x 10^-6) 1082.63"。
/// 第二の出典（IERS / EGM 版）との照合は未了（要確認）。
pub const EARTH_J2: f64 = 1.08263e-3;

/// 地球の赤道半径（m）。出典：JPL 惑星の物理定数 6378.1366 km（±0.0001 km）。
/// `params/astro/earth.toml` の `astro.earth.equatorial_radius` と一致する（テストで確認）。
pub const EARTH_EQUATORIAL_RADIUS_M: f64 = 6_378_136.6;

/// 元期 J2000.0 TDB の初期値を格納したデータファイル。
const INITIAL_STATES_TOML: &str = include_str!("../../../data/cosmos/horizons_j2000_states.toml");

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
/// km、km/s、km³/s² の値を m、m/s、m³/s² に換算する（換算係数は 1 km = 10³ m の定義どおり）。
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

#[derive(Clone)]
struct Particles {
    pos: [Vec3; BODY_COUNT],
    vel: [Vec3; BODY_COUNT],
}

/// 地球の扁平（J2）による月の加速度（m s⁻²）。地心に対する月の相対位置 `rel` と、地球の極（ICRS の z 軸）で計算する。
///
/// a = −(3/2) J2 GM R² / r⁵ · (x (1 − 5z²/r²), y (1 − 5z²/r²), z (3 − 5z²/r²))。
/// 地球の反作用（月の引力による地球の扁平の揺れ）は入れない（見積もり：地球の運動に約 10⁻⁵ 倍の寄与）。
fn j2_acceleration(rel: Vec3, gm_earth: f64, j2: f64, radius: f64) -> Vec3 {
    let r2 = rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2];
    let r = r2.sqrt();
    let z2_over_r2 = rel[2] * rel[2] / r2;
    let fac = -1.5 * j2 * gm_earth * radius * radius / (r2 * r2 * r);
    let a = 1.0 - 5.0 * z2_over_r2;
    let b = 3.0 - 5.0 * z2_over_r2;
    [fac * rel[0] * a, fac * rel[1] * a, fac * rel[2] * b]
}

/// 各天体の加速度（m s⁻²）。a_i = Σ_j GM_j (r_j − r_i) / |r_j − r_i|³。
/// `j2` が `Some((J2, 赤道半径))` のとき、地球の扁平による月の加速度を加える。
fn accelerations(
    pos: &[Vec3; BODY_COUNT],
    gm: &[f64; BODY_COUNT],
    j2: Option<(f64, f64)>,
    acc: &mut [Vec3; BODY_COUNT],
) {
    *acc = [[0.0; 3]; BODY_COUNT];
    for i in 0..BODY_COUNT {
        for j in (i + 1)..BODY_COUNT {
            let d = [
                pos[j][0] - pos[i][0],
                pos[j][1] - pos[i][1],
                pos[j][2] - pos[i][2],
            ];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let inv_r3 = 1.0 / (r2 * r2.sqrt());
            let fi = gm[j] * inv_r3;
            let fj = gm[i] * inv_r3;
            for k in 0..3 {
                acc[i][k] += fi * d[k];
                acc[j][k] -= fj * d[k];
            }
        }
    }
    if let Some((j2, radius)) = j2 {
        let rel = sub3(pos[Body::Moon.index()], pos[Body::Earth.index()]);
        let a = j2_acceleration(rel, gm[Body::Earth.index()], j2, radius);
        for k in 0..3 {
            acc[Body::Moon.index()][k] += a[k];
        }
    }
}

fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// 2 次の leapfrog（kick-drift-kick）の一歩。
fn leapfrog(
    p: &mut Particles,
    gm: &[f64; BODY_COUNT],
    j2: Option<(f64, f64)>,
    h: f64,
    acc: &mut [Vec3; BODY_COUNT],
) {
    accelerations(&p.pos, gm, j2, acc);
    kick(p, acc, 0.5 * h);
    for (r, v) in p.pos.iter_mut().zip(p.vel.iter()) {
        for (x, vk) in r.iter_mut().zip(v) {
            *x += h * vk;
        }
    }
    accelerations(&p.pos, gm, j2, acc);
    kick(p, acc, 0.5 * h);
}

/// 速度を `c × 加速度` だけ更新する。
fn kick(p: &mut Particles, acc: &[Vec3; BODY_COUNT], c: f64) {
    for (v, a) in p.vel.iter_mut().zip(acc) {
        for (vk, ak) in v.iter_mut().zip(a) {
            *vk += c * ak;
        }
    }
}

/// Yoshida の 4 次の合成（三重ジャンプ）の一歩。
fn yoshida4(
    p: &mut Particles,
    gm: &[f64; BODY_COUNT],
    j2: Option<(f64, f64)>,
    h: f64,
    acc: &mut [Vec3; BODY_COUNT],
) {
    let cbrt2 = 2.0_f64.cbrt();
    let w1 = 1.0 / (2.0 - cbrt2);
    let w0 = -cbrt2 * w1;
    leapfrog(p, gm, j2, w1 * h, acc);
    leapfrog(p, gm, j2, w0 * h, acc);
    leapfrog(p, gm, j2, w1 * h, acc);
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
    /// 地球の扁平（J2、赤道半径）。`None` なら点質量のみ。
    j2: Option<(f64, f64)>,
    /// 節点ごとの (位置 3, 速度 3) × 天体。添字は (node × BODY_COUNT + body) × 6。
    samples: Vec<f64>,
    /// 節点の数。
    node_count: usize,
}

impl Ephemeris {
    /// 初期値から、元期（t = 0）の前後へ積分して表を作る。
    ///
    /// `t_min` と `t_max` は J2000.0 TDB からの秒（`t_min <= 0 <= t_max`）。表は
    /// `NODE_STRIDE × STEP_S` の間隔の節点で保存される。
    ///
    /// Terms: PH-18-002, PH-18-052
    pub fn integrate(
        initial: &[InitialState],
        t_min: Time,
        t_max: Time,
    ) -> Result<Self, CosmosError> {
        Self::integrate_with_step(initial, t_min, t_max, STEP_S, NODE_STRIDE, true)
    }

    /// 歩の大きさ `step_s`（秒）と節点の歩数 `node_stride` を指定して積分する（収束の検査用）。
    /// `earth_j2` が真なら、地球の扁平（J2）による月の加速度を入れる（既定は真）。
    ///
    /// Terms: PH-30-023, PH-18-002
    pub fn integrate_with_step(
        initial: &[InitialState],
        t_min: Time,
        t_max: Time,
        step_s: f64,
        node_stride: usize,
        earth_j2: bool,
    ) -> Result<Self, CosmosError> {
        let j2 = earth_j2.then_some((EARTH_J2, EARTH_EQUATORIAL_RADIUS_M));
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
        let mut gm = [0.0; BODY_COUNT];
        let mut p = Particles {
            pos: [[0.0; 3]; BODY_COUNT],
            vel: [[0.0; 3]; BODY_COUNT],
        };
        for (i, s) in initial.iter().enumerate() {
            if s.body.index() != i {
                return Err(CosmosError::Data(
                    "initial states must be in Body::ALL order".into(),
                ));
            }
            gm[i] = s.gm.m3_per_s2();
            p.pos[i] = s.position.map(|x| x.value());
            p.vel[i] = s.velocity.map(|v| v.value());
        }

        if step_s.is_nan() || step_s <= 0.0 || node_stride == 0 {
            return Err(CosmosError::Data(
                "step and node stride must be positive".into(),
            ));
        }
        // 範囲を覆うように、歩数を節点の間隔（stride 歩）の整数倍に切り上げる。
        let block = (node_stride as f64 * step_s).max(f64::MIN_POSITIVE);
        let n_fwd = ((t_max / block).ceil() as usize) * node_stride;
        let n_back = ((-t_min / block).ceil() as usize) * node_stride;
        let fwd = run(&p, &gm, j2, step_s, n_fwd, node_stride);
        let back = run(&p, &gm, j2, -step_s, n_back, node_stride);

        // 節点の列を時刻の昇順に並べる（back の 0 番は fwd の 0 番と重複するので除く）。
        let stride = node_stride;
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
            t_first_s: -(back_nodes as f64) * stride as f64 * step_s,
            spacing_s: stride as f64 * step_s,
            gm,
            j2,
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
        Ok([p[0] - e[0], p[1] - e[1], p[2] - e[2]])
    }

    /// 時刻 `t` における全エネルギー（J）と全角運動量（kg m² s⁻¹、重心基準）。
    /// 質量は m = GM / G（G は [`NEWTON_G`]）で与える。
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
            kinetic += 0.5 * mass[i] * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            l[0] += mass[i] * (r[1] * v[2] - r[2] * v[1]);
            l[1] += mass[i] * (r[2] * v[0] - r[0] * v[2]);
            l[2] += mass[i] * (r[0] * v[1] - r[1] * v[0]);
            for j in (i + 1)..BODY_COUNT {
                let d = [
                    pos[i][0] - pos[j][0],
                    pos[i][1] - pos[j][1],
                    pos[i][2] - pos[j][2],
                ];
                let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                potential -= NEWTON_G * mass[i] * mass[j] / dist;
            }
        }
        // 地球の扁平による月のポテンシャル：m_M GM_E J2 R² P2(z/r) / r³（加速度 j2_acceleration と整合）。
        if let Some((j2, radius)) = self.j2 {
            let rel = sub3(pos[Body::Moon.index()], pos[Body::Earth.index()]);
            let r2 = rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2];
            let r = r2.sqrt();
            let z2_over_r2 = rel[2] * rel[2] / r2;
            let p2 = 0.5 * (3.0 * z2_over_r2 - 1.0);
            potential +=
                mass[Body::Moon.index()] * self.gm[Body::Earth.index()] * j2 * radius * radius * p2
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
    start: &Particles,
    gm: &[f64; BODY_COUNT],
    j2: Option<(f64, f64)>,
    h: f64,
    n: usize,
    node_stride: usize,
) -> Vec<Vec<f64>> {
    let mut p = start.clone();
    let mut acc = [[0.0; 3]; BODY_COUNT];
    let mut nodes = Vec::with_capacity(n / node_stride + 2);
    nodes.push(pack(&p));
    for step in 1..=n {
        yoshida4(&mut p, gm, j2, h, &mut acc);
        if step % node_stride == 0 {
            nodes.push(pack(&p));
        }
    }
    nodes
}

fn pack(p: &Particles) -> Vec<f64> {
    let mut out = Vec::with_capacity(BODY_COUNT * 6);
    for i in 0..BODY_COUNT {
        out.extend_from_slice(&p.pos[i]);
        out.extend_from_slice(&p.vel[i]);
    }
    out
}
