//! 彗星の塵の尾：シンダイン、シンクロン、多数粒子の面密度（PH-18-040）。
//!
//! 塵の運動は太陽の周りの有効な重力 `GM' = GM (1 − β)` の下の 3 次元の軌道（輻射圧は太陽から外向き、r⁻²）。
//! 核は偏心した三次元のケプラー軌道を、`KeplerElements`（解析解）で与える。
//!
//! - シンダイン：同じ β の粒子を、異なる時刻に核から放出した、ある時刻の位置の集まり。
//! - シンクロン：同じ時刻に放出された、異なる β の粒子の位置の集まり。
//! - 面密度：放出時刻を一様に、放出方向を等方に、放出速さを引数としてばらまいた粒子の、
//!   観測者から見た投影。明るさは面密度 × 断面積（`σ = π s²`）で、色と明るさの調整はしない。
//!
//! 観測者は位置と注視点、上方向で与える（透視投影）。軌道面は太陽を原点とする任意の向き。
//!
//! Terms: PH-18-040

use echo_core::rng::Rng;
use echo_core::units::Time;

use super::CelestialError;
use super::integrator::integrate_rk4;
use crate::GravitationalParameter;
use crate::kepler::KeplerElements;

/// 三次元のベクトル（単位は呼び出し側が決める。試験では AU と年）。
pub type Vec3 = [f64; 3];

/// 彗星の核（太陽の周りの三次元のケプラー軌道）。
///
/// Terms: PH-18-040
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Comet {
    /// 太陽の GM。
    pub gm: GravitationalParameter,
    /// 核の軌道要素（元期は時刻 0 の近日点基準で与えてよい）。
    pub orbit: KeplerElements,
}

impl Comet {
    /// 時刻 `t` の核の位置と速度（ケプラーの解析解）。
    ///
    /// # Errors
    /// ケプラー方程式が解けないとき（離心率が範囲の外など）。
    ///
    /// Terms: PH-18-040
    pub fn state(&self, t: f64) -> Result<(Vec3, Vec3), CelestialError> {
        let s = self
            .orbit
            .state_at(self.gm, Time::new(t))
            .map_err(|_| CelestialError::NoConvergence("comet Kepler state"))?;
        Ok((s.position.map(|c| c.value()), s.velocity.map(|c| c.value())))
    }
}

/// 有効な GM' の下での塵の運動を、RK4 で `duration` の間進める（三次元）。
///
/// # Errors
/// `steps` が 0 のとき。
///
/// Terms: PH-18-040
pub fn propagate_dust(
    gm: f64,
    beta: f64,
    pos: Vec3,
    vel: Vec3,
    duration: f64,
    steps: usize,
) -> Result<(Vec3, Vec3), CelestialError> {
    if steps == 0 {
        return Err(CelestialError::InvalidParameter("steps must be positive"));
    }
    let mu = gm * (1.0 - beta);
    let f = |_t: f64, s: &[f64; 6]| {
        let r2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
        let k = mu / (r2 * r2.sqrt());
        [s[3], s[4], s[5], -k * s[0], -k * s[1], -k * s[2]]
    };
    let y = integrate_rk4(
        [pos[0], pos[1], pos[2], vel[0], vel[1], vel[2]],
        duration,
        steps,
        &f,
    );
    Ok(([y[0], y[1], y[2]], [y[3], y[4], y[5]]))
}

/// 時刻 `tau` に核から、速さ `speed` で方向 `dir`（単位ベクトル）に放出された塵の、時刻 `t` の位置。
///
/// 放出速度は核の速度に加えたもの。
///
/// Terms: PH-18-040
pub fn dust_position(
    comet: &Comet,
    beta: f64,
    tau: f64,
    speed: f64,
    dir: Vec3,
    t: f64,
    steps: usize,
) -> Result<Vec3, CelestialError> {
    let (p0, v0) = comet.state(tau)?;
    let vel = [
        v0[0] + speed * dir[0],
        v0[1] + speed * dir[1],
        v0[2] + speed * dir[2],
    ];
    let (p, _) = propagate_dust(comet.gm.m3_per_s2(), beta, p0, vel, t - tau, steps)?;
    Ok(p)
}

/// シンダイン：β を固定し、放出時刻 `taus` を変えた、時刻 `t` の塵の位置（放出速度は 0）。
///
/// Terms: PH-18-040
pub fn syndyne(
    comet: &Comet,
    beta: f64,
    taus: &[f64],
    t: f64,
    steps: usize,
) -> Result<Vec<Vec3>, CelestialError> {
    taus.iter()
        .map(|&tau| dust_position(comet, beta, tau, 0.0, [1.0, 0.0, 0.0], t, steps))
        .collect()
}

/// シンクロン：放出時刻 `tau` を固定し、β を変えた、時刻 `t` の塵の位置（放出速度は 0）。
///
/// Terms: PH-18-040
pub fn synchrone(
    comet: &Comet,
    tau: f64,
    betas: &[f64],
    t: f64,
    steps: usize,
) -> Result<Vec<Vec3>, CelestialError> {
    betas
        .iter()
        .map(|&b| dust_position(comet, b, tau, 0.0, [1.0, 0.0, 0.0], t, steps))
        .collect()
}

/// 観測者（透視投影）：位置、注視点、上方向。
///
/// Terms: PH-18-040
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observer {
    /// 観測者の位置。
    pub position: Vec3,
    /// 注視点。
    pub target: Vec3,
    /// 画面の上方向（注視方向と平行でないこと）。
    pub up: Vec3,
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(a: Vec3) -> Vec3 {
    let n = dot(a, a).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

/// 点 `p` の画面座標 `(u, v)`（焦点距離 1 の透視投影）。観測者の後ろにあれば `None`。
///
/// # Errors
/// 注視方向と上方向が平行なとき。
///
/// Terms: PH-18-040
pub fn project(obs: &Observer, p: Vec3) -> Result<Option<[f64; 2]>, CelestialError> {
    let look = normalize([
        obs.target[0] - obs.position[0],
        obs.target[1] - obs.position[1],
        obs.target[2] - obs.position[2],
    ]);
    let right_raw = cross(look, obs.up);
    if dot(right_raw, right_raw) < 1e-24 {
        return Err(CelestialError::InvalidParameter(
            "up is parallel to the view direction",
        ));
    }
    let right = normalize(right_raw);
    let up = cross(right, look);
    let q = [
        p[0] - obs.position[0],
        p[1] - obs.position[1],
        p[2] - obs.position[2],
    ];
    let depth = dot(q, look);
    if depth <= 0.0 {
        return Ok(None);
    }
    Ok(Some([dot(q, right) / depth, dot(q, up) / depth]))
}

/// 面密度を描く画面の格子（`u` と `v` の範囲と画素数）。
///
/// Terms: PH-18-040
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenGrid {
    /// `u` の範囲 `[min, max]`。
    pub u: [f64; 2],
    /// `v` の範囲 `[min, max]`。
    pub v: [f64; 2],
    /// 横の画素数。
    pub width: usize,
    /// 縦の画素数。
    pub height: usize,
}

/// 塵の尾の粒子の設定。
///
/// Terms: PH-18-040
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TailSpec {
    /// 輻射圧と重力の比 β（一定）。
    pub beta: f64,
    /// 粒子の数。
    pub particles: usize,
    /// 乱数の種（`echo_core::rng`）。
    pub seed: u64,
    /// 放出時刻の範囲 `[start, end]`。
    pub release_window: [f64; 2],
    /// 放出速さ（核の速度に対する付加分、等方）。
    pub speed: f64,
    /// 粒子の半径（断面積 `π s²`）。
    pub radius: f64,
    /// 粒子の軌道積分の歩数。
    pub steps: usize,
}

/// 描いた面密度の結果。
///
/// Terms: PH-18-040
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceDensity {
    /// 画素ごとの面密度（行優先、`width × height`）。単位は断面積の総和を画素の面積で割った値。
    pub values: Vec<f64>,
    /// 画面に入った粒子の数。
    pub inside: usize,
    /// 観測者の前にあった粒子の数。
    pub in_front: usize,
}

/// 時刻 `t` の塵の面密度を、観測者から見て描く。
///
/// 粒子 `i` は乱数（`Rng::new(seed, 0)` の `uniform_f64(i, ·, ·)`）で放出時刻と等方の方向を得る。
///
/// # Errors
/// 観測者の上方向が不適切なとき、ケプラー解が得られないとき、画素数が 0 のとき。
///
/// Terms: PH-18-040
pub fn render_surface_density(
    comet: &Comet,
    obs: &Observer,
    t: f64,
    spec: &TailSpec,
    grid: &ScreenGrid,
) -> Result<SurfaceDensity, CelestialError> {
    if grid.width == 0 || grid.height == 0 {
        return Err(CelestialError::InvalidParameter("empty screen grid"));
    }
    let rng = Rng::new(spec.seed, 0);
    let [w0, w1] = spec.release_window;
    let du = (grid.u[1] - grid.u[0]) / grid.width as f64;
    let dv = (grid.v[1] - grid.v[0]) / grid.height as f64;
    let sigma = std::f64::consts::PI * spec.radius * spec.radius;
    let mut values = vec![0.0; grid.width * grid.height];
    let mut inside = 0;
    let mut in_front = 0;
    for i in 0..spec.particles {
        let idx = i as u32;
        let tau = w0 + (w1 - w0) * rng.uniform_f64(idx, 0, 0);
        let cos_th = 1.0 - 2.0 * rng.uniform_f64(idx, 0, 1);
        let sin_th = (1.0 - cos_th * cos_th).max(0.0).sqrt();
        let phi = std::f64::consts::TAU * rng.uniform_f64(idx, 0, 2);
        let dir = [sin_th * phi.cos(), sin_th * phi.sin(), cos_th];
        let p = dust_position(comet, spec.beta, tau, spec.speed, dir, t, spec.steps)?;
        let Some([u, v]) = project(obs, p)? else {
            continue;
        };
        in_front += 1;
        if u < grid.u[0] || u >= grid.u[1] || v < grid.v[0] || v >= grid.v[1] {
            continue;
        }
        inside += 1;
        let ix = ((u - grid.u[0]) / du) as usize;
        let iy = ((v - grid.v[0]) / dv) as usize;
        let ix = ix.min(grid.width - 1);
        let iy = iy.min(grid.height - 1);
        values[iy * grid.width + ix] += sigma;
    }
    let area = du * dv;
    for x in values.iter_mut() {
        *x /= area;
    }
    Ok(SurfaceDensity {
        values,
        inside,
        in_front,
    })
}
