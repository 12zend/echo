//! 円制限三体問題（PH-18-036, PH-18-037）。
//!
//! 二天体が円軌道を公転し、第三体の質量がゼロの極限。二天体の距離 1、全質量 1、
//! 公転角速度 1（`G = M = d = n = 1`）に正規化した無次元単位を使い、回転座標系で
//! 二天体を `(-μ, 0, 0)` と `(1 - μ, 0, 0)` に固定する。質量比は
//! `μ = m₂ / (m₁ + m₂)（0 < μ < 1）`。
//!
//! 有効ポテンシャル `Ω = (x² + y²)/2 + (1 − μ)/r₁ + μ/r₂`。
//! 運動方程式（回転系）：
//! `ẍ − 2ẏ = ∂Ω/∂x`、`ÿ + 2ẋ = ∂Ω/∂y`、`z̈ = ∂Ω/∂z`。
//! ヤコビ積分 `C_J = 2Ω − v²` は保存される。
//!
//! ラグランジュ点（PH-18-036）：L1〜L3 は `∂Ω/∂x = 0` の共線解を二分法で求め、
//! L4・L5 は正三角形の頂点 `(1/2 − μ, ±√3/2, 0)`。
//! 小さい μ の共線解の級数：`β = (μ/3)^{1/3}` として、小さい方の天体から
//! L1 までの距離 `γ₁ = β [1 − β/3 − β²/9 + (58/81)β³ − (11/243)β⁴ − (4/9)β⁵]`、
//! L2 までの距離 `γ₂ = β [1 + β/3 − β²/9 + (50/81)β³ + (43/243)β⁴ − (4/9)β⁵]`、
//! L3 の位置 `x₃ = −1 − (5/12)μ + (1127/20736)μ³ + (7889/248832)μ⁴`。
//! 係数はこのモジュールの共線平衡方程式を β または μ で展開して導出し、
//! 数値根と比較して確認した。先頭項 `β` が Hill 近似（カード PH-18-036 §1 T0）。
//!
//! L4・L5 の線形安定性：特性多項式 `λ⁴ + λ² + (27/4) μ(1 − μ) = 0`。
//! 安定条件（Routh）：`μ(1 − μ) < 1/27` ⇔ `μ < ½(1 − √(23/27)) ≈ 0.03852`
//! （μ が大きい側の双対 `μ > 1 − 0.03852` も同様）。導出は特性方程式の
//! 判別式 `1 − 27 μ(1 − μ) > 0` より。
//!
//! 慣性系との一致：回転系から慣性系へは `r_I = R(t) r_R`、
//! `v_I = R(t)(v_R + ẑ × r_R)`（角速度 1、時刻 0 で両系の x 軸を一致）。
//!
//! Terms: PH-18-036, PH-18-037

use super::TideError;

/// 回転座標系または慣性系の位置と速度（正規化単位）。
///
/// Terms: PH-18-036, PH-18-037
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseState {
    /// 位置 (x, y, z)。
    pub position: [f64; 3],
    /// 速度 (vx, vy, vz)。
    pub velocity: [f64; 3],
}

/// 5 つのラグランジュ点（正規化単位の位置）。
///
/// Terms: PH-18-036
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LagrangePoints {
    /// L1（二天体の間、小さい方の天体に近い）。
    pub l1: [f64; 3],
    /// L2（小さい方の天体の外側）。
    pub l2: [f64; 3],
    /// L3（大きい方の天体の外側）。
    pub l3: [f64; 3],
    /// L4（m₂ から見て公転方向に 60°）。
    pub l4: [f64; 3],
    /// L5（m₂ から見て公転方向と逆に 60°）。
    pub l5: [f64; 3],
}

/// 小さい質量比での共線ラグランジュ点の級数（正規化単位）。
///
/// `β = (μ/3)^{1/3}` は Hill 近似の距離（小さい方の天体から L1/L2 まで）。
///
/// Terms: PH-18-036
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollinearSeries {
    /// `β = (μ/3)^{1/3}`。
    pub beta: f64,
    /// L1 の x 座標（二天体の間）。
    pub l1_x: f64,
    /// L2 の x 座標（小さい方の天体の外側）。
    pub l2_x: f64,
    /// L3 の x 座標（大きい方の天体の外側）。
    pub l3_x: f64,
}

/// 複素数（L4/L5 の固有値に使う）。
///
/// Terms: PH-18-036
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex {
    /// 実部。
    pub re: f64,
    /// 虚部。
    pub im: f64,
}

/// 1:1 共鳴領域（回転系で伴天体に近い天体）の軌道の分類。
///
/// Terms: PH-18-035, PH-18-036
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrbitKind {
    /// L4 の周りのタドポール軌道（主天体から見た相対経度が 60° 付近で振動）。
    TadpoleL4,
    /// L5 の周りのタドポール軌道（相対経度が −60° 付近で振動）。
    TadpoleL5,
    /// 馬蹄形軌道（相対経度が L4・L5 の間を L3 側を通って大きく振動する）。
    Horseshoe,
    /// 上記以外（周回・共鳴外など）。
    Other,
}

/// L4・L5 の線形安定性と固有値。
///
/// Terms: PH-18-036
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct L4Stability {
    /// 線形安定なら true（`μ(1 − μ) < 1/27`）。
    pub stable: bool,
    /// 特性多項式の 4 つの根。
    pub eigenvalues: [Complex; 4],
}

fn validate_mu(mu: f64) -> Result<(), TideError> {
    if !(mu > 0.0 && mu < 1.0 && mu.is_finite()) {
        return Err(TideError::InvalidParameter("mass ratio must be in (0, 1)"));
    }
    Ok(())
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// 主天体（質量 1 − μ）の位置。
fn primary1(mu: f64) -> [f64; 3] {
    [-mu, 0.0, 0.0]
}

/// 伴天体（質量 μ）の位置。
fn primary2(mu: f64) -> [f64; 3] {
    [1.0 - mu, 0.0, 0.0]
}

/// 回転座標系の有効ポテンシャル `Ω = (x² + y²)/2 + (1 − μ)/r₁ + μ/r₂`。
///
/// # Errors
/// μ が `(0, 1)` の外、または点が二天体のどちらかに一致するとき。
///
/// Terms: PH-18-036
pub fn effective_potential(mu: f64, position: [f64; 3]) -> Result<f64, TideError> {
    validate_mu(mu)?;
    let r1 = norm3(sub3(position, primary1(mu)));
    let r2 = norm3(sub3(position, primary2(mu)));
    if r1 == 0.0 || r2 == 0.0 || !r1.is_finite() || !r2.is_finite() {
        return Err(TideError::ZeroDistance);
    }
    Ok(0.5 * (position[0] * position[0] + position[1] * position[1]) + (1.0 - mu) / r1 + mu / r2)
}

/// ヤコビ定数 `C_J = 2Ω − v²`（正規化単位）。
///
/// # Errors
/// μ が範囲外、または特異点のとき。
///
/// Terms: PH-18-036, PH-18-037
pub fn jacobi_constant(mu: f64, state: &PhaseState) -> Result<f64, TideError> {
    let omega = effective_potential(mu, state.position)?;
    let v2 = dot3(state.velocity, state.velocity);
    Ok(2.0 * omega - v2)
}

/// 回転座標系の時間微分 `(dx, dy, dz, dvx, dvy, dvz)`。
///
/// # Errors
/// μ が範囲外、または特異点のとき。
///
/// Terms: PH-18-036, PH-18-037
pub fn rotating_derivative(mu: f64, state: &PhaseState) -> Result<PhaseState, TideError> {
    validate_mu(mu)?;
    let p = state.position;
    let v = state.velocity;
    let d1 = sub3(p, primary1(mu));
    let d2 = sub3(p, primary2(mu));
    let r1 = norm3(d1);
    let r2 = norm3(d2);
    if r1 == 0.0 || r2 == 0.0 || !r1.is_finite() || !r2.is_finite() {
        return Err(TideError::ZeroDistance);
    }
    let inv1 = (1.0 - mu) / (r1 * r1 * r1);
    let inv2 = mu / (r2 * r2 * r2);
    let d_omega_dx = p[0] - inv1 * d1[0] - inv2 * d2[0];
    let d_omega_dy = p[1] - inv1 * d1[1] - inv2 * d2[1];
    let d_omega_dz = -inv1 * d1[2] - inv2 * d2[2];
    Ok(PhaseState {
        position: v,
        velocity: [
            2.0 * v[1] + d_omega_dx,
            -2.0 * v[0] + d_omega_dy,
            d_omega_dz,
        ],
    })
}

fn add_scaled_state(base: &PhaseState, k: &PhaseState, factor: f64) -> PhaseState {
    PhaseState {
        position: [
            base.position[0] + factor * k.position[0],
            base.position[1] + factor * k.position[1],
            base.position[2] + factor * k.position[2],
        ],
        velocity: [
            base.velocity[0] + factor * k.velocity[0],
            base.velocity[1] + factor * k.velocity[1],
            base.velocity[2] + factor * k.velocity[2],
        ],
    }
}

/// 回転座標系の 4 次ルンゲ・クッタ法の 1 歩（刻み `dt`）。
///
/// # Errors
/// μ・状態・刻みが有効でないとき。
///
/// Terms: PH-18-036, PH-18-037
pub fn rk4_step(mu: f64, state: &PhaseState, dt: f64) -> Result<PhaseState, TideError> {
    validate_mu(mu)?;
    if !dt.is_finite() {
        return Err(TideError::InvalidParameter("time step must be finite"));
    }
    let k1 = rotating_derivative(mu, state)?;
    let k2 = rotating_derivative(mu, &add_scaled_state(state, &k1, 0.5 * dt))?;
    let k3 = rotating_derivative(mu, &add_scaled_state(state, &k2, 0.5 * dt))?;
    let k4 = rotating_derivative(mu, &add_scaled_state(state, &k3, dt))?;
    let mut out = *state;
    for i in 0..3 {
        out.position[i] += dt / 6.0
            * (k1.position[i] + 2.0 * k2.position[i] + 2.0 * k3.position[i] + k4.position[i]);
        out.velocity[i] += dt / 6.0
            * (k1.velocity[i] + 2.0 * k2.velocity[i] + 2.0 * k3.velocity[i] + k4.velocity[i]);
    }
    Ok(out)
}

/// 回転座標系で `steps` 歩、4 次ルンゲ・クッタ法により積分した最終状態。
///
/// # Errors
/// μ・状態・刻みが有効でないとき。
///
/// Terms: PH-18-037
pub fn integrate(
    mu: f64,
    initial: &PhaseState,
    dt: f64,
    steps: usize,
) -> Result<PhaseState, TideError> {
    let mut state = *initial;
    for _ in 0..steps {
        state = rk4_step(mu, &state, dt)?;
    }
    Ok(state)
}

fn bisect<F: Fn(f64) -> f64>(f: F, mut lo: f64, mut hi: f64, f_lo: f64) -> Result<f64, TideError> {
    let mut flo = f_lo;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            return Ok(mid);
        }
        let fm = f(mid);
        if fm == 0.0 {
            return Ok(mid);
        }
        if (flo < 0.0) == (fm < 0.0) {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// 共線ラグランジュ点の x 座標を二分法で求める（L1, L2, L3 の順）。
fn collinear_x(mu: f64) -> Result<[f64; 3], TideError> {
    let m1 = 1.0 - mu;
    let delta = 1e-12;

    // L1: -μ < x < 1 - μ。f(x) = x - (1-μ)/(x+μ)² + μ/(1-μ-x)²。
    let f1 = |x: f64| x - m1 / ((x + mu) * (x + mu)) + mu / ((1.0 - mu - x) * (1.0 - mu - x));
    let l1_lo = -mu + delta;
    let l1_hi = 1.0 - mu - delta;
    let l1 = bisect(f1, l1_lo, l1_hi, f1(l1_lo))?;

    // L2: x > 1 - μ。f(x) = x - (1-μ)/(x+μ)² - μ/(x-(1-μ))²。
    let f2 = |x: f64| {
        let d1 = x + mu;
        let d2 = x - (1.0 - mu);
        x - m1 / (d1 * d1) - mu / (d2 * d2)
    };
    let l2_lo = 1.0 - mu + delta;
    let mut span = 1.0;
    let mut l2_hi = 1.0 - mu + span;
    for _ in 0..200 {
        if f2(l2_hi) > 0.0 {
            break;
        }
        span *= 2.0;
        l2_hi = 1.0 - mu + span;
        if !l2_hi.is_finite() {
            return Err(TideError::NoConvergence);
        }
    }
    let l2 = bisect(f2, l2_lo, l2_hi, f2(l2_lo))?;

    // L3: x < -μ。f(x) = x + (1-μ)/(x+μ)² + μ/(1-μ-x)²。
    let f3 = |x: f64| {
        let d1 = x + mu;
        let d2 = 1.0 - mu - x;
        x + m1 / (d1 * d1) + mu / (d2 * d2)
    };
    let l3_hi = -mu - delta;
    let mut span = 1.0;
    let mut l3_lo = -mu - span;
    for _ in 0..200 {
        if f3(l3_lo) < 0.0 {
            break;
        }
        span *= 2.0;
        l3_lo = -mu - span;
        if !l3_lo.is_finite() {
            return Err(TideError::NoConvergence);
        }
    }
    let l3 = bisect(f3, l3_lo, l3_hi, f3(l3_lo))?;

    Ok([l1, l2, l3])
}

/// 5 つのラグランジュ点の位置（正規化単位）。
///
/// L1〜L3 は平衡方程式の数値根、L4・L5 は `(1/2 − μ, ±√3/2, 0)`。
///
/// # Errors
/// μ が `(0, 1)` の外、または数値解が収束しないとき。
///
/// Terms: PH-18-036
pub fn lagrange_points(mu: f64) -> Result<LagrangePoints, TideError> {
    validate_mu(mu)?;
    let [l1, l2, l3] = collinear_x(mu)?;
    let y = 3.0_f64.sqrt() * 0.5;
    let x = 0.5 - mu;
    Ok(LagrangePoints {
        l1: [l1, 0.0, 0.0],
        l2: [l2, 0.0, 0.0],
        l3: [l3, 0.0, 0.0],
        l4: [x, y, 0.0],
        l5: [x, -y, 0.0],
    })
}

/// 小さい μ の共線ラグランジュ点の級数近似（正規化単位）。
///
/// `β = (μ/3)^{1/3}` の 6 次までの級数（L1, L2）と、μ の 4 次までの級数（L3）。
/// 適用範囲は μ ≪ 1（物理の太陽–惑星系・地球–月系程度）。
///
/// # Errors
/// μ が `(0, 1)` の外のとき。
///
/// Terms: PH-18-036
pub fn collinear_points_series(mu: f64) -> Result<CollinearSeries, TideError> {
    validate_mu(mu)?;
    let beta = (mu / 3.0).cbrt();
    let gamma1 = beta
        * (1.0
            + beta
                * (-1.0 / 3.0
                    + beta
                        * (-1.0 / 9.0
                            + beta
                                * (58.0 / 81.0 + beta * (-11.0 / 243.0 + beta * (-4.0 / 9.0))))));
    let gamma2 = beta
        * (1.0
            + beta
                * (1.0 / 3.0
                    + beta
                        * (-1.0 / 9.0
                            + beta * (50.0 / 81.0 + beta * (43.0 / 243.0 + beta * (-4.0 / 9.0))))));
    let l3_x = -1.0 - (5.0 / 12.0) * mu
        + (1127.0 / 20736.0) * mu * mu * mu
        + (7889.0 / 248832.0) * mu * mu * mu * mu;
    Ok(CollinearSeries {
        beta,
        l1_x: 1.0 - mu - gamma1,
        l2_x: 1.0 - mu + gamma2,
        l3_x,
    })
}

/// Routh の臨界質量比 `μ_R = ½(1 − √(23/27)) ≈ 0.03852`。
///
/// Terms: PH-18-036
pub fn routh_critical_mass_ratio() -> f64 {
    0.5 * (1.0 - (23.0_f64 / 27.0).sqrt())
}

/// L4・L5 の線形化の特性多項式 `λ⁴ + λ² + (27/4) μ(1 − μ) = 0` の根。
///
/// μ(1 − μ) < 1/27 のときすべて純虚数（線形安定）、それ以外は実部が 0 でない根を持つ。
///
/// # Errors
/// μ が `(0, 1)` の外のとき。
///
/// Terms: PH-18-036
pub fn l4_eigenvalues(mu: f64) -> Result<[Complex; 4], TideError> {
    validate_mu(mu)?;
    let product = mu * (1.0 - mu);
    let disc = 1.0 - 27.0 * product;
    if disc >= 0.0 {
        let root = disc.sqrt();
        let s1 = (-1.0 + root) / 2.0;
        let s2 = (-1.0 - root) / 2.0;
        let w1 = (-s1).max(0.0).sqrt();
        let w2 = (-s2).max(0.0).sqrt();
        Ok([
            Complex { re: 0.0, im: w1 },
            Complex { re: 0.0, im: -w1 },
            Complex { re: 0.0, im: w2 },
            Complex { re: 0.0, im: -w2 },
        ])
    } else {
        let abs_s = (6.75 * product).sqrt();
        let u = ((abs_s - 0.5) / 2.0).sqrt();
        let v = ((abs_s + 0.5) / 2.0).sqrt();
        Ok([
            Complex { re: u, im: v },
            Complex { re: -u, im: -v },
            Complex { re: u, im: -v },
            Complex { re: -u, im: v },
        ])
    }
}

/// L4・L5 の線形安定性の判定と固有値。
///
/// `μ(1 − μ) < 1/27` なら安定。等号は判定上不安定（臨界）とする。
///
/// # Errors
/// μ が `(0, 1)` の外のとき。
///
/// Terms: PH-18-036
pub fn l4_stability(mu: f64) -> Result<L4Stability, TideError> {
    validate_mu(mu)?;
    let eigenvalues = l4_eigenvalues(mu)?;
    let stable = mu * (1.0 - mu) < 1.0 / 27.0;
    Ok(L4Stability {
        stable,
        eigenvalues,
    })
}

fn rotate_z(v: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
}

/// 回転系の状態を時刻 `time`（正規化時間）の慣性系へ変換する。
///
/// `r_I = R(t) r_R`、`v_I = R(t)(v_R + ẑ × r_R)`。`t = 0` で両系の x 軸が一致する。
///
/// # Errors
/// μ が範囲外、または値が有限でないとき。
///
/// Terms: PH-18-036, PH-18-037
pub fn to_inertial(mu: f64, state: &PhaseState, time: f64) -> Result<PhaseState, TideError> {
    validate_mu(mu)?;
    if !time.is_finite() {
        return Err(TideError::InvalidParameter("time must be finite"));
    }
    let r = state.position;
    let v = state.velocity;
    let omega_cross_r = [-r[1], r[0], 0.0];
    let v_rot = [
        v[0] + omega_cross_r[0],
        v[1] + omega_cross_r[1],
        v[2] + omega_cross_r[2],
    ];
    Ok(PhaseState {
        position: rotate_z(r, time),
        velocity: rotate_z(v_rot, time),
    })
}

/// 回転系の軌道列から、1:1 共鳴（タドポール・馬蹄形）を分類する。
///
/// 主天体（質量 1 − μ、位置 `(-μ, 0, 0)`）から見た伴天体の相対経度
/// `atan2(y, x + μ)` を連続に展開し、その振れ幅と中心で判定する：
/// - 振れ幅が π を超え、2π 以下なら馬蹄形（L3 側を通って L4・L5 の間を振動）。
/// - 振れ幅が π 以下で中心が +60° 付近なら L4 のタドポール、−60° 付近なら L5 のタドポール。
/// - 振れ幅が 2π を超える（共鳴の外を周回する）などは [`OrbitKind::Other`]。
///
/// 判定は軌道の一部ではなく全体（少なくとも 1 周期以上）の列に対して行う。
///
/// # Errors
/// μ が `(0, 1)` の外、軌道が 2 点未満、または値が有限でないとき。
///
/// Terms: PH-18-035, PH-18-036
pub fn classify_coorbital_orbit(
    mu: f64,
    trajectory: &[PhaseState],
) -> Result<OrbitKind, TideError> {
    validate_mu(mu)?;
    if trajectory.len() < 2 {
        return Err(TideError::InvalidParameter(
            "trajectory must contain at least two states",
        ));
    }
    let tau = std::f64::consts::TAU;
    let mut min_angle = f64::INFINITY;
    let mut max_angle = f64::NEG_INFINITY;
    let mut previous_raw = 0.0;
    let mut previous_unwrapped = 0.0;
    for (index, state) in trajectory.iter().enumerate() {
        let p = state.position;
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(TideError::InvalidParameter(
                "trajectory positions must be finite",
            ));
        }
        let raw = p[1].atan2(p[0] + mu);
        let unwrapped = if index == 0 {
            raw
        } else {
            let mut delta = raw - previous_raw;
            while delta > std::f64::consts::PI {
                delta -= tau;
            }
            while delta <= -std::f64::consts::PI {
                delta += tau;
            }
            previous_unwrapped + delta
        };
        min_angle = min_angle.min(unwrapped);
        max_angle = max_angle.max(unwrapped);
        previous_raw = raw;
        previous_unwrapped = unwrapped;
    }
    let width = max_angle - min_angle;
    if width > tau {
        return Ok(OrbitKind::Other);
    }
    if width > std::f64::consts::PI {
        return Ok(OrbitKind::Horseshoe);
    }
    let center_raw = 0.5 * (min_angle + max_angle);
    // 中心を [-π, π) に戻して L4 (+60°) / L5 (−60°) と比べる。
    let center = center_raw - tau * (center_raw / tau).round();
    let l4 = std::f64::consts::FRAC_PI_3;
    let sector = 2.0 * std::f64::consts::FRAC_PI_3;
    if center > -0.1 && (center - l4).abs() <= sector {
        Ok(OrbitKind::TadpoleL4)
    } else if center < 0.1 && (center + l4).abs() <= sector {
        Ok(OrbitKind::TadpoleL5)
    } else {
        Ok(OrbitKind::Other)
    }
}

/// 慣性系の状態を時刻 `time` の回転系へ変換する。
///
/// `r_R = R(−t) r_I`、`v_R = R(−t) v_I − ẑ × r_R`。
///
/// # Errors
/// μ が範囲外、または値が有限でないとき。
///
/// Terms: PH-18-036, PH-18-037
pub fn to_rotating(mu: f64, state: &PhaseState, time: f64) -> Result<PhaseState, TideError> {
    validate_mu(mu)?;
    if !time.is_finite() {
        return Err(TideError::InvalidParameter("time must be finite"));
    }
    let r_inertial = rotate_z(state.position, -time);
    let v_inertial = rotate_z(state.velocity, -time);
    let omega_cross_r = [-r_inertial[1], r_inertial[0], 0.0];
    Ok(PhaseState {
        position: r_inertial,
        velocity: [
            v_inertial[0] - omega_cross_r[0],
            v_inertial[1] - omega_cross_r[1],
            v_inertial[2] - omega_cross_r[2],
        ],
    })
}

/// 慣性系での二天体の位置（正規化単位、時刻 `time`）。
fn primaries_inertial(mu: f64, time: f64) -> ([f64; 3], [f64; 3]) {
    (rotate_z(primary1(mu), time), rotate_z(primary2(mu), time))
}

/// 慣性系での第三体の加速度（二天体は円軌道を角速度 1 で公転）。
///
/// # Errors
/// μ が範囲外、位置が二天体に一致する、または値が有限でないとき。
///
/// Terms: PH-18-036, PH-18-037
pub fn inertial_acceleration(
    mu: f64,
    time: f64,
    position: [f64; 3],
) -> Result<[f64; 3], TideError> {
    validate_mu(mu)?;
    if !time.is_finite() {
        return Err(TideError::InvalidParameter("time must be finite"));
    }
    let (p1, p2) = primaries_inertial(mu, time);
    let d1 = sub3(position, p1);
    let d2 = sub3(position, p2);
    let r1 = norm3(d1);
    let r2 = norm3(d2);
    if r1 == 0.0 || r2 == 0.0 || !r1.is_finite() || !r2.is_finite() {
        return Err(TideError::ZeroDistance);
    }
    let k1 = -(1.0 - mu) / (r1 * r1 * r1);
    let k2 = -mu / (r2 * r2 * r2);
    Ok([
        k1 * d1[0] + k2 * d2[0],
        k1 * d1[1] + k2 * d2[1],
        k1 * d1[2] + k2 * d2[2],
    ])
}

/// 慣性系の時間微分 `(dx, dy, dz, dvx, dvy, dvz)`。
///
/// # Errors
/// μ・時刻・状態が有効でないとき。
///
/// Terms: PH-18-036, PH-18-037
pub fn inertial_derivative(
    mu: f64,
    time: f64,
    state: &PhaseState,
) -> Result<PhaseState, TideError> {
    let acceleration = inertial_acceleration(mu, time, state.position)?;
    Ok(PhaseState {
        position: state.velocity,
        velocity: acceleration,
    })
}

fn add_scaled_inertial(base: &PhaseState, k: &PhaseState, factor: f64) -> PhaseState {
    PhaseState {
        position: [
            base.position[0] + factor * k.position[0],
            base.position[1] + factor * k.position[1],
            base.position[2] + factor * k.position[2],
        ],
        velocity: [
            base.velocity[0] + factor * k.velocity[0],
            base.velocity[1] + factor * k.velocity[1],
            base.velocity[2] + factor * k.velocity[2],
        ],
    }
}

/// 慣性系の 4 次ルンゲ・クッタ法の 1 歩。戻り値は `(新しい状態, time + dt)`。
///
/// # Errors
/// μ・時刻・状態・刻みが有効でないとき。
///
/// Terms: PH-18-036, PH-18-037
pub fn rk4_step_inertial(
    mu: f64,
    time: f64,
    state: &PhaseState,
    dt: f64,
) -> Result<(PhaseState, f64), TideError> {
    validate_mu(mu)?;
    if !time.is_finite() || !dt.is_finite() {
        return Err(TideError::InvalidParameter(
            "time and time step must be finite",
        ));
    }
    let k1 = inertial_derivative(mu, time, state)?;
    let s2 = add_scaled_inertial(state, &k1, 0.5 * dt);
    let k2 = inertial_derivative(mu, time + 0.5 * dt, &s2)?;
    let s3 = add_scaled_inertial(state, &k2, 0.5 * dt);
    let k3 = inertial_derivative(mu, time + 0.5 * dt, &s3)?;
    let s4 = add_scaled_inertial(state, &k3, dt);
    let k4 = inertial_derivative(mu, time + dt, &s4)?;
    let mut out = *state;
    for i in 0..3 {
        out.position[i] += dt / 6.0
            * (k1.position[i] + 2.0 * k2.position[i] + 2.0 * k3.position[i] + k4.position[i]);
        out.velocity[i] += dt / 6.0
            * (k1.velocity[i] + 2.0 * k2.velocity[i] + 2.0 * k3.velocity[i] + k4.velocity[i]);
    }
    Ok((out, time + dt))
}

/// 回転系の初期状態（時刻 0）を、慣性系で `steps` 歩積分して戻した最終状態（回転系）。
///
/// 回転系の積分との一致の検証に使う。
///
/// # Errors
/// μ・状態・刻みが有効でないとき。
///
/// Terms: PH-18-037
pub fn integrate_inertial_from_rotating(
    mu: f64,
    initial_rotating: &PhaseState,
    dt: f64,
    steps: usize,
) -> Result<PhaseState, TideError> {
    let mut state = to_inertial(mu, initial_rotating, 0.0)?;
    let mut time = 0.0;
    for _ in 0..steps {
        let (next, next_time) = rk4_step_inertial(mu, time, &state, dt)?;
        state = next;
        time = next_time;
    }
    to_rotating(mu, &state, time)
}
